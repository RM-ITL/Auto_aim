#!/usr/bin/env python3
"""定靶转云台 —— world_yaw 抖动误差源「三选一」诊断 + 图像<->IMU 偏移 Δt 标定。

背景
----
打一块**静止**装甲板、只**来回转云台**时，可算出的装甲板世界方位角本应恒定。
它残余的抖动来自三类互不相同的系统性误差，各自和一个不同的自变量线性相关：

    world_yaw 抖动 ≈ Δt·ω  +  k_θ·θ  +  k_α·α  +  随机噪声
                     └─时间偏移┘  └─外参/标定┘ └─动态/模糊┘

  1. 时间偏移 Δt   ——误差 ∝ ω_gimbal(带符号角速率)。图像↔IMU 到达延迟差，
                     斜率即 Δt(秒)，填进 Gimbal.image_imu_offset 即可消除。
  2. 外参/q_calib ——误差 ∝ θ_gimbal(云台指向角)。相机-IMU 旋转标定有偏，
                     误差随云台**指向**而非速率变化。→ 查 rotation_matrix_*/q_calib。
  3. 动态/运动模糊——误差 ∝ α(角加速度) 或 |ω|(速率大小)。曝光时序/模糊/插值滞后。

用法
----
1. 固定**单块**静止装甲板于 2~3.5m 正前方（视野内仅保留单块静止板，避免双板同帧切换）：
   - 哨兵 bridge 模式：先起 sentry_bridge autoaim_debug.launch.py (allow_fire:=false)，
     再起 ros2 run pipeline sentry_node src/config/sentry.yaml
   - 普通车调试：ros2 run test_pipeline deep_node
   (首次诊断先确保 YAML 中 Gimbal.image_imu_offset = 0.0)
2. 手动/指令让云台在 yaw 上来回扫 ±(15~30°)、~0.5-1Hz，持续 20s+。
3. 另开终端：python3 tools/latency/measure_image_imu_offset.py [--topic /debug]
4. Ctrl-C 结束，看「主误差源」判定与建议。

只读 /debug，不改任何模块，不需要下位机配合。
"""

import argparse
import sys
import unicodedata

import numpy as np
import rclpy
from rclpy.node import Node

try:
    from autoaim_msgs.msg import Debug
except ImportError:
    sys.stderr.write(
        "无法导入 autoaim_msgs.msg.Debug — 请先 source 工作空间:\n"
        "  source install/setup.bash\n"
    )
    raise

MIN_OMEGA = 0.5       # rad/s，回归有效性判据：需有足够帧 |ω| 超过它才算「云台在动」
MAX_ABS_DT_MS = 60.0  # 合理 Δt 上界；超出多半是数据/装配问题，仅告警
R2_STRONG = 0.5       # 单项 R² 高于此 → 该项是显著误差源
R2_WEAK = 0.2         # 最高项 R² 仍低于此 → 残差主要是随机噪声(PnP/检测)


def _unwrap(a):
    return np.unwrap(np.asarray(a, dtype=float))


def _fit1(y, x):
    """单变量线性回归 y = slope·x + b，返回 (slope, R²)。"""
    if np.std(x) < 1e-9:
        return 0.0, 0.0
    slope, b = np.polyfit(x, y, 1)
    y_hat = slope * x + b
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return float(slope), float(r2)


def _fit_multi(y, cols):
    """多元线性回归 y ~ Σ cols + 1，返回 (系数数组, 联合R², 残差RMS)。"""
    X = np.column_stack(list(cols) + [np.ones_like(y)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ coef
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    resid_rms = float(np.sqrt(np.mean((y - y_hat) ** 2)))
    return coef, r2, resid_rms


def _extract_unique_valid(t, armor_yaw, gimbal_yaw, valid):
    """仅提取 raw_armor_valid == True 的真实视觉帧，并去重连续完全相同的 (armor_yaw, gimbal_yaw)。"""
    tv, av, gv = [], [], []
    last_pair = None
    for ti, ai, gi, vi in zip(t, armor_yaw, gimbal_yaw, valid):
        if not vi:
            continue
        if not (np.isfinite(ti) and np.isfinite(ai) and np.isfinite(gi)):
            continue
        pair = (float(ai), float(gi))
        if last_pair is not None and pair == last_pair:
            continue
        tv.append(float(ti))
        av.append(float(ai))
        gv.append(float(gi))
        last_pair = pair
    return np.asarray(tv, dtype=float), np.asarray(av, dtype=float), np.asarray(gv, dtype=float)


def _build_eroded_valid_mask(grid, t_valid, max_gap_s):
    """生成空窗隔离 + ±2 格形态学腐蚀的有效掩码，确保一阶/二阶中心差分不跨越漏检空窗。"""
    if len(grid) < 5 or len(t_valid) < 2:
        return np.zeros(len(grid), dtype=bool)
    idx_r = np.searchsorted(t_valid, grid, side="left")
    idx_l = np.clip(idx_r - 1, 0, len(t_valid) - 1)
    idx_r = np.clip(idx_r, 0, len(t_valid) - 1)
    dist_nearest = np.minimum(np.abs(grid - t_valid[idx_l]), np.abs(t_valid[idx_r] - grid))
    # 同时要求相邻有效样本跨度不超过 max_gap_s，杜绝桥接长漏检空窗
    span = np.abs(t_valid[idx_r] - t_valid[idx_l])
    valid_u = (dist_nearest <= max_gap_s * 0.5) & (span <= max_gap_s)

    # ±2 格形态学腐蚀：保证 omega(±1) 与 alpha(±2) 的差分模板完全位于真实连续有效段内
    eroded = np.zeros_like(valid_u)
    eroded[2:-2] = (
        valid_u[:-4] & valid_u[1:-3] & valid_u[2:-2] & valid_u[3:-1] & valid_u[4:]
    )
    return eroded


def _diagnose(t, armor_yaw, gimbal_yaw, valid, dt_hint=None):
    """把 world_yaw 抖动回归到 ω/θ/α/|ω| 四个自变量，返回各自拟合与联合结果。"""
    t_v, armor_v, gimbal_v = _extract_unique_valid(t, armor_yaw, gimbal_yaw, valid)
    if len(t_v) < 10:
        return None
    dts = np.diff(t_v)
    pos_dts = dts[dts > 0]
    if len(pos_dts) < 5:
        return None
    median_dt = float(np.median(pos_dts))
    dt = max(dt_hint if dt_hint is not None else median_dt, 0.002)
    if t_v[-1] - t_v[0] < dt * 10:
        return None

    grid = np.arange(t_v[0], t_v[-1], dt)
    max_gap_s = max(2.5 * median_dt, 0.05)
    valid_u = _build_eroded_valid_mask(grid, t_v, max_gap_s)

    armor_u = np.interp(grid, t_v, _unwrap(armor_v))
    gimbal_u = np.interp(grid, t_v, _unwrap(gimbal_v))

    omega = np.gradient(gimbal_u, dt)     # 角速率(带符号) → 时间偏移
    alpha = np.gradient(omega, dt)        # 角加速度 → 动态/滞后
    theta = gimbal_u - np.mean(gimbal_u[valid_u]) if valid_u.any() else (gimbal_u - np.mean(gimbal_u))
    absom = np.abs(omega)                 # 速率大小 → 运动模糊

    if valid_u.sum() < 30 or (valid_u & (absom > MIN_OMEGA)).sum() < 20:
        return None

    m = valid_u
    y = armor_u[m] - np.mean(armor_u[m])

    dt_slope, r2_omega = _fit1(y, omega[m])
    _, r2_theta = _fit1(y, theta[m])
    _, r2_alpha = _fit1(y, alpha[m])
    _, r2_absom = _fit1(y, absom[m] - np.mean(absom[m]))

    # 联合回归：扣掉 θ/α 后 ω 的偏系数即「干净」Δt。
    coef, r2_multi, resid_rms = _fit_multi(y, [omega[m], theta[m], alpha[m]])

    return {
        "n": int(m.sum()),
        "n_unique_valid": int(len(t_v)),
        "vision_hz": 1.0 / median_dt if median_dt > 0 else 0.0,
        "omega_span": (float(np.min(omega[m])), float(np.max(omega[m]))),
        "theta_span_deg": float(np.rad2deg(np.ptp(theta[m]))),
        "rms0_deg": float(np.rad2deg(np.sqrt(np.mean(y ** 2)))),
        "singles": [
            ("ω 角速率", r2_omega, "时间偏移 Δt"),
            ("θ 指向角", r2_theta, "外参/q_calib 标定"),
            ("α 角加速度", r2_alpha, "动态/插值滞后"),
            ("|ω| 速率大小", r2_absom, "运动模糊"),
        ],
        "dt_ms_single": dt_slope * 1e3,
        "dt_ms_multi": coef[0] * 1e3,
        "r2_multi": r2_multi,
        "resid_rms_deg": float(np.rad2deg(resid_rms)),
    }


class Collector(Node):
    def __init__(self, topic: str = "debug"):
        super().__init__("image_imu_offset_probe")
        self.topic = topic
        self.t, self.armor_yaw, self.gimbal_yaw, self.valid = [], [], [], []
        self.create_subscription(Debug, topic, self._cb, 50)
        self.get_logger().info(
            f"正在采集 {topic} ... 请保持视野内仅单块静止装甲板并来回扫云台，Ctrl-C 结束"
        )

    def _cb(self, m: Debug):
        self.t.append(self.get_clock().now().nanoseconds * 1e-9)
        self.armor_yaw.append(m.raw_armor_yaw)
        self.gimbal_yaw.append(m.raw_gimbal_yaw)
        self.valid.append(bool(m.raw_armor_valid))


def analyze(c: Collector):
    n = len(c.t)
    if n < 30:
        print(f"\n样本太少 ({n} 条), 无法诊断。请延长采集时间。")
        return
    valid_cnt = sum(c.valid)
    if valid_cnt < 10:
        print(
            f"\n有效帧太少 ({valid_cnt} 条)。确认 sentry_node / deep_node 正在运行且相机能稳定检测到静止装甲板。"
        )
        return
    t = np.asarray(c.t)
    dts = np.diff(t)
    pos_dts = dts[dts > 0]
    pub_dt = max(float(np.median(pos_dts)), 0.002) if len(pos_dts) > 0 else 0.01

    sep = "=" * 92
    sub_sep = "-" * 92
    print(f"\n{sep}")
    print("  ITL_AutoAim 图像 <-> IMU 时间偏移与 world_yaw 抖动误差源「三选一」诊断报告")
    print(sep)
    print("【1. 采样与运动概览】")
    print(f"  原始消息 {n} 条 (valid={valid_cnt}) | 采集时长 {t[-1] - t[0]:.1f} s | /debug 发布率 ≈ {1.0 / pub_dt:.0f} Hz")

    r = _diagnose(t, c.armor_yaw, c.gimbal_yaw, c.valid)
    if r is None:
        print("  [WARN] 有效运动样本不足 — 请在全程盯住单块静止靶的前提下更明显地左右摆动云台 (|ω| > 0.5 rad/s) 后重测。")
        print(sep)
        return

    lo, hi = r["omega_span"]
    print(
        f"  去重真实视觉帧 {r['n_unique_valid']} 条 (≈{r['vision_hz']:.1f} Hz) | "
        f"边界腐蚀后回归点 {r['n']} 条"
    )
    print(
        f"  云台运动覆盖   : 角速度 ω ∈ [{lo:+.2f}, {hi:+.2f}] rad/s | "
        f"扫过角度 Δθ ≈ {r['theta_span_deg']:.0f}° | 待解释抖动 RMS = {r['rms0_deg']:.3f}°"
    )
    print(sub_sep)
    print("【2. 各误差源单独回归对比】（R² = 该项能解释 world_yaw 抖动方差的比例，越高越为主因）")
    def _disp_w(s: str) -> int:
        return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in s)

    def _pad(s: str, width: int) -> str:
        return s + " " * max(0, width - _disp_w(s))

    singles = sorted(r["singles"], key=lambda s: s[1], reverse=True)
    for name, r2, meaning in singles:
        bar = "█" * int(round(max(0.0, min(1.0, r2)) * 20))
        print(f"    {_pad(name, 14)} R²={r2:5.3f} {bar:<20} -> {meaning}")

    best_name, best_r2, best_meaning = singles[0]
    print(
        f"\n  联合回归 (ω + θ + α) 总解释率 R² = {r['r2_multi']:.3f} | "
        f"剩余噪声地板 RMS = {r['resid_rms_deg']:.3f}°（≈ PnP/检测随机噪声）"
    )

    print(sub_sep)
    print("【3. 诊断结论与下一步操作】")
    if best_r2 < R2_WEAK:
        print("  [OK] 主误差源 = 随机噪声（各系统项 R² 均 < 0.20，无显著系统性偏差）")
        print("  -> 图像 <-> IMU 时间偏移不是主要矛盾，Gimbal.image_imu_offset 保持 0 即可。")
        print("  -> 若需继续压低抖动，优先排查相机清晰度、角点检测质量或灯条曝光。")
    elif best_meaning == "时间偏移 Δt":
        print(f"  [ACTION] 主误差源 = 图像 <-> IMU 时间偏移 Δt (R² = {best_r2:.3f})")
        dt_ms = r["dt_ms_multi"]
        print(f"  -> 联合回归 Δt（已扣除静态外参/动态干扰）≈ {dt_ms:+.2f} ms ({dt_ms * 1e-3:+.5f} s)")
        if abs(dt_ms) > MAX_ABS_DT_MS:
            print(f"  -> [WARN] |Δt| > {MAX_ABS_DT_MS:g} ms 偏大，请先确认靶子全程静止且云台做纯 yaw 摆动。")
        print(f"  -> 建议写入配置: Gimbal.image_imu_offset: {dt_ms * 1e-3:+.5f}")
        print("  -> 验证标准: 改完重跑本脚本，时间偏移项 R² 应明显塌陷且 Δt 趋近 0 ms。")
    elif best_meaning.startswith("外参"):
        print(f"  [ACTION] 主误差源 = 相机/云台外参或 q_calib 标定偏差 (R² = {best_r2:.3f})")
        print("  -> 误差随云台指向角 θ 而非角速度 ω 变化；先核查 Solver.coord_converter 的")
        print("     rotation_matrix_camera_to_gimbal / rotation_matrix_gimbal_to_imu 与 Gimbal.q_calib。")
        print("  -> 注意：外参未修好前切勿填 image_imu_offset（Δt 会被外参误差污染）。")
    else:
        print(f"  [ACTION] 主误差源 = 动态/运动模糊 ({best_name}, R² = {best_r2:.3f})")
        print("  -> 误差随角加速度 α 或速率大小 |ω| 变化；请先降低相机曝光时间、")
        print("     适当放缓摆动剧烈度后重测（当前 Δt 估计不可信）。")

    print(sub_sep)
    print("【附：三选一误差源物理含义】")
    print("  · ω (角速度项)      : 对应图像曝光时刻与 IMU 采样时刻的固定时间偏移 Δt（通过 Gimbal.image_imu_offset 补偿）。")
    print("  · θ (指向角项)      : 对应手眼外参 R_camera_to_gimbal / R_gimbal_to_imu 或 q_calib 静态安装偏差。")
    print("  · α / |ω| (动态项)  : 对应长曝光运动模糊、结构弹性形变或机械背隙。")
    print(sep)


def main():
    parser = argparse.ArgumentParser(description="图像<->IMU 时间偏移与抖动误差源诊断工具")
    parser.add_argument("--topic", default="debug", help="Debug 话题名（默认 debug）")
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = Collector(topic=args.topic)
    last_note = node.get_clock().now()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            now = node.get_clock().now()
            if (now - last_note).nanoseconds * 1e-9 >= 3.0:
                if len(node.t) == 0:
                    node.get_logger().warn(
                        f"仍未收到 {args.topic} — 确认 sentry_node / deep_node 已启动 "
                        f"(ros2 topic hz {args.topic} 自查)"
                    )
                last_note = now
    except KeyboardInterrupt:
        pass
    finally:
        analyze(node)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
