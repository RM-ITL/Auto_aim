#!/usr/bin/env python3
"""comm_latency 在线测量工具 —— 估计「电控解包 → 电机到位」的控制滞后。

原理
----
planner 线程每回合向 /debug 发布:
    msg.yaw          上位机规划的目标 yaw (指令)
    msg.yaw_gimbal   下位机反馈的当前 yaw (响应)
跟踪来回运动/小陀螺目标时, 反馈是指令的「延迟 + 平滑」版本。
把指令整体前移 τ 后与反馈做最佳对齐 (最小化均方误差),
使误差最小的 τ 即 comm_latency 的估计。pitch 同理。

用法
----
1. 启动自瞄:
   - 哨兵 bridge 模式: 先起 sentry_bridge autoaim_debug.launch.py (allow_fire:=false),
     再起 ros2 run pipeline sentry_node src/config/sentry.yaml
   - 普通车调试: ros2 run test_pipeline deep_node
2. 让云台稳定跟踪一个「来回平移」或「小陀螺」目标 (信号必须有足够运动, 20s+).
3. 另开终端:
   python3 tools/latency/measure_comm_latency.py --decision-speed 7.0 [--topic /debug]
4. Ctrl-C 结束, 打印:
   - yaw / pitch 的最佳滞后 τ、残差 RMS、「延迟贡献占比」(指令↔反馈, 控制滞后);
   - offset_rms = RMS(target_yaw - yaw_gimbal) (目标真值↔枪管实际, 命中诚实指标),
     并按自转角速度 |ω| 拆成 低速档/高速档, 分别对应 low/high_speed_delay_time。

只读 /debug, 不改任何模块, 不需要下位机配合。
"""

import argparse
import sys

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

MAX_LAG_S = 0.15    # 搜索的最大滞后 (s), 150ms 足够覆盖笨重云台
MOVE_STD_DEG = 1.0  # 反馈角滑窗标准差低于此值视为静止段, 不参与估计


def _wrap(x):
    """把角度差包裹到 [-pi, pi], 避免 ±pi 处跳变污染 RMS。"""
    return (np.asarray(x, dtype=float) + np.pi) % (2 * np.pi) - np.pi


def _unwrap(x):
    return np.unwrap(np.asarray(x, dtype=float))


class Collector(Node):
    def __init__(self, topic: str = "debug"):
        super().__init__("comm_latency_probe")
        self.topic = topic
        self.t, self.cmd_yaw, self.fb_yaw = [], [], []
        self.cmd_pitch, self.fb_pitch, self.fire = [], [], []
        self.tgt_yaw, self.omega = [], []
        self.enable_control, self.target_valid = [], []
        self.create_subscription(Debug, topic, self._cb, 50)
        self.get_logger().info(f"正在采集 {topic} ... 让云台跟踪运动目标, Ctrl-C 结束")

    def _cb(self, m: Debug):
        self.t.append(self.get_clock().now().nanoseconds * 1e-9)
        self.cmd_yaw.append(float(m.yaw))
        self.fb_yaw.append(float(m.yaw_gimbal))
        self.cmd_pitch.append(float(m.pitch))
        self.fb_pitch.append(float(m.pitch_gimbal))
        self.fire.append(1.0 if m.fire else 0.0)
        self.tgt_yaw.append(float(m.target_yaw))
        self.omega.append(float(m.omega))
        self.enable_control.append(bool(m.enable_control))
        self.target_valid.append(bool(m.target_valid))


def _best_lag(t, cmd, fb, enable_control, dt):
    """在均匀网格上搜索使 fb(k) ≈ cmd(k-n) 均方误差最小的滞后 n*·dt（含 unwrap 与双端失控掩码）。"""
    if len(t) < 20 or t[-1] - t[0] < dt * 20:
        return None
    grid = np.arange(t[0], t[-1], dt)
    cmd_u = np.interp(grid, t, _unwrap(cmd))
    fb_u = np.interp(grid, t, _unwrap(fb))
    ctrl_u = np.interp(grid, t, np.asarray(enable_control, dtype=float)) > 0.5

    # 只在「运动段」评估: 反馈角滑窗标准差达标且处于控制使能的样本才计入。
    win = max(3, int(0.05 / dt))
    move = np.zeros(len(fb_u), dtype=bool)
    for i in range(len(fb_u)):
        s = fb_u[max(0, i - win): i + win]
        move[i] = np.std(np.rad2deg(s)) > MOVE_STD_DEG
    if (move & ctrl_u).sum() < win * 4:
        return None

    max_n = min(int(MAX_LAG_S / dt), len(fb_u) - 1)
    errs = []
    for n in range(max_n + 1):
        a = fb_u[n:]
        b = cmd_u[: len(fb_u) - n] if n > 0 else cmd_u
        ctrl_b = ctrl_u[: len(fb_u) - n] if n > 0 else ctrl_u
        # 双端掩码：同时要求反馈端 k 与指令端 k-n 均处于 enable_control=True
        msk = move[n:] & ctrl_u[n:] & ctrl_b
        if msk.sum() < win * 4:
            errs.append(np.inf)
            continue
        diff = _wrap(a[msk] - b[msk])
        errs.append(float(np.mean(diff ** 2)))
    errs = np.asarray(errs, dtype=float)
    if not np.any(np.isfinite(errs)):
        return None
    n_star = int(np.argmin(errs))
    if not np.isfinite(errs[n_star]):
        return None
    rms_best = float(np.sqrt(errs[n_star]))
    rms0 = float(np.sqrt(errs[0])) if np.isfinite(errs[0]) else rms_best
    return {
        "lag_ms": n_star * dt * 1e3,
        "rms0_deg": float(np.rad2deg(rms0)),
        "rms_best_deg": float(np.rad2deg(rms_best)),
        "lag_share": 1.0 - (rms_best / rms0 if rms0 > 1e-9 else 1.0),
    }


def _offset_rms(t, tgt_yaw, fb_yaw, omega, target_valid, dt, decision_speed: float):
    """诚实瞄准误差: RMS(target_yaw - yaw_gimbal)（先 unwrap 再插值，并过滤无目标帧）。"""
    if len(t) < 20 or t[-1] - t[0] < dt * 20:
        return None
    grid = np.arange(t[0], t[-1], dt)
    tgt_u = np.interp(grid, t, _unwrap(tgt_yaw))
    fb_u = np.interp(grid, t, _unwrap(fb_yaw))
    om_u = np.abs(np.interp(grid, t, np.asarray(omega, dtype=float)))
    valid_u = np.interp(grid, t, np.asarray(target_valid, dtype=float)) > 0.5
    err = np.rad2deg(np.abs(_wrap(tgt_u - fb_u)))

    win = max(3, int(0.05 / dt))
    move = np.zeros(len(fb_u), dtype=bool)
    for i in range(len(fb_u)):
        s = fb_u[max(0, i - win): i + win]
        move[i] = np.std(np.rad2deg(s)) > MOVE_STD_DEG
    active = move & valid_u
    if active.sum() < win * 4:
        return None

    def _rms(mask):
        return float(np.sqrt(np.mean(err[mask] ** 2))) if mask.sum() else None

    lo = active & (om_u < decision_speed)
    hi = active & (om_u >= decision_speed)
    return {
        "all": _rms(active),
        "low": _rms(lo), "n_low": int(lo.sum()),
        "high": _rms(hi), "n_high": int(hi.sum()),
    }


def _report_offset(r, decision_speed: float):
    if r is None:
        print("[OFFSET] 有效运动样本不足 — 无法评估 offset_rms")
        return
    print(f"[OFFSET] offset_rms(target_yaw - yaw_gimbal) 整体 = {r['all']:.3f}°  (3m小装甲预算 ~1.14°)")
    lo = f"{r['low']:.3f}°" if r["low"] is not None else "样本不足"
    hi = f"{r['high']:.3f}°" if r["high"] is not None else "样本不足"
    print(f"         低速档 |ω|<{decision_speed:g} rad/s: {lo} (n={r['n_low']}) -> 验证 low_speed_delay_time")
    print(f"         高速档 |ω|>={decision_speed:g} rad/s: {hi} (n={r['n_high']}) -> 验证 high_speed_delay_time")


def _report(name, r):
    if r is None:
        print(f"[{name}] 有效运动样本不足 — 请让云台在 enable_control=true 下明显来回运动后重测")
        return
    print(
        f"[{name}] comm_latency ≈ {r['lag_ms']:.1f} ms | "
        f"零滞后RMS {r['rms0_deg']:.3f}° -> 对齐后RMS {r['rms_best_deg']:.3f}° | "
        f"延迟贡献占比 {r['lag_share'] * 100:.0f}%"
    )


def analyze(c: Collector, decision_speed: float):
    n = len(c.t)
    if n < 50:
        print(f"\n样本太少 ({n} 条), 无法估计。请延长采集时间。")
        return
    t = np.asarray(c.t, dtype=float)
    dts = np.diff(t)
    pos_dts = dts[dts > 0]
    if len(pos_dts) == 0:
        print("\n时间戳无递增样本，无法估计。")
        return
    dt = max(float(np.median(pos_dts)), 0.002)
    print("\n================ comm_latency 测量结果 ================")
    print(
        f"样本 {n} 条 (ctrl={sum(c.enable_control)}, target={sum(c.target_valid)}), "
        f"时长 {t[-1] - t[0]:.1f}s, 发布率 ≈ {1.0 / dt:.0f} Hz (dt≈{dt * 1e3:.1f}ms)"
    )
    _report("YAW  ", _best_lag(t, c.cmd_yaw, c.fb_yaw, c.enable_control, dt))
    _report("PITCH", _best_lag(t, c.cmd_pitch, c.fb_pitch, c.enable_control, dt))
    print("------------------------------------------------------")
    _report_offset(
        _offset_rms(t, c.tgt_yaw, c.fb_yaw, c.omega, c.target_valid, dt, decision_speed),
        decision_speed,
    )
    print(f"开火占比 fire_rate = {np.mean(c.fire) * 100:.0f}%")
    print("------------------------------------------------------")
    print("下一步: 把 YAW 的 comm_latency 值 (加上 ~2ms send_latency) 填进")
    print("        config 的 Planner.high_speed_delay_time / low_speed_delay_time,")
    print("        重测应看到 offset_rms 下降 (比 fire_rate 上升更可信)。")
    print("======================================================")


def main():
    parser = argparse.ArgumentParser(description="云台控制滞后与跟踪误差在线测量工具")
    parser.add_argument("--topic", default="debug", help="Debug 话题名（默认 debug）")
    parser.add_argument(
        "--decision-speed",
        type=float,
        default=7.0,
        help="高低速自转角速度分档阈值 rad/s，对齐 Planner.decision_speed（默认 7.0）",
    )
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
                        f"仍未收到 {args.topic} 消息 — 确认 sentry_node / deep_node 已启动且云台在跟踪目标 "
                        f"(ros2 topic hz {args.topic} 可自查)"
                    )
                last_note = now
    except KeyboardInterrupt:
        pass
    finally:
        analyze(node, args.decision_speed)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
