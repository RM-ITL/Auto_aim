#!/usr/bin/env python3
"""comm_latency 与真实净滞后验收工具（支持在线 ROS 2 订阅与离线 rosbag2 `.db3` 复盘）。

原理
----
1. 控制滞后 comm_latency（指令 ↔ 反馈）:
   planner 线程每回合向 /debug 发布:
       msg.yaw          上位机规划的目标 yaw (指令)
       msg.yaw_gimbal   下位机反馈的当前 yaw (响应)
   把指令整体前移 τ 后与反馈做最佳对齐 (最小化均方误差), 使误差最小的 τ 即 comm_latency。

2. 真实弹道净滞后（BL-15, 枪管实际 ↔ 未来飞时后装甲板真值）:
   /debug.target_yaw 本身已包含 delay_time + fly_time 预测超前,
   因此 offset_rms(target_yaw - yaw_gimbal) 仅反映「云台落后超前指令多少」, 无法衡量 delay_time 调参净收益。
   本工具利用 /debug.raw_armor_yaw(t) 与飞时 t_fly(t) = dist(t) / bullet_speed(t)（来自 /target 或命令行）
   构造真实命中基准:
       gun_yaw(t) = yaw_gimbal(t) - static_bias
       e_hit(t)   = wrap(gun_yaw(t) - raw_armor_yaw(t + t_fly(t)))
   沿目标角速度方向投影:
       signed_err(t) = sign(v_raw(t)) * e_hit(t)
       < 0 表示枪口落后于未来落点（需增大 delay_time）, > 0 表示过超前（需减小 delay_time）, ≈ 0 为精准补偿。
   同时区分 ALL_MOVE（全运动段）与 STEADY（平缓近匀速段，剔除折返急加减速拐点），避免单摆/高频往复拐点掩盖稳态延迟。

用法
----
在线采集:
  python3 tools/latency/measure_comm_latency.py --decision-speed 7.0 [--topic /debug] [--target-topic /target]
离线复盘 rosbag2:
  python3 tools/latency/measure_comm_latency.py --bag bags/std3_phase3_ab_delay48ms_20261215_170343
"""

import argparse
import contextlib
import math
import os
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from typing import List, Optional
from urllib.request import pathname2url

import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.serialization import deserialize_message
    from autoaim_msgs.msg import Debug, Target
except ImportError:
    sys.stderr.write(
        "无法导入 rclpy / autoaim_msgs.msg.{Debug,Target} — 请先 source 工作空间:\n"
        "  source /opt/ros/humble/setup.bash && source install/setup.bash\n"
    )
    raise

MAX_LAG_S = 0.15          # 控制滞后搜索上限 (s)
MAX_FLY_TIME_S = 1.0      # 飞时物理夹断上限 (s), 防止离群测距撑爆保护带
MOVE_STD_DEG = 1.0        # 反馈角滑窗标准差低于此值视为静止段
RAW_STEP_JUMP_DEG = 5.0   # 原始相邻有效视觉帧 raw_armor_yaw 跳变超过此值视为切板/掉跟不连续点
MIN_VEL_DEG_S = 10.0      # 运动段最小 |d(raw_armor_yaw)/dt| (deg/s)
STEADY_ACC_DEG_S2 = 180.0 # 平缓段最大 |d²(raw_armor_yaw)/dt²| (deg/s²)
STATIC_VEL_DEG_S = 3.0    # 静止段最大 |d(raw_armor_yaw)/dt| (deg/s), 用于估计静态偏置
STATIC_ACC_DEG_S2 = 30.0  # 静止段最大 |d²(raw_armor_yaw)/dt²| (deg/s²), 剔除往复折返拐点
STATIC_OMEGA_RAD_S = 0.5  # 静止段最大 |omega| (rad/s), 剔除自转目标


def _wrap(x):
    """把角度差包裹到 [-pi, pi], 避免 ±pi 处跳变污染 RMS。"""
    return (np.asarray(x, dtype=float) + np.pi) % (2 * np.pi) - np.pi


def _unwrap(x):
    return np.unwrap(np.asarray(x, dtype=float))


def _natural_sort_key(path: str):
    parts = re.split(r"(\d+)", os.path.basename(path))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _interp_finite_angle(grid: np.ndarray, t: np.ndarray, angle_seq):
    """仅对有限角度点解包并插值，避免单个 NaN 经 unwrap cumsum 毒化后续全部样本。"""
    arr = np.asarray(angle_seq, dtype=float)
    ok = np.isfinite(arr) & np.isfinite(t)
    if ok.sum() < 2:
        return None
    return np.interp(grid, t[ok], _unwrap(arr[ok]))


def _build_vision_valid_mask(grid: np.ndarray, t_valid: np.ndarray, max_gap_s: float) -> np.ndarray:
    """基于有效视觉帧时间跨度构造连续掩码，兼容 60~100Hz 异步视觉与 100Hz /debug 脉冲语义。"""
    if len(grid) == 0 or len(t_valid) < 2:
        return np.zeros(len(grid), dtype=bool)
    idx_r = np.searchsorted(t_valid, grid, side="left")
    idx_l = np.clip(idx_r - 1, 0, len(t_valid) - 1)
    idx_r = np.clip(idx_r, 0, len(t_valid) - 1)
    span = t_valid[idx_r] - t_valid[idx_l]
    in_range = (grid >= t_valid[0]) & (grid <= t_valid[-1])
    return in_range & (span <= max_gap_s)


@dataclass
class SampleBuffer:
    t: List[float] = field(default_factory=list)
    cmd_yaw: List[float] = field(default_factory=list)
    fb_yaw: List[float] = field(default_factory=list)
    cmd_pitch: List[float] = field(default_factory=list)
    fb_pitch: List[float] = field(default_factory=list)
    fire: List[float] = field(default_factory=list)
    bullet_speed: List[float] = field(default_factory=list)
    tgt_yaw: List[float] = field(default_factory=list)
    omega: List[float] = field(default_factory=list)
    radius: List[float] = field(default_factory=list)
    enable_control: List[bool] = field(default_factory=list)
    target_valid: List[bool] = field(default_factory=list)
    raw_armor_yaw: List[float] = field(default_factory=list)
    raw_armor_valid: List[bool] = field(default_factory=list)
    # 可选 /target 距离流，用于逐帧计算 t_fly(t) = dist_plate(t) / bullet_speed(t)
    target_t: List[float] = field(default_factory=list)
    target_dist: List[float] = field(default_factory=list)

    def append_debug(self, ts_s: float, m: Debug):
        self.t.append(ts_s)
        self.cmd_yaw.append(float(m.yaw))
        self.fb_yaw.append(float(m.yaw_gimbal))
        self.cmd_pitch.append(float(m.pitch))
        self.fb_pitch.append(float(m.pitch_gimbal))
        self.fire.append(1.0 if m.fire else 0.0)
        self.bullet_speed.append(float(m.bullet_speed))
        self.tgt_yaw.append(float(m.target_yaw))
        self.omega.append(float(m.omega))
        self.radius.append(float(getattr(m, "radius", 0.0)))
        self.enable_control.append(bool(m.enable_control))
        self.target_valid.append(bool(m.target_valid))
        self.raw_armor_yaw.append(float(m.raw_armor_yaw))
        self.raw_armor_valid.append(bool(m.raw_armor_valid))

    def append_target(self, ts_s: float, m: Target):
        d = float(np.sqrt(m.x * m.x + m.y * m.y + m.z * m.z))
        if np.isfinite(d) and 0.2 <= d <= 20.0:
            self.target_t.append(ts_s)
            self.target_dist.append(d)

    def sort_by_time(self):
        if len(self.t) > 1 and any(self.t[i] > self.t[i + 1] for i in range(len(self.t) - 1)):
            idx = np.argsort(np.asarray(self.t, dtype=float), kind="mergesort")
            for attr in (
                "t", "cmd_yaw", "fb_yaw", "cmd_pitch", "fb_pitch", "fire", "bullet_speed",
                "tgt_yaw", "omega", "radius", "enable_control", "target_valid",
                "raw_armor_yaw", "raw_armor_valid",
            ):
                seq = getattr(self, attr)
                setattr(self, attr, [seq[i] for i in idx])
        if len(self.target_t) > 1 and any(
            self.target_t[i] > self.target_t[i + 1] for i in range(len(self.target_t) - 1)
        ):
            tidx = np.argsort(np.asarray(self.target_t, dtype=float), kind="mergesort")
            self.target_t = [self.target_t[i] for i in tidx]
            self.target_dist = [self.target_dist[i] for i in tidx]


class Collector(Node):
    def __init__(self, topic: str = "debug", target_topic: str = "target"):
        super().__init__("comm_latency_probe")
        self.topic = topic
        self.target_topic = target_topic
        self.buf = SampleBuffer()
        self.create_subscription(Debug, topic, self._cb_debug, 50)
        if target_topic:
            self.create_subscription(Target, target_topic, self._cb_target, 50)
        self.get_logger().info(
            f"正在采集 {topic}"
            + (f" (+ {target_topic} 测距)" if target_topic else "")
            + " ... 让云台跟踪运动目标, Ctrl-C 结束"
        )

    def _cb_debug(self, m: Debug):
        ts = self.get_clock().now().nanoseconds * 1e-9
        self.buf.append_debug(ts, m)

    def _cb_target(self, m: Target):
        ts = self.get_clock().now().nanoseconds * 1e-9
        self.buf.append_target(ts, m)


def load_from_bag(bag_path: str, debug_topic: str = "/debug", target_topic: str = "/target") -> SampleBuffer:
    """从 rosbag2 目录或单个 .db3 文件只读离线加载 /debug 与可选 /target。"""
    if not bag_path or not bag_path.strip():
        raise FileNotFoundError("rosbag2 路径为空")
    if os.path.isdir(bag_path):
        dbs = sorted(
            (os.path.join(bag_path, fn) for fn in os.listdir(bag_path) if fn.endswith(".db3")),
            key=_natural_sort_key,
        )
    else:
        if not os.path.isfile(bag_path):
            raise FileNotFoundError(f"找不到 rosbag2 文件或目录: {bag_path}")
        dbs = [bag_path]
    if not dbs:
        raise FileNotFoundError(f"未在 {bag_path} 找到 .db3 文件")

    dbg_candidates = {debug_topic, "/" + debug_topic.lstrip("/")}
    tgt_candidates = {target_topic, "/" + target_topic.lstrip("/")} if target_topic else set()

    def _pick_topic(topic_meta, candidates, expected_type):
        for k in candidates:
            if k in topic_meta:
                tid, ttype, fmt = topic_meta[k]
                if ttype != expected_type:
                    raise ValueError(f"话题 {k} 消息类型为 {ttype!r}，期望 {expected_type!r}")
                if fmt != "cdr":
                    raise ValueError(f"话题 {k} 序列化格式为 {fmt!r}，仅支持 'cdr'")
                return tid
        return None

    buf = SampleBuffer()
    for db in dbs:
        if not os.path.isfile(db):
            raise FileNotFoundError(f"找不到分片文件: {db}")
        uri = f"file:{pathname2url(os.path.abspath(db))}?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as con:
            cur = con.cursor()
            topic_meta = {
                name: (tid, ttype, fmt)
                for tid, name, ttype, fmt in cur.execute(
                    "SELECT id, name, type, serialization_format FROM topics"
                )
            }
            dbg_tid = _pick_topic(topic_meta, dbg_candidates, "autoaim_msgs/msg/Debug")
            tgt_tid = _pick_topic(topic_meta, tgt_candidates, "autoaim_msgs/msg/Target") if tgt_candidates else None
            if dbg_tid is not None:
                for ts_ns, data in cur.execute(
                    "SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp",
                    (dbg_tid,),
                ):
                    buf.append_debug(ts_ns * 1e-9, deserialize_message(data, Debug))
            if tgt_tid is not None:
                for ts_ns, data in cur.execute(
                    "SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp",
                    (tgt_tid,),
                ):
                    buf.append_target(ts_ns * 1e-9, deserialize_message(data, Target))
    buf.sort_by_time()
    return buf


def _best_lag(t, cmd, fb, enable_control, dt):
    """在均匀网格上搜索使 fb(k) ≈ cmd(k-n) 均方误差最小的滞后 n*·dt（含 NaN 过滤与双端失控掩码）。"""
    if len(t) < 20 or t[-1] - t[0] < dt * 20:
        return None
    grid = np.arange(t[0], t[-1], dt)
    cmd_u = _interp_finite_angle(grid, t, cmd)
    fb_u = _interp_finite_angle(grid, t, fb)
    if cmd_u is None or fb_u is None:
        return None
    finite_pair = np.isfinite(np.asarray(cmd, dtype=float)) & np.isfinite(np.asarray(fb, dtype=float))
    ctrl_u = np.interp(grid, t, (np.asarray(enable_control, dtype=bool) & finite_pair).astype(float)) > 0.5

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
    """指令追随误差: RMS(target_yaw - yaw_gimbal)（注意 target_yaw 已含飞时与延迟预测超前）。"""
    if len(t) < 20 or t[-1] - t[0] < dt * 20:
        return None
    grid = np.arange(t[0], t[-1], dt)
    tgt_u = _interp_finite_angle(grid, t, tgt_yaw)
    fb_u = _interp_finite_angle(grid, t, fb_yaw)
    if tgt_u is None or fb_u is None:
        return None
    om_arr = np.asarray(omega, dtype=float)
    om_u = np.abs(np.interp(grid, t, np.where(np.isfinite(om_arr), om_arr, 0.0)))
    finite_pair = np.isfinite(np.asarray(tgt_yaw, dtype=float)) & np.isfinite(np.asarray(fb_yaw, dtype=float))
    valid_u = np.interp(grid, t, (np.asarray(target_valid, dtype=bool) & finite_pair).astype(float)) > 0.5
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


def _ballistic_net_lag(
    buf: SampleBuffer,
    dt: float,
    yaw_offset_deg: Optional[float] = None,
    fly_time_ms: Optional[float] = None,
    distance_m: Optional[float] = None,
):
    """基于 raw_armor_yaw(t + t_fly) 的真实弹道净滞后评估（BL-15）。"""
    t = np.asarray(buf.t, dtype=float)
    raw_valid = np.asarray(buf.raw_armor_valid, dtype=bool)
    ctrl = np.asarray(buf.enable_control, dtype=bool)
    cmd_arr = np.asarray(buf.cmd_yaw, dtype=float)
    fb_arr = np.asarray(buf.fb_yaw, dtype=float)
    raw_arr = np.asarray(buf.raw_armor_yaw, dtype=float)
    if len(t) < 40 or t[-1] - t[0] < dt * 30:
        return None

    valid_idx = np.where(raw_valid & np.isfinite(raw_arr) & np.isfinite(t))[0]
    if len(valid_idx) < 30:
        return None
    t_valid = t[valid_idx]
    v_dts = np.diff(t_valid)
    pos_v_dts = v_dts[v_dts > 0]
    if len(pos_v_dts) < 5:
        return None
    med_vision_dt = float(np.median(pos_v_dts))
    max_vision_gap = max(2.5 * med_vision_dt, 0.05)

    # 重采样到均匀时间网格（仅在有限样本与连续有效视觉区间使用）
    grid = np.arange(t[0], t[-1], dt)
    n = len(grid)
    cmd_u = _interp_finite_angle(grid, t, cmd_arr)
    fb_u = _interp_finite_angle(grid, t, fb_arr)
    if cmd_u is None or fb_u is None:
        return None
    raw_valid_u = _unwrap(raw_arr[valid_idx])
    raw_u = np.interp(grid, t_valid, raw_valid_u)

    # 用有效视觉帧跨度生成 valid_g，兼容 60~90Hz 异步视觉与 100Hz /debug 脉冲 semantic
    valid_g = _build_vision_valid_mask(grid, t_valid, max_vision_gap)
    finite_cf = np.isfinite(cmd_arr) & np.isfinite(fb_arr)
    ctrl_g = np.interp(grid, t, (ctrl & finite_cf).astype(float)) > 0.9

    # 插值前先在原始有效视觉帧序列上检测切板/丢跟跳变，防止跨多步插值将跳变均摊逃逸检测
    jump = np.zeros(n, dtype=bool)
    raw_frame_jumps = np.where(np.abs(np.rad2deg(np.diff(raw_valid_u))) > RAW_STEP_JUMP_DEG)[0]
    for j in raw_frame_jumps:
        i0 = int(np.searchsorted(grid, t_valid[j], side="left"))
        i1 = int(np.searchsorted(grid, t_valid[j + 1], side="right"))
        jump[max(0, i0): min(n, max(i0 + 1, i1))] = True
    d_raw_step = np.abs(np.rad2deg(np.diff(raw_u, prepend=raw_u[0])))
    jump |= d_raw_step > RAW_STEP_JUMP_DEG

    # 中心平滑差分估计目标方位角速度 v_raw (rad/s) 与角加速度 a_raw (rad/s²)
    smooth_k = max(3, int(round(0.05 / dt))) | 1  # ~50 ms 奇数窗口
    kernel = np.ones(smooth_k, dtype=float) / smooth_k
    raw_sm = np.convolve(raw_u, kernel, mode="same")
    v_raw = np.gradient(raw_sm, dt)
    a_raw = np.gradient(v_raw, dt)
    v_deg_s = np.rad2deg(v_raw)
    a_deg_s2 = np.rad2deg(a_raw)

    # jump 与丢跟空窗边沿邻域保护（±smooth_k），避免切板过渡或线性桥接斜率污染静止段与偏置估计
    jump_near = np.zeros(n, dtype=bool)
    for ji in np.where(jump | (~valid_g))[0]:
        jump_near[max(0, ji - smooth_k): min(n, ji + smooth_k + 1)] = True

    om_arr = np.asarray(buf.omega, dtype=float)
    omega_g = np.interp(grid, t, np.where(np.isfinite(om_arr), om_arr, 0.0))

    # 1) 静态偏置估计（Planner.yaw_offset：严格静止低加减速低自转段 cmd_yaw - raw_armor_yaw）
    static_msk = (
        valid_g
        & ctrl_g
        & (~jump_near)
        & (np.abs(v_deg_s) < STATIC_VEL_DEG_S)
        & (np.abs(a_deg_s2) < STATIC_ACC_DEG_S2)
        & (np.abs(omega_g) < STATIC_OMEGA_RAD_S)
    )
    static_msk[:smooth_k] = False
    static_msk[-smooth_k:] = False
    servo_static_err_deg = None
    if static_msk.sum() >= 25:
        servo_static_err_deg = float(np.rad2deg(np.median(_wrap(fb_u[static_msk] - cmd_u[static_msk]))))

    bias_warning = None
    if yaw_offset_deg is not None:
        bias_rad = float(np.deg2rad(yaw_offset_deg))
        bias_src = "CLI(--yaw-offset-deg)"
    elif static_msk.sum() >= 25:
        bias_rad = float(np.median(_wrap(cmd_u[static_msk] - raw_u[static_msk])))
        bias_src = f"静止段 cmd-raw 中位数(n={int(static_msk.sum())})"
    else:
        pos_m = valid_g & ctrl_g & (~jump_near) & (v_deg_s >= MIN_VEL_DEG_S)
        neg_m = valid_g & ctrl_g & (~jump_near) & (v_deg_s <= -MIN_VEL_DEG_S)
        pos_m[:smooth_k] = pos_m[-smooth_k:] = False
        neg_m[:smooth_k] = neg_m[-smooth_k:] = False
        n_pos = int(pos_m.sum())
        n_neg = int(neg_m.sum())
        if n_pos >= 25 and n_neg >= 25:
            med_pos = float(np.median(_wrap(cmd_u[pos_m] - raw_u[pos_m])))
            med_neg = float(np.median(_wrap(cmd_u[neg_m] - raw_u[neg_m])))
            vp = float(np.median(v_raw[pos_m]))
            vn = float(np.median(-v_raw[neg_m]))
            # 按正反角速率反权求 v=0 截距（速率对称时退化为等权均值，非对称时不把超前量误吞为偏置）
            bias_rad = (vn * med_pos + vp * med_neg) / (vp + vn)
            bias_src = f"正反向速率加权截距(+n={n_pos}/-n={n_neg})"
            vel_ratio = max(vp, vn) / max(min(vp, vn), 1e-6)
            cnt_ratio = max(n_pos, n_neg) / min(n_pos, n_neg)
            if vel_ratio > 2.0 or cnt_ratio > 5.0:
                bias_warning = (
                    f"缺静止段且正反向运动明显不对称(速率比 {vel_ratio:.1f}x, 样本比 {cnt_ratio:.1f}x)，"
                    "建议显式传入 --yaw-offset-deg 以核验机械零偏"
                )
        else:
            bias_rad = 0.0
            bias_src = "缺静止段且非双向对称，暂按 0°（未吞超前量）"
            bias_warning = "未检测到足够静止段或双向对称运动，请显式传入 --yaw-offset-deg 以防机械零偏误差"

    gun_u = fb_u - bias_rad
    cmd_nb = cmd_u - bias_rad

    # 2) 飞时 t_fly(t) 估计：优先级 --fly-time-ms > --distance-m > /target（扣减前板半径）
    vb_arr = np.asarray(buf.bullet_speed, dtype=float)
    vb_ok = np.isfinite(vb_arr) & (vb_arr >= 10.0) & (vb_arr <= 35.0)
    vb_valid = vb_arr[vb_ok]
    vb_med = float(np.median(vb_valid)) if len(vb_valid) else 22.0
    vb_label = f"{vb_med:.1f}m/s" if len(vb_valid) else "22.0m/s[默认回退]"
    vb_g = np.interp(grid, t, np.where(vb_ok, vb_arr, vb_med))

    t_fly_g = None
    t_fly_src = None
    target_cov_g = np.ones(n, dtype=bool)
    if fly_time_ms is not None:
        t_fly_g = np.clip(np.full(n, float(fly_time_ms) * 1e-3, dtype=float), 0.0, MAX_FLY_TIME_S)
        t_fly_src = f"CLI(--fly-time-ms={fly_time_ms:.1f}ms)"
    elif distance_m is not None:
        dist_med = float(distance_m)
        t_fly_g = np.clip(dist_med / vb_g, 0.0, MAX_FLY_TIME_S)
        note = " [覆盖 /target]" if len(buf.target_t) >= 10 else ""
        t_fly_src = f"CLI(--distance-m={dist_med:.2f}m, v0_med={vb_label}){note}"
    elif len(buf.target_t) >= 10:
        tt = np.asarray(buf.target_t, dtype=float)
        td = np.asarray(buf.target_dist, dtype=float)
        order = np.argsort(tt)
        tt_s, td_s = tt[order], td[order]
        dist_center_g = np.interp(grid, tt_s, td_s)
        tgt_pos_dts = np.diff(tt_s)
        tgt_pos_dts = tgt_pos_dts[tgt_pos_dts > 0]
        med_tgt_dt = float(np.median(tgt_pos_dts)) if len(tgt_pos_dts) else 0.01
        max_tgt_gap = max(0.5, 5.0 * med_tgt_dt)
        target_cov_g = _build_vision_valid_mask(grid, tt_s, max_tgt_gap)
        # /target 为车体中心距离，扣减 Debug.radius 得前装甲板近似距离（对齐 Planner::plan）
        r_arr = np.asarray(buf.radius, dtype=float) if len(buf.radius) == len(t) else np.zeros_like(t)
        r_clean = np.where(np.isfinite(r_arr) & (r_arr >= 0.0) & (r_arr <= 0.5), r_arr, 0.0)
        r_g = np.interp(grid, t, r_clean)
        dist_plate_g = np.maximum(0.2, dist_center_g - r_g)
        r_med = float(np.median(r_g[target_cov_g])) if target_cov_g.any() else 0.0
        dist_med = float(np.median(dist_plate_g[target_cov_g])) if target_cov_g.any() else float(np.median(td_s))
        t_fly_g = np.clip(dist_plate_g / vb_g, 0.0, MAX_FLY_TIME_S)
        t_fly_src = f"/target(前板中位={dist_med:.2f}m, 扣r≈{r_med:.2f}m, v0={vb_label})"

    # 逐样本前缀和前瞻掩码：确保 [k - smooth_k, k + n_fut[k]] 内无跳变/失控/丢跟/测距断流，
    # 避免用全局 max(t_fly) 造成远距离群帧或变距录包误杀近距高频切板样本。
    bad = (~valid_g) | (~ctrl_g) | (~target_cov_g) | jump
    bad_cs = np.concatenate(([0], np.cumsum(bad.astype(np.int64))))
    k_idx = np.arange(n, dtype=np.int64)
    if t_fly_g is not None:
        n_fut = np.maximum(smooth_k, np.ceil(t_fly_g / dt).astype(np.int64) + 2)
    else:
        n_fut = np.full(n, smooth_k, dtype=np.int64)
    in_bounds = (k_idx >= smooth_k) & (k_idx + n_fut < n)
    lo_idx = np.clip(k_idx - smooth_k, 0, n - 1)
    hi_idx = np.clip(k_idx + n_fut, 0, n - 1)
    cont_ok = in_bounds & ((bad_cs[hi_idx + 1] - bad_cs[lo_idx]) == 0)

    move_mask = cont_ok & (np.abs(v_deg_s) >= MIN_VEL_DEG_S)
    steady_mask = move_mask & (np.abs(a_deg_s2) <= STEADY_ACC_DEG_S2)

    def _eval_subset(mask):
        cnt = int(mask.sum())
        if cnt < 20:
            return None
        sgn = np.sign(v_raw[mask])
        abs_v = np.abs(v_raw[mask])

        # 指令超前量（相对当下 raw_armor_yaw(t)）
        e_cmd_now = sgn * _wrap(cmd_nb[mask] - raw_u[mask])
        cmd_lead_ms = float(np.median(e_cmd_now / abs_v) * 1e3)

        # 枪口相对当下 raw_armor_yaw(t)（正=超前，负=滞后）
        e_gun_now = sgn * _wrap(gun_u[mask] - raw_u[mask])
        now_err_med_deg = float(np.rad2deg(np.median(e_gun_now)))
        now_rms_deg = float(np.rad2deg(np.sqrt(np.mean(e_gun_now ** 2))))
        now_lead_ms = float(np.median(e_gun_now / abs_v) * 1e3)

        out = {
            "n": cnt,
            "cmd_lead_ms": cmd_lead_ms,
            "now_err_med_deg": now_err_med_deg,
            "now_rms_deg": now_rms_deg,
            "now_lead_ms": now_lead_ms,
        }
        if t_fly_g is not None:
            t_fut = grid[mask] + t_fly_g[mask]
            raw_fut = np.interp(t_fut, grid, raw_u)
            e_hit = sgn * _wrap(gun_u[mask] - raw_fut)
            out["t_fly_med_ms"] = float(np.median(t_fly_g[mask]) * 1e3)
            out["hit_err_med_deg"] = float(np.rad2deg(np.median(e_hit)))
            out["hit_rms_deg"] = float(np.rad2deg(np.sqrt(np.mean(e_hit ** 2))))
            # 正=过超前，负=滞后于未来落点（需增大 delay_time）
            out["net_lead_ms"] = float(np.median(e_hit / abs_v) * 1e3)
        return out

    return {
        "bias_deg": float(np.rad2deg(bias_rad)),
        "bias_src": bias_src,
        "bias_warning": bias_warning,
        "servo_static_err_deg": servo_static_err_deg,
        "t_fly_src": t_fly_src,
        "t_fly_med_ms": float(np.median(t_fly_g[target_cov_g]) * 1e3) if (t_fly_g is not None and target_cov_g.any()) else None,
        "all_move": _eval_subset(move_mask),
        "steady": _eval_subset(steady_mask),
    }


def _report_offset(r, decision_speed: float):
    if r is None:
        print("[CMD_FOLLOW] 有效运动样本不足 — 无法评估 target_yaw - yaw_gimbal")
        return
    print(
        f"[CMD_FOLLOW] RMS(target_yaw - yaw_gimbal) 整体 = {r['all']:.3f}°  "
        "(注: target_yaw 已含飞时/延迟预测超前, 仅表征伺服追随超前指令误差)"
    )
    lo = f"{r['low']:.3f}°" if r["low"] is not None else "样本不足"
    hi = f"{r['high']:.3f}°" if r["high"] is not None else "样本不足"
    print(f"             低速档 |ω|<{decision_speed:g} rad/s: {lo} (n={r['n_low']})")
    print(f"             高速档 |ω|>={decision_speed:g} rad/s: {hi} (n={r['n_high']})")


def _report_ballistic(b):
    if b is None:
        print("[NET_LAG] 缺少有效 raw_armor_yaw 样本 — 无法计算真实弹道净滞后")
        return
    bias_note = f"[NET_LAG] Planner yaw_offset 估计 = {b['bias_deg']:+.2f}° [{b['bias_src']}]"
    if b.get("servo_static_err_deg") is not None:
        bias_note += f" | 静止段伺服静差(fb-cmd) = {b['servo_static_err_deg']:+.2f}°"
    print(bias_note)
    if b.get("bias_warning"):
        print(f"          [WARN] {b['bias_warning']}")
    if b["t_fly_src"] and b["t_fly_med_ms"] is not None:
        print(f"          飞时来源     = {b['t_fly_src']} (中位 t_fly ≈ {b['t_fly_med_ms']:.1f} ms)")
    else:
        print("          飞时来源     = 缺失（未收到 /target 且未传 --fly-time-ms/--distance-m，仅报当下超前量）")

    for label, sub in (("ALL_MOVE", b["all_move"]), ("STEADY  ", b["steady"])):
        if sub is None:
            print(f"          {label}: 有效样本不足")
            continue
        line = (
            f"          {label} (n={sub['n']:4d}): "
            f"cmd超前={sub['cmd_lead_ms']:+5.1f}ms | "
            f"枪口vs当下: 中位={sub['now_err_med_deg']:+5.2f}° RMS={sub['now_rms_deg']:4.2f}° ({sub['now_lead_ms']:+5.1f}ms)"
        )
        if "net_lead_ms" in sub:
            line += (
                f" | 枪口vs未来(t+t_fly): 中位={sub['hit_err_med_deg']:+5.2f}° "
                f"RMS={sub['hit_rms_deg']:4.2f}° (净余量={sub['net_lead_ms']:+5.1f}ms)"
            )
        print(line)

    ref = b["steady"] or b["all_move"]
    if ref and "net_lead_ms" in ref:
        net_ms = ref["net_lead_ms"]
        if abs(net_ms) < 8.0:
            verdict = "补偿基本精准（|净余量| < 8 ms）"
        elif net_ms < 0:
            verdict = f"枪口落后未来落点 {-net_ms:.1f} ms（建议将对应 delay_time 调大 ~{-net_ms * 1e-3:.3f} s）"
        else:
            verdict = f"枪口过超前未来落点 {net_ms:.1f} ms（建议将对应 delay_time 调小 ~{net_ms * 1e-3:.3f} s）"
        print(f"          -> 判定(优先看 STEADY): {verdict}")


def _report(name, r):
    if r is None:
        print(f"[{name}] 有效运动样本不足 — 请让云台在 enable_control=true 下明显来回运动后重测")
        return
    print(
        f"[{name}] comm_latency ≈ {r['lag_ms']:.1f} ms | "
        f"零滞后RMS {r['rms0_deg']:.3f}° -> 对齐后RMS {r['rms_best_deg']:.3f}° | "
        f"延迟贡献占比 {r['lag_share'] * 100:.0f}%"
    )


def analyze(
    buf: SampleBuffer,
    decision_speed: float,
    yaw_offset_deg: Optional[float] = None,
    fly_time_ms: Optional[float] = None,
    distance_m: Optional[float] = None,
):
    buf.sort_by_time()
    n = len(buf.t)
    if n < 50:
        print(f"\n样本太少 ({n} 条), 无法估计。请延长采集时间。")
        return
    t = np.asarray(buf.t, dtype=float)
    dts = np.diff(t)
    pos_dts = dts[dts > 0]
    if len(pos_dts) == 0:
        print("\n时间戳无递增样本，无法估计。")
        return
    dt = max(float(np.median(pos_dts)), 0.002)
    print("\n================ comm_latency & 净滞后测量结果 ================")
    print(
        f"样本 {n} 条 (ctrl={sum(buf.enable_control)}, target={sum(buf.target_valid)}, "
        f"raw={sum(buf.raw_armor_valid)}, /target={len(buf.target_t)}), "
        f"时长 {t[-1] - t[0]:.1f}s, 发布率 ≈ {1.0 / dt:.0f} Hz (dt≈{dt * 1e3:.1f}ms)"
    )
    _report("YAW  ", _best_lag(t, buf.cmd_yaw, buf.fb_yaw, buf.enable_control, dt))
    _report("PITCH", _best_lag(t, buf.cmd_pitch, buf.fb_pitch, buf.enable_control, dt))
    print("--------------------------------------------------------------")
    _report_ballistic(
        _ballistic_net_lag(
            buf,
            dt,
            yaw_offset_deg=yaw_offset_deg,
            fly_time_ms=fly_time_ms,
            distance_m=distance_m,
        )
    )
    print("--------------------------------------------------------------")
    _report_offset(
        _offset_rms(t, buf.tgt_yaw, buf.fb_yaw, buf.omega, buf.target_valid, dt, decision_speed),
        decision_speed,
    )
    print(f"开火占比 fire_rate = {np.mean(buf.fire) * 100:.0f}%")
    print("--------------------------------------------------------------")
    print("说明: 1) 先用 [YAW] comm_latency (+~2ms send_latency) 设 Planner delay_time 初值;")
    print("      2) 再用 [NET_LAG] STEADY 枪口vs未来(t+t_fly) 净余量趋近 0ms 验收调参净收益")
    print("         (注: raw_armor_yaw 滞后曝光 τ_vis，反馈滞后 τ_fb，净余量含约 τ_vis-τ_fb ~ 8-15ms 参考偏置)。")
    print("==============================================================")


def main():
    parser = argparse.ArgumentParser(description="云台控制滞后与真实弹道净滞后测量工具（在线/离线 rosbag2）")
    parser.add_argument("--topic", default="debug", help="Debug 话题名（默认 debug）")
    parser.add_argument(
        "--target-topic",
        default="target",
        help="Target 话题名，用于逐帧测距算 t_fly（默认 target；传空串可禁用）",
    )
    parser.add_argument(
        "--bag",
        default=None,
        help="离线分析 rosbag2 目录或 .db3 文件路径（不启 ROS 2 节点）",
    )
    parser.add_argument(
        "--decision-speed",
        type=float,
        default=7.0,
        help="高低速自转角速度分档阈值 rad/s，对齐 Planner.decision_speed（默认 7.0）",
    )
    parser.add_argument(
        "--yaw-offset-deg",
        type=float,
        default=None,
        help="显式指定静态机械偏置 (deg)；默认自动从静止段估算",
    )
    parser.add_argument(
        "--fly-time-ms",
        type=float,
        default=None,
        help="显式指定固定子弹飞行时间 (ms)；默认优先由 /target 距离与 bullet_speed 计算",
    )
    parser.add_argument(
        "--distance-m",
        type=float,
        default=None,
        help="无 /target 话题时手动指定目标距离 (m)，结合 bullet_speed 算 t_fly",
    )
    args, ros_args = parser.parse_known_args()

    if not math.isfinite(args.decision_speed) or args.decision_speed <= 0.0:
        parser.error("--decision-speed 必须为有限正数")
    if args.yaw_offset_deg is not None and not math.isfinite(args.yaw_offset_deg):
        parser.error("--yaw-offset-deg 必须为有限实数")
    if args.fly_time_ms is not None and (not math.isfinite(args.fly_time_ms) or args.fly_time_ms < 0.0):
        parser.error("--fly-time-ms 必须为有限非负数")
    if args.distance_m is not None and (not math.isfinite(args.distance_m) or args.distance_m <= 0.0):
        parser.error("--distance-m 必须为有限正数")

    if args.bag is not None:
        buf = load_from_bag(args.bag, debug_topic=args.topic, target_topic=args.target_topic)
        analyze(
            buf,
            args.decision_speed,
            yaw_offset_deg=args.yaw_offset_deg,
            fly_time_ms=args.fly_time_ms,
            distance_m=args.distance_m,
        )
        return

    rclpy.init(args=ros_args)
    node = Collector(topic=args.topic, target_topic=args.target_topic)
    last_note = node.get_clock().now()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            now = node.get_clock().now()
            if (now - last_note).nanoseconds * 1e-9 >= 3.0:
                if len(node.buf.t) == 0:
                    node.get_logger().warn(
                        f"仍未收到 {args.topic} 消息 — 确认 sentry_node / deep_node 已启动且云台在跟踪目标 "
                        f"(ros2 topic hz {args.topic} 可自查)"
                    )
                last_note = now
    except KeyboardInterrupt:
        pass
    finally:
        analyze(
            node.buf,
            args.decision_speed,
            yaw_offset_deg=args.yaw_offset_deg,
            fly_time_ms=args.fly_time_ms,
            distance_m=args.distance_m,
        )
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
