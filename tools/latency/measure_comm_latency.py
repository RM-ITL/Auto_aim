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
import unicodedata
from dataclasses import dataclass, field
from typing import List, Optional
from urllib.request import pathname2url

import numpy as np


def _disp_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad(text: str, width: int, align: str = "left") -> str:
    pad = max(0, width - _disp_width(text))
    return (text + " " * pad) if align == "left" else (" " * pad + text)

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
    """把角度差包裹到 [-pi, pi], 避免 ±pi 处跳变污染 RMS（NaN 安全，无 RuntimeWarning）。"""
    if np.isscalar(x):
        xf = float(x)
        if not math.isfinite(xf):
            return np.float64(np.nan)
        return np.float64((xf + np.pi) % (2.0 * np.pi) - np.pi)
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        xf = float(arr)
        if not math.isfinite(xf):
            return np.float64(np.nan)
        return np.float64((xf + np.pi) % (2.0 * np.pi) - np.pi)
    out = np.full(arr.shape, np.nan, dtype=float)
    mask = np.isfinite(arr)
    if np.any(mask):
        out[mask] = (arr[mask] + np.pi) % (2.0 * np.pi) - np.pi
    return out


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
    # 诊断扩展字段（均来自 /debug，用于滤波器收敛防误导与电控/Pitch 体检）
    cmd_yaw_vel: List[float] = field(default_factory=list)
    cmd_yaw_acc: List[float] = field(default_factory=list)
    fb_yaw_vel: List[float] = field(default_factory=list)
    fb_yaw_acc: List[float] = field(default_factory=list)
    fb_pitch_vel: List[float] = field(default_factory=list)
    raw_gimbal_yaw: List[float] = field(default_factory=list)
    single_plate: List[bool] = field(default_factory=list)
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
        self.cmd_yaw_vel.append(float(getattr(m, "yaw_vel", float("nan"))))
        self.cmd_yaw_acc.append(float(getattr(m, "yaw_acc", float("nan"))))
        self.fb_yaw_vel.append(float(getattr(m, "yaw_vel_gimbal", float("nan"))))
        self.fb_yaw_acc.append(float(getattr(m, "yaw_acc_gimbal", float("nan"))))
        self.fb_pitch_vel.append(float(getattr(m, "pitch_vel_gimbal", float("nan"))))
        self.raw_gimbal_yaw.append(float(getattr(m, "raw_gimbal_yaw", float("nan"))))
        self.single_plate.append(bool(getattr(m, "single_plate", False)))

    def append_target(self, ts_s: float, m: Target):
        d = float(np.sqrt(m.x * m.x + m.y * m.y + m.z * m.z))
        if np.isfinite(d) and 0.2 <= d <= 20.0:
            self.target_t.append(ts_s)
            self.target_dist.append(d)

    def sort_by_time(self):
        if len(self.t) > 1 and any(self.t[i] > self.t[i + 1] for i in range(len(self.t) - 1)):
            idx = np.argsort(np.asarray(self.t, dtype=float), kind="mergesort")
            n_t = len(idx)
            for attr in (
                "t", "cmd_yaw", "fb_yaw", "cmd_pitch", "fb_pitch", "fire", "bullet_speed",
                "tgt_yaw", "omega", "radius", "enable_control", "target_valid",
                "raw_armor_yaw", "raw_armor_valid",
                "cmd_yaw_vel", "cmd_yaw_acc", "fb_yaw_vel", "fb_yaw_acc", "fb_pitch_vel",
                "raw_gimbal_yaw", "single_plate",
            ):
                seq = getattr(self, attr)
                if len(seq) == n_t:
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

    # 可选指令角速度与单板模式标记（用于检测滤波器速度是否收敛，防止高频手甩误导调整 delay_time）
    cmd_yv_g = None
    cmd_yv_ok_g = None
    if len(buf.cmd_yaw_vel) == len(t):
        cyv = np.asarray(buf.cmd_yaw_vel, dtype=float)
        ok_cyv = np.isfinite(cyv) & np.isfinite(t)
        # 仅当速度字段实际填充了非零数据时才启用（排除 test_node_aimer 等未赋值全 0.0f 的话题）
        if ok_cyv.sum() >= 20 and np.any(np.abs(cyv[ok_cyv]) > 1e-6):
            cmd_yv_g = np.interp(grid, t[ok_cyv], cyv[ok_cyv])
            cmd_yv_ok_g = (
                (grid >= t[ok_cyv][0])
                & (grid <= t[ok_cyv][-1])
                & (np.interp(grid, t, ok_cyv.astype(float)) > 0.9)
            )
    sp_g = None
    if len(buf.single_plate) == len(t):
        sp_g = np.interp(grid, t, np.asarray(buf.single_plate, dtype=float)) > 0.5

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
        if cmd_yv_g is not None and cmd_yv_ok_g is not None:
            m_v = mask & cmd_yv_ok_g
            if int(m_v.sum()) >= 20:
                out["vel_ratio"] = float(
                    np.median((np.sign(v_raw[m_v]) * cmd_yv_g[m_v]) / np.abs(v_raw[m_v]))
                )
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
        "steady_vehicle": _eval_subset(steady_mask & (~sp_g)) if sp_g is not None else None,
        "steady_single": _eval_subset(steady_mask & sp_g) if sp_g is not None else None,
    }


def _boxcar_smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 0 or len(x) == 0:
        return x.copy()
    w = 2 * k + 1
    pad = np.pad(x, (k, k), mode="edge")
    cs = np.concatenate(([0.0], np.cumsum(pad)))
    return (cs[w:] - cs[:-w]) / w


def _detect_yaw_step_overshoot(
    grid: np.ndarray,
    cmd_y_g: np.ndarray,
    fb_y_g: np.ndarray,
    ctrl_g: np.ndarray,
    cmd_ok_g: np.ndarray,
    fb_ok_g: np.ndarray,
    dt: float,
):
    """检测控制段内干净 Yaw 阶跃的欠阻尼超调与回弹（免疫开环、慢速正弦与手摇干扰）。"""
    ng = len(grid)
    min_seg = max(10, int(round(0.35 / dt)))
    if ng < min_seg:
        return None

    valid_g = ctrl_g & cmd_ok_g & fb_ok_g
    # 候选阶跃起点：1) enable_control 上升沿（含首帧）；2) 连续控制中指令 30ms 内突跳 >= 5°
    cand = []
    if valid_g[0]:
        cand.append(0)
    rising = np.where(valid_g[1:] & (~valid_g[:-1]))[0] + 1
    cand.extend(int(i) for i in rising)
    step3 = max(1, int(round(0.03 / dt)))
    if ng > step3:
        cmd_jmp = np.abs(np.rad2deg(_wrap(cmd_y_g[step3:] - cmd_y_g[:-step3])))
        err_now = np.abs(np.rad2deg(_wrap(cmd_y_g[step3:] - fb_y_g[step3:])))
        mid_steps = np.where(valid_g[step3:] & valid_g[:-step3] & (cmd_jmp >= 5.0) & (err_now >= 4.0))[0] + step3
        cand.extend(int(i) for i in mid_steps)
    cand = sorted(set(cand))

    debounce = max(1, int(round(0.40 / dt)))
    cross_win = max(5, int(round(0.45 / dt)))
    pk_win = max(5, int(round(0.25 / dt)))
    post_win = max(5, int(round(0.35 / dt)))
    pre_step = max(1, int(round(0.03 / dt)))

    events = []
    last_accepted = -debounce * 2
    for e in cand:
        if e - last_accepted < debounce:
            continue
        # 要求起点前云台相对平稳（排除切入前已在高速手摇的段）
        if e >= pre_step and fb_ok_g[e - pre_step]:
            pre_vel = abs(float(np.rad2deg(_wrap(fb_y_g[e] - fb_y_g[e - pre_step])))) / (pre_step * dt)
            if pre_vel > 50.0:
                continue
        # 找连续有效控制段末端（最多看 0.85 s）
        max_end = min(ng, e + max(min_seg, int(round(0.85 / dt))))
        end = e
        while end < max_end and valid_g[end]:
            end += 1
        if end - e < min_seg:
            continue

        fb0 = fb_y_g[e]
        jump0 = float(np.rad2deg(_wrap(cmd_y_g[e] - fb0)))
        jump2 = float(np.rad2deg(_wrap(cmd_y_g[min(end - 1, e + 2)] - fb0)))
        if abs(jump0) < 3.5 or (jump0 * jump2 <= 0.0):
            continue
        sgn = 1.0 if jump0 > 0.0 else -1.0
        fb_rel = sgn * np.rad2deg(fb_y_g[e:end] - fb0)
        cmd_rel = sgn * np.rad2deg(cmd_y_g[e:end] - fb0)
        wlen = len(fb_rel)

        # 确认闭环确实响应（至少在 0.45s 内向指令方向追出 >= 80% 阶跃幅值且 >= 3°）
        c_end = min(wlen, cross_win)
        if float(np.max(fb_rel[:c_end])) < max(3.0, 0.80 * min(abs(jump0), float(np.median(cmd_rel[:min(wlen, 10)])))):
            continue

        cross_idx = np.where((fb_rel[:c_end] >= cmd_rel[:c_end]) & (cmd_rel[:c_end] >= 3.0) & (fb_rel[:c_end] >= 3.0))[0]
        if len(cross_idx) == 0:
            # 有效响应但无超调（过阻尼/临界阻尼健康阶跃）
            events.append({
                "t_s": float(grid[e] - grid[0]),
                "jump_deg": jump0,
                "os_deg": 0.0,
                "os_pct": 0.0,
                "rebound_deg": 0.0,
                "flagged": False,
            })
            last_accepted = e
            continue

        k_cross = int(cross_idx[0])
        k_pk_end = min(wlen, k_cross + pk_win)
        k_pk = k_cross + int(np.argmax(fb_rel[k_cross:k_pk_end]))
        fb_pk = float(fb_rel[k_pk])
        cmd_at_pk = float(cmd_rel[k_pk])
        cmd_max_rise = float(np.max(cmd_rel[:k_pk + 1]))

        # 过滤“算法瞬态假脉冲/切板跳变”：干净阶跃要求起点 40ms 后到过峰后 150ms 内，
        # 指令自身不得出现 >=4°/步 的反向/切板断崖跳变，且在到达反馈峰值前指令不得已回撤 >45%
        k_hold0 = min(wlen - 1, max(1, int(round(0.04 / dt))))
        k_hold1 = min(wlen, k_pk + max(3, int(round(0.15 / dt))))
        if k_hold1 - k_hold0 >= 2:
            cmd_step_jumps = np.abs(np.diff(cmd_rel[k_hold0:k_hold1]))
            if float(np.max(cmd_step_jumps)) >= 4.0:
                continue
        if cmd_max_rise > 1e-3 and cmd_at_pk < 0.55 * cmd_max_rise:
            continue

        # 存在明显超调时，必须确认过峰后存在回拉（排除持续朝同一方向逃逸/手摇）
        p_end = min(wlen, k_pk + post_win)
        os_cmd_deg = fb_pk - cmd_at_pk
        pullback = (fb_pk - float(np.min(fb_rel[k_pk:p_end]))) if p_end > k_pk + 3 else 0.0
        has_pullback = (p_end > k_pk + 3) and (pullback >= max(0.5, 0.30 * max(0.0, os_cmd_deg)))

        # 严格超调量：反馈超过整个上升期最高指令 cmd_max_rise 的净值，免疫指令提前回撤假阳性
        os_strict_deg = max(0.0, fb_pk - cmd_max_rise)
        os_strict_pct = 100.0 * os_strict_deg / max(cmd_max_rise, 1e-3)
        os_cmd_pct = 100.0 * max(0.0, os_cmd_deg) / max(max(abs(jump0), cmd_at_pk), 1e-3)
        # 回弹量只在过峰后指令自身未再突跳的区间评估
        if p_end > k_pk + 3:
            cmd_post = cmd_rel[k_pk:p_end]
            post_jumps = np.where(np.abs(np.diff(cmd_post)) >= 4.0)[0]
            p_clean_end = (k_pk + int(post_jumps[0]) + 1) if len(post_jumps) > 0 else p_end
            rebound_deg = (
                float(np.min(fb_rel[k_pk:p_clean_end] - cmd_rel[k_pk:p_clean_end]))
                if p_clean_end > k_pk + 3
                else 0.0
            )
        else:
            rebound_deg = 0.0

        cmd_retreat_ok = (cmd_max_rise - cmd_at_pk) <= max(2.5, 0.25 * cmd_max_rise)
        strict_warn = has_pullback and (os_strict_deg >= 1.5 and os_strict_pct >= 18.0)
        rebound_warn = (
            has_pullback
            and cmd_retreat_ok
            and (os_cmd_deg >= 4.0 and os_cmd_pct >= 25.0 and rebound_deg <= -1.5)
        )
        if strict_warn:
            rep_deg, rep_pct = os_strict_deg, os_strict_pct
        elif rebound_warn:
            rep_deg, rep_pct = os_cmd_deg, os_cmd_pct
        else:
            rep_deg, rep_pct = os_strict_deg, os_strict_pct

        events.append({
            "t_s": float(grid[e + k_pk] - grid[0]),
            "jump_deg": jump0,
            "os_deg": rep_deg,
            "os_pct": rep_pct,
            "rebound_deg": rebound_deg,
            "flagged": bool(strict_warn or rebound_warn),
        })
        last_accepted = e

    if not events:
        return None
    flagged = [ev for ev in events if ev["flagged"]]
    worst = max(flagged, key=lambda x: x["os_pct"]) if flagged else max(events, key=lambda x: x["os_pct"])
    return {
        "n_steps": len(events),
        "n_flagged": len(flagged),
        "max_os_deg": worst["os_deg"],
        "max_os_pct": worst["os_pct"],
        "worst_t_s": worst["t_s"],
        "worst_jump_deg": worst["jump_deg"],
        "worst_rebound_deg": worst["rebound_deg"],
    }


def _detect_pitch_oscillation(
    grid: np.ndarray,
    cmd_p_g: np.ndarray,
    fb_p_g: np.ndarray,
    ctrl_g: np.ndarray,
    cp_ok_g: np.ndarray,
    fp_ok_g: np.ndarray,
    dt: float,
):
    """检测控制段内 Pitch 2.3~14 Hz 欠阻尼/自激震荡（即使未撞限位锁死也能检出，免疫慢速手摆靶）。"""
    ng = len(grid)
    min_seg = max(10, int(round(0.30 / dt)))
    if ng < min_seg:
        return None

    valid_g = ctrl_g & cp_ok_g & fp_ok_g
    # 拆分为连续控制段
    segs = []
    i = 0
    while i < ng:
        if not valid_g[i]:
            i += 1
            continue
        j = i
        while j < ng and valid_g[j]:
            j += 1
        if j - i >= min_seg:
            segs.append((i, j))
        i = j

    prom_deg = 2.0        # Zig-zag 滞回门限，滤除 <2° 微小毛刺
    min_half_s = 0.035    # 对应 <= 14.3 Hz
    max_half_s = 0.220    # 对应 >= 2.27 Hz（免疫 ~1 Hz 正常上下摆靶）
    k_hp = max(3, int(round(0.18 / dt)))

    best = None
    for s0, s1 in segs:
        err = np.rad2deg(_wrap(fb_p_g[s0:s1] - cmd_p_g[s0:s1]))
        ts = grid[s0:s1]
        # 滞回 Zig-zag 提取交替局部极值点 [(idx, val), ...]
        ext = []
        mode = 0  # 0=未定, +1=寻极大值, -1=寻极小值
        hi_i, hi_v = 0, float(err[0])
        lo_i, lo_v = 0, float(err[0])
        for k in range(1, len(err)):
            v = float(err[k])
            if mode == 0:
                if v > hi_v:
                    hi_i, hi_v = k, v
                if v < lo_v:
                    lo_i, lo_v = k, v
                if hi_v - v >= prom_deg:
                    ext.append((hi_i, hi_v))
                    mode = -1
                    lo_i, lo_v = k, v
                elif v - lo_v >= prom_deg:
                    ext.append((lo_i, lo_v))
                    mode = 1
                    hi_i, hi_v = k, v
            elif mode == 1:
                if v > hi_v:
                    hi_i, hi_v = k, v
                elif hi_v - v >= prom_deg:
                    ext.append((hi_i, hi_v))
                    mode = -1
                    lo_i, lo_v = k, v
            else:
                if v < lo_v:
                    lo_i, lo_v = k, v
                elif v - lo_v >= prom_deg:
                    ext.append((lo_i, lo_v))
                    mode = 1
                    hi_i, hi_v = k, v
        # 补上尾段未闭合但已超过门限的末极值
        if mode == 1 and ext and (hi_v - ext[-1][1] >= prom_deg):
            ext.append((hi_i, hi_v))
        elif mode == -1 and ext and (ext[-1][1] - lo_v >= prom_deg):
            ext.append((lo_i, lo_v))

        if len(ext) < 4:
            continue

        # 扫描连续落入 [min_half_s, max_half_s] 的交替半周期串
        n_hc = len(ext) - 1
        r_start = 0
        while r_start < n_hc:
            dt_h = float(ts[ext[r_start + 1][0]] - ts[ext[r_start][0]])
            amp_h = abs(ext[r_start + 1][1] - ext[r_start][1])
            if not (min_half_s <= dt_h <= max_half_s and amp_h >= prom_deg):
                r_start += 1
                continue
            r_end = r_start + 1
            while r_end < n_hc:
                dt_n = float(ts[ext[r_end + 1][0]] - ts[ext[r_end][0]])
                amp_n = abs(ext[r_end + 1][1] - ext[r_end][1])
                if min_half_s <= dt_n <= max_half_s and amp_n >= prom_deg:
                    r_end += 1
                else:
                    break
            cnt_hc = r_end - r_start
            if cnt_hc >= 3:
                amps = [abs(ext[m + 1][1] - ext[m][1]) for m in range(r_start, r_end)]
                dts_h = [float(ts[ext[m + 1][0]] - ts[ext[m][0]]) for m in range(r_start, r_end)]
                med_amp = float(np.median(amps))
                max_pp = float(np.max(amps))
                if med_amp >= 3.0 and max_pp >= 4.5:
                    # 排除“视觉指令本身在高频狂抖”：要求反馈高频分量明显大于指令高频分量
                    i_lo = s0 + ext[r_start][0]
                    i_hi = s0 + ext[r_end][0] + 1
                    fb_win = np.rad2deg(fb_p_g[i_lo:i_hi])
                    cmd_win = np.rad2deg(cmd_p_g[i_lo:i_hi])
                    k_loc = min(k_hp, max(1, (len(fb_win) - 1) // 3))
                    hp_fb = fb_win - _boxcar_smooth(fb_win, k_loc)
                    hp_cmd = cmd_win - _boxcar_smooth(cmd_win, k_loc)
                    std_fb = float(np.std(hp_fb))
                    std_cmd = float(np.std(hp_cmd))
                    if std_fb >= 1.5 and std_fb >= 1.6 * std_cmd:
                        hz = 1.0 / (2.0 * float(np.median(dts_h)))
                        cand_osc = {
                            "hz": hz,
                            "max_pp_deg": max_pp,
                            "cycles": cnt_hc / 2.0,
                            "t_start_s": float(grid[i_lo] - grid[0]),
                            "t_end_s": float(grid[min(ng - 1, i_hi - 1)] - grid[0]),
                        }
                        if best is None or (cand_osc["max_pp_deg"], cand_osc["cycles"]) > (
                            best["max_pp_deg"], best["cycles"]
                        ):
                            best = cand_osc
            r_start = r_end

    return best


def _detect_yaw_wrong_way_runaway(
    t: np.ndarray,
    cmd_y: np.ndarray,
    fb_y: np.ndarray,
    yv: np.ndarray,
    ya: np.ndarray,
    ctrl: np.ndarray,
):
    """基于原始采样（禁平滑）检出 Yaw「已越界 >3° 仍维持同向满力矩加速」硬异常（BL-13 非线性锁死特征）。"""
    n = len(t)
    if n < 30 or len(cmd_y) != n or len(fb_y) != n or len(yv) != n or len(ctrl) != n:
        return None
    dts = np.diff(t)
    pos_dts = dts[np.isfinite(dts) & (dts > 1e-4) & (dts < 0.1)]
    if len(pos_dts) < 10:
        return None
    med_dt = float(np.median(pos_dts))

    # 优先用 /debug.yaw_acc_gimbal（只要字段有效且存在非零值即直用）；缺失/全 NaN/全 0 时回退至原始 (t, fb_yaw_vel) 一阶差分
    ya_use = None
    if len(ya) == n:
        ya_fin = np.isfinite(ya)
        if np.sum(ya_fin) >= 20 and np.any(np.abs(ya[ya_fin]) > 1e-4):
            ya_use = ya
    if ya_use is None:
        yv_fin = np.isfinite(yv)
        if np.sum(yv_fin) < 20 or not np.any(np.abs(yv[yv_fin]) > 1e-4):
            return None
        ya_use = np.full(n, np.nan, dtype=float)
        dt_step = np.diff(t)
        valid_step = np.isfinite(dt_step) & (dt_step >= 0.003) & (dt_step <= 0.030)
        dyv = np.diff(yv)
        ok_d = valid_step & np.isfinite(dyv)
        ya_use[1:][ok_d] = dyv[ok_d] / dt_step[ok_d]

    err_deg = np.rad2deg(_wrap(cmd_y - fb_y))
    # 物理传输滞后护栏：要求瞬时误差 cmd(t)-fb(t) 与 30ms 前指令误差 cmd(t-30ms)-fb(t) 同时 >3° 反向，
    # 且 t-30ms 时刻同样处于控制态（防刚使能切入 20–30ms 通信滞后窗误报），排除正常高频锯齿波滞后假阳性。
    ok_cy = np.isfinite(cmd_y) & np.isfinite(t)
    if np.sum(ok_cy) < 20:
        return None
    cy_u = _unwrap(cmd_y[ok_cy])
    t_cy = t[ok_cy]
    tq = t - 0.030
    in_delay = (tq >= t_cy[0]) & (tq <= t_cy[-1])
    cmd_y_d30 = np.full(n, np.nan, dtype=float)
    cmd_y_d30[in_delay] = np.interp(tq[in_delay], t_cy, cy_u)
    ctrl_d30 = np.zeros(n, dtype=bool)
    ctrl_d30[in_delay] = np.interp(tq[in_delay], t, ctrl.astype(float)) > 0.99
    err_d30_deg = np.rad2deg(_wrap(cmd_y_d30 - fb_y))

    ok = ctrl & ctrl_d30 & np.isfinite(err_deg) & np.isfinite(err_d30_deg) & np.isfinite(yv) & np.isfinite(ya_use)
    wrong_neg = ok & (err_deg > 3.0) & (err_d30_deg > 3.0) & (yv < -2.0) & (ya_use < -20.0)
    wrong_pos = ok & (err_deg < -3.0) & (err_d30_deg < -3.0) & (yv > 2.0) & (ya_use > 20.0)
    idx = np.where(wrong_neg | wrong_pos)[0]
    if len(idx) == 0:
        return None

    # 仅合并同向且近连续帧（间隔 <= max(25ms, 2.5*med_dt)），杜绝相隔 40ms 的两帧孤立毛刺拼成伪 >=30ms 硬锁死
    merge_gap_s = max(0.025, 2.5 * med_dt)
    episodes = []
    cur = [int(idx[0])]
    cur_neg = bool(wrong_neg[cur[0]])
    for k in idx[1:]:
        ki = int(k)
        k_neg = bool(wrong_neg[ki])
        if k_neg == cur_neg and (t[ki] - t[cur[-1]]) <= merge_gap_s:
            cur.append(ki)
        else:
            episodes.append(cur)
            cur = [ki]
            cur_neg = k_neg
    episodes.append(cur)

    t0 = float(t[0])
    n_hard = 0
    n_multi = 0
    max_dur_ms = 0.0
    ep_records = []
    for ep in episodes:
        # 基于实际命中帧累计时长判定硬锁死（至少 2 帧且累计时长 >= 29 ms），防低频单帧或稀疏毛刺误报
        dur_ms = float(len(ep) * med_dt * 1e3)
        is_multi = len(ep) >= 2
        is_hard = is_multi and dur_ms >= 29.0
        if is_multi:
            n_multi += 1
        if is_hard:
            n_hard += 1
        ahead = (t >= t[ep[0]]) & (t <= t[ep[-1]] + 0.15) & ctrl & np.isfinite(err_deg)
        pk_err = float(np.max(np.abs(err_deg[ahead]))) if np.any(ahead) else float(np.max(np.abs(err_deg[ep])))
        pk_yv = float(np.max(np.abs(yv[ep])))
        if dur_ms > max_dur_ms:
            max_dur_ms = dur_ms
        ep_records.append((is_hard, is_multi, pk_err, pk_yv, float(t[ep[0]] - t0)))

    # worst_* 优先从硬锁死事件中挑选，次选多帧事件，最后回退全体事件，避免单帧毛刺抢走定位时间戳
    hard_recs = [r for r in ep_records if r[0]]
    multi_recs = [r for r in ep_records if r[1]]
    pool = hard_recs or multi_recs or ep_records
    _, _, worst_err, worst_yv, worst_t = max(pool, key=lambda r: r[2])

    return {
        "n_episodes": len(episodes),
        "n_multi_frame": n_multi,
        "n_hard_30ms": n_hard,
        "max_dur_ms": max_dur_ms,
        "worst_err_deg": worst_err,
        "worst_peak_yv": worst_yv,
        "worst_t_s": worst_t,
    }


def _detect_pitch_drive_loss(
    grid: np.ndarray,
    cmd_p_g: np.ndarray,
    fb_p_g: np.ndarray,
    ctrl_g: np.ndarray,
    cp_ok_g: np.ndarray,
    fp_ok_g: np.ndarray,
    dt: float,
):
    """滑动 5 s 窗口检出 Pitch 轴中途掉驱/卡死（指令持续变化但反馈纹丝不动且滞后对齐相关性崩塌）。"""
    ng = len(grid)
    win_n = max(50, int(round(5.0 / dt)))
    step_n = max(10, int(round(1.0 / dt)))
    max_lag_n = max(1, int(round(0.08 / dt)))
    if ng < win_n:
        return None

    valid_all = ctrl_g & cp_ok_g & fp_ok_g
    t0 = float(grid[0])
    flagged_wins = []
    for s in range(0, ng - win_n + 1, step_n):
        e = s + win_n
        vm = valid_all[s:e]
        if int(vm.sum()) < int(0.80 * win_n):
            continue
        c_deg = np.rad2deg(cmd_p_g[s:e])
        f_deg = np.rad2deg(fb_p_g[s:e])
        c_std = float(np.std(c_deg[vm]))
        f_std = float(np.std(f_deg[vm]))
        if c_std < 0.45 or f_std > 0.15 or (f_std / c_std) > 0.25:
            continue
        err_abs = np.abs(np.rad2deg(_wrap(cmd_p_g[s:e][vm] - fb_p_g[s:e][vm])))
        med_err = float(np.median(err_abs))
        p90_err = float(np.percentile(err_abs, 90))
        if p90_err < 0.80:
            continue

        # 0..80 ms 滞后对齐最大相关系数，防止正常大相位滞后云台被误报
        best_corr = -1.0
        for lag in range(0, min(max_lag_n + 1, win_n // 4)):
            cs = c_deg[: win_n - lag]
            fs = f_deg[lag:]
            ms = vm[: win_n - lag] & vm[lag:]
            if int(ms.sum()) < 30:
                continue
            cv = cs[ms]
            fv = fs[ms]
            sc = float(np.std(cv))
            sf = float(np.std(fv))
            if sc < 1e-4 or sf < 1e-4:
                corr = 0.0
            else:
                corr = float(np.mean((cv - np.mean(cv)) * (fv - np.mean(fv))) / (sc * sf))
            if corr > best_corr:
                best_corr = corr
        if best_corr <= 0.25:
            flagged_wins.append({
                "t_start_s": float(grid[s] - t0),
                "t_end_s": float(grid[e - 1] - t0),
                "cmd_std_deg": c_std,
                "fb_std_deg": f_std,
                "max_corr": best_corr,
                "med_err_deg": med_err,
                "p90_err_deg": p90_err,
            })

    if not flagged_wins:
        return None

    # 合并重叠/相邻窗口为连续时段，返回最长掉驱时段
    merged = []
    cur = dict(flagged_wins[0])
    for w in flagged_wins[1:]:
        if w["t_start_s"] <= cur["t_end_s"] + 0.5:
            cur["t_end_s"] = max(cur["t_end_s"], w["t_end_s"])
            cur["cmd_std_deg"] = max(cur["cmd_std_deg"], w["cmd_std_deg"])
            cur["fb_std_deg"] = min(cur["fb_std_deg"], w["fb_std_deg"])
            cur["max_corr"] = min(cur["max_corr"], w["max_corr"])
            cur["med_err_deg"] = max(cur["med_err_deg"], w["med_err_deg"])
            cur["p90_err_deg"] = max(cur["p90_err_deg"], w["p90_err_deg"])
        else:
            merged.append(cur)
            cur = dict(w)
    merged.append(cur)

    best = max(merged, key=lambda x: (x["t_end_s"] - x["t_start_s"], x["p90_err_deg"]))
    best["duration_s"] = best["t_end_s"] - best["t_start_s"]
    return best


def _health_diagnostics(buf: SampleBuffer, t: np.ndarray, dt: float):
    """输出与硬件/电控/调参强相关的体检摘要，单人离线即可识别常见异常。"""
    n = len(t)
    out = {
        "tau_vis_ms": None,
        "fb_yaw_acc_p95": None,
        "cmd_yaw_acc_p95": None,
        "vel_dup_ratio": None,
        "vel_dup_n": 0,
        "pitch_static_err_deg": None,
        "pitch_static_n": 0,
        "pitch_p99_err_deg": None,
        "pitch_runaway": False,
        "pitch_dead": False,
        "pitch_drive_loss": None,
        "pitch_cmd_span_deg": None,
        "pitch_fb_span_deg": None,
        "pitch_osc": None,
        "yaw_step": None,
        "yaw_wrong_way": None,
        "bullet_zero_on_fire": False,
    }
    if n < 2 or not (np.isfinite(t[0]) and np.isfinite(t[-1])) or t[-1] <= t[0]:
        return out

    ctrl = np.asarray(buf.enable_control, dtype=bool)
    fb_y_arr = np.asarray(buf.fb_yaw, dtype=float)
    ok_fb_y = np.isfinite(fb_y_arr) & np.isfinite(t)

    # 1) 视觉管线总延迟 τ_vis（脉冲安全法）：直接在 raw_armor_valid=True 的新视觉帧时刻
    #    将 raw_gimbal_yaw(t_v) 与连续解包的 fb_yaw(t_v - tau) 对齐，兼容 50~100Hz 异步视觉脉冲
    if (
        len(buf.raw_gimbal_yaw) == n
        and len(buf.raw_armor_valid) == n
        and ok_fb_y.sum() >= 30
    ):
        rgy = np.asarray(buf.raw_gimbal_yaw, dtype=float)
        rv = np.asarray(buf.raw_armor_valid, dtype=bool)
        v_idx = np.where(rv & np.isfinite(rgy) & np.isfinite(t))[0]
        if len(v_idx) >= 30:
            t_fb = t[ok_fb_y]
            fb_u_raw = _unwrap(fb_y_arr[ok_fb_y])
            t_v = t[v_idx]
            rgy_v = rgy[v_idx]
            # 仅在云台明显运动的视觉帧上评估 τ_vis（滑窗 std > MOVE_STD_DEG，避免静止段拉平目标函数）
            fb_at_v = np.interp(t_v, t_fb, fb_u_raw)
            win_v = max(5, int(round(0.25 / max(float(np.median(np.diff(t_v))), 0.005))))
            move_v = np.zeros(len(t_v), dtype=bool)
            for i in range(0, len(t_v), max(1, win_v // 2)):
                j = min(len(t_v), i + win_v)
                if j - i >= 5 and np.rad2deg(np.std(fb_at_v[i:j])) > MOVE_STD_DEG:
                    move_v[i:j] = True
            if move_v.sum() >= 25:
                step = min(dt, 0.002)
                lags = np.arange(0.0, MAX_LAG_S + 1e-9, step)
                best_err = float("inf")
                best_tau = None
                for tau in lags:
                    ts_q = t_v - tau
                    in_r = move_v & (ts_q >= t_fb[0]) & (ts_q <= t_fb[-1])
                    if in_r.sum() < 25:
                        continue
                    fb_q = np.interp(ts_q[in_r], t_fb, fb_u_raw)
                    e2 = float(np.mean(_wrap(rgy_v[in_r] - fb_q) ** 2))
                    if e2 < best_err:
                        best_err = e2
                        best_tau = float(tau)
                if best_tau is not None:
                    out["tau_vis_ms"] = best_tau * 1e3

    # 2) 云台 Yaw 动态角加速度能力 P95（滑窗运动掩码保留折返与起步峰值 + 屏蔽 NaN 空窗）
    grid = np.arange(t[0], t[-1], dt)
    ng = len(grid)
    if ng >= 30:
        fb_u = _interp_finite_angle(grid, t, buf.fb_yaw)
        ctrl_g = np.interp(grid, t, ctrl.astype(float)) > 0.5
        fb_ok_g = np.interp(grid, t, ok_fb_y.astype(float)) > 0.9
        if fb_u is not None:
            k_acc = max(1, int(round(0.03 / dt)))
            fb_s = _boxcar_smooth(fb_u, k_acc)
            v_fb = np.gradient(fb_s, dt)
            a_fb = np.gradient(v_fb, dt)

            # 与 _best_lag 一致的滑窗运动掩码（保留折返/起步 v≈0 处的真实最大角加速度）
            win = max(5, int(round(0.25 / dt)))
            move_g = np.zeros(ng, dtype=bool)
            for i in range(0, ng, max(1, win // 2)):
                j = min(ng, i + win)
                if j - i >= 5 and np.rad2deg(np.std(fb_u[i:j])) > MOVE_STD_DEG:
                    move_g[i:j] = True

            # 对 fb_yaw 非有限段邻域 ±(k_acc+2) 腐蚀，避免线性桥接拐点产生虚假二阶差分尖峰
            pad_a = k_acc + 2
            fb_bad_near = np.zeros(ng, dtype=bool)
            for bi in np.where(~fb_ok_g)[0]:
                fb_bad_near[max(0, bi - pad_a): min(ng, bi + pad_a + 1)] = True

            m_acc = ctrl_g & move_g & (~fb_bad_near)
            m_acc[:pad_a] = False
            m_acc[-pad_a:] = False
            if m_acc.sum() >= 25:
                out["fb_yaw_acc_p95"] = float(np.percentile(np.abs(a_fb[m_acc]), 95))
                if len(buf.cmd_yaw_acc) == n:
                    cya = np.asarray(buf.cmd_yaw_acc, dtype=float)
                    ok_cya = np.isfinite(cya) & np.isfinite(t)
                    if ok_cya.sum() >= 25:
                        cya_g = np.interp(grid, t[ok_cya], cya[ok_cya])
                        cya_ok_g = (
                            (grid >= t[ok_cya][0])
                            & (grid <= t[ok_cya][-1])
                            & (np.interp(grid, t, ok_cya.astype(float)) > 0.9)
                        )
                        m_cya = m_acc & cya_ok_g
                        if m_cya.sum() >= 25:
                            out["cmd_yaw_acc_p95"] = float(np.percentile(np.abs(cya_g[m_cya]), 95))

        # 3) Pitch 静态静差与持续失控/掉线体检（50ms 平滑 + 有限值掩码 + _wrap + 剔除使能切入瞬态）
        cp_arr = np.asarray(buf.cmd_pitch, dtype=float)
        fp_arr = np.asarray(buf.fb_pitch, dtype=float)
        ok_cp = np.isfinite(cp_arr) & np.isfinite(t)
        ok_fp = np.isfinite(fp_arr) & np.isfinite(t)
        cmd_p_g = _interp_finite_angle(grid, t, buf.cmd_pitch)
        fb_p_g = _interp_finite_angle(grid, t, buf.fb_pitch)
        if cmd_p_g is not None and fb_p_g is not None and fb_u is not None:
            cp_ok_g = (grid >= t[ok_cp][0]) & (grid <= t[ok_cp][-1]) & (np.interp(grid, t, ok_cp.astype(float)) > 0.9)
            fp_ok_g = (grid >= t[ok_fp][0]) & (grid <= t[ok_fp][-1]) & (np.interp(grid, t, ok_fp.astype(float)) > 0.9)
            k_st = max(2, int(round(0.05 / dt)))
            dcp = np.abs(np.rad2deg(np.gradient(_boxcar_smooth(cmd_p_g, k_st), dt)))
            dfp = np.abs(np.rad2deg(np.gradient(_boxcar_smooth(fb_p_g, k_st), dt)))
            dfy = np.abs(np.rad2deg(np.gradient(_boxcar_smooth(fb_u, k_st), dt)))
            st_p = ctrl_g & cp_ok_g & fp_ok_g & fb_ok_g & (dcp < 2.5) & (dfp < 2.5) & (dfy < 3.0)
            st_p[:k_st] = False
            st_p[-k_st:] = False
            if st_p.sum() >= 30:
                out["pitch_static_err_deg"] = float(
                    np.rad2deg(np.median(_wrap(cmd_p_g[st_p] - fb_p_g[st_p])))
                )
                out["pitch_static_n"] = int(st_p.sum())

            # 剔除 enable_control 由 False->True 切入后的 150ms 正常阶跃瞬态，防健康云台切目标误报脱跟
            edge_pad = max(1, int(round(0.15 / dt)))
            ctrl_steady = ctrl_g.copy()
            edges = np.where(ctrl_g[1:] & (~ctrl_g[:-1]))[0] + 1
            for ei in edges:
                ctrl_steady[ei: min(ng, ei + edge_pad)] = False
            p_eval = ctrl_steady & cp_ok_g & fp_ok_g
            if p_eval.sum() >= 30:
                err_p_deg = np.abs(np.rad2deg(_wrap(cmd_p_g[p_eval] - fb_p_g[p_eval])))
                out["pitch_p99_err_deg"] = float(np.percentile(err_p_deg, 99))
                # 要求持续超限（>=10 连续帧 > 10°）或 P98 > 10°，免疫单帧 PnP 尖峰
                over = err_p_deg > 10.0
                max_run = 0
                cur_run = 0
                for v_over in over:
                    if v_over:
                        cur_run += 1
                        if cur_run > max_run:
                            max_run = cur_run
                    else:
                        cur_run = 0
                if max_run >= 10 or float(np.percentile(err_p_deg, 98)) > 10.0:
                    out["pitch_runaway"] = True

                # 稳健跨度 P99 - P1 判定 Pitch 掉线，免疫单帧毛刺
                cp_deg = np.rad2deg(cmd_p_g[p_eval])
                fp_deg = np.rad2deg(fb_p_g[p_eval])
                c_span = float(np.percentile(cp_deg, 99) - np.percentile(cp_deg, 1))
                f_span = float(np.percentile(fp_deg, 99) - np.percentile(fp_deg, 1))
                out["pitch_cmd_span_deg"] = c_span
                out["pitch_fb_span_deg"] = f_span
                if c_span >= 10.0 and f_span <= 2.0:
                    out["pitch_dead"] = True

            # 3b) Pitch 2.3~14 Hz 自激/欠阻尼震荡检测（覆盖未锁死场景）
            out["pitch_osc"] = _detect_pitch_oscillation(
                grid, cmd_p_g, fb_p_g, ctrl_g, cp_ok_g, fp_ok_g, dt
            )
            # 3b-2) Pitch 轴中途掉驱/卡死滑动窗检测（覆盖平地窄幅指令 + 前半段正常后半段失能场景）
            out["pitch_drive_loss"] = _detect_pitch_drive_loss(
                grid, cmd_p_g, fb_p_g, ctrl_g, cp_ok_g, fp_ok_g, dt
            )

        # 3c) Yaw 干净阶跃欠阻尼超调检测
        cy_arr = np.asarray(buf.cmd_yaw, dtype=float)
        ok_cy = np.isfinite(cy_arr) & np.isfinite(t)
        cmd_y_g = _interp_finite_angle(grid, t, buf.cmd_yaw)
        if cmd_y_g is not None and fb_u is not None and ok_cy.sum() >= 20:
            cy_ok_g = (
                (grid >= t[ok_cy][0])
                & (grid <= t[ok_cy][-1])
                & (np.interp(grid, t, ok_cy.astype(float)) > 0.9)
            )
            out["yaw_step"] = _detect_yaw_step_overshoot(
                grid, cmd_y_g, fb_u, ctrl_g, cy_ok_g, fb_ok_g, dt
            )

    # 3d) Yaw 越界满力矩锁死检测（必须在原始采样上评估，禁经平滑削平急刹拐点）
    if len(buf.fb_yaw_vel) == n:
        out["yaw_wrong_way"] = _detect_yaw_wrong_way_runaway(
            t,
            np.asarray(buf.cmd_yaw, dtype=float),
            fb_y_arr,
            np.asarray(buf.fb_yaw_vel, dtype=float),
            np.asarray(buf.fb_yaw_acc, dtype=float) if len(buf.fb_yaw_acc) == n else np.empty(0),
            ctrl,
        )

    # 4) 下位机字段误复用检测：pitch_vel_gimbal == yaw_vel_gimbal
    if len(buf.fb_yaw_vel) == n and len(buf.fb_pitch_vel) == n:
        yv = np.asarray(buf.fb_yaw_vel, dtype=float)
        pv = np.asarray(buf.fb_pitch_vel, dtype=float)
        nz = np.isfinite(yv) & np.isfinite(pv) & ((np.abs(yv) > 1e-4) | (np.abs(pv) > 1e-4))
        out["vel_dup_n"] = int(nz.sum())
        if out["vel_dup_n"] >= 50:
            out["vel_dup_ratio"] = float(np.mean(yv[nz] == pv[nz]))

    # 5) 实弹开火但弹速全程为 0 检测（台架 fire=0 时不误报）
    fire_arr = np.asarray(buf.fire, dtype=float)
    bs_arr = np.asarray(buf.bullet_speed, dtype=float)
    if np.sum(fire_arr > 0.5) >= 20 and len(bs_arr) == n:
        valid_bs = np.isfinite(bs_arr) & (bs_arr >= 8.0) & (bs_arr <= 35.0)
        if not np.any(valid_bs):
            out["bullet_zero_on_fire"] = True

    return out


def _report_health(h):
    print("【2. 电控与链路健康体检 [HEALTH]】（最先看：有告警项先修硬件/电控，再调算法！）")
    if h is None:
        print("  [HEALTH] 无有效样本")
        return
    parts = []
    if h["tau_vis_ms"] is not None:
        parts.append(f"视觉管线延迟 τ_vis ≈ {h['tau_vis_ms']:.1f} ms")
    if h["fb_yaw_acc_p95"] is not None:
        acc_s = f"云台 |a_yaw| P95 ≈ {h['fb_yaw_acc_p95']:.1f} rad/s²"
        if h["cmd_yaw_acc_p95"] is not None:
            acc_s += f"（原始指令 P95={h['cmd_yaw_acc_p95']:.1f}）"
        parts.append(acc_s)
    if parts:
        print("  [HEALTH] " + " | ".join(parts))
    else:
        print("  [HEALTH] 运动样本不足（跳过 τ_vis 与 |a_yaw| P95）")

    flags = []
    if h["vel_dup_ratio"] is not None and h["vel_dup_ratio"] >= 0.95:
        flags.append(
            f"[WARN] pitch_vel_gimbal 与 yaw_vel_gimbal 相等占比 {h['vel_dup_ratio'] * 100:.1f}% "
            f"(n={h['vel_dup_n']})，下位机串口打包疑似将 yaw_vel 误写入 pitch_vel"
        )
    if h["pitch_dead"]:
        flags.append(
            f"[WARN] Pitch 轴疑似掉线/失能：指令稳健跨度 {h['pitch_cmd_span_deg']:.1f}° 但反馈仅动 "
            f"{h['pitch_fb_span_deg']:.2f}°（P99误差 {h['pitch_p99_err_deg']:.1f}°）"
        )
    else:
        if h["pitch_static_err_deg"] is not None and abs(h["pitch_static_err_deg"]) > 5.0:
            flags.append(
                f"[WARN] 静态段 Pitch 误差异常巨大(cmd-fb = {h['pitch_static_err_deg']:+.2f}°, n={h['pitch_static_n']})，"
                "疑似 Pitch 电机中途掉线/失能或卡死在限位"
            )
        elif h["pitch_static_err_deg"] is not None and abs(h["pitch_static_err_deg"]) > 0.8:
            flags.append(
                f"[WARN] Pitch 静态静差(cmd-fb) = {h['pitch_static_err_deg']:+.2f}° "
                f"(n={h['pitch_static_n']})，建议先由电控查重力前馈/积分，勿直接用 pitch_offset 硬补"
            )
        if h["pitch_runaway"] and h["pitch_p99_err_deg"] is not None:
            flags.append(
                f"[WARN] 控制段出现持续 Pitch 脱跟/甩振（P99|cmd-fb| = {h['pitch_p99_err_deg']:.1f}°），"
                "建议排查电控 Pitch 串级 PID 稳定性及 pitch_vel/pitch_acc 前馈符号"
            )
        osc = h.get("pitch_osc")
        if osc is not None:
            flags.append(
                f"[WARN] Pitch 轴检出约 {osc['hz']:.1f} Hz 自激/欠阻尼震荡"
                f"（最大峰峰值 {osc['max_pp_deg']:.1f}°，持续 {osc['cycles']:.1f} 周期，"
                f"t≈{osc['t_start_s']:.1f}~{osc['t_end_s']:.1f}s），"
                "请在 PlotJuggler 放大该时段查看 /debug/pitch vs pitch_gimbal 并交电控调阻尼"
            )
        pdl = h.get("pitch_drive_loss")
        if pdl is not None:
            flags.append(
                f"[WARN] Pitch 轴疑似中途掉驱/卡死（t≈{pdl['t_start_s']:.1f}~{pdl['t_end_s']:.1f}s，"
                f"持续 {pdl['duration_s']:.1f}s：指令 std={pdl['cmd_std_deg']:.2f}° 但反馈仅 "
                f"std={pdl['fb_std_deg']:.2f}°、滞后对齐相关={pdl['max_corr']:+.2f}、P90误差={pdl['p90_err_deg']:.2f}°），"
                "请急查 Pitch 电机过热/过流/CAN 掉线或机械卡阻"
            )
    yst = h.get("yaw_step")
    if yst is not None and yst["n_flagged"] > 0:
        reb_s = f"，回弹 {yst['worst_rebound_deg']:+.1f}°" if yst["worst_rebound_deg"] <= -1.0 else ""
        flags.append(
            f"[WARN] Yaw 轴阶跃欠阻尼超调（{yst['n_flagged']}/{yst['n_steps']} 次干净阶跃超标，"
            f"最大超调 +{yst['max_os_deg']:.1f}° / +{yst['max_os_pct']:.0f}%{reb_s}，"
            f"发生在 t≈{yst['worst_t_s']:.1f}s），建议电控查 Yaw PID 阻尼并核对 PlotJuggler"
        )
    yww = h.get("yaw_wrong_way")
    if yww is not None and (yww["n_hard_30ms"] >= 1 or yww.get("n_multi_frame", 0) >= 3):
        flags.append(
            f"[WARN] Yaw 轴检出越界满力矩锁死/刹车失灵（多帧 {yww.get('n_multi_frame', 0)} 次 / 共 {yww['n_episodes']} 次，"
            f"其中 >=30ms 硬锁死 {yww['n_hard_30ms']} 次，最长 {yww['max_dur_ms']:.0f}ms，"
            f"最坏误差 {yww['worst_err_deg']:.1f}°、峰值 |yv|={yww['worst_peak_yv']:.2f} rad/s，"
            f"发生在 t≈{yww['worst_t_s']:.1f}s），"
            "建议电控查下位机位置/速度环抗饱和、外环/CAN 任务抢占与非线性控制项"
        )
    if h.get("bullet_zero_on_fire"):
        flags.append(
            "[WARN] 存在持续开火指令但 bullet_speed 全程无效/为 0，请核查裁判系统弹速转发"
        )
    if flags:
        print(f"  检出 {len(flags)} 项异常（请在 PlotJuggler 中打开对应 t≈...s 核查）：")
        for idx, f in enumerate(flags, 1):
            print(f"    {idx}. {f}")
    else:
        if h["pitch_static_err_deg"] is not None:
            extra = f"（Pitch 静态静差 {h['pitch_static_err_deg']:+.2f}°）"
        else:
            extra = "（缺少静态 Pitch 样本）"
        print(f"  [OK] 未检出下位机速度字段复用、Yaw 阶跃超调/锁死或 Pitch 震荡/掉驱{extra}")


def _report_offset(r, decision_speed: float, fire_rate_pct: float):
    print("【5. 超前指令追随误差 [CMD_FOLLOW] & 开火占空比】")
    if r is None:
        print("  [CMD_FOLLOW] 有效运动样本不足 — 无法评估 target_yaw - yaw_gimbal")
    else:
        lo = f"{r['low']:.3f}°" if r["low"] is not None else "样本不足"
        hi = f"{r['high']:.3f}°" if r["high"] is not None else "样本不足"
        print(f"  [CMD_FOLLOW] 整体 RMS(target_yaw - yaw_gimbal) : {r['all']:.3f}°")
        print(f"               低速档 |ω| <  {decision_speed:g} rad/s         : {lo} (n={r['n_low']})")
        print(f"               高速档 |ω| >= {decision_speed:g} rad/s         : {hi} (n={r['n_high']})")
        print("               (注: target_yaw 已含飞时与延迟预测超前，仅反映伺服追随超前指令的贴合度)")
    print(f"  开火占比 fire_rate = {fire_rate_pct:.0f}%（台架不开火时为 0% 属正常）")


def _report_ballistic(b):
    print("【4. 闭环净滞后与预测余量 [NET_LAG]】（用于校准 Planner delay_time）")
    if b is None:
        print("  [NET_LAG] 缺少有效 raw_armor_yaw 样本 — 无法计算真实弹道净滞后")
        return
    bias_line = f"  [NET_LAG] 静态偏置估计 (yaw_offset) : {b['bias_deg']:+.2f}° [{b['bias_src']}]"
    if b.get("servo_static_err_deg") is not None:
        bias_line += f" | 静止段伺服静差(fb-cmd) = {b['servo_static_err_deg']:+.2f}°"
    print(bias_line)
    if b.get("bias_warning"):
        print(f"            [WARN] {b['bias_warning']}")
    if b["t_fly_src"] and b["t_fly_med_ms"] is not None:
        print(f"            子弹飞时来源 (t_fly)      : {b['t_fly_src']} (中位 t_fly ≈ {b['t_fly_med_ms']:.1f} ms)")
    else:
        print("            子弹飞时来源 (t_fly)      : 缺失（无 /target 且未传 --fly-time-ms/--distance-m，仅报当下超前量）")

    print("")
    print(
        f"  {_pad('分段', 10)} {_pad('样本n', 6, 'right')} {_pad('cmd超前', 10, 'right')} "
        f"{_pad('枪口vs当下(中位/RMS/ms)', 25, 'right')} "
        f"{_pad('枪口vs未来(中位/RMS/净余量)', 28, 'right')} {_pad('vel比', 6, 'right')}"
    )
    print("  " + "-" * 90)
    for label, sub in (("ALL_MOVE", b["all_move"]), ("STEADY", b["steady"])):
        if sub is None:
            print(f"  {_pad(label, 10)} (有效样本不足)")
            continue
        now_s = f"{sub['now_err_med_deg']:+5.2f}°/{sub['now_rms_deg']:4.2f}°/{sub['now_lead_ms']:+5.1f}ms"
        if "net_lead_ms" in sub:
            hit_s = f"{sub['hit_err_med_deg']:+5.2f}°/{sub['hit_rms_deg']:4.2f}°/{sub['net_lead_ms']:+6.1f}ms"
        else:
            hit_s = "-"
        vr_s = f"{sub['vel_ratio']:.2f}" if "vel_ratio" in sub else "-"
        cmd_s = f"{sub['cmd_lead_ms']:+.1f}ms"
        print(
            f"  {_pad(label, 10)} {_pad(str(sub['n']), 6, 'right')} {_pad(cmd_s, 10, 'right')} "
            f"{_pad(now_s, 25, 'right')} {_pad(hit_s, 28, 'right')} {_pad(vr_s, 6, 'right')}"
        )

    sv, ss = b.get("steady_vehicle"), b.get("steady_single")
    if sv is not None and ss is not None and "net_lead_ms" in sv and "net_lead_ms" in ss:
        print(
            f"  模型拆解(STEADY): Vehicle11D(n={sv['n']}) 净余量={sv['net_lead_ms']:+5.1f}ms"
            f" vs SingleArmor(n={ss['n']}) 净余量={ss['net_lead_ms']:+5.1f}ms"
        )

    ref = b["steady"] or b["all_move"]
    if ref and "net_lead_ms" in ref:
        net_ms = ref["net_lead_ms"]
        vr = ref.get("vel_ratio")
        if vr is not None and np.isfinite(vr) and vr < 0.85:
            verdict = (
                f"[WARN] 滤波器速度未充分收敛 (cmd_vel/v_raw={vr:.2f} < 0.85，多为短周期高频往复甩臂导致 CV 滤波器相位滞后)，"
                f"当前净余量 {net_ms:+.1f} ms 不能直接等价为 delay_time 缺口，勿据此盲目调整 delay_time；"
                "请改用单向匀速横移(>=0.8s)或匀速小陀螺复测"
            )
        elif abs(net_ms) < 8.0:
            verdict = f"[OK] 补偿基本精准（|净余量| = {abs(net_ms):.1f} ms < 8 ms）"
        elif net_ms < 0:
            verdict = f"枪口落后未来落点 {-net_ms:.1f} ms（建议将对应 delay_time 调大 ~{-net_ms * 1e-3:.3f} s）"
        else:
            verdict = f"枪口过超前未来落点 {net_ms:.1f} ms（建议将对应 delay_time 调小 ~{net_ms * 1e-3:.3f} s）"
        print(f"  -> 综合判定（优先看 STEADY）: {verdict}")


def _report(name, r):
    if r is None:
        print(f"  [{name}] 有效运动样本不足 — 请让云台在 enable_control=true 下明显来回运动后重测")
        return
    print(
        f"  [{name}] comm_latency ≈ {r['lag_ms']:5.1f} ms | "
        f"零滞后 RMS {r['rms0_deg']:5.3f}° -> 对齐后 RMS {r['rms_best_deg']:5.3f}° | "
        f"延迟贡献占比 {r['lag_share'] * 100:3.0f}%"
    )


def compute_metrics(
    buf: SampleBuffer,
    decision_speed: float = 7.0,
    yaw_offset_deg: Optional[float] = None,
    fly_time_ms: Optional[float] = None,
    distance_m: Optional[float] = None,
) -> dict:
    """只读计算全套通信延迟、净滞后与健康诊断指标（供 analyze() 与 analyze_sentry_bag.py 复用）。"""
    buf.sort_by_time()
    n = len(buf.t)
    if n < 50:
        return {
            "ok": False,
            "reason": f"样本太少 ({n} 条), 无法估计。请延长采集时间。",
            "n_samples": n,
            "duration_s": 0.0,
            "dt_s": 0.0,
            "yaw_lag": None,
            "pitch_lag": None,
            "offset_res": None,
            "offset_low": None,
            "offset_high": None,
            "ballistic_net_lag": None,
            "health": {},
        }
    t = np.asarray(buf.t, dtype=float)
    dts = np.diff(t)
    pos_dts = dts[dts > 0]
    if len(pos_dts) == 0:
        return {
            "ok": False,
            "reason": "时间戳无递增样本，无法估计。",
            "n_samples": n,
            "duration_s": 0.0,
            "dt_s": 0.0,
            "yaw_lag": None,
            "pitch_lag": None,
            "offset_res": None,
            "offset_low": None,
            "offset_high": None,
            "ballistic_net_lag": None,
            "health": {},
        }
    dt = max(float(np.median(pos_dts)), 0.002)
    health = _health_diagnostics(buf, t, dt)
    yaw_lag = _best_lag(t, buf.cmd_yaw, buf.fb_yaw, buf.enable_control, dt)
    pitch_lag = _best_lag(t, buf.cmd_pitch, buf.fb_pitch, buf.enable_control, dt)
    ballistic = _ballistic_net_lag(
        buf,
        dt,
        yaw_offset_deg=yaw_offset_deg,
        fly_time_ms=fly_time_ms,
        distance_m=distance_m,
    )
    offset_res = _offset_rms(t, buf.tgt_yaw, buf.fb_yaw, buf.omega, buf.target_valid, dt, decision_speed)
    return {
        "ok": True,
        "reason": None,
        "n_samples": n,
        "n_ctrl": int(sum(buf.enable_control)),
        "n_target_valid": int(sum(buf.target_valid)),
        "n_raw_valid": int(sum(buf.raw_armor_valid)),
        "n_target": int(len(buf.target_t)),
        "duration_s": float(t[-1] - t[0]),
        "dt_s": float(dt),
        "fire_rate_pct": float(np.mean(buf.fire) * 100.0) if len(buf.fire) > 0 else 0.0,
        "yaw_lag": yaw_lag,
        "pitch_lag": pitch_lag,
        "offset_res": offset_res,
        "offset_low": offset_res["low"] if offset_res is not None else None,
        "offset_high": offset_res["high"] if offset_res is not None else None,
        "ballistic_net_lag": ballistic,
        "health": health,
    }


def analyze(
    buf: SampleBuffer,
    decision_speed: float,
    yaw_offset_deg: Optional[float] = None,
    fly_time_ms: Optional[float] = None,
    distance_m: Optional[float] = None,
):
    m = compute_metrics(
        buf,
        decision_speed=decision_speed,
        yaw_offset_deg=yaw_offset_deg,
        fly_time_ms=fly_time_ms,
        distance_m=distance_m,
    )
    if not m["ok"]:
        print(f"\n{m['reason']}")
        return
    n = m["n_samples"]
    dt = m["dt_s"]
    sep = "=" * 92
    sub_sep = "-" * 92
    print(f"\n{sep}")
    print("  ITL_AutoAim 视觉闭环延迟与健康诊断")
    print(sep)
    print("【1. 数据概览】")
    print(
        f"  样本 {n} 条 (ctrl={m['n_ctrl']}, valid={m['n_target_valid']}, raw={m['n_raw_valid']}, /target={m['n_target']}) "
        f"| 时长 {m['duration_s']:.1f} s | /debug ≈ {1.0 / dt:.0f} Hz (dt={dt * 1e3:.1f} ms)"
    )
    print(sub_sep)
    _report_health(m["health"])
    print(sub_sep)
    print("【3. 伺服通信与执行延迟 [COMM_LATENCY]】")
    _report("YAW  ", m["yaw_lag"])
    _report("PITCH", m["pitch_lag"])
    print(sub_sep)
    _report_ballistic(m["ballistic_net_lag"])
    print(sub_sep)
    _report_offset(
        m["offset_res"],
        decision_speed,
        m["fire_rate_pct"],
    )
    print(sub_sep)
    print("【6. 参数参考】")
    h = m["health"]
    yl = m["yaw_lag"]
    bl = m["ballistic_net_lag"]
    has_hw_warn = bool(
        (h.get("vel_dup_ratio") is not None and h["vel_dup_ratio"] >= 0.95)
        or h.get("pitch_runaway")
        or h.get("pitch_dead")
        or h.get("pitch_drive_loss")
        or h.get("pitch_osc")
        or (h.get("pitch_static_err_deg") is not None and abs(h["pitch_static_err_deg"]) > 0.8)
        or (h.get("yaw_step") and h["yaw_step"].get("n_over", 0) > 0)
        or h.get("yaw_wrong_way")
    )
    if has_hw_warn:
        print("  [前置] 检测到电控/硬件异常（见【2】），以下数值仅供基线参考，整改后再写回 YAML。")
    if yl is not None:
        init_dt = (yl["lag_ms"] + 2.0) * 1e-3
        dt_note = f"comm_latency {yl['lag_ms']:.1f} ms + 2 ms"
        st = (bl or {}).get("steady") if bl else None
        if st and "net_lead_ms" in st:
            vr = st.get("vel_ratio")
            net_ms = st["net_lead_ms"]
            if vr is not None and np.isfinite(vr) and vr >= 0.85:
                act = "已精准" if abs(net_ms) < 8.0 else ("调大" if net_ms < 0 else "调小")
                dt_note += f"; STEADY 净余量 {net_ms:+.1f} ms (vel比 {vr:.2f}, 建议{act})"
            elif vr is not None and np.isfinite(vr):
                dt_note += f"; STEADY vel比 {vr:.2f}<0.85 (勿按净余量微调)"
        print(f"  Planner.{{low,high}}_speed_delay_time : ≈ {init_dt:.3f} s  （{dt_note}）")
    if h.get("fb_yaw_acc_p95") is not None:
        rec_acc = max(10, int(round(float(h["fb_yaw_acc_p95"]) * 1.15)))
        print(f"  Planner.max_yaw_acc               : <= {rec_acc} rad/s²  （实测 |a_yaw| P95 = {h['fb_yaw_acc_p95']:.1f} rad/s²）")
    if h.get("tau_vis_ms") is not None:
        tv = float(h["tau_vis_ms"])
        tv_st = "正常" if tv <= 20.0 else ("偏高" if tv <= 30.0 else "超标，查曝光与推理帧率")
        print(f"  视觉延迟 τ_vis                    : {tv:.1f} ms  （{tv_st}，目标 8~20 ms）")
    print(sep)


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
