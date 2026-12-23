#!/usr/bin/env python3
"""哨兵五阶段台架与真视觉闭环统一离线红绿灯分锅诊断工具。

统一入口（兼容单包 / 单工况目录 / 整批套包目录 / latest / 跨版本 diff）：
  python3 -s tools/latency/analyze_sentry_bag.py [target] [--check-5pose] [--brief] [--report <path>] [--decision-speed 7.0] [--no-color]
  python3 -s tools/latency/analyze_sentry_bag.py diff <base_path> [curr_path|latest] [--report <path>] [--no-color]

核心分层诊断卡片（按包内实际话题自动路由）
-------------------------------------------
  [LINK]    : 250 Hz 频率/断流、BridgeStatus 单调计数器包内增量 vs 瞬时超时位分账与中途重启检测、速度符号/零偏
  [IMU-Q]   : 严格双轴门禁检验 0xB1 ZYX vs Ry·Rz，失配时输出 2×3 轴耦合斜率表 + 分层 SO(3)/体轴右乘/欧拉乱序/Δψ₀ 数学反演
  [PITCH]   : 分段最坏静差、阶跃 t90/起动死区/黏滑卡停 + 最差事件明细、微阶跃死区、多谐波正弦、Yaw→Pitch 耦合
  [YAW]     : 大阶跃一阶控制(t90/限速/单边过冲卡滞)、微阶跃死区、正弦一阶跟踪、高频换板追踪(spin_track)、反刹双峰、匀速滞后/突冲、滞回与跨 ±π
  [FF-AB]   : 批量目录自动配对 sine_*_ff0/sine_*_ff1（250 Hz .db3 复用 analyze_sine_ab + 250 Hz THD / 过超前检查）
  [5-POSE]  : 严格 AND 双轴跨度防作弊门禁 + 准静止 3D 点云直径 + 目标视线局部系无量纲角灵敏度归因 (极性/Roll偏角/焦距杆臂/深度PnP)
  [AUTOAIM] : 惰性复用 measure_comm_latency.compute_metrics()（零算法复制），电控 FAIL 时喊停算法调参
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sqlite3
import struct
import sys
import unicodedata
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from analyze_sine_ab import _estimate_cmd_omega, analyze_sine_run, compare_ab
from bench_trajectories import (
    quat_order_separation_deg,
    quat_to_rotmat,
    rotmat_angle_diff_deg,
    rotmat_rev_yz,
    rotmat_to_zyx_eulers,
    rotmat_zyx,
    wrap_pi,
)

# ---------------------------------------------------------------------------
# 显示对齐与终端着色工具（CJK 等宽 + 写文件/管道零 ANSI）
# ---------------------------------------------------------------------------

_ANSI = {
    "PASS": "\033[1;32m",
    "WARN": "\033[1;33m",
    "FAIL": "\033[1;31m",
    "INCONCLUSIVE": "\033[1;36m",
    "SKIP": "\033[0;37m",
    "N/A": "\033[0;37m",
    "ERROR": "\033[1;31m",
    "BOLD": "\033[1m",
    "RESET": "\033[0m",
}

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

_STATUS_RANK = {
    "FAIL": 5,
    "ERROR": 5,
    "WARN": 3,
    "INCONCLUSIVE": 2,
    "PASS": 1,
    "SKIP": 0,
    "N/A": 0,
}


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _disp_width(text: str) -> int:
    clean = strip_ansi(text)
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in clean)


def _pad(text: str, width: int, align: str = "left") -> str:
    pad = max(0, width - _disp_width(text))
    return (text + " " * pad) if align == "left" else (" " * pad + text)


def _fmt_status(status: str, color: bool) -> str:
    tag = f"[{status}]"
    if not color:
        return tag
    code = _ANSI.get(status, "")
    return f"{code}{tag}{_ANSI['RESET']}" if code else tag


def _worst_status(statuses: Sequence[str], default: str = "N/A") -> str:
    valid = [s for s in statuses if s in _STATUS_RANK and s not in ("N/A", "SKIP")]
    if not valid:
        return default
    return max(valid, key=lambda s: _STATUS_RANK.get(s, 0))


# ---------------------------------------------------------------------------
# 纯 Python BridgeStatus CDR 解码与诊断文本解析（无需 source ITL_SentryNav）
# ---------------------------------------------------------------------------

_DIAG_INT_KEYS = (
    "crc_fail",
    "tx_drop",
    "tx_stall",
    "slides",
    "invalid_payload",
    "len_mismatch",
    "overflow",
    "peer_reset",
    "sessions",
)


def parse_bridge_diagnostic(diag: str) -> dict[str, Any]:
    """从 BridgeStatus.diagnostic 文本正则提取真实链路计数器。"""
    out: dict[str, Any] = {}
    for k in _DIAG_INT_KEYS:
        m = re.search(rf"\b{k}=(\d+)", diag)
        if m:
            out[k] = int(m.group(1))
    m_pl = re.search(r"\bpeer_lost=(\d+(?:/\d+)*)", diag)
    if m_pl:
        parts = [int(p) for p in m_pl.group(1).split("/")]
        out["peer_lost_raw"] = m_pl.group(1)
        out["peer_lost"] = sum(parts)
    m_tf = re.search(r"\bcurrent_timeout_flags=(0[xX][0-9a-fA-F]+|\d+)", diag)
    if m_tf:
        raw_tf = m_tf.group(1)
        out["current_timeout_flags"] = (
            int(raw_tf, 16) if raw_tf.lower().startswith("0x") else int(raw_tf, 10)
        )
    return out


def decode_bridge_status_cdr(raw: bytes) -> dict[str, Any]:
    """纯 Python CDR 小端/大端解码 sentry_interfaces/msg/BridgeStatus。"""
    if len(raw) < 20:
        raise ValueError(f"BridgeStatus CDR 长度过短: {len(raw)}")
    endian = "<" if (raw[1] & 1) else ">"
    p = raw[4:]
    sec, nsec, flen = struct.unpack_from(endian + "iII", p, 0)
    off = 12 + flen
    if off + 3 > len(p):
        raise ValueError("BridgeStatus CDR frame_id 越界")
    mode = int(p[off])
    online = bool(p[off + 1])
    degraded = bool(p[off + 2])
    off += 3
    off = (off + 3) & ~3
    if off + 4 > len(p):
        raise ValueError("BridgeStatus CDR diagnostic 长度越界")
    (dlen,) = struct.unpack_from(endian + "I", p, off)
    off += 4
    if off + dlen > len(p):
        raise ValueError(f"BridgeStatus CDR diagnostic 内容截断: need {off + dlen}, got {len(p)}")
    diag_bytes = p[off : off + dlen]
    diag = diag_bytes.rstrip(b"\x00").decode("utf-8", errors="replace")
    parsed = parse_bridge_diagnostic(diag)
    return {
        "stamp": sec + nsec * 1e-9,
        "mode": mode,
        "online": online,
        "degraded": degraded,
        "diagnostic": diag,
        **parsed,
    }


# ---------------------------------------------------------------------------
# 基础信号处理辅助（纯 NumPy）
# ---------------------------------------------------------------------------


def _wrap_arr(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    m = np.isfinite(arr)
    if np.any(m):
        out[m] = (arr[m] + np.pi) % (2.0 * np.pi) - np.pi
    return out


def _median3(x: np.ndarray) -> np.ndarray:
    """3 点中值滤波去单点毛刺，保持 250 Hz 边沿与双峰不被削平。"""
    arr = np.asarray(x, dtype=float)
    if len(arr) < 3:
        return arr.copy()
    out = arr.copy()
    stack = np.vstack([arr[:-2], arr[1:-1], arr[2:]])
    out[1:-1] = np.median(stack, axis=0)
    return out


def _boxcar(x: np.ndarray, k: int) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if k <= 1 or len(arr) < k:
        return arr.copy()
    pad_l = k // 2
    pad_r = k - 1 - pad_l
    padded = np.pad(arr, (pad_l, pad_r), mode="edge")
    cs = np.cumsum(np.insert(padded, 0, 0.0))
    return (cs[k:] - cs[:-k]) / float(k)


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """返回布尔数组所有连续 True 区间 [start, end)（左闭右开）。"""
    m = np.asarray(mask, dtype=bool)
    if len(m) == 0 or not np.any(m):
        return []
    diff = np.diff(m.astype(np.int8))
    starts = list(np.where(diff == 1)[0] + 1)
    ends = list(np.where(diff == -1)[0] + 1)
    if m[0]:
        starts.insert(0, 0)
    if m[-1]:
        ends.append(len(m))
    return list(zip(starts, ends))


def _align_cmd_zoh(state_t: np.ndarray, cmd: dict[str, np.ndarray], max_age_s: float = 0.15) -> dict[str, np.ndarray]:
    """将 100 Hz /gimbal/cmd 以零阶保持 (ZOH) 精确对齐到 250 Hz /gimbal/state 时间轴。"""
    ct = np.asarray(cmd["t"], dtype=float)
    n = len(state_t)
    if len(ct) == 0 or n == 0:
        return {
            "valid": np.zeros(n, dtype=bool),
            "control": np.zeros(n, dtype=bool),
            "yaw": np.full(n, np.nan),
            "pitch": np.full(n, np.nan),
            "yaw_vel": np.zeros(n),
            "pitch_vel": np.zeros(n),
            "idx": np.zeros(n, dtype=int),
        }
    idx = np.searchsorted(ct, state_t, side="right") - 1
    in_range = idx >= 0
    safe_idx = np.clip(idx, 0, len(ct) - 1)
    age = state_t - ct[safe_idx]
    valid = in_range & (age >= -1e-6) & (age <= max_age_s)
    ctrl = valid & np.asarray(cmd["control"], dtype=bool)[safe_idx]
    return {
        "valid": valid,
        "control": ctrl,
        "yaw": np.asarray(cmd["yaw"], dtype=float)[safe_idx],
        "pitch": np.asarray(cmd["pitch"], dtype=float)[safe_idx],
        "yaw_vel": np.asarray(cmd["yaw_vel"], dtype=float)[safe_idx],
        "pitch_vel": np.asarray(cmd["pitch_vel"], dtype=float)[safe_idx],
        "idx": safe_idx,
    }


def _align_cmd_linear(
    state_t: np.ndarray,
    cmd: dict[str, np.ndarray],
    max_age_s: float = 0.15,
) -> dict[str, np.ndarray]:
    """对连续 control==True 段内的 /gimbal/cmd 按 state_t 做线性插值（零相位偏置，专用于正弦分析）。"""
    st = np.asarray(state_t, dtype=float)
    ct = np.asarray(cmd.get("t", []), dtype=float)
    n = len(st)
    out_valid = np.zeros(n, dtype=bool)
    out_ctrl = np.zeros(n, dtype=bool)
    out_yaw = np.full(n, np.nan, dtype=float)
    out_pitch = np.full(n, np.nan, dtype=float)
    out_yv = np.zeros(n, dtype=float)
    out_pv = np.zeros(n, dtype=float)
    if len(ct) < 2 or n == 0:
        return {
            "valid": out_valid,
            "control": out_ctrl,
            "yaw": out_yaw,
            "pitch": out_pitch,
            "yaw_vel": out_yv,
            "pitch_vel": out_pv,
        }

    cc = np.asarray(cmd["control"], dtype=bool)
    cy = np.asarray(cmd["yaw"], dtype=float)
    cp = np.asarray(cmd["pitch"], dtype=float)
    cyv = np.asarray(cmd["yaw_vel"], dtype=float)
    cpv = np.asarray(cmd["pitch_vel"], dtype=float)
    fin_c = (
        np.isfinite(ct)
        & np.isfinite(cy)
        & np.isfinite(cp)
        & np.isfinite(cyv)
        & np.isfinite(cpv)
    )
    zoh = _align_cmd_zoh(st, cmd, max_age_s=max_age_s)

    # 按连续 control==True 且无大时间间隔切段，并在段内对 unwrap(yaw)/pitch/vel 线性插值
    seg_mask = cc & fin_c
    for cs, ce in _contiguous_runs(seg_mask):
        if ce - cs < 2:
            continue
        t_seg = ct[cs:ce]
        y_seg = cy[cs:ce]
        p_seg = cp[cs:ce]
        yv_seg = cyv[cs:ce]
        pv_seg = cpv[cs:ce]
        # 按 cmd 大 gap (> max_age_s) 再细分子段，避免跨断流插值
        gap_splits = np.where(np.diff(t_seg) > max_age_s)[0] + 1
        bounds = [0, *gap_splits.tolist(), len(t_seg)]
        for bi in range(len(bounds) - 1):
            a, b = bounds[bi], bounds[bi + 1]
            if b - a < 2:
                continue
            ts_sub = t_seg[a:b]
            keep = np.concatenate([[True], np.diff(ts_sub) > 1e-6])
            if int(np.sum(keep)) < 2:
                continue
            ts_u = ts_sub[keep]
            yu = np.unwrap(y_seg[a:b][keep])
            pu = p_seg[a:b][keep]
            yvu = yv_seg[a:b][keep]
            pvu = pv_seg[a:b][keep]

            m_st = zoh["control"] & np.isfinite(st) & (st >= ts_u[0]) & (st <= ts_u[-1])
            if not np.any(m_st):
                continue
            st_sub = st[m_st]
            out_valid[m_st] = True
            out_ctrl[m_st] = True
            out_yaw[m_st] = _wrap_arr(np.interp(st_sub, ts_u, yu))
            out_pitch[m_st] = np.interp(st_sub, ts_u, pu)
            out_yv[m_st] = np.interp(st_sub, ts_u, yvu)
            out_pv[m_st] = np.interp(st_sub, ts_u, pvu)

    return {
        "valid": out_valid,
        "control": out_ctrl,
        "yaw": out_yaw,
        "pitch": out_pitch,
        "yaw_vel": out_yv,
        "pitch_vel": out_pv,
    }


def _compute_250hz_acc(t: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """基于 250 Hz 相邻有限差分 (2 ms <= dt <= 12 ms) + 3 点中值滤波求真实角加速度。"""
    n = len(t)
    acc = np.zeros(n, dtype=float)
    if n < 3:
        return acc
    dt = np.diff(t)
    dv = np.diff(vel)
    ok = (dt >= 0.002) & (dt <= 0.012) & np.isfinite(dv)
    raw = np.zeros(n - 1, dtype=float)
    raw[ok] = dv[ok] / dt[ok]
    acc[1:] = raw
    acc[0] = raw[0] if len(raw) > 0 else 0.0
    return _median3(acc)


# ---------------------------------------------------------------------------
# 卡片 1: [LINK]
# ---------------------------------------------------------------------------


def analyze_link(state: dict[str, np.ndarray], bridge: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    t = np.asarray(state.get("t", []), dtype=float)
    if len(t) < 20:
        return {
            "card": "LINK",
            "status": "FAIL" if len(t) > 0 else "N/A",
            "summary": f"/gimbal/state 样本不足 (n={len(t)})",
            "details": [],
            "metrics": {"n": len(t)},
        }

    dts = np.diff(t)
    pos_dts = dts[dts > 0.0]
    span_s = float(t[-1] - t[0])
    hz = (len(t) - 1) / span_s if span_s > 1e-6 else 0.0
    med_dt_ms = float(np.median(pos_dts) * 1e3) if len(pos_dts) > 0 else 0.0
    max_gap_ms = float(np.max(pos_dts) * 1e3) if len(pos_dts) > 0 else 0.0
    n_gap_20 = int(np.sum(pos_dts > 0.020))
    n_gap_40 = int(np.sum(pos_dts > 0.040))

    statuses: list[str] = ["PASS"]
    details: list[str] = [
        f"频率 {hz:.1f} Hz (n={len(t)}, 时长 {span_s:.1f} s, 中位 dt={med_dt_ms:.2f} ms, 最大 gap={max_gap_ms:.1f} ms)"
    ]
    if hz < 200.0 or max_gap_ms > 40.0:
        statuses.append("FAIL")
        details.append(f"链路断流/低频异常: hz={hz:.1f} Hz (<200) 或 max_gap={max_gap_ms:.1f} ms (>40 ms, >40ms 次数={n_gap_40})")
    elif max_gap_ms > 20.0 or hz < 230.0:
        statuses.append("WARN")
        details.append(f"存在轻度抖动: max_gap={max_gap_ms:.1f} ms (>20 ms, 次数={n_gap_20})")

    # BridgeStatus 体检（严格区分「单调累计计数器增量」与「瞬时状态位」，并识别录包中途重启）
    bridge_metrics: dict[str, Any] = {}
    if bridge:
        first = bridge[0]
        last = bridge[-1]
        n_br = len(bridge)
        any_degraded = any(b.get("degraded", False) for b in bridge)
        any_offline = any(not b.get("online", True) for b in bridge)
        sessions_seq = [b["sessions"] for b in bridge if "sessions" in b]
        sessions_vals = set(sessions_seq)
        # 包内发生重连 (sessions 变化) 或未建链 (sessions == 0) 判 FAIL；
        # 单帧夹具兼容：仅 1 帧时若 sessions != 1 维持原有严格语义；多帧时恒定 sessions>1 视为历史重连仅记 INFO
        if n_br == 1:
            sessions_bad = any(s != 1 for s in sessions_vals)
            sessions_history = False
        else:
            sessions_bad = (len(sessions_vals) > 1) or any(s == 0 for s in sessions_vals)
            sessions_history = (not sessions_bad) and bool(sessions_vals) and any(s > 1 for s in sessions_vals)

        def _counter_stats(key: str) -> tuple[int, int, bool]:
            """返回 (包内新增量, 起始历史基线, 是否发生包内回零重启)。"""
            seq = [int(b[key]) for b in bridge if key in b]
            if not seq:
                return 0, 0, False
            if len(seq) == 1:
                # 单帧包/单测夹具：保留绝对值作为有效计数
                return seq[0], 0, False
            delta = 0
            restarted = False
            for i in range(1, len(seq)):
                if seq[i] >= seq[i - 1]:
                    delta += seq[i] - seq[i - 1]
                else:
                    restarted = True
                    delta += seq[i]
            return delta, seq[0], restarted

        bad_counters: dict[str, int] = {}
        warn_counters: dict[str, int] = {}
        history_notes: list[str] = []
        counter_restarted = False

        for key in ("crc_fail", "tx_drop", "tx_stall", "overflow"):
            delta, base_v, rst = _counter_stats(key)
            counter_restarted = counter_restarted or rst
            bridge_metrics[key] = delta
            bridge_metrics[f"{key}_baseline"] = base_v
            if delta > 0:
                bad_counters[key] = delta
            elif base_v > 0:
                history_notes.append(f"{key}={base_v}(+0)")

        for key in ("slides", "invalid_payload", "len_mismatch", "peer_lost", "peer_reset"):
            delta, base_v, rst = _counter_stats(key)
            counter_restarted = counter_restarted or rst
            bridge_metrics[key] = delta
            bridge_metrics[f"{key}_baseline"] = base_v
            if delta > 0:
                warn_counters[key] = delta
            elif base_v > 0:
                history_notes.append(f"{key}={base_v}(+0)")

        # current_timeout_flags 为瞬时位图，必须全包瞬时判定（不可做 last - first）
        tf_max = max((int(b.get("current_timeout_flags", 0)) for b in bridge), default=0)
        bridge_metrics["current_timeout_flags"] = tf_max
        if tf_max > 0:
            warn_counters["current_timeout_flags"] = tf_max

        bridge_metrics["sessions"] = last.get("sessions")
        bridge_metrics["sessions_first"] = first.get("sessions")
        bridge_metrics["degraded"] = any_degraded
        bridge_metrics["online"] = not any_offline
        bridge_metrics["counter_restarted"] = counter_restarted
        if sessions_history:
            history_notes.append(f"sessions={last.get('sessions')}(稳定)")
        bridge_metrics["history_notes"] = history_notes

        if any_degraded or any_offline or sessions_bad or counter_restarted or bad_counters:
            statuses.append("FAIL")
            reasons = []
            if any_offline:
                reasons.append("online=False")
            if any_degraded:
                reasons.append("degraded=True")
            if sessions_bad:
                reasons.append(f"sessions={sorted(sessions_vals)}")
            if counter_restarted:
                reasons.append("包内计数回零(bridge中途重启)")
            for k, v in bad_counters.items():
                reasons.append(f"Δ{k}=+{v}" if n_br > 1 else f"{k}={v}")
            details.append("BridgeStatus 异常: " + ", ".join(reasons))
        else:
            sess_str = str(last.get("sessions", "?"))
            delta_tag = "包内增量全为0" if n_br > 1 else "crc_fail=0, tx_drop=0, tx_stall=0, overflow=0"
            details.append(
                f"BridgeStatus (n={n_br}): online=True, degraded=False, sessions={sess_str}, {delta_tag}"
            )
        if warn_counters:
            statuses.append("WARN")
            w_parts = []
            for k, v in warn_counters.items():
                if k == "current_timeout_flags":
                    w_parts.append(f"{k}=0x{v:02x}")
                else:
                    w_parts.append(f"Δ{k}=+{v}" if n_br > 1 else f"{k}={v}")
            details.append("BridgeStatus 辅助异常: " + ", ".join(w_parts))
        if history_notes:
            details.append(
                "[INFO] BridgeStatus 历史累计非零（本包增量=0，不判 FAIL）: " + ", ".join(history_notes)
            )
    else:
        details.append("BridgeStatus: 未录 /sentry_bridge/status（跳过串口计数核验）")

    # 速度符号相关与静态零偏
    vel_corrs: dict[str, Optional[float]] = {}
    vel_biases: dict[str, Optional[float]] = {}
    dt_med = float(np.median(pos_dts)) if len(pos_dts) > 0 else 0.004
    k_sm = max(3, int(round(0.02 / max(dt_med, 0.001))))

    for axis, ang_key, vel_key in (("yaw", "yaw", "yaw_vel"), ("pitch", "pitch", "pitch_vel")):
        raw_ang = np.asarray(state[ang_key], dtype=float)
        vel = np.asarray(state[vel_key], dtype=float)
        ok = np.isfinite(raw_ang) & np.isfinite(vel) & np.isfinite(t)
        if int(np.sum(ok)) < 20:
            vel_corrs[axis] = None
            vel_biases[axis] = None
            continue
        t_ok = t[ok]
        ang_ok = np.unwrap(raw_ang[ok])
        vel_ok = vel[ok]
        # 防止重复时间戳导致 gradient 除零
        keep = np.concatenate([[True], np.diff(t_ok) > 1e-6])
        t_ok, ang_ok, vel_ok = t_ok[keep], ang_ok[keep], vel_ok[keep]
        if len(t_ok) < 20:
            vel_corrs[axis] = None
            vel_biases[axis] = None
            continue
        d_ang_dt = np.gradient(_boxcar(ang_ok, k_sm), t_ok)
        span_deg = float(np.degrees(np.ptp(ang_ok)))
        v_std = float(np.std(vel_ok))
        if span_deg >= 3.0 and v_std >= 0.15 and float(np.std(d_ang_dt)) > 1e-3:
            corr = float(np.corrcoef(d_ang_dt, vel_ok)[0, 1])
            vel_corrs[axis] = corr
            if corr < 0.50:
                statuses.append("FAIL")
                details.append(f"{vel_key} 符号/标度异常: corr(d{axis}/dt, {vel_key})={corr:+.3f} (<0.50)")
            elif corr <= 0.90:
                statuses.append("WARN")
                details.append(f"{vel_key} 相关性偏低: corr(d{axis}/dt, {vel_key})={corr:+.3f} (0.50~0.90)")
            else:
                details.append(f"{vel_key} 符号一致: corr={corr:+.3f} (span={span_deg:.1f}°)")
        else:
            vel_corrs[axis] = None
            details.append(f"{vel_key} 符号检验: N/A（静止未激励, span={span_deg:.1f}°）")

        static_m = np.abs(d_ang_dt) < 0.02
        if int(np.sum(static_m)) >= 20:
            bias = float(np.median(vel_ok[static_m]))
            vel_biases[axis] = bias
            if abs(bias) > 0.005:
                statuses.append("WARN")
                details.append(f"[WARN] {vel_key} 静态零偏 {bias:+.4f} rad/s (>0.005, n={int(np.sum(static_m))})")
            elif abs(bias) > 0.002:
                details.append(f"[INFO] {vel_key} 静态零偏 {bias:+.4f} rad/s (0.002~0.005, n={int(np.sum(static_m))})")
        else:
            vel_biases[axis] = None

    final_status = _worst_status(statuses, default="PASS")
    bias_tag = ""
    if vel_biases.get("pitch") is not None and abs(vel_biases["pitch"]) > 0.002:
        bias_tag = f", pitch_vel 零偏 {vel_biases['pitch']:+.4f} rad/s"
    summary = f"{hz:.1f} Hz, max_gap={max_gap_ms:.1f} ms{bias_tag}"
    return {
        "card": "LINK",
        "status": final_status,
        "summary": summary,
        "details": details,
        "metrics": {
            "n": len(t),
            "hz": hz,
            "med_dt_ms": med_dt_ms,
            "max_gap_ms": max_gap_ms,
            "bridge": bridge_metrics,
            "vel_corrs": vel_corrs,
            "vel_biases": vel_biases,
        },
    }


# ---------------------------------------------------------------------------
# 卡片 2: [IMU-Q]（严格双轴 + 防底座倾角误报）
# ---------------------------------------------------------------------------


def _eval_deroll_candidate(R_cand: np.ndarray, ym: np.ndarray, pm: np.ndarray) -> tuple[float, float, float]:
    """在标准 ZYX 约定下对称剥离静态 roll，返回 (mean_deg, max_deg, r0_deg)。"""
    R_zyx0 = rotmat_zyx(ym, pm)
    M = np.einsum("nji,njk->nik", R_zyx0, R_cand)
    r0_rad = float(np.median(np.arctan2(M[:, 2, 1], M[:, 2, 2])))
    err = rotmat_angle_diff_deg(R_cand, rotmat_zyx(ym, pm, r0_rad))
    return float(np.mean(err)), float(np.max(err)), math.degrees(r0_rad)


def _axis_rotmat(axis: str, angle: np.ndarray) -> np.ndarray:
    """绕单轴 x/y/z 旋转矩阵批量构造 (N, 3, 3)。"""
    a = np.asarray(angle, dtype=float)
    c, s = np.cos(a), np.sin(a)
    n = len(a)
    R = np.zeros((n, 3, 3), dtype=float)
    if axis == "x":
        R[:, 0, 0] = 1.0
        R[:, 1, 1], R[:, 1, 2] = c, -s
        R[:, 2, 1], R[:, 2, 2] = s, c
    elif axis == "y":
        R[:, 1, 1] = 1.0
        R[:, 0, 0], R[:, 0, 2] = c, s
        R[:, 2, 0], R[:, 2, 2] = -s, c
    elif axis == "z":
        R[:, 2, 2] = 1.0
        R[:, 0, 0], R[:, 0, 1] = c, -s
        R[:, 1, 0], R[:, 1, 1] = s, c
    else:
        raise ValueError(f"未知旋转轴: {axis}")
    return R


_SO3_AXIS_PERMS_CACHE: Optional[list[dict[str, Any]]] = None


def _describe_so3_perm(P: np.ndarray) -> tuple[str, int]:
    """返回 SO(3) 轴置换矩阵的物理旋转描述与简洁度优先级（越小越简洁）。"""
    if np.array_equal(P, np.eye(3, dtype=float)):
        return "I", 0
    tr = int(round(float(np.trace(P))))
    # 单轴 180° (tr == -1 且对角有一个 +1)
    if tr == -1:
        for idx, ax in enumerate(("X", "Y", "Z")):
            if P[idx, idx] > 0.5 and P[(idx + 1) % 3, (idx + 1) % 3] < -0.5:
                return f"R{ax.lower()}(180°)", 1
    # 单轴 ±90° (tr == 1 且对角有一个 +1)
    if tr == 1:
        for idx, ax in enumerate(("X", "Y", "Z")):
            if P[idx, idx] > 0.5:
                # 右手系 +90°: (j, k) 满足 P[k, j] = +1
                j = (idx + 1) % 3
                k = (idx + 2) % 3
                sgn = "+" if P[k, j] > 0.5 else "-"
                return f"R{ax.lower()}({sgn}90°)", 1
    # 其余 90°/120° 复合旋转：按轴映射描述
    ax_names = ("X", "Y", "Z")
    mapped = []
    for r in range(3):
        c = int(np.argmax(np.abs(P[r])))
        s = "+" if P[r, c] > 0 else "-"
        mapped.append(f"{s}{ax_names[c]}")
    return f"({','.join(mapped)})", 2


def _format_quat_perm_expr(P: np.ndarray, *, conjugate: bool = False) -> str:
    """将 R' = P R P^T（或叠加共轭）转成四元数分量改写表达式 (+w, ...)。"""
    vec_names = ("x", "y", "z")
    parts = ["+w"]
    M = -P if conjugate else P
    for r in range(3):
        c = int(np.argmax(np.abs(M[r])))
        s = "+" if M[r, c] > 0 else "-"
        parts.append(f"{s}{vec_names[c]}")
    return f"({', '.join(parts)})"


def _get_so3_axis_permutations() -> list[dict[str, Any]]:
    """生成并缓存全部 24 组右手系正交轴置换矩阵 P ∈ SO(3) (det=+1)。"""
    global _SO3_AXIS_PERMS_CACHE
    if _SO3_AXIS_PERMS_CACHE is not None:
        return _SO3_AXIS_PERMS_CACHE
    import itertools

    perms: list[dict[str, Any]] = []
    for cols in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            P = np.zeros((3, 3), dtype=float)
            for r in range(3):
                P[r, cols[r]] = signs[r]
            if round(float(np.linalg.det(P))) == 1:
                label, priority = _describe_so3_perm(P)
                perms.append({
                    "P": P,
                    "label": label,
                    "priority": priority,
                    "q_expr": _format_quat_perm_expr(P, conjugate=False),
                    "q_expr_conj": _format_quat_perm_expr(P, conjugate=True),
                    "is_identity": np.array_equal(P, np.eye(3, dtype=float)),
                })
    _SO3_AXIS_PERMS_CACHE = perms
    return perms


def _compute_quat_axis_coupling(R_meas: np.ndarray, ym: np.ndarray, pm: np.ndarray) -> dict[str, Any]:
    """计算实测四元数 ZYX 欧拉角 (yaw_q, pitch_q, roll_q) 对标量 (yaw, pitch) 的局部线性斜率。"""
    yq, pq, rq = rotmat_to_zyx_eulers(R_meas)
    yq_u = np.unwrap(yq)
    ym_u = np.unwrap(ym)
    span_y_deg = float(np.degrees(np.ptp(ym_u)))
    span_p_deg = float(np.degrees(np.ptp(pm)))
    Y_mat = np.column_stack([yq_u, pq, rq])

    out: dict[str, Any] = {"span_yaw_deg": span_y_deg, "span_pitch_deg": span_p_deg}
    has_y = span_y_deg >= 5.0
    has_p = span_p_deg >= 3.0
    if has_y and has_p:
        X = np.column_stack([np.ones_like(ym_u), ym_u - float(np.mean(ym_u)), pm - float(np.mean(pm))])
        if float(np.linalg.cond(X)) < 1e2:
            coef, _, _, _ = np.linalg.lstsq(X, Y_mat, rcond=None)
            out["d_dyaw"] = [float(coef[1, 0]), float(coef[1, 1]), float(coef[1, 2])]
            out["d_dpitch"] = [float(coef[2, 0]), float(coef[2, 1]), float(coef[2, 2])]
            return out
    if has_y:
        X = np.column_stack([np.ones_like(ym_u), ym_u - float(np.mean(ym_u))])
        coef, _, _, _ = np.linalg.lstsq(X, Y_mat, rcond=None)
        out["d_dyaw"] = [float(coef[1, 0]), float(coef[1, 1]), float(coef[1, 2])]
    if has_p:
        X = np.column_stack([np.ones_like(pm), pm - float(np.mean(pm))])
        coef, _, _, _ = np.linalg.lstsq(X, Y_mat, rcond=None)
        out["d_dpitch"] = [float(coef[1, 0]), float(coef[1, 1]), float(coef[1, 2])]
    return out


def _format_axis_coupling(coupling: dict[str, Any]) -> Optional[str]:
    parts: list[str] = []
    if "d_dyaw" in coupling:
        dy = coupling["d_dyaw"]
        parts.append(f"∂(q_y,q_p,q_r)/∂yaw=({dy[0]:+.2f}, {dy[1]:+.2f}, {dy[2]:+.2f})")
    if "d_dpitch" in coupling:
        dp = coupling["d_dpitch"]
        parts.append(f"∂(q_y,q_p,q_r)/∂pitch=({dp[0]:+.2f}, {dp[1]:+.2f}, {dp[2]:+.2f})")
    if not parts:
        return None
    return "轴耦合斜率(标准应为 y=(+1,0,0), p=(0,+1,0)): " + " | ".join(parts)


def _select_unique_equiv_class(
    scored: list[dict[str, Any]],
    *,
    mean_thr: float = 1.5,
    max_thr: float = 3.5,
    r0_thr: float = 5.0,
    equiv_deg: float = 1.0,
) -> Optional[dict[str, Any]]:
    """按旋转等价类聚类归并：防平地 roll≈0 时等价变换互相抵消，仅在存在唯一低残差等价类时返回最优解释。"""
    if not scored:
        return None
    scored_sorted = sorted(scored, key=lambda item: (item["mean_deg"], item.get("priority", 5)))
    best = scored_sorted[0]
    if not (best["mean_deg"] < mean_thr and best["max_deg"] < max_thr and abs(best["r0_deg"]) <= r0_thr):
        return None

    R_best = best["R_cmp"]
    in_class: list[dict[str, Any]] = [best]
    out_best_mean = float("inf")
    for cand in scored_sorted[1:]:
        diff_deg = float(np.mean(rotmat_angle_diff_deg(cand["R_cmp"], R_best)))
        if diff_deg < equiv_deg:
            in_class.append(cand)
        else:
            if cand["mean_deg"] < out_best_mean:
                out_best_mean = cand["mean_deg"]

    if out_best_mean <= max(2.0, 2.0 * best["mean_deg"]):
        return None

    # 等价类内优先选择物理上最简洁的合法旋转解释（priority 最小，其次 mean_deg 最小）
    chosen = min(in_class, key=lambda item: (item.get("priority", 5), item["mean_deg"]))
    if len(in_class) > 1:
        alt_notes = [c["alt_label"] for c in in_class if c is not chosen and c.get("alt_label")]
        if alt_notes:
            chosen = dict(chosen)
            chosen["equiv_notes"] = alt_notes[:3]
    return chosen


def _diagnose_quat_mismatch(
    ym: np.ndarray,
    pm: np.ndarray,
    qwm: np.ndarray,
    qxm: np.ndarray,
    qym: np.ndarray,
    qzm: np.ndarray,
    R_meas: np.ndarray,
) -> Optional[dict[str, Any]]:
    """当 0xB1 四元数与标量姿态严重失配（且非 Ry·Rz 反序）时，分层执行数学反演诊断：

    Stage A  : 5 个经典零自由度结构指纹（兼容单测枚举码: xyzw / conjugate / 单双轴反号，并附等效 180° SO(3) 改法）；
    Stage B1 : 24 组纯 SO(3) 右手系轴置换相似变换 P R P^T（等价类归并，直接给出 SO(3) 四元数改法）；
    Stage B1b: 24 组原生重力对齐 AHRS 体轴右乘偏置 Rs @ P^T（|r0|<=15° 消绕 X 4 重简并，芯片竖装/倒装）；
    Stage C  : 48 组广义双轴欧拉顺序/轴向传参错配（等价类归并，抓 Rx/Ry/Rz 乱序，附垫轮 Roll 复核警示）；
    Stage B2 : 24 组轴置换 + 共轭 P R^T P^T（涵盖真共轭+安装角差及单分量镜像翻转，附垫轮 Roll 复核警示）；
    Stage D  : 2 自由度常值零点偏移 const_euler_offset（异源未归零）；
    Stage E  : 24 组右手系轴置换 P ∈ SO(3) × 1 自由度任意上电航向零偏 Δψ₀。
    """
    # 大样本包抽样上限 240 帧加速矩阵群搜索，保留均匀覆盖
    n_all = len(ym)
    if n_all > 240:
        idx_s = np.linspace(0, n_all - 1, 240, dtype=int)
        ys, ps = ym[idx_s], pm[idx_s]
        qws, qxs, qys, qzs = qwm[idx_s], qxm[idx_s], qym[idx_s], qzm[idx_s]
        Rs = R_meas[idx_s]
    else:
        ys, ps = ym, pm
        qws, qxs, qys, qzs = qwm, qxm, qym, qzm
        Rs = R_meas

    # -------- Stage A: 经典 5 类零自由度结构性假设 --------
    R_xyzw = quat_to_rotmat(qzs, qws, qxs, qys)  # 实测 (w,x,y,z) 实为 (x,y,z,w)
    R_conj = quat_to_rotmat(qws, -qxs, -qys, -qzs)  # 共轭/逆四元数 q*

    struct_specs: list[tuple[str, str, str, str, np.ndarray, np.ndarray, np.ndarray]] = [
        (
            "xyzw_field_order",
            "IMU字段xyzw",
            "0xB1.q[4] 字段顺序装错：误将 [x,y,z,w] 当 [w,x,y,z] 发送",
            "按 wire v4 协议严格以 [w, x, y, z] 顺序打包 0xB1.q[4]",
            R_xyzw,
            ys,
            ps,
        ),
        (
            "conjugate",
            "IMU共轭q*",
            "0xB1.q[4] 为共轭/逆四元数 q*（world↔gimbal 方向写反）",
            "发送前对四元数取共轭 (w, -x, -y, -z)（输出 gimbal_to_world）",
            R_conj,
            ys,
            ps,
        ),
        (
            "pitch_sign_flipped",
            "IMU-Pitch反号",
            "四元数 Pitch 与标量 pitch 正负号相反（或 IMU 绕 Z 轴差 Rz(180°)）",
            "统一 0xB1 四元数与标量 pitch 符号约定（低头为正）；若源于 IMU 绕 Z 轴转 180°，等价 SO(3) 改法为 q_target = (+w, -x, -y, +z)",
            Rs,
            ys,
            -ps,
        ),
        (
            "yaw_sign_flipped",
            "IMU-Yaw反号",
            "四元数 Yaw 与标量 yaw 正负号相反（或 IMU 绕 Y 轴差 Ry(180°)）",
            "统一 0xB1 四元数与标量 yaw 符号约定（左转为正）；若源于 IMU 绕 Y 轴转 180°，等价 SO(3) 改法为 q_target = (+w, -x, +y, -z)",
            Rs,
            -ys,
            ps,
        ),
        (
            "both_axes_sign_flipped",
            "IMU双轴反号",
            "四元数 Yaw 与 Pitch 均与标量反号（或 IMU 绕 X 轴差 Rx(180°)）",
            "统一 0xB1 四元数与标量双轴右手系符号（左转 yaw 增、低头 pitch 增）；若源于 IMU 倒装 Rx(180°)，等价 SO(3) 改法为 q_target = (+w, +x, -y, -z)",
            Rs,
            -ys,
            -ps,
        ),
    ]

    scored_a: list[dict[str, Any]] = []
    for code, tag, desc, fix_hint, Rc, yc, pc in struct_specs:
        mean_d, max_d, r0_d = _eval_deroll_candidate(Rc, yc, pc)
        scored_a.append({
            "code": code,
            "tag": tag,
            "desc": desc,
            "fix_hint": fix_hint,
            "mean_deg": mean_d,
            "max_deg": max_d,
            "r0_deg": r0_d,
        })
    scored_a.sort(key=lambda item: item["mean_deg"])
    best_a = scored_a[0]
    second_a = scored_a[1]["mean_deg"] if len(scored_a) > 1 else float("inf")
    if (
        best_a["mean_deg"] < 1.5
        and best_a["max_deg"] < 3.5
        and abs(best_a["r0_deg"]) <= 5.0
        and second_a > max(2.0, 2.0 * best_a["mean_deg"])
    ):
        return best_a

    # -------- Stage B1: 24 组右手系正交轴置换相似变换 P R P^T（纯 SO(3) 物理安装角，不含共轭）--------
    so3_perms = _get_so3_axis_permutations()
    scored_b1: list[dict[str, Any]] = []
    for item in so3_perms:
        if item["is_identity"]:
            continue
        P = item["P"]
        R_fix = np.einsum("ij,njk,lk->nil", P, Rs, P)
        mean_d, max_d, r0_d = _eval_deroll_candidate(R_fix, ys, ps)
        q_expr = item["q_expr"]
        scored_b1.append({
            "code": "so3_frame_rotation",
            "tag": f"IMU轴系{item['label']}",
            "desc": (
                f"IMU 坐标系与云台系存在合法 SO(3) 轴系旋转差 {item['label']}，"
                "相似变换后匹配标准 ZYX"
            ),
            "fix_hint": f"按 SO(3) 相似变换 {item['label']} 将 0xB1.q[4] 改写为 q_target = {q_expr}",
            "mean_deg": mean_d,
            "max_deg": max_d,
            "r0_deg": r0_d,
            "priority": item["priority"],
            "R_cmp": R_fix,
            "alt_label": f"{item['label']}->{q_expr}",
            "q_fix_expr": q_expr,
        })
    hit_b1 = _select_unique_equiv_class(scored_b1)
    if hit_b1 is not None:
        hit_b1.pop("R_cmp", None)
        return hit_b1

    # -------- Stage B1b: 原生重力对齐 AHRS 体轴系右乘偏置 Rs @ P^T（芯片竖装/倒装但世界 Z 仍沿重力）--------
    scored_b1b: list[dict[str, Any]] = []
    for item in so3_perms:
        if item["is_identity"]:
            continue
        P = item["P"]
        # R_meas = R_zyx * P => R_fix = R_meas @ P^T
        R_fix = np.einsum("nij,kj->nik", Rs, P)
        mean_d, max_d, r0_d = _eval_deroll_candidate(R_fix, ys, ps)
        # 体轴正交安装偏置已含 90°/180° 绕 X 旋转，要求剥离后残余静倾 |r0| <= 15° 消除绕 X 4 重简并
        if abs(r0_d) > 15.0:
            continue
        scored_b1b.append({
            "code": "so3_body_right_rotation",
            "tag": f"IMU体轴右乘{item['label']}",
            "desc": (
                f"原生重力对齐 AHRS 存在体轴系右乘刚体偏置 {item['label']}（R_meas ≈ R_zyx·P），"
                "右乘 P^T 后匹配标准 ZYX"
            ),
            "fix_hint": (
                f"对 0xB1.q[4] 右乘体轴校正四元数 q_target = q_meas ⊗ q({item['label']})^*"
                "（或在解算前把陀螺/加计三轴旋转至云台前左上 FLU）"
            ),
            "mean_deg": mean_d,
            "max_deg": max_d,
            "r0_deg": r0_d,
            "priority": item["priority"],
            "R_cmp": R_fix,
            "alt_label": f"right:{item['label']}",
        })
    hit_b1b = _select_unique_equiv_class(scored_b1b)
    if hit_b1b is not None:
        hit_b1b.pop("R_cmp", None)
        return hit_b1b

    # -------- Stage C: 48 组广义双轴欧拉顺序/轴向传参错配 R_{a1}(s1*α1)·R_{a2}(s2*α2) --------
    _roll_polarity_warn = "；警告：切勿仅靠单翻四元数分量凑平地 PASS，修复后须垫轮 5°~10° 复核 Roll 极性"
    scored_c: list[dict[str, Any]] = []
    axis_pairs = (("x", "y"), ("x", "z"), ("y", "x"), ("y", "z"), ("z", "x"), ("z", "y"))
    for a1, a2 in axis_pairs:
        for arg_order in (("yaw", "pitch"), ("pitch", "yaw")):
            v1 = ys if arg_order[0] == "yaw" else ps
            v2 = ys if arg_order[1] == "yaw" else ps
            for s1 in (1.0, -1.0):
                for s2 in (1.0, -1.0):
                    # 跳过标准 ZYX 与已独立判定的反序 Ry·Rz
                    if (a1, a2, arg_order, s1, s2) in (
                        ("z", "y", ("yaw", "pitch"), 1.0, 1.0),
                        ("y", "z", ("pitch", "yaw"), 1.0, 1.0),
                    ):
                        continue
                    R_mod = np.einsum("nij,njk->nik", _axis_rotmat(a1, s1 * v1), _axis_rotmat(a2, s2 * v2))
                    # 在实测四元数侧剥离静态 roll 后对比模型
                    M = np.einsum("nji,njk->nik", R_mod, Rs)
                    r0_rad = float(np.median(np.arctan2(M[:, 2, 1], M[:, 2, 2])))
                    R_mod_r = np.einsum("nij,njk->nik", R_mod, _axis_rotmat("x", np.full(len(ys), r0_rad)))
                    err = rotmat_angle_diff_deg(Rs, R_mod_r)
                    mean_d = float(np.mean(err))
                    max_d = float(np.max(err))
                    r0_d = math.degrees(r0_rad)
                    s1_t = "+" if s1 > 0 else "-"
                    s2_t = "+" if s2 > 0 else "-"
                    expr = f"R{a1}({s1_t}{arg_order[0]})·R{a2}({s2_t}{arg_order[1]})"
                    prio = 1 if (s1 > 0 and s2 > 0) else 2
                    scored_c.append({
                        "code": "euler_order_or_axis_mismatch",
                        "tag": f"IMU欧拉{expr[:12]}",
                        "desc": f"实测四元数符合 {expr}（欧拉角轴向或传参顺序与标准 Rz(+yaw)·Ry(+pitch) 不一致）",
                        "fix_hint": (
                            f"核对电控欧拉转四元数/IMU轴映射：当前实测为 {expr}，"
                            f"需改为标准 ZYX Rz(+yaw)·Ry(+pitch){_roll_polarity_warn}"
                        ),
                        "mean_deg": mean_d,
                        "max_deg": max_d,
                        "r0_deg": r0_d,
                        "priority": prio,
                        "R_cmp": R_mod_r,
                        "alt_label": expr,
                        "matched_model": expr,
                        "non_so3_warning": True,
                    })
    hit_c = _select_unique_equiv_class(scored_c)
    if hit_c is not None:
        hit_c.pop("R_cmp", None)
        return hit_c

    # -------- Stage B2: 24 组右手系轴置换 + 共轭 q*（P R^T P^T，涵盖真共轭+安装角差及单分量镜像翻转）--------
    scored_b2: list[dict[str, Any]] = []
    Rs_t = np.swapaxes(Rs, 1, 2)
    for item in so3_perms:
        if item["is_identity"]:
            continue
        P = item["P"]
        R_fix = np.einsum("ij,njk,lk->nil", P, Rs_t, P)
        mean_d, max_d, r0_d = _eval_deroll_candidate(R_fix, ys, ps)
        q_expr = item["q_expr_conj"]
        scored_b2.append({
            "code": "so3_frame_rotation_conj",
            "tag": f"IMU共轭{item['label']}",
            "desc": (
                f"实测四元数与标准 ZYX 差共轭 q* + 轴置换 {item['label']}（含单分量镜像翻转或左手系/方向反转）"
            ),
            "fix_hint": (
                f"核对四元数方向(world←body vs body←world)与底层轴符号（数学等价式 {q_expr}）"
                f"{_roll_polarity_warn}"
            ),
            "mean_deg": mean_d,
            "max_deg": max_d,
            "r0_deg": r0_d,
            "priority": item["priority"] + 2,
            "R_cmp": R_fix,
            "alt_label": f"{item['label']}+q*->{q_expr}",
            "q_fix_expr": q_expr,
            "non_so3_warning": True,
        })
    hit_b2 = _select_unique_equiv_class(scored_b2)
    if hit_b2 is not None:
        hit_b2.pop("R_cmp", None)
        return hit_b2

    # -------- Stage D: 2 自由度固定常值零偏（不同源/零点未对齐）--------
    yq, pq, _ = rotmat_to_zyx_eulers(Rs)
    dy = ((yq - ys + math.pi) % (2.0 * math.pi)) - math.pi
    dp = ((pq - ps + math.pi) % (2.0 * math.pi)) - math.pi
    dy0 = float(np.median(dy))
    dp0 = float(np.median(dp))
    dy0_deg = math.degrees(dy0)
    dp0_deg = math.degrees(dp0)
    span_y_deg = float(np.degrees(np.ptp(ys)))
    span_p_deg = float(np.degrees(np.ptp(ps)))
    if abs(dy0_deg) >= 2.0 or abs(dp0_deg) >= 2.0:
        corr_ok = True
        if span_y_deg >= 4.0:
            dy_unw = np.unwrap(yq) - np.unwrap(ys)
            if float(np.std(dy_unw)) > 0.35 * math.radians(span_y_deg):
                corr_ok = False
        if span_p_deg >= 4.0:
            if float(np.std(pq - ps)) > 0.35 * math.radians(span_p_deg):
                corr_ok = False
        if corr_ok:
            mean_d, max_d, r0_d = _eval_deroll_candidate(Rs, ys + dy0, ps + dp0)
            if mean_d < 1.5 and max_d < 3.5 and abs(r0_d) <= 5.0:
                return {
                    "code": "const_euler_offset",
                    "tag": "IMU零偏差",
                    "desc": (
                        f"四元数与标量存在固定零点偏移 (Δyaw={dy0_deg:+.1f}°, Δpitch={dp0_deg:+.1f}°)，"
                        "疑似标量取电机编码器而四元数取 IMU 或零偏未对齐"
                    ),
                    "fix_hint": "将 0xB1 标量 yaw/pitch 与四元数 q[4] 统一为同一姿态源并对齐零点基准",
                    "mean_deg": mean_d,
                    "max_deg": max_d,
                    "r0_deg": r0_d,
                    "dy0_deg": dy0_deg,
                    "dp0_deg": dp0_deg,
                }

    # -------- Stage E: 24 组右手系轴置换 P ∈ SO(3) × 1 自由度任意上电航向零偏 Δψ₀ --------
    scored_e: list[dict[str, Any]] = []
    for item in so3_perms:
        if item["is_identity"]:
            continue
        P = item["P"]
        R_rot = np.einsum("ij,njk,lk->nil", P, Rs, P)
        yq_r, pq_r, _ = rotmat_to_zyx_eulers(R_rot)
        dy_r = ((yq_r - ys + math.pi) % (2.0 * math.pi)) - math.pi
        dy0_r = float(np.median(dy_r))
        dy0_r_deg = math.degrees(dy0_r)
        if abs(dy0_r_deg) < 2.0:
            continue
        # 正相关防强拟合护栏
        if span_y_deg >= 4.0 and float(np.std(np.unwrap(yq_r) - np.unwrap(ys))) > 0.35 * math.radians(span_y_deg):
            continue
        if span_p_deg >= 4.0 and float(np.std(pq_r - ps)) > 0.35 * math.radians(span_p_deg):
            continue
        mean_d, max_d, r0_d = _eval_deroll_candidate(R_rot, ys + dy0_r, ps)
        # 归并比较用 R_z(-dy0_r) * R_rot（对齐到同一航向基准）
        R_aligned = np.einsum("nij,njk->nik", _axis_rotmat("z", np.full(len(ys), -dy0_r)), R_rot)
        scored_e.append({
            "code": "so3_rot_plus_yaw_offset",
            "tag": f"IMU轴系+零偏",
            "desc": (
                f"IMU 存在 SO(3) 安装轴系旋转 {item['label']} 且叠加常值航向零偏 Δyaw={dy0_r_deg:+.1f}°"
                "（常见于异源编码器标量 + 独立上电 AHRS 四元数）"
            ),
            "fix_hint": (
                f"先对 0xB1.q[4] 应用 SO(3) 相似变换 {item['label']} -> {item['q_expr']}，"
                f"并统一标量 yaw 与四元数的上电航向零点（当前差 {dy0_r_deg:+.1f}°）"
            ),
            "mean_deg": mean_d,
            "max_deg": max_d,
            "r0_deg": r0_d,
            "priority": item["priority"],
            "R_cmp": R_aligned,
            "alt_label": f"{item['label']}+Δyaw={dy0_r_deg:+.1f}°",
            "dy0_deg": dy0_r_deg,
            "q_fix_expr": item["q_expr"],
        })
    hit_e = _select_unique_equiv_class(scored_e)
    if hit_e is not None:
        hit_e.pop("R_cmp", None)
        return hit_e

    return None


def analyze_imu_quat(state: dict[str, np.ndarray]) -> dict[str, Any]:
    yaw = np.asarray(state.get("yaw", []), dtype=float)
    pitch = np.asarray(state.get("pitch", []), dtype=float)
    qw = np.asarray(state.get("qw", []), dtype=float)
    qx = np.asarray(state.get("qx", []), dtype=float)
    qy = np.asarray(state.get("qy", []), dtype=float)
    qz = np.asarray(state.get("qz", []), dtype=float)
    if len(yaw) == 0 or len(qw) != len(yaw):
        return {
            "card": "IMU-Q",
            "status": "N/A",
            "summary": "缺少 /gimbal/state 四元数数据",
            "details": [],
            "metrics": {},
        }

    qnorm = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    pose_finite = np.isfinite(yaw) & np.isfinite(pitch)
    valid = pose_finite & np.isfinite(qnorm) & (qnorm > 0.5)
    n_pose_finite = int(np.sum(pose_finite))
    n_valid = int(np.sum(valid))
    if n_valid < 20:
        if n_pose_finite >= 20:
            qnorm_fin = qnorm[pose_finite & np.isfinite(qnorm)]
            qnorm_med = float(np.median(qnorm_fin)) if len(qnorm_fin) > 0 else float("nan")
            fix_hint = "检查 0xB1.q[4] 是否正确填充并归一化为单位四元数 (||q||=1, [w,x,y,z])"
            return {
                "card": "IMU-Q",
                "status": "FAIL",
                "summary": f"0xB1 四元数全零或模长严重异常 (median ||q||={qnorm_med:.3f}, 有效 {n_valid}/{n_pose_finite})",
                "details": [
                    f"标量姿态有效样本 n={n_pose_finite}，但满足 ||q||>0.5 的四元数仅 {n_valid} 帧",
                    f"改法建议: {fix_hint}",
                ],
                "metrics": {
                    "n_valid": n_valid,
                    "n_dual": 0,
                    "reversed_order": False,
                    "qnorm_median": qnorm_med,
                    "diagnosis": "zero_or_bad_norm",
                    "diagnosis_tag": "IMU全零",
                    "fix_hint": fix_hint,
                },
            }
        return {
            "card": "IMU-Q",
            "status": "INCONCLUSIVE",
            "summary": f"有效四元数样本不足 (n={n_valid})",
            "details": [],
            "metrics": {"n_valid": n_valid, "n_dual": 0},
        }

    yv, pv = yaw[valid], pitch[valid]
    sep_deg = quat_order_separation_deg(yv, pv)
    dual_mask = (sep_deg >= 5.0) & (np.abs(np.degrees(yv)) >= 25.0) & (np.abs(np.degrees(pv)) >= 7.0)
    n_dual = int(np.sum(dual_mask))
    max_sep = float(np.max(sep_deg)) if len(sep_deg) > 0 else 0.0
    max_y_deg = float(np.max(np.abs(np.degrees(yv))))
    max_p_deg = float(np.max(np.abs(np.degrees(pv))))

    if n_dual < 20:
        return {
            "card": "IMU-Q",
            "status": "INCONCLUSIVE",
            "summary": (
                f"双轴有效样本不足 (n={n_dual}<20, max|yaw|={max_y_deg:.1f}°, "
                f"max|pitch|={max_p_deg:.1f}°, max_sep={max_sep:.1f}°)，严禁判 PASS"
            ),
            "details": [
                "门禁要求: quat_order_separation_deg >= 5.0° 且 |yaw| >= 25° 且 |pitch| >= 7° 至少 20 帧",
                "建议: 跑 15 秒 `run_sentry_bench_suite.sh imu_quat` 专验 0xB1 四元数乘法顺序",
            ],
            "metrics": {
                "n_dual": n_dual,
                "max_sep_deg": max_sep,
                "max_abs_yaw_deg": max_y_deg,
                "max_abs_pitch_deg": max_p_deg,
                "reversed_order": False,
            },
        }

    ym = yv[dual_mask]
    pm = pv[dual_mask]
    qwm = qw[valid][dual_mask]
    qxm = qx[valid][dual_mask]
    qym = qy[valid][dual_mask]
    qzm = qz[valid][dual_mask]
    qnorm_dual = qnorm[valid][dual_mask]
    qnorm_med = float(np.median(qnorm_dual))
    qnorm_dev = float(np.median(np.abs(qnorm_dual - 1.0)))

    R_meas = quat_to_rotmat(qwm, qxm, qym, qzm)
    R_zyx = rotmat_zyx(ym, pm)
    R_rev0 = rotmat_rev_yz(ym, pm)

    e_zyx = rotmat_angle_diff_deg(R_meas, R_zyx)
    e_rev = rotmat_angle_diff_deg(R_meas, R_rev0)
    e_zyx_mean = float(np.mean(e_zyx))
    e_zyx_max = float(np.max(e_zyx))
    e_rev_mean = float(np.mean(e_rev))
    e_rev_max = float(np.max(e_rev))

    # 对标准 ZYX 与反序 Ry·Rz 对称估计并剥离静态 roll，防止「反序 + 静态底座倾角」误降级为 WARN
    _, _, r_q = rotmat_to_zyx_eulers(R_meas)
    r0_rad = float(np.median(r_q))
    r0_deg = math.degrees(r0_rad)
    R_zyx_deroll = rotmat_zyx(ym, pm, r0_rad)
    e_deroll = rotmat_angle_diff_deg(R_meas, R_zyx_deroll)
    e_deroll_mean = float(np.mean(e_deroll))
    e_deroll_max = float(np.max(e_deroll))

    M = np.einsum("nji,njk->nik", R_rev0, R_meas)
    r0_rev = float(np.median(np.arctan2(M[:, 2, 1], M[:, 2, 2])))
    r0_rev_deg = math.degrees(r0_rev)
    e_rev_deroll = rotmat_angle_diff_deg(R_meas, rotmat_rev_yz(ym, pm, r0_rev))
    e_rev_deroll_mean = float(np.mean(e_rev_deroll))
    e_rev_deroll_max = float(np.max(e_rev_deroll))

    reversed_order = (
        (e_rev_mean < 1.5 and e_zyx_mean > 2.5 * e_rev_mean and e_zyx_mean >= 2.0)
        or (
            e_rev_deroll_mean < 1.2
            and e_deroll_mean > 2.5 * e_rev_deroll_mean
            and e_zyx_mean >= 2.0
            and e_deroll_mean >= 1.2
        )
    )
    details = [
        f"双轴样本 n={n_dual} (max_sep={float(np.max(sep_deg[dual_mask])):.1f}°, max|yaw|={max_y_deg:.1f}°, max|pitch|={max_p_deg:.1f}°)",
        f"vs 标准 ZYX (Rz·Ry): 均值 {e_zyx_mean:.2f}°, 最大 {e_zyx_max:.2f}° | vs 反序 (Ry·Rz): 均值 {e_rev_mean:.2f}°, 最大 {e_rev_max:.2f}°",
        (
            f"扣静 roll 后残差: ZYX (roll={r0_deg:+.2f}°) 均值 {e_deroll_mean:.2f}°/最大 {e_deroll_max:.2f}° | "
            f"Ry·Rz (roll={r0_rev_deg:+.2f}°) 均值 {e_rev_deroll_mean:.2f}°/最大 {e_rev_deroll_max:.2f}°"
        ),
    ]

    diagnosis = "ok"
    diagnosis_tag = ""
    fix_hint = ""
    axis_coupling = _compute_quat_axis_coupling(R_meas, ym, pm)
    coupling_line = _format_axis_coupling(axis_coupling)
    if reversed_order:
        status = "FAIL"
        diagnosis = "reversed_order"
        diagnosis_tag = f"IMU反序(max {e_zyx_max:.1f}°)"
        fix_hint = "将 0xB1.q[4] 四元数乘法顺序由 q_pitch*q_yaw 改为 q_yaw*q_pitch（或直接上发解算器原生世界系四元数）"
        summary = (
            f"确认 0xB1 四元数乘法反序 (Ry·Rz): ZYX 均值 {e_zyx_mean:.2f}° (最大 {e_zyx_max:.2f}°) "
            f"vs Ry·Rz 均值 {e_rev_mean:.2f}° (扣静roll {e_rev_deroll_mean:.2f}°)"
        )
        if coupling_line:
            details.append(coupling_line)
        details.append("结论: 电控 0xB1.q[4] 四元数乘法顺序反序 (Ry·Rz)，严禁进入手眼标定！")
        details.append(f"改法建议: {fix_hint}")
    elif e_deroll_max >= 3.5 or e_deroll_mean >= 2.0 or abs(r0_deg) > 5.0:
        status = "FAIL"
        if coupling_line:
            details.append(coupling_line)
        if abs(r0_deg) > 5.0 and not (e_deroll_max >= 3.5 or e_deroll_mean >= 2.0):
            diagnosis = "large_static_roll"
            diagnosis_tag = f"IMU静倾过大({r0_deg:+.1f}°)"
            fix_hint = "核查 IMU 芯片在云台上的物理安装方向与电控内部坐标系映射"
            summary = f"静态 roll 偏角过大 ({r0_deg:+.2f}°, |roll|>5.0°)，严禁降级为 WARN，请核查 IMU 安装与坐标系"
            details.append(f"改法建议: {fix_hint}")
        else:
            fp = _diagnose_quat_mismatch(ym, pm, qwm, qxm, qym, qzm, R_meas)
            if fp is not None:
                diagnosis = fp["code"]
                diagnosis_tag = fp["tag"]
                fix_hint = fp["fix_hint"]
                summary = (
                    f"{fp['desc']}（按该假设还原后均值 {fp['mean_deg']:.2f}°/最大 {fp['max_deg']:.2f}° vs 原始 ZYX {e_zyx_mean:.2f}°）"
                )
                details.append(f"自动数学反演确诊 [{fp['code']}]: {fp['desc']}")
                if fp.get("equiv_notes"):
                    details.append(f"平地 roll≈0 同等价类候选: {', '.join(fp['equiv_notes'])}")
                details.append(f"改法建议: {fix_hint}")
            else:
                diagnosis = "unknown_mismatch"
                diagnosis_tag = f"IMU失配(max {e_deroll_max:.1f}°)"
                fix_hint = "结合上方轴耦合斜率表与 sentry_bench_diag.xml Tab 3 对比 quat_zyx_yaw/pitch 与标量曲线，排查采样不同步或非线性映射"
                summary = f"四元数与标量姿态严重失配 (扣静 roll {r0_deg:+.2f}° 后 ZYX 均值 {e_deroll_mean:.2f}°, 最大 {e_deroll_max:.2f}°)"
                details.append(f"排查建议: {fix_hint}")
    elif qnorm_dev > 0.20:
        status = "FAIL"
        diagnosis = "unnormalized_quat"
        diagnosis_tag = f"IMU模长{qnorm_med:.2f}"
        fix_hint = "发送 0xB1.q[4] 前归一化为单位四元数 (||q||=1.0)"
        summary = f"0xB1 四元数严重未归一化 (median ||q||={qnorm_med:.3f}，归一化后 ZYX 均值 {e_zyx_mean:.2f}°)"
        details.append(f"改法建议: {fix_hint}")
    elif qnorm_dev > 0.05:
        status = "WARN"
        diagnosis = "unnormalized_quat"
        diagnosis_tag = f"IMU模长{qnorm_med:.2f}"
        fix_hint = "发送 0xB1.q[4] 前归一化为单位四元数 (||q||=1.0)"
        summary = f"0xB1 四元数未归一化 (median ||q||={qnorm_med:.3f}，方向与标准 ZYX 一致)"
        details.append(f"改法建议: {fix_hint}")
    elif e_zyx_mean >= 1.0 or e_zyx_max >= 2.0:
        status = "WARN"
        diagnosis = "static_base_tilt"
        diagnosis_tag = f"IMU静倾角({r0_deg:+.1f}°)"
        summary = f"疑似静态底座/安装倾角 (roll≈{r0_deg:+.2f}°, ZYX {e_zyx_mean:.2f}° -> 扣 roll 后 {e_deroll_mean:.2f}°)，非四元数反序"
    else:
        status = "PASS"
        summary = f"标准 ZYX 一致 (均值 {e_zyx_mean:.2f}°, 最大 {e_zyx_max:.2f}°, n={n_dual})"

    return {
        "card": "IMU-Q",
        "status": status,
        "summary": summary,
        "details": details,
        "metrics": {
            "n_dual": n_dual,
            "e_zyx_mean_deg": e_zyx_mean,
            "e_zyx_max_deg": e_zyx_max,
            "e_rev_mean_deg": e_rev_mean,
            "e_rev_max_deg": e_rev_max,
            "static_roll_deg": r0_deg,
            "r0_rev_deg": r0_rev_deg,
            "e_zyx_deroll_mean_deg": e_deroll_mean,
            "e_zyx_deroll_max_deg": e_deroll_max,
            "e_rev_deroll_mean_deg": e_rev_deroll_mean,
            "e_rev_deroll_max_deg": e_rev_deroll_max,
            "qnorm_median": qnorm_med,
            "reversed_order": reversed_order,
            "diagnosis": diagnosis,
            "diagnosis_tag": diagnosis_tag,
            "fix_hint": fix_hint,
            "axis_coupling": axis_coupling,
        },
    }


# ---------------------------------------------------------------------------
# 卡片 3: [PITCH]
# ---------------------------------------------------------------------------


def _multi_harmonic_sine_fit(t: np.ndarray, y: np.ndarray, omega: float, n_harm: int = 5) -> dict[str, Any]:
    """多谐波最小二乘拟合 k=1..n_harm，含有限值过滤、周期数/Nyquist/条件数护栏。"""
    ta = np.asarray(t, dtype=float)
    ya = np.asarray(y, dtype=float)
    ok = np.isfinite(ta) & np.isfinite(ya)
    ta = ta[ok]
    ya = ya[ok]
    if len(ta) < 20 or not (math.isfinite(omega) and omega > 0.0):
        raise ValueError("多谐波正弦拟合样本不足或角频率非法")
    span = float(ta[-1] - ta[0])
    freq_hz = omega / (2.0 * math.pi)
    cycles = span * freq_hz
    if cycles < 1.2:
        raise ValueError(f"正弦拟合周期数不足 ({cycles:.2f} < 1.2)")
    dts = np.diff(ta)
    pos_dts = dts[dts > 1e-6]
    if len(pos_dts) == 0:
        raise ValueError("时间序列步长无效")
    fs = 1.0 / float(np.median(pos_dts))
    if freq_hz >= 0.45 * fs:
        raise ValueError(f"基频 {freq_hz:.2f} Hz 超过 Nyquist 护栏 0.45*fs ({0.45 * fs:.2f} Hz)")
    eff_harm = max(1, min(int(n_harm), int(math.floor((0.45 * fs) / freq_hz))))

    cols = [np.ones_like(ta)]
    for k in range(1, eff_harm + 1):
        cols.append(np.sin(k * omega * ta))
        cols.append(np.cos(k * omega * ta))
    X = np.column_stack(cols)
    cond = float(np.linalg.cond(X))
    if not math.isfinite(cond) or cond >= 1e3:
        raise ValueError(f"谐波回归矩阵病态 (cond={cond:.1e} >= 1e3)")
    coef, _, _, _ = np.linalg.lstsq(X, ya, rcond=None)
    # 单独计算 k=1 基频 R²
    X1 = X[:, :3]
    c1, _, _, _ = np.linalg.lstsq(X1, ya, rcond=None)
    pred1 = X1 @ c1
    tss = float(np.sum((ya - np.mean(ya)) ** 2))
    r2_fund = 1.0 - float(np.sum((ya - pred1) ** 2)) / tss if tss > 1e-12 else 0.0

    amps: list[float] = []
    phases: list[float] = []
    for k in range(1, eff_harm + 1):
        a_s = float(coef[2 * k - 1])
        b_c = float(coef[2 * k])
        amps.append(math.hypot(a_s, b_c))
        phases.append(math.atan2(b_c, a_s))
    a1 = max(amps[0], 1e-12)
    harm_sq = sum(a * a for a in amps[1:])
    thd_pct = math.sqrt(harm_sq) / a1 * 100.0
    h3_pct = (amps[2] / a1 * 100.0) if len(amps) >= 3 else 0.0
    return {
        "dc": float(coef[0]),
        "amp1": amps[0],
        "phase1": phases[0],
        "amps": amps,
        "r2_fund": r2_fund,
        "thd_pct": thd_pct,
        "h3_pct": h3_pct,
    }


def _analyze_micro_steps(
    st_t: np.ndarray,
    ct: np.ndarray,
    c_ctrl: np.ndarray,
    cmd_ang: np.ndarray,
    fb_ang: np.ndarray,
    ctrl_st: np.ndarray,
    *,
    wrap: bool = False,
) -> Optional[dict[str, Any]]:
    """公共微阶跃响应与死区评估（同时服务 Yaw / Pitch 的 micro_step 工况）。

    识别条件（与大阶跃 step / 换板 spin 严格正交）：
      - 存在 >= 4 次前后驻留 >= 0.35s（指令波动 <= 0.15°）且跳变 |Δcmd| >= 0.18° 的阶梯事件；
      - 其中至少 3 次属于小步跳变 (0.18° <= |Δcmd| <= 2.2°)，且最大单次跳变 <= 5.0°、全包指令跨度 <= 6.5°。
    """
    if len(st_t) < 40 or len(ct) < 40 or int(np.sum(ctrl_st)) < 40:
        return None
    c_ang = np.asarray(cmd_ang, dtype=float)
    f_ang = np.asarray(fb_ang, dtype=float)
    fin_c = c_ctrl & np.isfinite(ct) & np.isfinite(c_ang)
    if int(np.sum(fin_c)) < 30:
        return None
    c_unw = np.unwrap(c_ang[fin_c]) if wrap else c_ang[fin_c]
    total_cmd_span_deg = float(np.degrees(np.ptp(c_unw)))
    if total_cmd_span_deg < 0.5 or total_cmd_span_deg > 6.5:
        return None

    # 扫描所有合法平顶阶梯跳变
    raw_events: list[dict[str, Any]] = []
    i = 1
    while i < len(ct):
        if c_ctrl[i] and c_ctrl[i - 1] and np.isfinite(c_ang[i]) and np.isfinite(c_ang[i - 1]):
            d_rad = wrap_pi(float(c_ang[i] - c_ang[i - 1])) if wrap else float(c_ang[i] - c_ang[i - 1])
            d_deg = math.degrees(d_rad)
            if abs(d_deg) >= 0.18:
                t_e = float(ct[i])
                val_pre = float(c_ang[i - 1])
                val_post = float(c_ang[i])
                # 校验前驻留 >= 0.35s 稳定
                pre_m = (ct >= t_e - 0.38) & (ct < t_e) & c_ctrl & np.isfinite(c_ang)
                if int(np.sum(pre_m)) >= 5:
                    pre_diff = _wrap_arr(c_ang[pre_m] - val_pre) if wrap else (c_ang[pre_m] - val_pre)
                    pre_ok = float(np.max(np.abs(np.degrees(pre_diff)))) <= 0.15
                else:
                    pre_ok = False
                # 找到后驻留结束点
                j = i
                while j < len(ct) and c_ctrl[j] and np.isfinite(c_ang[j]):
                    cur_d = wrap_pi(float(c_ang[j] - val_post)) if wrap else float(c_ang[j] - val_post)
                    if abs(math.degrees(cur_d)) > 0.15:
                        break
                    j += 1
                t_post_end = float(ct[j - 1]) if j > i else t_e
                if pre_ok and (t_post_end - t_e) >= 0.35:
                    raw_events.append({
                        "t_edge": t_e,
                        "t_pre_start": max(float(ct[0]), t_e - 0.35),
                        "t_post_end": t_post_end,
                        "cmd_pre": val_pre,
                        "cmd_post": val_post,
                        "cmd_delta_deg": d_deg,
                    })
                    i = max(i + 1, j)
                    continue
        i += 1

    if len(raw_events) < 4:
        return None
    max_step_deg = max(abs(ev["cmd_delta_deg"]) for ev in raw_events)
    n_small = sum(1 for ev in raw_events if 0.18 <= abs(ev["cmd_delta_deg"]) <= 2.2)
    if max_step_deg > 5.0 or n_small < 3:
        return None

    # 逐档计算驻留平台中位响应：仅对有限值子切片 unwrap，防单帧 NaN 经 cumsum 毒化整段或抛 RuntimeWarning
    def _unwrap_finite(arr: np.ndarray) -> np.ndarray:
        if not wrap:
            return arr
        out = np.full_like(arr, np.nan, dtype=float)
        fin = np.isfinite(arr)
        if np.any(fin):
            out[fin] = np.unwrap(arr[fin])
        return out

    steps_out: list[dict[str, float]] = []
    cmd_plateaus: list[float] = []
    fb_plateaus: list[float] = []
    c_unw_all = _unwrap_finite(c_ang)
    f_unw_all = _unwrap_finite(f_ang)
    t0_st = float(st_t[0])

    for ev in raw_events:
        t_e = ev["t_edge"]
        t_pe = ev["t_post_end"]
        pre_st = (st_t >= t_e - 0.35) & (st_t < t_e - 0.02) & ctrl_st & np.isfinite(f_unw_all)
        post_start = t_e + min(0.40, 0.45 * (t_pe - t_e))
        post_st = (st_t >= post_start) & (st_t <= t_pe - 0.02) & ctrl_st & np.isfinite(f_unw_all)
        pre_cm = (ct >= t_e - 0.35) & (ct < t_e) & c_ctrl & np.isfinite(c_unw_all)
        post_cm = (ct >= t_e) & (ct <= t_pe) & c_ctrl & np.isfinite(c_unw_all)
        if int(np.sum(pre_st)) < 8 or int(np.sum(post_st)) < 8 or int(np.sum(pre_cm)) < 2 or int(np.sum(post_cm)) < 2:
            continue
        cmd_pre_u = float(np.median(c_unw_all[pre_cm]))
        cmd_post_u = float(np.median(c_unw_all[post_cm]))
        fb_pre = float(np.median(f_unw_all[pre_st]))
        fb_post = float(np.median(f_unw_all[post_st]))
        fb_delta_deg = math.degrees(fb_post - fb_pre)
        cmd_delta_deg = math.degrees(cmd_post_u - cmd_pre_u)
        ratio = fb_delta_deg / cmd_delta_deg if abs(cmd_delta_deg) > 1e-6 else 0.0
        tail_err_rad = wrap_pi(fb_post - ev["cmd_post"]) if wrap else (fb_post - ev["cmd_post"])
        steps_out.append({
            "t_rel": t_e - t0_st,
            "cmd_delta_deg": cmd_delta_deg,
            "fb_delta_deg": fb_delta_deg,
            "ratio": ratio,
            "tail_err_deg": math.degrees(tail_err_rad),
        })
        cmd_plateaus.extend([cmd_pre_u, cmd_post_u])
        fb_plateaus.extend([fb_pre, fb_post])

    if len(steps_out) < 3:
        return None

    cmd_span_deg = float(np.degrees(np.ptp(cmd_plateaus)))
    fb_span_deg = float(np.degrees(np.ptp(fb_plateaus)))
    span_ratio = fb_span_deg / max(cmd_span_deg, 1e-6)
    ge05 = [s for s in steps_out if abs(s["cmd_delta_deg"]) >= 0.5]
    med_ratio = float(np.median([s["ratio"] for s in ge05])) if ge05 else float(np.median([s["ratio"] for s in steps_out]))
    pass_rate = (
        sum(1 for s in ge05 if s["ratio"] >= 0.65) / len(ge05)
        if ge05 else sum(1 for s in steps_out if s["ratio"] >= 0.65) / len(steps_out)
    )
    dead_steps = [abs(s["cmd_delta_deg"]) for s in steps_out if s["ratio"] < 0.40]
    max_dead_step_deg = max(dead_steps) if dead_steps else 0.0

    if span_ratio < 0.60 or med_ratio < 0.55:
        status = "FAIL"
    elif span_ratio < 0.80 or med_ratio < 0.75:
        status = "WARN"
    else:
        status = "PASS"

    return {
        "status": status,
        "n_steps": len(steps_out),
        "cmd_span_deg": cmd_span_deg,
        "fb_span_deg": fb_span_deg,
        "span_ratio": span_ratio,
        "med_ratio": med_ratio,
        "pass_rate": pass_rate,
        "max_dead_step_deg": max_dead_step_deg,
        "steps": steps_out,
    }


def analyze_pitch(state: dict[str, np.ndarray], cmd: dict[str, np.ndarray]) -> dict[str, Any]:
    st_t = np.asarray(state.get("t", []), dtype=float)
    ct = np.asarray(cmd.get("t", []), dtype=float)
    if len(st_t) < 20 or len(ct) < 20:
        return {
            "card": "PITCH",
            "status": "SKIP",
            "summary": "缺少有效 /gimbal/cmd 或 /gimbal/state",
            "details": [],
            "metrics": {},
        }

    zoh = _align_cmd_zoh(st_t, cmd)
    ctrl = zoh["control"]
    if int(np.sum(ctrl)) < 20:
        return {
            "card": "PITCH",
            "status": "SKIP",
            "summary": f"control=True 样本不足 (n={int(np.sum(ctrl))})",
            "details": [],
            "metrics": {},
        }

    fb_p = np.asarray(state["pitch"], dtype=float)
    fb_pv = np.asarray(state["pitch_vel"], dtype=float)
    fb_y = np.asarray(state["yaw"], dtype=float)
    fb_yv = np.asarray(state["yaw_vel"], dtype=float)
    cmd_p = zoh["pitch"]

    dt_st = float(np.median(np.diff(st_t)[np.diff(st_t) > 0])) if len(st_t) > 1 else 0.004
    statuses: list[str] = []
    details: list[str] = []
    metrics: dict[str, Any] = {}

    # ① 分连续恒定段最坏静差
    ct_pos = np.diff(ct)
    cmd_dp_dt = np.zeros(len(ct), dtype=float)
    if len(ct) > 1:
        ok_c = ct_pos > 1e-6
        dcp = np.diff(np.asarray(cmd["pitch"], dtype=float))
        raw_rate = np.zeros(len(ct) - 1, dtype=float)
        raw_rate[ok_c] = np.abs(np.degrees(dcp[ok_c]) / ct_pos[ok_c])
        cmd_dp_dt[1:] = raw_rate
        cmd_dp_dt[:-1] = np.maximum(cmd_dp_dt[:-1], raw_rate)
    cmd_flat_zoh = cmd_dp_dt[zoh["idx"]] < 0.5
    yv_sm = np.abs(np.degrees(_boxcar(fb_yv, max(3, int(round(0.02 / max(dt_st, 0.001)))))))
    static_mask = ctrl & cmd_flat_zoh & (yv_sm < 3.0)
    static_segs: list[dict[str, float]] = []
    for s, e in _contiguous_runs(static_mask):
        dur = float(st_t[e - 1] - st_t[s])
        if dur < 1.5:
            continue
        t_trim = st_t[s] + 0.8
        m_tail = (st_t[s:e] >= t_trim)
        if int(np.sum(m_tail)) < 20:
            continue
        err_deg = np.degrees(fb_p[s:e][m_tail] - cmd_p[s:e][m_tail])
        med_err = float(np.median(err_deg))
        target_deg = float(np.median(np.degrees(cmd_p[s:e][m_tail])))
        static_segs.append({
            "t0": float(st_t[s] - st_t[0]),
            "t1": float(st_t[e - 1] - st_t[0]),
            "target_deg": target_deg,
            "med_err_deg": med_err,
        })
    if static_segs:
        worst_seg = max(static_segs, key=lambda d: abs(d["med_err_deg"]))
        worst_abs = abs(worst_seg["med_err_deg"])
        st_s = "PASS" if worst_abs < 0.35 else ("WARN" if worst_abs < 0.60 else "FAIL")
        statuses.append(st_s)
        seg_txt = ", ".join(f"{sg['target_deg']:+.1f}°段:{sg['med_err_deg']:+.2f}°" for sg in static_segs)
        details.append(f"静态分平台静差 ({st_s}): 最坏 {worst_seg['med_err_deg']:+.2f}° (@{worst_seg['target_deg']:+.1f}°) | 各段 [{seg_txt}]")
        metrics["static_segs"] = static_segs
        metrics["worst_static_err_deg"] = worst_seg["med_err_deg"]

    # ② 阶跃响应与中途黏滑卡停
    c_ctrl = np.asarray(cmd["control"], dtype=bool)
    c_p_deg = np.degrees(np.asarray(cmd["pitch"], dtype=float))
    step_events: list[dict[str, Any]] = []
    i = 1
    while i < len(ct):
        if c_ctrl[i] and c_ctrl[i - 1]:
            delta = float(c_p_deg[i] - c_p_deg[i - 1])
            if abs(delta) >= 2.0:
                t_edge = float(ct[i])
                p_before = float(c_p_deg[i - 1])
                p_after = float(c_p_deg[i])
                # 校验前驻留 >= 0.3 s
                pre_m = (ct >= t_edge - 0.35) & (ct < t_edge) & c_ctrl
                pre_ok = int(np.sum(pre_m)) >= 5 and float(np.max(np.abs(c_p_deg[pre_m] - p_before))) <= 0.35
                # 找到后驻留结束点
                j = i
                while j < len(ct) and c_ctrl[j] and abs(c_p_deg[j] - p_after) <= 0.35:
                    j += 1
                t_post_end = float(ct[j - 1]) if j > i else t_edge
                if pre_ok and (t_post_end - t_edge) >= 0.30:
                    w_m = (st_t >= t_edge) & (st_t <= t_post_end)
                    pre_st = (st_t >= t_edge - 0.12) & (st_t < t_edge)
                    if int(np.sum(w_m)) >= 20:
                        wt = st_t[w_m] - t_edge
                        wp = np.degrees(fb_p[w_m])
                        wpv = fb_pv[w_m]
                        fb0 = float(np.median(np.degrees(fb_p[pre_st]))) if int(np.sum(pre_st)) >= 3 else float(wp[0])
                        sgn = 1.0 if delta > 0 else -1.0
                        actual_travel = sgn * (p_after - fb0)
                        if actual_travel >= 0.5:
                            disp = sgn * (wp - fb0)
                            rem_to_tgt = sgn * (p_after - wp)
                            # 起动死区
                            dead_thr = max(0.15, 0.05 * actual_travel)
                            idx_start = np.where(disp >= dead_thr)[0]
                            deadtime_ms = float(wt[idx_start[0]] * 1e3) if len(idx_start) > 0 else math.inf
                            # t90 按实际待行进距离 actual_travel 评估，避免起始静差误报 t90=inf 或漏报未达目标
                            idx_90 = np.where(disp >= 0.90 * actual_travel)[0]
                            t90_s = float(wt[idx_90[0]]) if len(idx_90) > 0 else math.inf
                            # 超调
                            over = float(np.max(sgn * (wp - p_after)))
                            overshoot_pct = max(0.0, over / actual_travel * 100.0)
                            # 中途黏滑卡停: 行程 10%~85%, t > 30ms, 剩余误差 > max(0.5°, 15% actual_travel), 连续 >= 40ms |pv|<0.03
                            frac = disp / actual_travel
                            mid_m = (
                                (wt > 0.030)
                                & (frac >= 0.10)
                                & (frac <= 0.85)
                                & (rem_to_tgt > max(0.5, 0.15 * actual_travel))
                            )
                            stall_m = mid_m & (np.abs(wpv) < 0.03)
                            max_stall_ms = 0.0
                            total_stall_ms = 0.0
                            for rs, re_ in _contiguous_runs(stall_m):
                                dur_ms = float((wt[re_ - 1] - wt[rs]) * 1e3)
                                if dur_ms >= 40.0:
                                    max_stall_ms = max(max_stall_ms, dur_ms)
                                    total_stall_ms += dur_ms
                            step_events.append({
                                "t_edge": t_edge - float(st_t[0]),
                                "step_deg": delta,
                                "actual_travel_deg": actual_travel,
                                "deadtime_ms": deadtime_ms,
                                "t90_s": t90_s,
                                "overshoot_pct": overshoot_pct,
                                "max_stall_ms": max_stall_ms,
                                "total_stall_ms": total_stall_ms,
                            })
                    i = max(i + 1, j)
                    continue
        i += 1

    if step_events:
        worst_t90 = max(ev["t90_s"] for ev in step_events)
        worst_stall = max(ev["max_stall_ms"] for ev in step_events)
        worst_dead = max(ev["deadtime_ms"] for ev in step_events)
        worst_os = max(ev["overshoot_pct"] for ev in step_events)
        st_step = "PASS"
        if not math.isfinite(worst_t90) or worst_t90 >= 0.80 or worst_stall >= 40.0:
            st_step = "FAIL"
        elif worst_t90 >= 0.35 or worst_os >= 20.0:
            st_step = "WARN"
        statuses.append(st_step)
        t90_str = f"{worst_t90:.2f} s" if math.isfinite(worst_t90) else "未达90% (inf)"
        dead_str = f"{worst_dead:.0f} ms" if math.isfinite(worst_dead) else "inf"
        details.append(
            f"阶跃响应 ({st_step}, n={len(step_events)}): 最差 t90={t90_str}, 起动死区={dead_str}, "
            f"超调={worst_os:.1f}%, 中途最长黏滑卡停={worst_stall:.0f} ms"
        )
        if st_step in ("FAIL", "WARN"):
            ev_rows = sorted(
                step_events,
                key=lambda e: (999.0 if not math.isfinite(e["t90_s"]) else e["t90_s"]) + e["max_stall_ms"] * 0.01,
                reverse=True,
            )[:4]
            row_parts = []
            for e in ev_rows:
                t90_e = "inf" if not math.isfinite(e["t90_s"]) else f"{e['t90_s']:.2f}s"
                row_parts.append(f"t={e['t_edge']:.1f}s Δ{e['step_deg']:+.1f}°(t90={t90_e},卡停{e['max_stall_ms']:.0f}ms)")
            details.append("  阶跃明细(最差): " + " ; ".join(row_parts))
        metrics["step_events"] = step_events
        metrics["worst_t90_s"] = worst_t90
        metrics["worst_stall_ms"] = worst_stall

    # ②-b 微阶跃响应与死区评估（与大阶跃正交）
    p_micro = _analyze_micro_steps(st_t, ct, c_ctrl, np.asarray(cmd["pitch"], dtype=float), fb_p, ctrl, wrap=False)
    if p_micro is not None:
        st_pm = p_micro["status"]
        statuses.append(st_pm)
        dead_note = f", <= {p_micro['max_dead_step_deg']:.1f}° 档位不响应" if p_micro["max_dead_step_deg"] > 0.0 else ""
        details.append(
            f"微阶跃响应 ({st_pm}, n={p_micro['n_steps']}): 总跨度 {p_micro['fb_span_deg']:.2f}°/{p_micro['cmd_span_deg']:.2f}° "
            f"({p_micro['span_ratio']:.2f}x), 中位档位响应比 {p_micro['med_ratio']:.2f}x, 达标率 {p_micro['pass_rate']*100:.0f}%{dead_note}"
        )
        if st_pm in ("FAIL", "WARN"):
            ev_s = " | ".join(
                f"Δ{s['cmd_delta_deg']:+.1f}°→{s['fb_delta_deg']:+.2f}°({s['ratio']*100:.0f}%)"
                for s in p_micro["steps"][:6]
            )
            details.append(f"  微阶跃逐档: {ev_s}")
        metrics["micro_step"] = p_micro

    # ③ 正弦质量（连续 control==True 线性插值消 ZOH 偏置 + 多谐波 k=1..5 最小二乘）
    lin = _align_cmd_linear(st_t, cmd)
    lin_ctrl = lin["control"] & np.isfinite(lin["pitch"]) & np.isfinite(fb_p) & np.isfinite(fb_pv)
    ctrl_runs = _contiguous_runs(lin_ctrl)
    if ctrl_runs:
        rs, re_ = max(ctrl_runs, key=lambda pair: st_t[pair[1] - 1] - st_t[pair[0]])
        t_start = float(st_t[rs]) + 1.5
        t_end = float(st_t[re_ - 1]) - 0.6
        if t_end - t_start >= 2.0:
            sm = (st_t >= t_start) & (st_t <= t_end) & lin_ctrl
            if int(np.sum(sm)) >= 100 and float(np.degrees(np.ptp(lin["pitch"][sm]))) >= 2.0:
                ts = st_t[sm]
                # 保证严格递增
                keep = np.concatenate([[True], np.diff(ts) > 1e-6])
                ts = ts[keep]
                cps = lin["pitch"][sm][keep]
                fps = fb_p[sm][keep]
                fpvs = fb_pv[sm][keep]
                if len(ts) >= 80:
                    try:
                        t0 = ts - ts[0]
                        omega = _estimate_cmd_omega(t0, cps)
                        fit_c = _multi_harmonic_sine_fit(t0, cps, omega, n_harm=5)
                        if fit_c["r2_fund"] >= 0.995 and fit_c["thd_pct"] < 1.5 and math.degrees(fit_c["amp1"]) >= 1.0:
                            fit_f = _multi_harmonic_sine_fit(t0, fps, omega, n_harm=5)
                            phase_lag = wrap_pi(fit_c["phase1"] - fit_f["phase1"])
                            lag_ms = (phase_lag / omega) * 1e3
                            gain = fit_f["amp1"] / max(fit_c["amp1"], 1e-9)
                            dead_duty = float(np.mean(np.abs(fpvs) < 0.03) * 100.0)
                            # 门禁
                            s_lag = "PASS" if abs(lag_ms) < 80.0 else ("WARN" if abs(lag_ms) < 120.0 else "FAIL")
                            if 0.90 <= gain <= 1.10:
                                s_gain = "PASS"
                            elif 0.85 <= gain <= 1.15:
                                s_gain = "WARN"
                            else:
                                s_gain = "FAIL"
                            s_thd = "PASS" if fit_f["thd_pct"] < 3.0 else ("WARN" if fit_f["thd_pct"] < 5.0 else "FAIL")
                            st_sine = _worst_status([s_lag, s_gain, s_thd])
                            statuses.append(st_sine)
                            details.append(
                                f"正弦跟踪 ({st_sine}, f={omega/(2*math.pi):.2f} Hz): 滞后={lag_ms:+.1f} ms, "
                                f"增益={gain:.3f}x, R²(fb)={fit_f['r2_fund']:.4f}, "
                                f"THD={fit_f['thd_pct']:.1f}% (3次谐波 {fit_f['h3_pct']:.1f}%), 速度死区占比={dead_duty:.1f}%"
                            )
                            metrics["sine"] = {
                                "freq_hz": omega / (2.0 * math.pi),
                                "lag_ms": lag_ms,
                                "gain": gain,
                                "r2_fb": fit_f["r2_fund"],
                                "thd_pct": fit_f["thd_pct"],
                                "h3_pct": fit_f["h3_pct"],
                                "dead_duty_pct": dead_duty,
                                "status": st_sine,
                            }
                    except Exception:
                        pass

    # ④ Yaw→Pitch 耦合与底座静倾角分离（仅当 Yaw 行程 >= 50° 时才允许分离底座静倾角，防窄行程吞噬动态耦合）
    cpl_ok = ctrl & np.isfinite(cmd_p) & np.isfinite(fb_y) & np.isfinite(fb_p) & np.isfinite(fb_yv)
    if int(np.sum(cpl_ok)) >= 20:
        cp_span_deg = float(np.degrees(np.ptp(cmd_p[cpl_ok])))
        fy_u = np.unwrap(fb_y[cpl_ok])
        y_span_deg = float(np.degrees(np.ptp(fy_u)))
        yv_peak = float(np.max(np.abs(fb_yv[cpl_ok])))
    else:
        cp_span_deg = 999.0
        y_span_deg = 0.0
        yv_peak = 0.0
    if cp_span_deg < 0.5 and (y_span_deg >= 15.0 or (y_span_deg >= 3.0 and yv_peak >= 0.8)):
        ym = fb_y[cpl_ok]
        pm = fb_p[cpl_ok]
        raw_pp_deg = float(np.degrees(np.ptp(pm)))
        tilt_deg: Optional[float] = None
        dyn_pp_deg = raw_pp_deg
        if y_span_deg >= 50.0:
            X = np.column_stack([np.ones_like(ym), np.cos(ym), np.sin(ym)])
            coef, _, _, _ = np.linalg.lstsq(X, pm, rcond=None)
            pred = X @ coef
            tss = float(np.sum((pm - np.mean(pm)) ** 2))
            r2_tilt = 1.0 - float(np.sum((pm - pred) ** 2)) / tss if tss > 1e-12 else 0.0
            cand_tilt = math.degrees(math.hypot(float(coef[1]), float(coef[2])))
            if r2_tilt >= 0.35 and cand_tilt <= 10.0:
                tilt_deg = cand_tilt
                dyn_pp_deg = float(np.degrees(np.ptp(pm - pred)))
        st_cpl = "PASS" if dyn_pp_deg < 0.5 else ("WARN" if dyn_pp_deg < 1.0 else "FAIL")
        statuses.append(st_cpl)
        if tilt_deg is not None:
            details.append(
                f"Yaw→Pitch 耦合 ({st_cpl}): 原始峰峰值={raw_pp_deg:.2f}°, "
                f"分离底座静倾角 α̂={tilt_deg:.2f}°, 动态残差峰峰值={dyn_pp_deg:.2f}° (Yaw 行程 {y_span_deg:.1f}°)"
            )
        else:
            details.append(
                f"Yaw→Pitch 动态耦合 ({st_cpl}): Pitch 峰峰值={dyn_pp_deg:.2f}° "
                f"(Yaw 行程 {y_span_deg:.1f}°, |yv|_max={yv_peak:.2f} rad/s)"
            )
        metrics["coupling"] = {
            "raw_pp_deg": raw_pp_deg,
            "static_tilt_deg": tilt_deg,
            "dyn_pp_deg": dyn_pp_deg,
            "yaw_span_deg": y_span_deg,
            "status": st_cpl,
        }

    if not statuses:
        return {
            "card": "PITCH",
            "status": "N/A",
            "summary": "无 Pitch 静态平台/阶跃/正弦或耦合有效段",
            "details": details,
            "metrics": metrics,
        }

    final_status = _worst_status(statuses)
    # 摘要取最严重项
    summary_parts: list[str] = []
    if "worst_static_err_deg" in metrics:
        summary_parts.append(f"最坏静差 {metrics['worst_static_err_deg']:+.2f}°")
    if "worst_t90_s" in metrics:
        t90s = f"{metrics['worst_t90_s']:.2f}s" if math.isfinite(metrics["worst_t90_s"]) else "未达90%"
        summary_parts.append(f"t90={t90s}, 卡停={metrics['worst_stall_ms']:.0f}ms")
    if "micro_step" in metrics:
        ms = metrics["micro_step"]
        summary_parts.append(f"微步 {ms['fb_span_deg']:.2f}°/{ms['cmd_span_deg']:.2f}°({ms['span_ratio']:.2f}x)")
    if "sine" in metrics:
        sn = metrics["sine"]
        summary_parts.append(f"正弦滞后 {sn['lag_ms']:.0f}ms, 增益 {sn['gain']:.2f}x, THD {sn['thd_pct']:.1f}%")
    if "coupling" in metrics:
        cp = metrics["coupling"]
        t_txt = f", 底座静倾角 {cp['static_tilt_deg']:.2f}°" if cp["static_tilt_deg"] is not None else ""
        summary_parts.append(f"耦合动态残差 {cp['dyn_pp_deg']:.2f}°{t_txt}")

    return {
        "card": "PITCH",
        "status": final_status,
        "summary": " | ".join(summary_parts),
        "details": details,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# 卡片 4: [YAW]
# ---------------------------------------------------------------------------


def _detect_yaw_edges(cmd: dict[str, np.ndarray], min_step_deg: float = 4.0, debounce_s: float = 0.12) -> list[dict[str, float]]:
    ct = np.asarray(cmd["t"], dtype=float)
    cy = np.asarray(cmd["yaw"], dtype=float)
    cc = np.asarray(cmd["control"], dtype=bool)
    edges: list[dict[str, float]] = []
    last_t = -1e9
    for i in range(1, len(ct)):
        if not (cc[i] and cc[i - 1]):
            continue
        dy = wrap_pi(float(cy[i] - cy[i - 1]))
        if abs(math.degrees(dy)) >= min_step_deg and (ct[i] - last_t) >= debounce_s:
            edges.append({
                "t": float(ct[i]),
                "cmd_before": float(cy[i - 1]),
                "cmd_after": float(cy[i]),
                "step_rad": dy,
                "step_deg": math.degrees(dy),
            })
            last_t = float(ct[i])
    return edges


def analyze_yaw(state: dict[str, np.ndarray], cmd: dict[str, np.ndarray]) -> dict[str, Any]:
    st_t = np.asarray(state.get("t", []), dtype=float)
    ct = np.asarray(cmd.get("t", []), dtype=float)
    if len(st_t) < 20 or len(ct) < 20:
        return {
            "card": "YAW",
            "status": "SKIP",
            "summary": "缺少有效 /gimbal/cmd 或 /gimbal/state",
            "details": [],
            "metrics": {},
        }

    zoh = _align_cmd_zoh(st_t, cmd)
    ctrl = zoh["control"]
    if int(np.sum(ctrl)) < 20:
        return {
            "card": "YAW",
            "status": "SKIP",
            "summary": f"control=True 样本不足 (n={int(np.sum(ctrl))})",
            "details": [],
            "metrics": {},
        }

    fb_y = np.asarray(state["yaw"], dtype=float)
    fb_yv = np.asarray(state["yaw_vel"], dtype=float)
    cmd_y = zoh["yaw"]
    a_yaw = _compute_250hz_acc(st_t, fb_yv)
    # 原始 250 Hz 有限差分（配合 >=8 ms 连续段与速度跌落/回升验证，避免 3 点中值削平 2 帧宽 M 形峰）
    a_yaw_raw = np.zeros(len(st_t), dtype=float)
    if len(st_t) >= 2:
        _dt = np.diff(st_t)
        _dv = np.diff(fb_yv)
        _ok = (_dt >= 0.002) & (_dt <= 0.012) & np.isfinite(_dv)
        a_yaw_raw[1:] = np.where(_ok, _dv / np.where(_ok, _dt, 1.0), 0.0)
    dt_st_med = float(np.median(np.diff(st_t)[np.diff(st_t) > 0])) if len(st_t) > 1 else 0.004

    statuses: list[str] = []
    details: list[str] = []
    metrics: dict[str, Any] = {}

    # ① 250 Hz 方向投影中途反刹 M 形双峰
    edges = _detect_yaw_edges(cmd, min_step_deg=4.0, debounce_s=0.12)
    m_peak_hits = 0
    m_peak_total = 0
    worst_rev_acc = 0.0
    for idx_e, ev in enumerate(edges):
        t_edge = ev["t"]
        t_next = edges[idx_e + 1]["t"] if (idx_e + 1 < len(edges)) else (t_edge + 0.8)
        t_end = min(t_next - 0.01, t_edge + 0.8)
        wm = (st_t >= t_edge) & (st_t <= t_end) & ctrl
        if int(np.sum(wm)) < 20:
            continue
        m_peak_total += 1
        wt = st_t[wm]
        s = 1.0 if ev["step_rad"] > 0.0 else -1.0
        v_par = s * fb_yv[wm]
        a_par_raw = s * a_yaw_raw[wm]
        a_par_med = s * a_yaw[wm]
        e_rem_deg = np.degrees(s * _wrap_arr(cmd_y[wm] - fb_y[wm]))
        step_abs_deg = abs(ev["step_deg"])
        mid_thr = max(1.5, 0.20 * step_abs_deg)
        mid_m = (e_rem_deg > mid_thr) & (v_par > 0.3)

        # 寻找中途窗口内持续 >= 8 ms 的强反向制动（连续 >=2 帧，均值/峰值满足反刹阈值）
        hit = False
        rev_mask = mid_m & ((a_par_med < -75.0) | (a_par_raw < -75.0))
        for rs, re_ in _contiguous_runs(rev_mask):
            n_run = re_ - rs
            # 离散区间实际占据时长 = (wt[re_-1] - wt[rs]) + 1 个采样周期
            dur_s = (float(wt[re_ - 1] - wt[rs]) + dt_st_med) if n_run >= 1 else 0.0
            if n_run < 2 or dur_s < 0.0075 or rs < 2:
                continue
            a1 = float(np.max(a_par_raw[:rs]))
            v1 = float(np.max(v_par[:rs]))
            rev_peak = float(np.min(a_par_raw[rs:re_]))
            rev_mean = float(np.mean(a_par_raw[rs:re_]))
            if a1 < 20.0 or v1 < 0.6 or rev_peak > -80.0 or rev_mean > -75.0 or abs(rev_peak) < 0.25 * a1:
                continue
            # 速度谷值紧随反刹段结束（最多向后看 2 帧 / 8 ms，不跨越后续二次加速段！）
            post_end = min(len(wt), re_ + 2)
            v_slice = v_par[rs:post_end]
            if len(v_slice) == 0:
                continue
            i_vmin = rs + int(np.argmin(v_slice))
            v_min = float(v_par[i_vmin])
            if not (v_min <= 0.80 * v1 and (v1 - v_min) >= 0.4):
                continue
            # 中途二次正向加速与速度回升（要求仍在中途 e_rem > max(0.8°, 10%|step|) 内，且至少 2 帧正向加速）
            after_m = (np.arange(len(wt)) > i_vmin) & (e_rem_deg > max(0.8, 0.10 * step_abs_deg))
            if not np.any(after_m):
                continue
            a2_slice = a_par_raw[after_m]
            v2_slice = v_par[after_m]
            a2 = float(np.max(a2_slice))
            v2 = float(np.max(v2_slice))
            n_pos_a2 = int(np.sum(a2_slice > 20.0))
            if n_pos_a2 >= 2 and a2 >= max(60.0, 0.20 * a1) and (v2 - v_min) >= max(0.3, 0.15 * v1):
                hit = True
                worst_rev_acc = min(worst_rev_acc, rev_peak)
                break
        if hit:
            m_peak_hits += 1

    if m_peak_total > 0:
        ratio = m_peak_hits / m_peak_total
        st_m = "PASS" if m_peak_hits == 0 else ("WARN" if ratio < 0.20 else "FAIL")
        statuses.append(st_m)
        details.append(
            f"250Hz 中途反刹 M 形双峰 ({st_m}): {m_peak_hits}/{m_peak_total} 次 ({ratio*100:.0f}%)"
            + (f", 最深反刹 {worst_rev_acc:.0f} rad/s²" if m_peak_hits > 0 else "")
        )
        metrics["m_peak"] = {
            "hits": m_peak_hits,
            "total": m_peak_total,
            "ratio": ratio,
            "worst_rev_acc": worst_rev_acc,
            "status": st_m,
        }

    # ② 匀速突冲（直接从 unwrap(cmd_yaw) 微分识别恒速段，兼容 ff0）
    c_ctrl = np.asarray(cmd["control"], dtype=bool)
    raw_cy = np.asarray(cmd["yaw"], dtype=float)
    fin_c = np.isfinite(ct) & np.isfinite(raw_cy)
    if int(np.sum(fin_c)) >= 30:
        ct_f = ct[fin_c]
        cy_f = np.unwrap(raw_cy[fin_c])
        cc_f = c_ctrl[fin_c]
        keep_c = np.concatenate([[True], np.diff(ct_f) > 1e-6])
        ct_u = ct_f[keep_c]
        cy_u2 = cy_f[keep_c]
        cc_u = cc_f[keep_c]
        dt_c = float(np.median(np.diff(ct_u))) if len(ct_u) > 1 else 0.01
        k_cv = max(3, int(round(0.05 / max(dt_c, 0.002))))
        v_cmd = _boxcar(np.gradient(_boxcar(cy_u2, k_cv), ct_u), k_cv)
        cruise_strokes: list[dict[str, float]] = []
        for sign_dir in (1.0, -1.0):
            dir_m = cc_u & ((sign_dir * np.degrees(v_cmd)) >= 15.0)
            for rs, re_ in _contiguous_runs(dir_m):
                dur = float(ct_u[re_ - 1] - ct_u[rs])
                if dur < 1.0:
                    continue
                t_lo = float(ct_u[rs]) + 0.25
                t_hi = float(ct_u[re_ - 1]) - 0.25
                if t_hi - t_lo < 0.4:
                    continue
                cm_in = (ct_u >= t_lo) & (ct_u <= t_hi)
                if int(np.sum(cm_in)) < 10:
                    continue
                v_nom = float(np.median(v_cmd[cm_in]))
                # 严格恒速门禁（排除 0.25 Hz wrap_pi 等低频正弦波峰）：P90-P10 <= 5% 且 std/|v_nom| <= 3%
                v_rel_spread = float((np.percentile(v_cmd[cm_in], 90) - np.percentile(v_cmd[cm_in], 10)) / max(abs(v_nom), 1e-6))
                v_rel_std = float(np.std(v_cmd[cm_in])) / max(abs(v_nom), 1e-6)
                if v_rel_spread > 0.05 or v_rel_std > 0.03:
                    continue
                sm = (st_t >= t_lo) & (st_t <= t_hi) & ctrl
                if int(np.sum(sm)) < 40:
                    continue
                vt = st_t[sm]
                vv = _boxcar(fb_yv[sm], 3)
                ripple_pct = float((np.percentile(vv, 95) - np.percentile(vv, 5)) / max(abs(v_nom), 1e-6) * 100.0)
                dev = vv - v_nom
                thr = max(0.12, 0.15 * abs(v_nom))
                surges = 0
                last_surge_t = -1e9
                for k in range(2, len(dev) - 2):
                    is_pk = (dev[k] > thr and dev[k] >= dev[k - 1] and dev[k] >= dev[k + 1])
                    is_vl = (dev[k] < -thr and dev[k] <= dev[k - 1] and dev[k] <= dev[k + 1])
                    if not (is_pk or is_vl):
                        continue
                    if vt[k] - last_surge_t < 0.08:
                        continue
                    lo_i = max(0, k - 25)
                    hi_i = min(len(dev), k + 26)
                    prom = (float(dev[k] - np.min(dev[lo_i:hi_i])) if is_pk else float(np.max(dev[lo_i:hi_i]) - dev[k]))
                    if prom > 0.15:
                        surges += 1
                        last_surge_t = float(vt[k])
                # 匀速段等效滞后 (cmd - fb) / v_nom 与跟踪 RMS（用线性插值对齐消 ZOH 偏置）
                cy_at_vt = np.interp(vt, ct_u, cy_u2)
                fy_seg_u = np.unwrap(fb_y[sm])
                fy_seg_u = fy_seg_u - round(float(np.median(fy_seg_u - cy_at_vt)) / (2.0 * math.pi)) * (2.0 * math.pi)
                err_seg = cy_at_vt - fy_seg_u
                stroke_lag_ms = float(np.median(err_seg / v_nom) * 1e3) if abs(v_nom) > 1e-3 else 0.0
                stroke_rms_deg = float(np.sqrt(np.mean(np.degrees(err_seg) ** 2)))
                cruise_strokes.append({
                    "v_nom_deg_s": math.degrees(v_nom),
                    "dur_s": t_hi - t_lo,
                    "ripple_pct": ripple_pct,
                    "surges": surges,
                    "lag_ms": stroke_lag_ms,
                    "rms_err_deg": stroke_rms_deg,
                })

        if cruise_strokes:
            avg_surges = float(np.mean([cs["surges"] for cs in cruise_strokes]))
            max_surges = max(cs["surges"] for cs in cruise_strokes)
            max_ripple = max(cs["ripple_pct"] for cs in cruise_strokes)
            med_lag_ms = float(np.median([cs["lag_ms"] for cs in cruise_strokes]))
            max_rms_deg = max(cs["rms_err_deg"] for cs in cruise_strokes)
            if max_surges >= 5 or max_ripple >= 25.0 or abs(med_lag_ms) >= 110.0:
                st_cr = "FAIL"
            elif avg_surges < 2.0 and max_ripple < 12.0 and abs(med_lag_ms) < 80.0:
                st_cr = "PASS"
            else:
                st_cr = "WARN"
            statuses.append(st_cr)
            details.append(
                f"匀速跟踪品质 ({st_cr}, {len(cruise_strokes)} 段): 等效滞后 {med_lag_ms:+.1f} ms, "
                f"RMS {max_rms_deg:.2f}°, 速度纹波最大 {max_ripple:.1f}%, "
                f"突冲均值 {avg_surges:.1f} 次/行程 (最大 {max_surges} 次)"
            )
            metrics["cruise"] = {
                "n_strokes": len(cruise_strokes),
                "avg_surges": avg_surges,
                "max_surges": max_surges,
                "max_ripple_pct": max_ripple,
                "lag_ms": med_lag_ms,
                "rms_err_deg": max_rms_deg,
                "status": st_cr,
            }

    # ③ 稳态滞回半宽 + 二次外推 + 固定误差边界回踢
    # 提取所有恒定 cmd_yaw 稳态平台（支持 step / micro_step / static_hold）
    all_step_edges = _detect_yaw_edges(cmd, min_step_deg=0.2, debounce_s=0.2)
    pos_errs: list[float] = []
    neg_errs: list[float] = []
    pushout_hits = 0
    pushout_total = 0
    kick_errs_abs: list[float] = []
    kick_times: list[float] = []

    for idx_e, ev in enumerate(all_step_edges):
        t_e = ev["t"]
        t_next = all_step_edges[idx_e + 1]["t"] if (idx_e + 1 < len(all_step_edges)) else float(ct[-1])
        hold_dur = t_next - t_e
        if hold_dur < 0.8:
            continue
        # 确认该段 cmd_yaw 基本恒定
        cm = (ct >= t_e + 0.05) & (ct <= t_next - 0.05) & c_ctrl & np.isfinite(raw_cy)
        if int(np.sum(cm)) < 5 or float(np.degrees(np.ptp(np.unwrap(raw_cy[cm])))) > 0.25:
            continue
        # 尾部稳态误差（滞回）
        tail_m = (st_t >= t_e + max(0.6, 0.4 * hold_dur)) & (st_t <= t_next - 0.05) & ctrl
        if int(np.sum(tail_m)) >= 20:
            err_tail = float(np.median(np.degrees(_wrap_arr(cmd_y[tail_m] - fb_y[tail_m]))))
            if ev["step_deg"] > 0:
                pos_errs.append(err_tail)
            else:
                neg_errs.append(err_tail)

        # 大阶跃二次外推检验
        if abs(ev["step_deg"]) >= 4.0 and hold_dur >= 1.0:
            pushout_total += 1
            wm = (st_t >= t_e + 0.10) & (st_t <= t_next - 0.05) & ctrl
            if int(np.sum(wm)) >= 40:
                wt = st_t[wm]
                werr = np.abs(np.degrees(_wrap_arr(cmd_y[wm] - fb_y[wm])))
                wv = np.abs(fb_yv[wm])
                settled = (werr < 0.20) & (wv < 0.08)
                for rs, re_ in _contiguous_runs(settled):
                    if float(wt[re_ - 1] - wt[rs]) >= 0.080:
                        if re_ < len(werr) and float(np.max(werr[re_:])) >= 0.35:
                            pushout_hits += 1
                        break

        # 固定误差边界回踢（阶跃稳态段）
        steady_m = (st_t >= t_e + 0.50) & (st_t <= t_next - 0.05) & ctrl
        if int(np.sum(steady_m)) >= 40:
            st_sub = st_t[steady_m]
            err_sub = np.degrees(_wrap_arr(cmd_y[steady_m] - fb_y[steady_m]))
            acc_sub = a_yaw[steady_m]
            # 回踢方向与误差同号（err = cmd - fb，a_yaw > 0 向 cmd 推回）
            kick_m = (np.abs(acc_sub) > 6.0) & (acc_sub * err_sub > 0.0) & (np.abs(err_sub) >= 0.20)
            last_kt = -1e9
            for rs, re_ in _contiguous_runs(kick_m):
                k_pk = rs + int(np.argmax(np.abs(acc_sub[rs:re_])))
                kt = float(st_sub[k_pk])
                if kt - last_kt >= 0.04:
                    kick_times.append(kt)
                    kick_errs_abs.append(abs(float(err_sub[k_pk])))
                    last_kt = kt

    if pos_errs and neg_errs:
        e_plus = float(np.median(pos_errs))
        e_minus = float(np.median(neg_errs))
        hyst_deg = 0.5 * abs(e_plus - e_minus)
        st_h = "PASS" if hyst_deg < 0.20 else ("WARN" if hyst_deg < 0.35 else "FAIL")
        statuses.append(st_h)
        details.append(
            f"正反稳态滞回半宽 ({st_h}): h={hyst_deg:.2f}° (正向稳态 {e_plus:+.2f}°, 负向稳态 {e_minus:+.2f}°)"
        )
        metrics["hysteresis_deg"] = hyst_deg

    if pushout_total > 0 and pushout_hits > 0:
        st_po = "FAIL" if (pushout_hits >= 2 or pushout_hits / pushout_total >= 0.5) else "WARN"
        statuses.append(st_po)
        details.append(f"稳态二次外推 ({st_po}): {pushout_hits}/{pushout_total} 次阶跃稳停后在恒定指令下主动漂离 >=0.35°")
        metrics["pushout"] = {"hits": pushout_hits, "total": pushout_total, "status": st_po}

    if len(kick_times) >= 3:
        dts_k = np.diff(np.asarray(kick_times))
        in_band = dts_k[(dts_k >= 0.04) & (dts_k <= 0.333)]
        med_bound = float(np.median(kick_errs_abs))
        iqr_bound = float(np.percentile(kick_errs_abs, 75) - np.percentile(kick_errs_abs, 25))
        if len(in_band) >= 2 and med_bound >= 0.25 and iqr_bound <= 0.35:
            kick_hz = 1.0 / float(np.median(in_band))
            st_kb = "FAIL" if med_bound >= 0.35 else "WARN"
            statuses.append(st_kb)
            details.append(
                f"固定误差边界回踢 ({st_kb}): 边界 ≈ ±{med_bound:.2f}° (IQR={iqr_bound:.2f}°), "
                f"频率 ≈ {kick_hz:.1f} Hz (检出 {len(kick_times)} 次脉冲)"
            )
            metrics["kickback"] = {
                "boundary_deg": med_bound,
                "freq_hz": kick_hz,
                "count": len(kick_times),
                "status": st_kb,
            }

    # ④ 跨 ±π 边界验证
    wrap_ok = ctrl & np.isfinite(cmd_y) & np.isfinite(fb_y)
    cy_ctrl = cmd_y[wrap_ok]
    fy_ctrl = fb_y[wrap_ok]
    if len(cy_ctrl) >= 20:
        raw_d = np.abs(np.diff(cy_ctrl))
        wrap_d = np.abs(_wrap_arr(np.diff(cy_ctrl)))
        cross_idx = np.where((raw_d > math.pi) & (wrap_d < 0.5))[0]
        if len(cross_idx) > 0:
            cu = np.unwrap(cy_ctrl)
            fu = np.unwrap(fy_ctrl)
            turns = round(float(np.median(fu - cu)) / (2.0 * math.pi))
            fu = fu - turns * 2.0 * math.pi
            max_wrap_err = float(np.max(np.abs(np.degrees(fu - cu))))
            st_w = "FAIL" if max_wrap_err > 45.0 else "PASS"
            statuses.append(st_w)
            details.append(f"跨 ±π 最短弧验证 ({st_w}): 穿越 {len(cross_idx)} 次, 解包最大偏差 {max_wrap_err:.1f}°")
            metrics["wrap"] = {"crossings": int(len(cross_idx)), "max_err_deg": max_wrap_err, "status": st_w}

    # ⑤ 一阶大阶跃响应（严格前/后平顶隔离 spin，抓低带宽/限速/单边过冲卡滞；放行健康欠阻尼）
    c_y_arr = np.asarray(cmd["yaw"], dtype=float)
    y_step_events: list[dict[str, Any]] = []
    t0_st = float(st_t[0])
    i_s = 1
    while i_s < len(ct):
        if c_ctrl[i_s] and c_ctrl[i_s - 1] and np.isfinite(c_y_arr[i_s]) and np.isfinite(c_y_arr[i_s - 1]):
            delta_rad = wrap_pi(float(c_y_arr[i_s] - c_y_arr[i_s - 1]))
            delta_deg = math.degrees(delta_rad)
            if abs(delta_deg) >= 4.0:
                t_e = float(ct[i_s])
                y_pre = float(c_y_arr[i_s - 1])
                y_post = float(c_y_arr[i_s])
                # 跳变前 >= 0.35 s 指令平顶（波动 <= 0.35°），彻底隔离 spin 换板斜坡
                pre_m = (ct >= t_e - 0.38) & (ct < t_e) & c_ctrl & np.isfinite(c_y_arr)
                pre_ok = (
                    int(np.sum(pre_m)) >= 5
                    and float(np.max(np.abs(np.degrees(_wrap_arr(c_y_arr[pre_m] - y_pre))))) <= 0.35
                )
                j_s = i_s
                while j_s < len(ct) and c_ctrl[j_s] and np.isfinite(c_y_arr[j_s]):
                    if abs(math.degrees(wrap_pi(float(c_y_arr[j_s] - y_post)))) > 0.35:
                        break
                    j_s += 1
                t_post_end = float(ct[j_s - 1]) if j_s > i_s else t_e
                if pre_ok and (t_post_end - t_e) >= 0.50:
                    w_m = (st_t >= t_e) & (st_t <= t_post_end) & ctrl & np.isfinite(fb_y)
                    pre_st = (st_t >= t_e - 0.12) & (st_t < t_e) & ctrl & np.isfinite(fb_y)
                    if int(np.sum(w_m)) >= 25:
                        wt = st_t[w_m] - t_e
                        wy_u = np.unwrap(fb_y[w_m])
                        wyv = fb_yv[w_m]
                        if int(np.sum(pre_st)) >= 3:
                            # 以 y_pre 为圆周参考锚定中位数，防止 ±π 交界处抖动把中位数拉塌到 0 rad
                            fb0 = wrap_pi(y_pre + float(np.median(_wrap_arr(fb_y[pre_st] - y_pre))))
                        else:
                            fb0 = float(wy_u[0])
                        # 将 wy_u 锚定到 fb0 所在圆周，并算出 y_post 相对 fb0 的最短弧
                        wy_u = wy_u - round((float(wy_u[0]) - fb0) / (2.0 * math.pi)) * (2.0 * math.pi)
                        travel_signed_deg = math.degrees(wrap_pi(y_post - fb0))
                        sgn = 1.0 if delta_deg > 0 else -1.0
                        actual_travel = sgn * travel_signed_deg
                        if actual_travel >= 2.0:
                            disp = sgn * np.degrees(wy_u - fb0)
                            dead_thr = max(0.20, 0.05 * actual_travel)
                            idx_st = np.where(disp >= dead_thr)[0]
                            deadtime_ms = float(wt[idx_st[0]] * 1e3) if len(idx_st) > 0 else math.inf
                            idx_90 = np.where(disp >= 0.90 * actual_travel)[0]
                            t90_s = float(wt[idx_90[0]]) if len(idx_90) > 0 else math.inf
                            peak_vel = float(np.max(np.abs(wyv)))
                            overshoot_deg = max(0.0, float(np.max(disp)) - actual_travel)
                            overshoot_pct = overshoot_deg / actual_travel * 100.0
                            tail_start = max(0.50, 0.45 * (t_post_end - t_e))
                            tail_m = wt >= tail_start
                            if int(np.sum(tail_m)) >= 10:
                                tail_err_deg = float(np.median(np.degrees(_wrap_arr(wy_u[tail_m] - y_post))))
                            else:
                                tail_err_deg = float(math.degrees(wrap_pi(float(wy_u[-1]) - y_post)))
                            # 过冲不回拉卡滞：沿运动方向超过目标 >=0.60° 且尾部稳态仍卡在同侧 >=0.60°
                            stuck_overshoot = (overshoot_deg >= 0.60) and ((sgn * tail_err_deg) >= 0.60)
                            y_step_events.append({
                                "t_edge": t_e - t0_st,
                                "cmd_pre_deg": math.degrees(y_pre),
                                "cmd_post_deg": math.degrees(y_post),
                                "step_deg": delta_deg,
                                "actual_travel_deg": actual_travel,
                                "deadtime_ms": deadtime_ms,
                                "t90_s": t90_s,
                                "peak_vel_rads": peak_vel,
                                "overshoot_deg": overshoot_deg,
                                "overshoot_pct": overshoot_pct,
                                "tail_err_deg": tail_err_deg,
                                "stuck_overshoot": stuck_overshoot,
                            })
                    i_s = max(i_s + 1, j_s)
                    continue
        i_s += 1

    if y_step_events:
        worst_t90 = max(ev["t90_s"] for ev in y_step_events)
        min_peak_vel = min(ev["peak_vel_rads"] for ev in y_step_events)
        max_peak_vel = max(ev["peak_vel_rads"] for ev in y_step_events)
        worst_tail_ev = max(y_step_events, key=lambda e: abs(e["tail_err_deg"]))
        worst_tail_abs = abs(worst_tail_ev["tail_err_deg"])
        worst_os_pct = max(ev["overshoot_pct"] for ev in y_step_events)
        stuck_hits = sum(1 for ev in y_step_events if ev["stuck_overshoot"])
        large_steps = [ev for ev in y_step_events if ev["actual_travel_deg"] >= 10.0]
        large_min_vmax = min((ev["peak_vel_rads"] for ev in large_steps), default=max_peak_vel)

        pos_tails = [ev["tail_err_deg"] for ev in y_step_events if ev["step_deg"] > 0]
        neg_tails = [ev["tail_err_deg"] for ev in y_step_events if ev["step_deg"] < 0]
        pos_med_err = float(np.median(pos_tails)) if pos_tails else None
        neg_med_err = float(np.median(neg_tails)) if neg_tails else None

        st_ystep = "PASS"
        if (
            (not math.isfinite(worst_t90))
            or worst_t90 >= 0.45
            or worst_tail_abs >= 0.70
            or stuck_hits > 0
            or worst_os_pct >= 40.0
            or (large_steps and large_min_vmax < 2.0)
        ):
            st_ystep = "FAIL"
        elif (
            worst_t90 >= 0.25
            or worst_tail_abs >= 0.35
            or worst_os_pct >= 25.0
            or (large_steps and large_min_vmax < 3.0)
        ):
            st_ystep = "WARN"
        statuses.append(st_ystep)
        t90_txt = f"{worst_t90:.2f}s" if math.isfinite(worst_t90) else "未达90%(inf)"
        stuck_txt = f", 过冲卡滞 {stuck_hits}/{len(y_step_events)} 次" if stuck_hits > 0 else ""
        dir_txt = ""
        if pos_med_err is not None and neg_med_err is not None:
            dir_txt = f" (正跳残差 {pos_med_err:+.2f}° / 负跳 {neg_med_err:+.2f}°)"
        details.append(
            f"一阶阶跃响应 ({st_ystep}, n={len(y_step_events)}): 最差 t90={t90_txt}, "
            f"峰值速度 {min_peak_vel:.2f}~{max_peak_vel:.2f} rad/s, 最大超调 {worst_os_pct:.1f}%, "
            f"最坏稳态残差 {worst_tail_ev['tail_err_deg']:+.2f}°{dir_txt}{stuck_txt}"
        )
        if st_ystep in ("FAIL", "WARN"):
            bad_rows = sorted(
                y_step_events,
                key=lambda e: (1 if e["stuck_overshoot"] else 0, abs(e["tail_err_deg"]), 99.0 if not math.isfinite(e["t90_s"]) else e["t90_s"]),
                reverse=True,
            )[:5]
            for ev in bad_rows:
                t90_e = "inf" if not math.isfinite(ev["t90_s"]) else f"{ev['t90_s']:.2f}s"
                tag_s = " [过冲不回拉]" if ev["stuck_overshoot"] else ""
                details.append(
                    f"  事件 t={ev['t_edge']:5.1f}s: cmd {ev['cmd_pre_deg']:+6.1f}°→{ev['cmd_post_deg']:+6.1f}° "
                    f"(Δ{ev['step_deg']:+5.1f}°) | 终位残差 {ev['tail_err_deg']:+5.2f}° | t90={t90_e} | vmax={ev['peak_vel_rads']:.2f} rad/s{tag_s}"
                )
        metrics["step"] = {
            "n_events": len(y_step_events),
            "worst_t90_s": worst_t90,
            "min_peak_vel_rads": min_peak_vel,
            "max_peak_vel_rads": max_peak_vel,
            "worst_tail_err_deg": worst_tail_ev["tail_err_deg"],
            "worst_tail_err_abs_deg": worst_tail_abs,
            "worst_overshoot_pct": worst_os_pct,
            "stuck_overshoot_hits": stuck_hits,
            "pos_med_err_deg": pos_med_err,
            "neg_med_err_deg": neg_med_err,
            "events": y_step_events,
            "status": st_ystep,
        }

    # ⑥ 微阶跃响应与死区评估（抓 4.0° 指令仅动 0.67° 等大死区问题）
    y_micro = _analyze_micro_steps(st_t, ct, c_ctrl, c_y_arr, fb_y, ctrl, wrap=True)
    if y_micro is not None:
        st_ym = y_micro["status"]
        statuses.append(st_ym)
        dead_note = f", <= {y_micro['max_dead_step_deg']:.1f}° 档位不响应" if y_micro["max_dead_step_deg"] > 0.0 else ""
        details.append(
            f"微阶跃死区 ({st_ym}, n={y_micro['n_steps']}): 总跨度 {y_micro['fb_span_deg']:.2f}°/{y_micro['cmd_span_deg']:.2f}° "
            f"({y_micro['span_ratio']:.2f}x), 中位档位响应比 {y_micro['med_ratio']:.2f}x, 达标率 {y_micro['pass_rate']*100:.0f}%{dead_note}"
        )
        if st_ym in ("FAIL", "WARN"):
            ev_s = " | ".join(
                f"Δ{s['cmd_delta_deg']:+.1f}°→{s['fb_delta_deg']:+.2f}°({s['ratio']*100:.0f}%)"
                for s in y_micro["steps"][:8]
            )
            details.append(f"  微阶跃逐档: {ev_s}")
        metrics["micro_step"] = y_micro

    # ⑦ 正弦一阶跟踪（解包裹 + 对齐圈数 + 多谐波拟合，抓 sine_yaw 滞后暴涨/幅值塌缩/失真）
    lin_y = _align_cmd_linear(st_t, cmd)
    lin_ctrl_y = lin_y["control"] & np.isfinite(lin_y["yaw"]) & np.isfinite(fb_y) & np.isfinite(fb_yv)
    y_runs = _contiguous_runs(lin_ctrl_y)
    if y_runs:
        rs_y, re_y = max(y_runs, key=lambda pair: st_t[pair[1] - 1] - st_t[pair[0]])
        t_sy0 = float(st_t[rs_y]) + 1.5
        t_sy1 = float(st_t[re_y - 1]) - 0.6
        if t_sy1 - t_sy0 >= 2.0:
            sm_y = (st_t >= t_sy0) & (st_t <= t_sy1) & lin_ctrl_y
            if int(np.sum(sm_y)) >= 100:
                ts_y = st_t[sm_y]
                keep_y = np.concatenate([[True], np.diff(ts_y) > 1e-6])
                ts_y = ts_y[keep_y]
                # 同步解包裹并消除 2π 整圈差，保证跨 ±π 正弦无跳变
                cys = np.unwrap(lin_y["yaw"][sm_y][keep_y])
                fys = np.unwrap(fb_y[sm_y][keep_y])
                fys = fys - round(float(np.median(fys - cys)) / (2.0 * math.pi)) * (2.0 * math.pi)
                fyvs = fb_yv[sm_y][keep_y]
                if len(ts_y) >= 80 and float(np.degrees(np.ptp(cys))) >= 2.0:
                    try:
                        t0_y = ts_y - ts_y[0]
                        omega_y = _estimate_cmd_omega(t0_y, cys)
                        fit_cy = _multi_harmonic_sine_fit(t0_y, cys, omega_y, n_harm=5)
                        if fit_cy["r2_fund"] >= 0.995 and fit_cy["thd_pct"] < 1.5 and math.degrees(fit_cy["amp1"]) >= 1.0:
                            fit_fy = _multi_harmonic_sine_fit(t0_y, fys, omega_y, n_harm=5)
                            phase_lag_y = wrap_pi(fit_cy["phase1"] - fit_fy["phase1"])
                            lag_ms_y = (phase_lag_y / omega_y) * 1e3
                            gain_y = fit_fy["amp1"] / max(fit_cy["amp1"], 1e-9)
                            rms_err_deg_y = float(np.sqrt(np.mean(np.degrees(fys - cys) ** 2)))
                            dead_duty_y = float(np.mean(np.abs(fyvs) < 0.03) * 100.0)
                            s_lag_y = "PASS" if abs(lag_ms_y) < 80.0 else ("WARN" if abs(lag_ms_y) < 110.0 else "FAIL")
                            if 0.90 <= gain_y <= 1.10:
                                s_gain_y = "PASS"
                            elif 0.82 <= gain_y <= 1.18:
                                s_gain_y = "WARN"
                            else:
                                s_gain_y = "FAIL"
                            s_thd_y = "PASS" if fit_fy["thd_pct"] < 3.0 else ("WARN" if fit_fy["thd_pct"] < 5.0 else "FAIL")
                            st_ysine = _worst_status([s_lag_y, s_gain_y, s_thd_y])
                            statuses.append(st_ysine)
                            details.append(
                                f"正弦跟踪 ({st_ysine}, f={omega_y/(2*math.pi):.2f} Hz): 滞后={lag_ms_y:+.1f} ms, "
                                f"增益={gain_y:.3f}x, RMS={rms_err_deg_y:.2f}°, R²(fb)={fit_fy['r2_fund']:.4f}, "
                                f"THD={fit_fy['thd_pct']:.1f}% (3次谐波 {fit_fy['h3_pct']:.1f}%), 速度死区={dead_duty_y:.1f}%"
                            )
                            metrics["sine"] = {
                                "freq_hz": omega_y / (2.0 * math.pi),
                                "lag_ms": lag_ms_y,
                                "gain": gain_y,
                                "rms_err_deg": rms_err_deg_y,
                                "r2_fb": fit_fy["r2_fund"],
                                "thd_pct": fit_fy["thd_pct"],
                                "h3_pct": fit_fy["h3_pct"],
                                "dead_duty_pct": dead_duty_y,
                                "status": st_ysine,
                            }
                    except Exception:
                        pass

    # ⑧ 高频换板/小陀螺追踪品质（抗毛刺 P95-P5 + 逐周期中位幅值比 + 互相关滞后，封死 0.22x 假 PASS）
    if len(edges) >= 3:
        edge_ts = np.array([ev["t"] for ev in edges], dtype=float)
        edge_dts = np.diff(edge_ts)
        med_edge_dt = float(np.median(edge_dts)) if len(edge_dts) > 0 else 99.0
        # 换板频率 >= ~1.25 Hz (周期 <= 0.80 s) 精确隔离 spin / move_spin
        if 0.08 <= med_edge_dt <= 0.80:
            t_sp0 = float(edge_ts[0])
            t_sp1 = min(float(st_t[-1]), float(edge_ts[-1]) + min(0.35, med_edge_dt))
            sp_m = (st_t >= t_sp0) & (st_t <= t_sp1) & ctrl & np.isfinite(cmd_y) & np.isfinite(fb_y)
            if int(np.sum(sp_m)) >= 60:
                sp_t = st_t[sp_m]
                sp_cy = np.unwrap(cmd_y[sp_m])
                sp_fy = np.unwrap(fb_y[sp_m])
                sp_fy = sp_fy - round(float(np.median(sp_fy - sp_cy)) / (2.0 * math.pi)) * (2.0 * math.pi)
                sp_fv = fb_yv[sp_m]
                # 若存在持续大平移趋势（如 move_spin 单向平移 >15°），各自剥离自身线性趋势以评估高频换板幅值，
                # 同时把低频平移斜率追踪比 trend_ratio 并入 eff_ratio，避免云台冻结/塌缩时把 -cmd_trend 当成假追踪
                sp_t0 = sp_t - float(sp_t[0])
                trend_slope, trend_ic = np.polyfit(sp_t0, sp_cy, 1)
                trend_span_deg = abs(math.degrees(float(trend_slope) * float(sp_t0[-1])))
                detrended = trend_span_deg >= 15.0
                trend_ratio: Optional[float] = None
                if detrended:
                    fb_slope, fb_ic = np.polyfit(sp_t0, sp_fy, 1)
                    sp_cy_eval = sp_cy - (trend_slope * sp_t0 + trend_ic)
                    sp_fy_eval = sp_fy - (fb_slope * sp_t0 + fb_ic)
                    trend_ratio = max(0.0, float(fb_slope) / float(trend_slope)) if abs(float(trend_slope)) > 1e-6 else 1.0
                else:
                    sp_cy_eval = sp_cy
                    sp_fy_eval = sp_fy

                # 抗单点毛刺总体幅值比 (P95 - P5)
                cmd_p95_p5_deg = float(np.degrees(np.percentile(sp_cy_eval, 95) - np.percentile(sp_cy_eval, 5)))
                fb_p95_p5_deg = float(np.degrees(np.percentile(sp_fy_eval, 95) - np.percentile(sp_fy_eval, 5)))
                p95_ratio = fb_p95_p5_deg / max(cmd_p95_p5_deg, 1e-6)
                fb_vmax_p99 = float(np.percentile(np.abs(sp_fv), 99))
                rms_sp_deg = float(np.sqrt(np.mean(np.degrees(sp_fy - sp_cy) ** 2)))

                # 按重叠切片局部去均值与局部范数归一化计算互相关滞后 ([-50ms, +250ms])
                t_u = np.arange(float(sp_t[0]), float(sp_t[-1]), 0.004)
                xcorr_lag_ms = 0.0
                xcorr_r = 0.0
                if len(t_u) >= 80:
                    cu_r = np.interp(t_u, sp_t, sp_cy_eval)
                    fu_r = np.interp(t_u, sp_t, sp_fy_eval)
                    best_r = -2.0
                    best_sh = 0
                    max_sh = min(62, len(t_u) // 3)
                    min_sh = -min(12, len(t_u) // 6)
                    for sh in range(min_sh, max_sh + 1):
                        if sh > 0:
                            c_seg, f_seg = cu_r[:-sh], fu_r[sh:]
                        elif sh < 0:
                            c_seg, f_seg = cu_r[-sh:], fu_r[:sh]
                        else:
                            c_seg, f_seg = cu_r, fu_r
                        cz = c_seg - float(np.mean(c_seg))
                        fz = f_seg - float(np.mean(f_seg))
                        den = math.sqrt(float(np.sum(cz * cz) * np.sum(fz * fz)))
                        if den <= 1e-12:
                            continue
                        r_val = float(np.sum(cz * fz)) / den
                        if r_val > best_r:
                            best_r = r_val
                            best_sh = sh
                    if best_r > -1.5:
                        xcorr_r = best_r
                        xcorr_lag_ms = best_sh * 4.0

                lag_s_align = max(0.0, min(0.18, xcorr_lag_ms * 1e-3))
                cyc_ratios: list[float] = []
                for k_e in range(len(edge_ts) - 1):
                    t_c0, t_c1 = float(edge_ts[k_e]), float(edge_ts[k_e + 1])
                    # 窗口前扩 30ms 包含换板跳变前锚点，避免漏掉跳变阶跃本身导致分母偏小
                    t_a0 = max(float(sp_t[0]), t_c0 - 0.03)
                    cm_k = (sp_t >= t_a0) & (sp_t < t_c1)
                    fm_k = (sp_t >= t_a0 + lag_s_align) & (sp_t < t_c1 + lag_s_align)
                    if int(np.sum(cm_k)) >= 10 and int(np.sum(fm_k)) >= 10:
                        c_ptp = float(np.ptp(sp_cy_eval[cm_k]))
                        f_ptp = float(np.ptp(sp_fy_eval[fm_k]))
                        if math.degrees(c_ptp) >= 2.0:
                            cyc_ratios.append(f_ptp / c_ptp)
                cyc_ratio_med = float(np.median(cyc_ratios)) if cyc_ratios else p95_ratio
                eff_ratio = min(p95_ratio, cyc_ratio_med)
                if trend_ratio is not None:
                    eff_ratio = min(eff_ratio, trend_ratio)

                switch_hz = 1.0 / med_edge_dt
                st_sp = "PASS"
                if eff_ratio < 0.65 or xcorr_r < 0.60 or xcorr_lag_ms > 120.0:
                    st_sp = "FAIL"
                elif eff_ratio < 0.80 or eff_ratio > 1.35 or cyc_ratio_med > 1.35 or xcorr_lag_ms > 80.0:
                    st_sp = "WARN"
                statuses.append(st_sp)
                dt_note = f"，去趋势/平移比{trend_ratio:.2f}x" if (detrended and trend_ratio is not None) else ""
                details.append(
                    f"高频换板追踪 ({st_sp}, {switch_hz:.2f} Hz, {len(edges)} 次换板{dt_note}): "
                    f"P95-P5 幅值 {fb_p95_p5_deg:.2f}°/{cmd_p95_p5_deg:.2f}° ({p95_ratio:.2f}x, 逐周期中位 {cyc_ratio_med:.2f}x), "
                    f"互相关滞后 {xcorr_lag_ms:+.0f} ms (r={xcorr_r:.2f}), RMS={rms_sp_deg:.2f}°, |yv|_P99={fb_vmax_p99:.2f} rad/s"
                )
                metrics["spin_track"] = {
                    "switch_hz": switch_hz,
                    "n_edges": len(edges),
                    "cmd_p95_p5_deg": cmd_p95_p5_deg,
                    "fb_p95_p5_deg": fb_p95_p5_deg,
                    "p95_ratio": p95_ratio,
                    "cycle_ratio_med": cyc_ratio_med,
                    "eff_ratio": eff_ratio,
                    "xcorr_lag_ms": xcorr_lag_ms,
                    "xcorr_r": xcorr_r,
                    "rms_err_deg": rms_sp_deg,
                    "fb_vmax_p99_rads": fb_vmax_p99,
                    "status": st_sp,
                }

    if not statuses:
        return {
            "card": "YAW",
            "status": "N/A",
            "summary": "无 Yaw 阶跃/微步/正弦/换板/匀速/跨π 有效激励",
            "details": details,
            "metrics": metrics,
        }

    final_status = _worst_status(statuses)
    parts: list[str] = []
    if "step" in metrics:
        st_m = metrics["step"]
        t90_p = f"{st_m['worst_t90_s']:.2f}s" if math.isfinite(st_m["worst_t90_s"]) else "inf"
        parts.append(f"阶跃t90={t90_p}/vmax={st_m['min_peak_vel_rads']:.2f}/残差{st_m['worst_tail_err_deg']:+.2f}°")
    if "micro_step" in metrics:
        ms = metrics["micro_step"]
        parts.append(f"微步 {ms['fb_span_deg']:.2f}°/{ms['cmd_span_deg']:.2f}°({ms['span_ratio']:.2f}x)")
    if "sine" in metrics:
        sn = metrics["sine"]
        parts.append(f"正弦 {sn['lag_ms']:+.0f}ms/{sn['gain']:.2f}x/THD{sn['thd_pct']:.1f}%")
    if "spin_track" in metrics:
        sp = metrics["spin_track"]
        parts.append(f"换板追踪 {sp['eff_ratio']:.2f}x/滞后{sp['xcorr_lag_ms']:+.0f}ms")
    if "m_peak" in metrics:
        mp = metrics["m_peak"]
        parts.append(f"反刹双峰 {mp['hits']}/{mp['total']} ({mp['ratio']*100:.0f}%)")
    if "cruise" in metrics:
        cr = metrics["cruise"]
        parts.append(f"匀速突冲 {cr['avg_surges']:.1f}次/纹波 {cr['max_ripple_pct']:.1f}%")
    if "hysteresis_deg" in metrics:
        parts.append(f"滞回 ±{metrics['hysteresis_deg']:.2f}°")
    if "pushout" in metrics:
        po = metrics["pushout"]
        parts.append(f"二次外推 {po['hits']}/{po['total']}")
    if "kickback" in metrics:
        kb = metrics["kickback"]
        parts.append(f"±{kb['boundary_deg']:.2f}°回踢@{kb['freq_hz']:.1f}Hz")
    if "wrap" in metrics:
        parts.append(f"跨±π {metrics['wrap']['status']}")

    return {
        "card": "YAW",
        "status": final_status,
        "summary": " | ".join(parts),
        "details": details,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# 卡片 5: [FF-AB]（250 Hz .db3 直接复用 analyze_sine_ab）
# ---------------------------------------------------------------------------


def _build_sine_dict_from_bag(state: dict[str, np.ndarray], cmd: dict[str, np.ndarray]) -> Optional[dict[str, np.ndarray]]:
    """从 250 Hz /gimbal/state 与 100 Hz /gimbal/cmd 线性插值构建零相位偏置正弦字典。"""
    st_t = np.asarray(state.get("t", []), dtype=float)
    ct = np.asarray(cmd.get("t", []), dtype=float)
    if len(st_t) < 60 or len(ct) < 20:
        return None
    lin = _align_cmd_linear(st_t, cmd)
    fb_y = np.asarray(state["yaw"], dtype=float)
    fb_yv = np.asarray(state["yaw_vel"], dtype=float)
    fb_p = np.asarray(state["pitch"], dtype=float)
    fb_pv = np.asarray(state["pitch_vel"], dtype=float)
    ctrl = (
        lin["control"]
        & np.isfinite(st_t)
        & np.isfinite(lin["yaw"])
        & np.isfinite(lin["pitch"])
        & np.isfinite(fb_y)
        & np.isfinite(fb_yv)
        & np.isfinite(fb_p)
        & np.isfinite(fb_pv)
    )
    if int(np.sum(ctrl)) < 60:
        return None
    t_c = st_t[ctrl]
    keep = np.concatenate([[True], np.diff(t_c) > 1e-6])
    idx_ctrl = np.where(ctrl)[0][keep]
    if len(idx_ctrl) < 60:
        return None
    t_out = st_t[idx_ctrl] - st_t[idx_ctrl[0]]
    # 裁去末尾 0.6 s 淡出段（若有足够长度）以免影响基频对比
    if t_out[-1] > 4.0:
        m_end = t_out <= (t_out[-1] - 0.6)
        idx_ctrl = idx_ctrl[m_end]
        t_out = t_out[m_end]
    return {
        "t": t_out,
        "cmd_yaw": lin["yaw"][idx_ctrl],
        "cmd_yaw_vel": lin["yaw_vel"][idx_ctrl],
        "fb_yaw": fb_y[idx_ctrl],
        "fb_yaw_vel": fb_yv[idx_ctrl],
        "cmd_pitch": lin["pitch"][idx_ctrl],
        "cmd_pitch_vel": lin["pitch_vel"][idx_ctrl],
        "fb_pitch": fb_p[idx_ctrl],
        "fb_pitch_vel": fb_pv[idx_ctrl],
    }


def analyze_ff_ab_pair(
    bag_a: dict[str, Any],
    bag_b: dict[str, Any],
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    da = _build_sine_dict_from_bag(bag_a.get("state", {}), bag_a.get("cmd", {}))
    db = _build_sine_dict_from_bag(bag_b.get("state", {}), bag_b.get("cmd", {}))
    if da is None or db is None:
        missing = label_a if da is None else label_b
        return {
            "card": "FF-AB",
            "pair": f"{label_a} vs {label_b}",
            "status": "INCONCLUSIVE",
            "summary": f"{missing} 无有效正弦指令/激励，无法做 A/B 对比",
            "details": [],
            "metrics": {},
        }
    try:
        ra = analyze_sine_run(da, axis="auto", skip_sec=1.0)
        rb = analyze_sine_run(db, axis=ra["axis"], skip_sec=1.0)
    except Exception as exc:
        return {
            "card": "FF-AB",
            "pair": f"{label_a} vs {label_b}",
            "status": "INCONCLUSIVE",
            "summary": f"正弦拟合失败: {exc}",
            "details": [],
            "metrics": {},
        }

    if ra.get("cmd_r2", 0.0) < 0.990 or rb.get("cmd_r2", 0.0) < 0.990:
        return {
            "card": "FF-AB",
            "pair": f"{label_a} vs {label_b}",
            "status": "INCONCLUSIVE",
            "summary": (
                f"指令非纯正弦 (cmd R²: A={ra.get('cmd_r2', 0.0):.4f}, B={rb.get('cmd_r2', 0.0):.4f} < 0.990)，"
                "跳过正弦 A/B 对比"
            ),
            "details": [],
            "metrics": {"a": ra, "b": rb},
        }

    try:
        cmp_res = compare_ab(ra, rb)
        # 附加 250 Hz THD 与过超前 (<-5 ms) 检查
        axis = ra["axis"]
        thds: dict[str, float] = {}
        for tag, d, r in (("a", da, ra), ("b", db, rb)):
            m = d["t"] >= (d["t"][0] + r["skip_sec"])
            t_sub = d["t"][m]
            raw_sig = d["fb_yaw"][m] if axis == "yaw" else d["fb_pitch"][m]
            ok_s = np.isfinite(t_sub) & np.isfinite(raw_sig)
            t0 = t_sub[ok_s] - t_sub[ok_s][0]
            fb_sig = np.unwrap(raw_sig[ok_s]) if axis == "yaw" else raw_sig[ok_s]
            fit_f = _multi_harmonic_sine_fit(t0, fb_sig, 2.0 * math.pi * r["freq_hz"], n_harm=5)
            thds[tag] = fit_f["thd_pct"]
    except Exception as exc:
        return {
            "card": "FF-AB",
            "pair": f"{label_a} vs {label_b}",
            "status": "INCONCLUSIVE",
            "summary": f"多谐波 A/B 评估失败: {exc}",
            "details": [],
            "metrics": {"a": ra, "b": rb},
        }

    verdict = cmp_res["verdict"]
    notes = [str(w).replace("k_ff", "k_v") for w in cmp_res["warnings"]]
    if rb["lag_ms"] < -5.0:
        notes.append(f"B 组出现过超前 ({rb['lag_ms']:+.1f} ms < -5 ms)，请降低电控 k_v")
        if verdict == "PASS":
            verdict = "WARN"
        if rb["lag_ms"] < -15.0:
            verdict = "FAIL"
    if thds["b"] >= 5.0 and thds["b"] > thds["a"] + 2.0:
        notes.append(f"开启前馈后 250Hz THD 恶化 ({thds['a']:.1f}% -> {thds['b']:.1f}%)")
        verdict = "FAIL"

    summary = (
        f"{axis} {ra['freq_hz']:.2f}Hz: 滞后 {ra['lag_ms']:+.1f}->{rb['lag_ms']:+.1f}ms "
        f"(Δ{cmp_res['d_lag_ms']:+.1f}ms), 增益 {ra['gain']:.2f}->{rb['gain']:.2f}x, "
        f"RMS {ra['rms_deg']:.2f}°->{rb['rms_deg']:.2f}°, THD {thds['a']:.1f}%->{thds['b']:.1f}%"
    )
    cmp_sum_clean = str(cmp_res["summary"]).replace("k_ff", "k_v")
    details = [cmp_sum_clean, *notes]
    return {
        "card": "FF-AB",
        "pair": f"{label_a} vs {label_b}",
        "status": verdict,
        "summary": summary,
        "details": details,
        "metrics": {"a": ra, "b": rb, "cmp": cmp_res, "thd_a": thds["a"], "thd_b": thds["b"]},
    }


# ---------------------------------------------------------------------------
# 卡片 6: [5-POSE]（严格 AND 双轴跨度防作弊 + 3D 点云直径）
# ---------------------------------------------------------------------------


def _point_cloud_diameter_m(pts: np.ndarray) -> float:
    """计算 3D 点云最大欧氏距离 max_{i,j} ||p_i - p_j||_2 (m)。"""
    n = len(pts)
    if n < 2:
        return 0.0
    if n <= 1200:
        diff = pts[:, None, :] - pts[None, :, :]
        return float(np.sqrt(np.max(np.sum(diff * diff, axis=-1))))
    # 大点数时：保留各方向极值点 + 均匀子采样 800 点联合求精确直径
    dirs = np.array([
        [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1],
        [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1],
    ], dtype=float)
    proj = pts @ dirs.T
    ext_idx = set(np.argmax(proj, axis=0).tolist()) | set(np.argmin(proj, axis=0).tolist())
    step = max(1, n // 800)
    sub_idx = sorted(ext_idx | set(range(0, n, step)))
    sub = pts[sub_idx]
    diff = sub[:, None, :] - sub[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    # 以最远候选点对全集做一次精化确保不低估
    i_best, j_best = np.unravel_index(int(np.argmax(d2)), d2.shape)
    p_a, p_b = sub[i_best], sub[j_best]
    best = float(np.sqrt(d2[i_best, j_best]))
    for anchor in (p_a, p_b):
        dist_all = np.sqrt(np.sum((pts - anchor) ** 2, axis=1))
        k = int(np.argmax(dist_all))
        if dist_all[k] > best:
            best = float(dist_all[k])
            dist2 = np.sqrt(np.sum((pts - pts[k]) ** 2, axis=1))
            best = max(best, float(np.max(dist2)))
    return best


def _analyze_5pose_sensitivity(
    kept_pts: np.ndarray,
    kept_y: np.ndarray,
    kept_p: np.ndarray,
) -> Optional[dict[str, Any]]:
    """在目标视线局部正交系 (depth, lat, vert) 下计算无量纲角灵敏度矩阵 J 与物理归因。"""
    p_bar = np.mean(kept_pts, axis=0)
    dist = float(np.linalg.norm(p_bar))
    if not math.isfinite(dist) or dist < 0.30:
        return None
    e_depth = p_bar / dist
    uz = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(e_depth, uz))) >= 0.98:
        return None
    e_lat = np.cross(uz, e_depth)
    e_lat /= float(np.linalg.norm(e_lat))
    e_vert = np.cross(e_depth, e_lat)
    e_vert /= float(np.linalg.norm(e_vert))

    delta = kept_pts - p_bar
    d_depth = delta @ e_depth
    d_lat = delta @ e_lat
    d_vert = delta @ e_vert

    pp_depth_cm = float(np.ptp(d_depth) * 100.0)
    pp_lat_cm = float(np.ptp(d_lat) * 100.0)
    pp_vert_cm = float(np.ptp(d_vert) * 100.0)

    dy = kept_y - float(np.mean(kept_y))
    dp_neg = -(kept_p - float(np.mean(kept_p)))
    X = np.column_stack([np.ones_like(dy), dy, dp_neg])
    cond = float(np.linalg.cond(X))
    if not math.isfinite(cond) or cond >= 1e2:
        return {
            "dist_m": dist,
            "pp_cm": {"depth": pp_depth_cm, "lat": pp_lat_cm, "vert": pp_vert_cm},
            "J": None,
            "hints": ["姿态激励共线（条件数偏高），无法独立分离 Yaw/Pitch 灵敏度"],
        }

    Y_ang = np.column_stack([d_lat / dist, d_vert / dist])
    coef, _, _, _ = np.linalg.lstsq(X, Y_ang, rcond=None)
    pred = X @ coef
    J = np.array(
        [[float(coef[1, 0]), float(coef[2, 0])], [float(coef[1, 1]), float(coef[2, 1])]],
        dtype=float,
    )
    tss_lat = float(np.sum((Y_ang[:, 0] - np.mean(Y_ang[:, 0])) ** 2))
    tss_vert = float(np.sum((Y_ang[:, 1] - np.mean(Y_ang[:, 1])) ** 2))
    r2_lat = 1.0 - float(np.sum((Y_ang[:, 0] - pred[:, 0]) ** 2)) / tss_lat if tss_lat > 1e-12 else 0.0
    r2_vert = 1.0 - float(np.sum((Y_ang[:, 1] - pred[:, 1]) ** 2)) / tss_vert if tss_vert > 1e-12 else 0.0

    j11, j12 = float(J[0, 0]), float(J[0, 1])
    j21, j22 = float(J[1, 0]), float(J[1, 1])
    hints: list[str] = []

    if r2_lat >= 0.50 and 1.30 <= abs(j11) <= 2.70:
        hints.append(f"Yaw 轴旋转极性疑似反号 (J11={j11:+.2f}≈±2.0, R²={r2_lat:.2f}) -> 查 R_gimbal_to_imu 与 0xB1 Yaw 极性")
    elif r2_lat >= 0.50 and 0.75 <= abs(j11) < 1.30:
        hints.append(f"Yaw 旋转补偿疑似缺失/未生效 (J11={j11:+.2f}≈±1.0, R²={r2_lat:.2f}) -> 查姿态订阅与坐标变换链")

    if r2_vert >= 0.50 and 1.30 <= abs(j22) <= 2.70:
        hints.append(f"Pitch 轴旋转极性疑似反号 (J22={j22:+.2f}≈±2.0, R²={r2_vert:.2f}) -> 查 R_gimbal_to_imu 与 0xB1 Pitch 极性")
    elif r2_vert >= 0.50 and 0.75 <= abs(j22) < 1.30:
        hints.append(f"Pitch 旋转补偿疑似缺失/未生效 (J22={j22:+.2f}≈±1.0, R²={r2_vert:.2f}) -> 查姿态订阅与坐标变换链")

    # 反对称跨轴耦合：手眼绕光轴 Roll 偏角 / R_gimbal_to_imu 安装偏角
    if abs(j12) >= 0.05 and abs(j21) >= 0.05 and (j12 * j21 < 0.0) and max(r2_lat, r2_vert) >= 0.45:
        roll_est_deg = math.degrees(math.atan2(0.5 * (j12 - j21), 1.0))
        hints.append(
            f"存在反对称跨轴耦合 (J12={j12:+.2f}, J21={j21:+.2f}, 估算光轴Roll偏角≈{roll_est_deg:+.1f}°) "
            "-> 查相机绕光轴 Roll 手眼外参或 R_gimbal_to_imu 安装偏角"
        )

    # 比例误差：内参焦距 fx/fy 或杆臂 t_camera_to_gimbal 偏移
    diag_scale_hit = (
        (r2_lat >= 0.45 and 0.04 <= abs(j11) <= 0.45)
        or (r2_vert >= 0.45 and 0.04 <= abs(j22) <= 0.45)
    )
    if diag_scale_hit and not hints:
        hints.append(
            f"存在对角比例灵敏度 (J11={j11:+.2f}, J22={j22:+.2f}, R²={r2_lat:.2f}/{r2_vert:.2f}) "
            "-> 查相机内参焦距 fx/fy 标定比例或杆臂平移 t_camera_to_gimbal 偏移"
        )

    if not hints and pp_depth_cm > 2.2 * max(pp_lat_cm, pp_vert_cm) and max(r2_lat, r2_vert) < 0.40:
        hints.append(
            f"漂移以视线深度方向为主 (depth={pp_depth_cm:.1f} cm vs lat/vert={pp_lat_cm:.1f}/{pp_vert_cm:.1f} cm，与转角弱相关) "
            "-> 查 PnP 测距抖动、靶板几何尺寸或内参畸变"
        )

    return {
        "dist_m": dist,
        "pp_cm": {"depth": pp_depth_cm, "lat": pp_lat_cm, "vert": pp_vert_cm},
        "J": [[j11, j12], [j21, j22]],
        "r2_lat": r2_lat,
        "r2_vert": r2_vert,
        "hints": hints,
    }


def analyze_5pose(
    target: dict[str, np.ndarray],
    pose: dict[str, np.ndarray],
    debug: Optional[dict[str, np.ndarray]] = None,
) -> dict[str, Any]:
    tt = np.asarray(target.get("t", []), dtype=float)
    pt = np.asarray(pose.get("t", []), dtype=float)
    if len(tt) < 20 or len(pt) < 20:
        return {
            "card": "5-POSE",
            "status": "INCONCLUSIVE",
            "summary": f"缺少 /target (n={len(tt)}) 或姿态源 (n={len(pt)}) 样本",
            "details": [],
            "metrics": {},
        }

    pts_all = np.column_stack([
        np.asarray(target["x"], dtype=float),
        np.asarray(target["y"], dtype=float),
        np.asarray(target["z"], dtype=float),
    ])
    norms = np.linalg.norm(pts_all, axis=1)
    valid = np.all(np.isfinite(pts_all), axis=1) & (norms >= 0.2) & (norms <= 20.0)

    # 有效跟踪段切分与每段前 0.3 s 裁剪
    if debug is not None and len(debug.get("t", [])) >= 10 and "target_valid" in debug:
        dt_dbg = np.asarray(debug["t"], dtype=float)
        tv_dbg = np.asarray(debug["target_valid"], dtype=bool)
        idx_d = np.clip(np.searchsorted(dt_dbg, tt, side="left"), 0, len(dt_dbg) - 1)
        idx_d_l = np.clip(idx_d - 1, 0, len(dt_dbg) - 1)
        use_l = np.abs(tt - dt_dbg[idx_d_l]) < np.abs(tt - dt_dbg[idx_d])
        best_d = np.where(use_l, idx_d_l, idx_d)
        near_d = np.abs(tt - dt_dbg[best_d]) < 0.030
        valid = valid & near_d & tv_dbg[best_d]

    # 按有效标志与 gap > 0.25 s 切段，每段裁前 0.3 s
    seg_keep = np.zeros(len(tt), dtype=bool)
    gaps = np.concatenate([[True], np.diff(tt) > 0.25])
    seg_start_t: Optional[float] = None
    for i in range(len(tt)):
        if not valid[i]:
            seg_start_t = None
            continue
        if seg_start_t is None or gaps[i]:
            seg_start_t = float(tt[i])
        if tt[i] - seg_start_t >= 0.30:
            seg_keep[i] = True

    # 姿态源对齐 (<30 ms) + 准静止筛选 (<5°/s)
    py = np.asarray(pose["yaw"], dtype=float)
    pp = np.asarray(pose["pitch"], dtype=float)
    if "yaw_vel" in pose and "pitch_vel" in pose and len(pose["yaw_vel"]) == len(pt):
        pyv = np.asarray(pose["yaw_vel"], dtype=float)
        ppv = np.asarray(pose["pitch_vel"], dtype=float)
    else:
        fin_p = np.isfinite(pt) & np.isfinite(py) & np.isfinite(pp)
        pt_f, py_f, pp_f = pt[fin_p], py[fin_p], pp[fin_p]
        if len(pt_f) < 5:
            return {
                "card": "5-POSE",
                "status": "INCONCLUSIVE",
                "summary": "姿态样本无有限值",
                "details": [],
                "metrics": {},
            }
        keep_p = np.concatenate([[True], np.diff(pt_f) > 1e-6])
        pt_u = pt_f[keep_p]
        py_u = np.unwrap(py_f[keep_p])
        pp_u = pp_f[keep_p]
        if len(pt_u) < 5:
            return {
                "card": "5-POSE",
                "status": "INCONCLUSIVE",
                "summary": "姿态时间戳无效",
                "details": [],
                "metrics": {},
            }
        dt_p = float(np.median(np.diff(pt_u)))
        k_s = max(3, int(round(0.05 / max(dt_p, 0.002))))
        yv_u = np.gradient(_boxcar(py_u, k_s), pt_u)
        pv_u = np.gradient(_boxcar(pp_u, k_s), pt_u)
        pyv = np.interp(pt, pt_u, yv_u)
        ppv = np.interp(pt, pt_u, pv_u)

    idx_p = np.clip(np.searchsorted(pt, tt, side="left"), 0, len(pt) - 1)
    idx_p_l = np.clip(idx_p - 1, 0, len(pt) - 1)
    use_pl = np.abs(tt - pt[idx_p_l]) < np.abs(tt - pt[idx_p])
    best_p = np.where(use_pl, idx_p_l, idx_p)
    dt_align = np.abs(tt - pt[best_p])
    speed = np.hypot(pyv[best_p], ppv[best_p])
    quasi_static = seg_keep & (dt_align < 0.030) & (speed < math.radians(5.0)) & np.isfinite(py[best_p]) & np.isfinite(pp[best_p])

    n_kept = int(np.sum(quasi_static))
    if n_kept < 20:
        return {
            "card": "5-POSE",
            "status": "INCONCLUSIVE",
            "summary": f"准静止有效样本不足 (n={n_kept}<20)",
            "details": ["请确保 5 个姿态各停稳 >= 1.5 s 且云台角速度 < 5°/s"],
            "metrics": {"n_kept": n_kept},
        }

    kept_pts = pts_all[quasi_static]
    kept_y = np.unwrap(py[best_p][quasi_static])
    kept_p = pp[best_p][quasi_static]
    yaw_span_deg = float(np.degrees(np.ptp(kept_y)))
    pitch_span_deg = float(np.degrees(np.ptp(kept_p)))

    diam_cm = _point_cloud_diameter_m(kept_pts) * 100.0
    axis_pp_cm = np.ptp(kept_pts, axis=0) * 100.0
    axis_p99_cm = (np.percentile(kept_pts, 99, axis=0) - np.percentile(kept_pts, 1, axis=0)) * 100.0
    rms_3d_cm = float(np.sqrt(np.mean(np.sum((kept_pts - np.mean(kept_pts, axis=0)) ** 2, axis=1))) * 100.0)

    missing_axes: list[str] = []
    if yaw_span_deg < 15.0:
        missing_axes.append(f"Yaw span={yaw_span_deg:.1f}° (<15.0°)")
    if pitch_span_deg < 6.0:
        missing_axes.append(f"Pitch span={pitch_span_deg:.1f}° (<6.0°)")

    details = [
        f"准静止样本 n={n_kept} (姿态源: {pose.get('source', 'unknown')}) | 姿态跨度: Yaw={yaw_span_deg:.1f}°, Pitch={pitch_span_deg:.1f}°",
        f"世界系 3D 直径={diam_cm:.2f} cm | 3D RMS={rms_3d_cm:.2f} cm",
        f"各轴 max-min: X={axis_pp_cm[0]:.2f}, Y={axis_pp_cm[1]:.2f}, Z={axis_pp_cm[2]:.2f} cm | "
        f"P99-P1: X={axis_p99_cm[0]:.2f}, Y={axis_p99_cm[1]:.2f}, Z={axis_p99_cm[2]:.2f} cm",
    ]

    if missing_axes:
        return {
            "card": "5-POSE",
            "status": "INCONCLUSIVE",
            "summary": f"双轴跨度不达标 ({', '.join(missing_axes)})，防单轴作弊拒判 PASS (参考 3D 直径 {diam_cm:.1f} cm)",
            "details": details + ["门禁要求: Yaw span >= 15° AND Pitch span >= 6°"],
            "metrics": {
                "n_kept": n_kept,
                "yaw_span_deg": yaw_span_deg,
                "pitch_span_deg": pitch_span_deg,
                "diam_cm": diam_cm,
                "rms_3d_cm": rms_3d_cm,
            },
        }

    status = "PASS" if diam_cm < 5.0 else ("WARN" if diam_cm < 10.0 else "FAIL")
    sens: Optional[dict[str, Any]] = None
    if status in ("WARN", "FAIL"):
        sens = _analyze_5pose_sensitivity(kept_pts, kept_y, kept_p)
        if sens is not None:
            pp_s = sens["pp_cm"]
            details.append(
                f"视线局部系残差 (D={sens['dist_m']:.2f} m): depth={pp_s['depth']:.2f}, "
                f"lat={pp_s['lat']:.2f}, vert={pp_s['vert']:.2f} cm"
            )
            if sens.get("J") is not None:
                Jm = sens["J"]
                details.append(
                    f"无量纲角灵敏度 J=∂(lat,vert)/D·∂(Δψ,-Δθ): "
                    f"[[{Jm[0][0]:+.2f}, {Jm[0][1]:+.2f}], [{Jm[1][0]:+.2f}, {Jm[1][1]:+.2f}]] "
                    f"(R²_lat={sens['r2_lat']:.2f}, R²_vert={sens['r2_vert']:.2f})"
                )
            for h in sens.get("hints", []):
                details.append(f"归因提示: {h}")

    summary = f"3D 点云直径 {diam_cm:.2f} cm (RMS {rms_3d_cm:.2f} cm, Yaw={yaw_span_deg:.1f}° / Pitch={pitch_span_deg:.1f}°)"
    if sens and sens.get("hints"):
        summary += f" | {sens['hints'][0].split(' -> ')[0]}"
    out_metrics: dict[str, Any] = {
        "n_kept": n_kept,
        "yaw_span_deg": yaw_span_deg,
        "pitch_span_deg": pitch_span_deg,
        "diam_cm": diam_cm,
        "rms_3d_cm": rms_3d_cm,
        "axis_pp_cm": axis_pp_cm.tolist(),
        "axis_p99_cm": axis_p99_cm.tolist(),
    }
    if sens is not None:
        out_metrics["sensitivity"] = sens
    return {
        "card": "5-POSE",
        "status": status,
        "summary": summary,
        "details": details,
        "metrics": out_metrics,
    }


# ---------------------------------------------------------------------------
# 卡片 7: [AUTOAIM]（惰性复用 measure_comm_latency.compute_metrics）
# ---------------------------------------------------------------------------


def analyze_autoaim(
    mcl_buf: Any,
    *,
    decision_speed: float = 7.0,
    elec_failed: bool = False,
) -> dict[str, Any]:
    if mcl_buf is None or len(getattr(mcl_buf, "t", [])) < 50:
        return {
            "card": "AUTOAIM",
            "status": "N/A",
            "summary": "无有效 /debug 视觉样本",
            "details": [],
            "metrics": {},
        }
    import measure_comm_latency as mcl

    m = mcl.compute_metrics(mcl_buf, decision_speed=decision_speed)
    if not m.get("ok"):
        return {
            "card": "AUTOAIM",
            "status": "INCONCLUSIVE",
            "summary": m.get("reason", "样本不足"),
            "details": [],
            "metrics": m,
        }

    h = m.get("health") or {}
    tau_vis = h.get("tau_vis_ms")
    acc_p95 = h.get("fb_yaw_acc_p95")
    ylag = m.get("yaw_lag")
    bnet = m.get("ballistic_net_lag")
    steady = (bnet.get("steady") or bnet.get("all_move")) if bnet else None

    statuses: list[str] = []
    details: list[str] = []
    recs: list[str] = []
    health_tags: list[str] = []

    # 完整消费 measure_comm_latency health 体检告警（严禁吞掉底层硬故障）
    yww = h.get("yaw_wrong_way")
    if yww is not None and (yww.get("n_hard_30ms", 0) >= 1 or yww.get("n_multi_frame", 0) >= 3):
        statuses.append("FAIL")
        health_tags.append(f"Yaw越界锁死({yww.get('n_hard_30ms', 0)}硬/{yww.get('n_multi_frame', 0)}多帧)")
        details.append(
            f"[HEALTH][FAIL] Yaw 越界满力矩锁死/刹车失灵: >=30ms 硬锁死 {yww.get('n_hard_30ms', 0)} 次, "
            f"多帧 {yww.get('n_multi_frame', 0)} 次, 最坏误差 {yww.get('worst_err_deg', 0.0):.1f}° "
            f"(t≈{yww.get('worst_t_s', 0.0):.1f}s)"
        )
    if h.get("pitch_dead"):
        statuses.append("FAIL")
        health_tags.append("Pitch失能/掉线")
        details.append(
            f"[HEALTH][FAIL] Pitch 轴疑似掉线/失能: 指令跨度 {h.get('pitch_cmd_span_deg', 0.0):.1f}° "
            f"但反馈仅动 {h.get('pitch_fb_span_deg', 0.0):.2f}°"
        )
    if h.get("pitch_runaway"):
        statuses.append("FAIL")
        health_tags.append("Pitch脱跟/甩振")
        details.append(
            f"[HEALTH][FAIL] Pitch 持续脱跟/甩振 (P99|cmd-fb|={h.get('pitch_p99_err_deg', 0.0):.1f}°)"
        )
    pdl = h.get("pitch_drive_loss")
    if pdl is not None:
        statuses.append("FAIL")
        health_tags.append(f"Pitch掉驱({pdl.get('duration_s', 0.0):.1f}s)")
        details.append(
            f"[HEALTH][FAIL] Pitch 轴疑似中途掉驱/卡死 (t≈{pdl.get('t_start_s', 0.0):.1f}~{pdl.get('t_end_s', 0.0):.1f}s, "
            f"持续 {pdl.get('duration_s', 0.0):.1f}s, P90误差={pdl.get('p90_err_deg', 0.0):.2f}°)"
        )
    vdr = h.get("vel_dup_ratio")
    if vdr is not None and vdr >= 0.95:
        statuses.append("FAIL")
        health_tags.append(f"速度字段复用({vdr * 100:.0f}%)")
        details.append(
            f"[HEALTH][FAIL] pitch_vel_gimbal 与 yaw_vel_gimbal 相等占比 {vdr * 100:.1f}% (>=95%)，疑串口打包复用"
        )
    osc = h.get("pitch_osc")
    if osc is not None:
        statuses.append("WARN")
        health_tags.append(f"Pitch震荡({osc.get('hz', 0.0):.1f}Hz)")
        details.append(
            f"[HEALTH][WARN] Pitch 轴检出 {osc.get('hz', 0.0):.1f} Hz 自激/欠阻尼震荡 "
            f"(最大峰峰值 {osc.get('max_pp_deg', 0.0):.1f}°, 持续 {osc.get('cycles', 0.0):.1f} 周期)"
        )
    pse = h.get("pitch_static_err_deg")
    if pse is not None and math.isfinite(float(pse)):
        pse_f = float(pse)
        if abs(pse_f) > 5.0:
            statuses.append("FAIL")
            health_tags.append(f"Pitch静态静差({pse_f:+.1f}°)")
            details.append(
                f"[HEALTH][FAIL] Pitch 静态跟踪静差 {pse_f:+.2f}° (>5.0°)，疑似掉线/卡死或重力偏置严重"
            )
        elif abs(pse_f) > 0.8:
            statuses.append("WARN")
            health_tags.append(f"Pitch静态静差({pse_f:+.2f}°)")
            details.append(
                f"[HEALTH][WARN] Pitch 静态跟踪静差 {pse_f:+.2f}° (>0.8°)，建议检查重力前馈或积分项"
            )
    yst = h.get("yaw_step")
    if yst is not None and yst.get("n_flagged", 0) > 0:
        statuses.append("WARN")
        health_tags.append(f"Yaw超调({yst['n_flagged']}/{yst.get('n_steps', 0)})")
        details.append(
            f"[HEALTH][WARN] Yaw 阶跃欠阻尼超调 ({yst['n_flagged']}/{yst.get('n_steps', 0)} 次超标, "
            f"最大 +{yst.get('max_os_deg', 0.0):.1f}° / +{yst.get('max_os_pct', 0.0):.0f}%)"
        )
    if h.get("bullet_zero_on_fire"):
        statuses.append("WARN")
        health_tags.append("开火弹速为0")
        details.append("[HEALTH][WARN] 存在持续开火指令但 bullet_speed 全程为 0，请核查裁判系统弹速转发")

    has_steady_net = steady is not None and ("net_lead_ms" in steady)
    has_health_anomaly = len(health_tags) > 0

    if tau_vis is None and ylag is None and (not has_steady_net) and (not has_health_anomaly):
        return {
            "card": "AUTOAIM",
            "status": "INCONCLUSIVE",
            "summary": "运动视觉样本不足（τ_vis / comm_lag / STEADY 净余量均缺失），严禁判 PASS",
            "details": ["请录制包含连续运动目标的 Stage 3 闭环包后再评估视觉延迟与预测余量"],
            "metrics": m,
        }

    if tau_vis is not None:
        s_tv = "PASS" if tau_vis <= 20.0 else ("WARN" if tau_vis <= 30.0 else "FAIL")
        statuses.append(s_tv)
        details.append(f"视觉管线延迟 τ_vis = {tau_vis:.1f} ms ({s_tv}, 目标 8~20 ms)")
    else:
        details.append("视觉管线延迟 τ_vis = N/A (运动视觉帧不足)")

    if acc_p95 is not None:
        details.append(f"云台实测 |a_yaw| P95 = {acc_p95:.1f} rad/s²")
        recs.append(f"max_yaw_acc 参考 <= {acc_p95 * 1.15:.0f} rad/s²")

    if ylag is not None:
        statuses.append("PASS")
        details.append(
            f"[YAW] comm_latency = {ylag['lag_ms']:.1f} ms "
            f"(RMS {ylag['rms0_deg']:.2f}° -> {ylag['rms_best_deg']:.2f}°, 延迟占比 {ylag['lag_share']*100:.0f}%)"
        )
        recs.append(f"Planner delay_time 初值 ≈ {(ylag['lag_ms'] + 2.0) * 1e-3:.3f} s")

    if has_steady_net:
        net_ms = steady["net_lead_ms"]
        vr = steady.get("vel_ratio")
        vr_str = f"{vr:.2f}" if vr is not None else "N/A"
        details.append(f"STEADY 弹道净余量 = {net_ms:+.1f} ms | vel比 = {vr_str} (n={steady['n']})")
        if vr is not None and vr < 0.85:
            statuses.append("WARN")
            recs.append(f"vel比={vr:.2f}<0.85（滤波器未收敛，勿盲改 delay_time，请用 >=0.8s 匀速横移/小陀螺复测）")
        elif abs(net_ms) <= 8.0:
            statuses.append("PASS")
            recs.append("净余量在 ±8 ms 内，delay_time 精准")
        elif abs(net_ms) <= 15.0:
            statuses.append("WARN")
            direction = "调大" if net_ms < 0 else "调小"
            recs.append(f"建议将 delay_time {direction} ~{abs(net_ms)*1e-3:.3f} s")
        else:
            statuses.append("FAIL")
            direction = "调大" if net_ms < 0 else "调小"
            recs.append(f"建议将 delay_time {direction} ~{abs(net_ms)*1e-3:.3f} s")

    if recs:
        details.append("调参建议: " + "；".join(recs))
    if elec_failed:
        details.append("[注意] 电控底层存在 FAIL，当前视觉指标受电控异常污染，仅供参考！请先修电控再调算法。")

    final_status = _worst_status(statuses, default="INCONCLUSIVE")
    parts: list[str] = []
    if health_tags:
        parts.append("HEALTH异常: " + ", ".join(health_tags))
    if tau_vis is not None:
        parts.append(f"τ_vis={tau_vis:.0f}ms")
    if ylag is not None:
        parts.append(f"comm_lag={ylag['lag_ms']:.0f}ms")
    if has_steady_net:
        vr_s = f", vel比={steady['vel_ratio']:.2f}" if steady.get("vel_ratio") is not None else ""
        parts.append(f"STEADY净余量={steady['net_lead_ms']:+.1f}ms{vr_s}")
    if elec_failed:
        parts.append("(受电控异常污染，仅供参考)")

    return {
        "card": "AUTOAIM",
        "status": final_status,
        "summary": " | ".join(parts) if parts else "已计算（运动样本不足）",
        "details": details,
        "metrics": m,
    }


# ---------------------------------------------------------------------------
# 单次 SQLite 扫描读包（零崩溃 + 兼容未 source ITL_SentryNav）
# ---------------------------------------------------------------------------


def _natural_sort_key(path: str) -> list[Any]:
    parts = re.split(r"(\d+)", os.path.basename(path))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _resolve_db3_files(bag_path: Path) -> list[Path]:
    if bag_path.is_file() and bag_path.suffix == ".db3":
        return [bag_path]
    if bag_path.is_dir():
        direct = sorted((p for p in bag_path.iterdir() if p.is_file() and p.suffix == ".db3"), key=lambda p: _natural_sort_key(str(p)))
        if direct:
            return direct
        sub_bag = bag_path / "bag"
        if sub_bag.is_dir():
            sub_dbs = sorted((p for p in sub_bag.iterdir() if p.is_file() and p.suffix == ".db3"), key=lambda p: _natural_sort_key(str(p)))
            if sub_dbs:
                return sub_dbs
    return []


def _choose_stamp(header_stamp: Any, bag_ts_ns: int) -> float:
    bt = bag_ts_ns * 1e-9
    try:
        ht = float(header_stamp.sec) + float(header_stamp.nanosec) * 1e-9
        if ht > 0.0 and math.isfinite(ht) and abs(ht - bt) < 10.0:
            return ht
    except Exception:
        pass
    return bt


def load_bag_data(bag_path: Path) -> dict[str, Any]:
    """单次 SQLite 扫描加载包内全部 6 个诊断话题并同时构建 measure_comm_latency.SampleBuffer。"""
    dbs = _resolve_db3_files(bag_path)
    if not dbs:
        return {"error": f"未找到 .db3 文件: {bag_path}"}

    # 按需导入 ROS 消息类型
    deserialize_message = None
    msg_types: dict[str, Any] = {}
    bridge_msg_cls = None
    mcl_mod = None
    try:
        from rclpy.serialization import deserialize_message as _deser
        from autoaim_msgs.msg import Debug, GimbalCmd, GimbalState, Orienta, Target

        deserialize_message = _deser
        msg_types = {
            "autoaim_msgs/msg/GimbalState": GimbalState,
            "autoaim_msgs/msg/GimbalCmd": GimbalCmd,
            "autoaim_msgs/msg/Debug": Debug,
            "autoaim_msgs/msg/Target": Target,
            "autoaim_msgs/msg/Orienta": Orienta,
        }
        try:
            from sentry_interfaces.msg import BridgeStatus
            bridge_msg_cls = BridgeStatus
        except ImportError:
            bridge_msg_cls = None
    except ImportError:
        pass

    st_lists: dict[str, list[float]] = {k: [] for k in ("t", "yaw", "pitch", "yaw_vel", "pitch_vel", "qw", "qx", "qy", "qz")}
    cmd_lists: dict[str, list[Any]] = {k: [] for k in ("t", "control", "fire_advice", "yaw", "pitch", "yaw_vel", "pitch_vel")}
    tgt_lists: dict[str, list[float]] = {k: [] for k in ("t", "x", "y", "z", "vx", "vy", "vz")}
    ori_lists: dict[str, list[float]] = {k: [] for k in ("t", "qw", "qx", "qy", "qz")}
    dbg_lists: dict[str, list[Any]] = {"t": [], "target_valid": [], "raw_armor_valid": []}
    bridge_list: list[dict[str, Any]] = []
    topics_present: dict[str, int] = {}
    mcl_buf = None
    ros_topics_needed: set[str] = set()
    ros_msgs_skipped = 0
    total_target_msgs = 0

    _ROS_DESER_TOPICS = {
        "/gimbal/state",
        "/gimbal/cmd",
        "/debug",
        "/target",
        "/orientation",
        "/imu/quaternion",
    }

    for db in dbs:
        con = None
        try:
            db_uri = "file:" + urllib.request.pathname2url(os.path.abspath(str(db))) + "?mode=ro"
            con = sqlite3.connect(db_uri, uri=True)
            rows_t = con.execute("SELECT id, name, type FROM topics").fetchall()
            tid_meta: dict[int, tuple[str, str]] = {}
            want_tids: list[int] = []
            for tid, tname, ttype in rows_t:
                topics_present.setdefault(tname, 0)
                if tname in _ROS_DESER_TOPICS or tname == "/sentry_bridge/status":
                    tid_meta[tid] = (tname, ttype)
                    want_tids.append(tid)
                    if tname in _ROS_DESER_TOPICS:
                        ros_topics_needed.add(tname)
            if not want_tids:
                continue

            placeholders = ",".join("?" for _ in want_tids)
            cur = con.execute(
                f"SELECT topic_id, timestamp, data FROM messages WHERE topic_id IN ({placeholders}) ORDER BY timestamp ASC",
                want_tids,
            )
            for tid, ts_ns, raw in cur:
                tname, ttype = tid_meta[tid]
                topics_present[tname] = topics_present.get(tname, 0) + 1
                ts_s = ts_ns * 1e-9

                if tname == "/sentry_bridge/status":
                    if bridge_msg_cls is not None and deserialize_message is not None:
                        try:
                            bm = deserialize_message(raw, bridge_msg_cls)
                            parsed = parse_bridge_diagnostic(bm.diagnostic)
                            bridge_list.append({
                                "stamp": _choose_stamp(bm.header.stamp, ts_ns),
                                "mode": int(bm.mode),
                                "online": bool(bm.online),
                                "degraded": bool(bm.degraded),
                                "diagnostic": str(bm.diagnostic),
                                **parsed,
                            })
                            total_target_msgs += 1
                            continue
                        except Exception:
                            pass
                    try:
                        bridge_list.append(decode_bridge_status_cdr(raw))
                        total_target_msgs += 1
                    except Exception:
                        pass
                    continue

                if deserialize_message is None or ttype not in msg_types:
                    ros_msgs_skipped += 1
                    continue

                try:
                    msg = deserialize_message(raw, msg_types[ttype])
                except Exception:
                    ros_msgs_skipped += 1
                    continue
                total_target_msgs += 1

                if tname == "/gimbal/state":
                    t_use = _choose_stamp(msg.header.stamp, ts_ns)
                    st_lists["t"].append(t_use)
                    st_lists["yaw"].append(float(msg.yaw))
                    st_lists["pitch"].append(float(msg.pitch))
                    st_lists["yaw_vel"].append(float(msg.yaw_vel))
                    st_lists["pitch_vel"].append(float(msg.pitch_vel))
                    st_lists["qw"].append(float(msg.orientation.w))
                    st_lists["qx"].append(float(msg.orientation.x))
                    st_lists["qy"].append(float(msg.orientation.y))
                    st_lists["qz"].append(float(msg.orientation.z))
                elif tname == "/gimbal/cmd":
                    t_use = _choose_stamp(msg.header.stamp, ts_ns)
                    cmd_lists["t"].append(t_use)
                    cmd_lists["control"].append(bool(msg.control))
                    cmd_lists["fire_advice"].append(bool(msg.fire_advice))
                    cmd_lists["yaw"].append(float(msg.yaw))
                    cmd_lists["pitch"].append(float(msg.pitch))
                    cmd_lists["yaw_vel"].append(float(msg.yaw_vel))
                    cmd_lists["pitch_vel"].append(float(msg.pitch_vel))
                elif tname == "/target":
                    tgt_lists["t"].append(ts_s)
                    tgt_lists["x"].append(float(msg.x))
                    tgt_lists["y"].append(float(msg.y))
                    tgt_lists["z"].append(float(msg.z))
                    tgt_lists["vx"].append(float(msg.vx))
                    tgt_lists["vy"].append(float(msg.vy))
                    tgt_lists["vz"].append(float(msg.vz))
                    if mcl_buf is not None:
                        mcl_buf.append_target(ts_s, msg)
                elif tname in ("/orientation", "/imu/quaternion"):
                    ori_lists["t"].append(ts_s)
                    ori_lists["qw"].append(float(msg.w))
                    ori_lists["qx"].append(float(msg.x))
                    ori_lists["qy"].append(float(msg.y))
                    ori_lists["qz"].append(float(msg.z))
                elif tname == "/debug":
                    dbg_lists["t"].append(ts_s)
                    dbg_lists["target_valid"].append(bool(getattr(msg, "target_valid", False)))
                    dbg_lists["raw_armor_valid"].append(bool(getattr(msg, "raw_armor_valid", False)))
                    if mcl_mod is None:
                        import measure_comm_latency as _mcl
                        mcl_mod = _mcl
                        mcl_buf = mcl_mod.SampleBuffer()
                        # 回补此前已读的 /target
                        for ti, tx, ty, tz in zip(tgt_lists["t"], tgt_lists["x"], tgt_lists["y"], tgt_lists["z"]):
                            d_norm = math.sqrt(tx * tx + ty * ty + tz * tz)
                            if math.isfinite(d_norm) and 0.2 <= d_norm <= 20.0:
                                mcl_buf.target_t.append(ti)
                                mcl_buf.target_dist.append(d_norm)
                    if mcl_buf is not None:
                        mcl_buf.append_debug(ts_s, msg)
        except (sqlite3.DatabaseError, OSError) as exc:
            return {"error": f"SQLite 读取失败 ({db.name}): {exc}"}
        finally:
            if con is not None:
                con.close()

    if deserialize_message is None and (ros_msgs_skipped > 0 or ros_topics_needed):
        tp_list = ", ".join(sorted(ros_topics_needed))
        return {
            "error": (
                f"包内存在需 ROS 2 反序列化的话题 ({tp_list})，但当前环境未加载 rclpy/autoaim_msgs；"
                "请先执行 `source /opt/ros/humble/setup.bash && source install/setup.bash` 后用 `python3 -s` 运行"
            )
        }
    if total_target_msgs == 0:
        if ros_msgs_skipped > 0:
            return {"error": f"EMPTY_BAG: 包内 {ros_msgs_skipped} 条目标话题消息全部反序列化失败或类型不匹配 ({bag_path})"}
        return {"error": f"EMPTY_BAG: 包内全部目标诊断话题消息总数为 0 ({bag_path})"}

    def _to_sorted_dict(d: dict[str, list[Any]]) -> dict[str, np.ndarray]:
        if not d["t"]:
            return {k: np.asarray([], dtype=float) for k in d}
        ta = np.asarray(d["t"], dtype=float)
        if len(ta) > 1 and np.any(np.diff(ta) < 0):
            order = np.argsort(ta, kind="mergesort")
            return {k: np.asarray(v)[order] for k, v in d.items()}
        return {k: np.asarray(v) for k, v in d.items()}

    state_d = _to_sorted_dict(st_lists)
    cmd_d = _to_sorted_dict(cmd_lists)
    tgt_d = _to_sorted_dict(tgt_lists)
    ori_d = _to_sorted_dict(ori_lists)
    dbg_d = _to_sorted_dict(dbg_lists)

    # 构建 5-POSE 姿态源（优先级 /gimbal/state -> /orientation -> /imu/quaternion）
    pose_d: dict[str, Any] = {"t": np.asarray([], dtype=float), "source": "none"}
    if len(state_d["t"]) >= 20:
        pose_d = {
            "t": state_d["t"],
            "yaw": state_d["yaw"],
            "pitch": state_d["pitch"],
            "yaw_vel": state_d["yaw_vel"],
            "pitch_vel": state_d["pitch_vel"],
            "source": "/gimbal/state",
        }
    elif len(ori_d["t"]) >= 20:
        R = quat_to_rotmat(ori_d["qw"], ori_d["qx"], ori_d["qy"], ori_d["qz"])
        oy, op, _ = rotmat_to_zyx_eulers(R)
        src = "/orientation" if topics_present.get("/orientation", 0) > 0 else "/imu/quaternion"
        pose_d = {"t": ori_d["t"], "yaw": oy, "pitch": op, "source": src}

    return {
        "error": None,
        "path": str(bag_path),
        "topics": topics_present,
        "state": state_d,
        "cmd": cmd_d,
        "bridge": bridge_list,
        "target": tgt_d,
        "pose": pose_d,
        "debug": dbg_d,
        "mcl_buf": mcl_buf,
    }


# ---------------------------------------------------------------------------
# 单包与整批套包分析编排
# ---------------------------------------------------------------------------


def analyze_single_bag(
    bag_path: Path,
    *,
    check_5pose: bool = False,
    decision_speed: float = 7.0,
) -> dict[str, Any]:
    data = load_bag_data(bag_path)
    if data.get("error"):
        return {
            "name": bag_path.name,
            "path": str(bag_path),
            "error": data["error"],
            "status": "ERROR",
            "cards": {},
            "raw": data,
        }

    state = data["state"]
    cmd = data["cmd"]
    bridge = data["bridge"]
    has_state = len(state.get("t", [])) >= 20
    n_cmd_on = int(np.sum(cmd["control"])) if len(cmd.get("t", [])) > 0 else 0
    has_cmd = n_cmd_on >= 20
    n_raw_vis = int(np.sum(data["debug"]["raw_armor_valid"])) if len(data["debug"].get("t", [])) > 0 else 0
    has_debug = len(data["debug"].get("t", [])) >= 20

    cards: dict[str, dict[str, Any]] = {}
    ringbag_no_state = (not has_state) and has_debug

    if has_state:
        cards["LINK"] = analyze_link(state, bridge)
        cards["IMU-Q"] = analyze_imu_quat(state)
    elif ringbag_no_state:
        na_msg = "N/A (RingBag 未录 250 Hz /gimbal/state，请用 `run_sentry_bench_suite.sh record` 录制 5 话题)"
        cards["LINK"] = {"card": "LINK", "status": "N/A", "summary": na_msg, "details": [], "metrics": {}}
        cards["IMU-Q"] = {"card": "IMU-Q", "status": "N/A", "summary": na_msg, "details": [], "metrics": {}}

    if has_state and has_cmd:
        cards["PITCH"] = analyze_pitch(state, cmd)
        cards["YAW"] = analyze_yaw(state, cmd)
    elif has_state and not has_cmd:
        skip_msg = f"[SKIP / NO_CMD] 无有效 /gimbal/cmd (control=True 仅 {n_cmd_on} 帧，疑预检拒启或纯监听包)"
        cards["PITCH"] = {"card": "PITCH", "status": "SKIP", "summary": skip_msg, "details": [], "metrics": {}}
        cards["YAW"] = {"card": "YAW", "status": "SKIP", "summary": skip_msg, "details": [], "metrics": {}}
    elif ringbag_no_state:
        na_msg = "N/A (RingBag 未录 250 Hz /gimbal/state)"
        cards["PITCH"] = {"card": "PITCH", "status": "N/A", "summary": na_msg, "details": [], "metrics": {}}
        cards["YAW"] = {"card": "YAW", "status": "N/A", "summary": na_msg, "details": [], "metrics": {}}

    auto_5pose = check_5pose or (len(data["target"].get("t", [])) >= 20 and len(data["pose"].get("t", [])) >= 20 and not has_cmd and not n_raw_vis)
    if auto_5pose:
        cards["5-POSE"] = analyze_5pose(data["target"], data["pose"], data["debug"] if has_debug else None)

    elec_failed = any(
        cards.get(k, {}).get("status") == "FAIL"
        for k in ("LINK", "IMU-Q", "PITCH", "YAW")
    )
    if n_raw_vis > 0 or ringbag_no_state:
        cards["AUTOAIM"] = analyze_autoaim(data["mcl_buf"], decision_speed=decision_speed, elec_failed=elec_failed)

    return {
        "name": bag_path.name,
        "path": str(bag_path),
        "error": None,
        "no_cmd": has_state and not has_cmd,
        "ringbag_no_state": ringbag_no_state,
        "cards": cards,
        "raw": data,
    }


def _canonical_case_name(dir_name: str) -> str:
    return re.sub(r"^\d+_", "", dir_name)


def _find_suite_subdirs(suite_dir: Path) -> list[Path]:
    if not suite_dir.is_dir():
        return []
    out: list[Path] = []
    for child in sorted(suite_dir.iterdir(), key=lambda p: _natural_sort_key(str(p))):
        if child.is_dir() and _resolve_db3_files(child):
            out.append(child)
    return out


def analyze_suite_dir(
    suite_dir: Path,
    *,
    check_5pose: bool = False,
    decision_speed: float = 7.0,
) -> dict[str, Any]:
    subdirs = _find_suite_subdirs(suite_dir)
    cases: list[dict[str, Any]] = []
    for sd in subdirs:
        res = analyze_single_bag(sd, check_5pose=check_5pose, decision_speed=decision_speed)
        res["canon_name"] = _canonical_case_name(sd.name)
        cases.append(res)

    # 自动配对 sine_*_ff0 与 sine_*_ff1 正弦包（严禁配对 cruise/spin 等非正弦包）
    by_canon = {c["canon_name"]: c for c in cases}
    ff_pairs: list[dict[str, Any]] = []
    for c in cases:
        cn = c["canon_name"]
        if cn.startswith("sine_") and cn.endswith("_ff0"):
            partner = cn[:-4] + "_ff1"
            if partner in by_canon:
                ca, cb = c, by_canon[partner]
                if ca.get("error") or cb.get("error"):
                    ff_pairs.append({
                        "card": "FF-AB",
                        "pair": f"{ca['name']} vs {cb['name']}",
                        "status": "INCONCLUSIVE",
                        "summary": "配对包存在读取错误，跳过 A/B 对比",
                        "details": [],
                        "metrics": {},
                    })
                else:
                    ff_pairs.append(analyze_ff_ab_pair(ca["raw"], cb["raw"], ca["name"], cb["name"]))

    # 汇总全局每张卡片状态
    agg_cards: dict[str, str] = {}
    for card_name in ("LINK", "IMU-Q", "PITCH", "YAW", "5-POSE", "AUTOAIM"):
        sts = [c["cards"][card_name]["status"] for c in cases if card_name in c.get("cards", {})]
        # IMU-Q 只要有任意一包拿到了明确 PASS/WARN/FAIL，就不被单轴包的 INCONCLUSIVE 覆盖
        if card_name == "IMU-Q":
            decisive = [s for s in sts if s in ("PASS", "WARN", "FAIL")]
            agg_cards[card_name] = _worst_status(decisive) if decisive else _worst_status(sts)
        else:
            agg_cards[card_name] = _worst_status(sts)
    if ff_pairs:
        agg_cards["FF-AB"] = _worst_status([p["status"] for p in ff_pairs])

    return {
        "is_suite": True,
        "path": str(suite_dir),
        "cases": cases,
        "ff_pairs": ff_pairs,
        "agg_cards": agg_cards,
        "has_error": any(c.get("error") for c in cases) or len(cases) == 0,
    }


# ---------------------------------------------------------------------------
# latest 自动发现
# ---------------------------------------------------------------------------


def find_latest_target(search_roots: Sequence[Path]) -> Optional[Path]:
    """按 mtime 查找 bags/ 下最新的有效套包目录或单包目录。"""
    candidates: list[tuple[float, Path]] = []

    def _inspect(root: Path, depth: int) -> None:
        if not root.is_dir() or depth > 2:
            return
        for child in root.iterdir():
            if not child.is_dir() or child.name.startswith("."):
                continue
            if _resolve_db3_files(child):
                candidates.append((child.stat().st_mtime, child))
                continue
            subs = _find_suite_subdirs(child)
            if subs:
                # 若子目录像套包（含数字前缀或 >=1 个 bag/ 子目录），则作为套包候选
                is_suite_like = any((s / "bag").is_dir() or re.match(r"^\d+_", s.name) for s in subs)
                if is_suite_like:
                    latest_mt = max(s.stat().st_mtime for s in subs)
                    candidates.append((max(child.stat().st_mtime, latest_mt), child))
                    continue
            # 否则（如 bags/nuc_sentry 分组目录）继续向下找一层
            _inspect(child, depth + 1)

    for r in search_roots:
        _inspect(r, 0)
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1]


# ---------------------------------------------------------------------------
# 倒金字塔 3 段式报告渲染
# ---------------------------------------------------------------------------


def _stage_gates(agg: dict[str, str]) -> list[tuple[str, str, str]]:
    link_s = agg.get("LINK", "N/A")
    imu_s = agg.get("IMU-Q", "N/A")
    pitch_s = agg.get("PITCH", "N/A")
    yaw_s = agg.get("YAW", "N/A")
    pose_s = agg.get("5-POSE", "N/A")
    aim_s = agg.get("AUTOAIM", "N/A")
    ff_s = agg.get("FF-AB", "N/A")

    # Stage 0A: [LINK] + [IMU-Q]
    if link_s == "N/A" and imu_s == "N/A":
        s0a = "N/A"
    elif "FAIL" in (link_s, imu_s):
        s0a = "FAIL"
    elif imu_s == "INCONCLUSIVE":
        s0a = "INCONCLUSIVE"
    elif "WARN" in (link_s, imu_s):
        s0a = "WARN"
    else:
        s0a = "PASS"

    # Stage 0B: Stage 0A + [PITCH] + [YAW]
    if pitch_s == "N/A" and yaw_s == "N/A":
        s0b = "N/A"
    elif "FAIL" in (s0a, pitch_s, yaw_s):
        s0b = "FAIL"
    elif "WARN" in (s0a, pitch_s, yaw_s):
        s0b = "WARN"
    elif "INCONCLUSIVE" in (s0a, pitch_s, yaw_s):
        s0b = "INCONCLUSIVE"
    else:
        s0b = "PASS"

    # Stage 3: 电控层全绿 + [AUTOAIM]
    if aim_s == "N/A":
        s3 = "N/A"
    elif "FAIL" in (link_s, imu_s, pitch_s, yaw_s):
        s3 = "FAIL"
    else:
        s3 = aim_s

    return [
        ("Stage 0A 链路与四元数", s0a, f"LINK={link_s}  IMU-Q={imu_s}"),
        ("Stage 0B 电控闭环", s0b, f"PITCH={pitch_s}  YAW={yaw_s}"),
        ("Stage 2B 5姿态外参", pose_s, f"5-POSE={pose_s}"),
        ("Stage 3  视觉闭环", s3, f"AUTOAIM={aim_s}"),
        ("Stage 4B 速度前馈A/B", ff_s, f"FF-AB={ff_s}"),
    ]


def _next_step_advice(
    agg: dict[str, str],
    imu_reversed: bool,
    ringbag_only: bool,
    *,
    has_error: bool = False,
) -> str:
    if has_error:
        return "存在空包/损坏包或 ROS 2 环境未就绪 [ERROR / EMPTY_BAG]，核查录包与环境后重跑。"
    if imu_reversed:
        return "P0 阻断：0xB1 四元数乘法反序 (Ry·Rz)，修复后重跑 `imu_quat` 通过再进手眼标定。"
    if agg.get("IMU-Q") == "FAIL":
        return "P0 阻断：0xB1 四元数异常，按下方异常项修复后重跑 `imu_quat` 再进手眼标定。"
    if agg.get("LINK") == "FAIL":
        return "串口链路/桥状态异常，优先排查 wire v4 丢包断流与 ModemManager。"
    if agg.get("5-POSE") == "FAIL":
        return "5 姿态世界系 3D 直径 >= 10 cm，复查内参 / R_g2i / 手眼外参 / t_camera_to_gimbal。"
    if agg.get("5-POSE") == "INCONCLUSIVE":
        return "5 姿态双轴跨度不足（需 Yaw>=15° 且 Pitch>=6°），补采双轴停稳包。"
    if agg.get("PITCH") == "FAIL" or agg.get("YAW") == "FAIL":
        return "底层伺服存在 FAIL：暂停视觉调参，按下方异常项完成电控/机械整改后复验 `gate`。"
    if ringbag_only:
        if agg.get("AUTOAIM") == "FAIL":
            return "视觉闭环检出异常且当前为 RingBag（缺 250 Hz /gimbal/state），建议补录 5 话题做联合排查。"
        return "当前为 RingBag（缺 /gimbal/state），如需 250 Hz 伺服诊断请改用 `record` 录 5 话题。"
    if agg.get("IMU-Q") == "INCONCLUSIVE":
        return "双轴覆盖不足，先跑 `imu_quat`（~15 s）完成 Stage 0A 四元数验收。"
    if agg.get("AUTOAIM") in ("WARN", "FAIL"):
        return "底层链路正常，按下方参数参考调整 Planner delay_time / max_yaw_acc。"
    effective = [st for st in agg.values() if st not in ("N/A", "SKIP")]
    if not effective:
        return "未检出有效诊断卡片，核查话题完整性与控制使能状态。"
    if any(st in ("WARN", "INCONCLUSIVE") for st in effective):
        return "存在 WARN / INCONCLUSIVE 项，核对下方明细确认后再放行下一阶段。"
    return "当前阶段门禁全部通过，可推进下一阶段。"


def _compact_card_tag(card_name: str, card: dict[str, Any]) -> str:
    """为套包总览表生成紧凑短标签（保证全部 FAIL 卡片同屏展示不折行）。"""
    st = card.get("status", "N/A")
    m = card.get("metrics") or {}
    if card_name == "IMU-Q":
        if m.get("diagnosis_tag"):
            return str(m["diagnosis_tag"])
        if m.get("reversed_order"):
            return f"IMU反序(max {m.get('e_zyx_max_deg', 0.0):.1f}°)"
        if st == "WARN":
            return f"IMU静倾角({m.get('static_roll_deg', 0.0):+.1f}°)"
        err_m = m.get("e_zyx_deroll_max_deg", m.get("e_zyx_max_deg", 0.0))
        return f"IMU失配(max {err_m:.1f}°)"
    if card_name == "PITCH":
        if st == "SKIP":
            return "P无指令"
        sub_tags: list[str] = []
        if "worst_static_err_deg" in m and abs(m["worst_static_err_deg"]) >= 0.35:
            sub_tags.append(f"静差{m['worst_static_err_deg']:+.2f}°")
        if "worst_t90_s" in m:
            t90 = m["worst_t90_s"]
            stall = m.get("worst_stall_ms", 0.0)
            if (not math.isfinite(t90)) or t90 >= 0.35 or stall >= 40.0:
                t90_s = f"{t90:.2f}s" if math.isfinite(t90) else "inf"
                seg = f"t90={t90_s}"
                if stall >= 40.0:
                    seg += f"·卡停{stall:.0f}ms"
                sub_tags.append(seg)
        if "micro_step" in m and m["micro_step"].get("status") in ("FAIL", "WARN"):
            ms = m["micro_step"]
            sub_tags.append(f"微步{ms['span_ratio']:.2f}x")
        if "sine" in m and m["sine"].get("status") in ("FAIL", "WARN"):
            sn = m["sine"]
            sub_tags.append(f"正弦{sn['lag_ms']:.0f}ms·{sn['gain']:.2f}x·THD{sn['thd_pct']:.1f}%")
        if "coupling" in m and m["coupling"].get("status") in ("FAIL", "WARN"):
            sub_tags.append(f"耦合{m['coupling']['dyn_pp_deg']:.2f}°")
        return "P" + ("·".join(sub_tags) if sub_tags else st)
    if card_name == "YAW":
        if st == "SKIP":
            return "Y无指令"
        sub_tags = []
        if "step" in m and m["step"].get("status") in ("FAIL", "WARN"):
            st_y = m["step"]
            st_bits: list[str] = []
            if st_y.get("stuck_overshoot_hits", 0) > 0:
                st_bits.append(f"卡滞{st_y['worst_tail_err_deg']:+.1f}°")
            elif st_y.get("worst_tail_err_abs_deg", 0.0) >= 0.35:
                st_bits.append(f"残差{st_y['worst_tail_err_deg']:+.1f}°")
            if st_y.get("min_peak_vel_rads", 9.9) < 3.0:
                st_bits.append(f"v={st_y['min_peak_vel_rads']:.1f}")
            t90_y = st_y.get("worst_t90_s", 0.0)
            if (not math.isfinite(t90_y)) or t90_y >= 0.25:
                st_bits.append(f"t90={'inf' if not math.isfinite(t90_y) else f'{t90_y:.2f}s'}")
            sub_tags.append("阶跃" + ("/".join(st_bits) if st_bits else st_y["status"]))
        if "micro_step" in m and m["micro_step"].get("status") in ("FAIL", "WARN"):
            ms = m["micro_step"]
            sub_tags.append(f"微步{ms['span_ratio']:.2f}x")
        if "sine" in m and m["sine"].get("status") in ("FAIL", "WARN"):
            sn = m["sine"]
            sub_tags.append(f"正弦{sn['lag_ms']:.0f}ms·{sn['gain']:.2f}x")
        if "spin_track" in m and m["spin_track"].get("status") in ("FAIL", "WARN"):
            sp = m["spin_track"]
            sub_tags.append(f"换板{sp['eff_ratio']:.2f}x·{sp['xcorr_lag_ms']:.0f}ms")
        if "m_peak" in m and m["m_peak"].get("status") in ("FAIL", "WARN"):
            mp = m["m_peak"]
            sub_tags.append(f"双峰{mp['hits']}/{mp['total']}")
        if "cruise" in m and m["cruise"].get("status") in ("FAIL", "WARN"):
            cr = m["cruise"]
            sub_tags.append(f"突冲{cr['avg_surges']:.1f}次")
        if "hysteresis_deg" in m and m["hysteresis_deg"] >= 0.20:
            sub_tags.append(f"滞回±{m['hysteresis_deg']:.2f}°")
        if "pushout" in m and m["pushout"].get("status") in ("FAIL", "WARN"):
            po = m["pushout"]
            sub_tags.append(f"外推{po['hits']}/{po['total']}")
        if "kickback" in m and m["kickback"].get("status") in ("FAIL", "WARN"):
            kb = m["kickback"]
            sub_tags.append(f"回踢±{kb['boundary_deg']:.2f}°")
        if "wrap" in m and m["wrap"].get("status") == "FAIL":
            sub_tags.append("跨±π异常")
        return "Y" + ("·".join(sub_tags) if sub_tags else st)
    if card_name == "LINK":
        hz = m.get("hz", 0.0)
        gap = m.get("max_gap_ms", 0.0)
        br = m.get("bridge") or {}
        if any(br.get(k, 0) > 0 for k in ("crc_fail", "tx_drop", "tx_stall", "overflow")) or br.get("degraded"):
            return f"链路错包({hz:.0f}Hz)"
        return f"链路{hz:.0f}Hz·gap{gap:.0f}ms"
    return f"[{card_name}]{st}"


def _case_duration_s(c: dict[str, Any]) -> float:
    raw = c.get("raw") or {}
    for key in ("state", "debug", "pose", "target", "cmd"):
        arr = (raw.get(key) or {}).get("t")
        if arr is not None and len(arr) >= 2:
            dur = float(arr[-1] - arr[0])
            if math.isfinite(dur) and dur >= 0.0:
                return dur
    return 0.0


def _build_data_header(result: dict[str, Any], cases: list[dict[str, Any]]) -> str:
    """生成 1 行高密度数据元信息摘要（时长、采样率、话题覆盖、有效指令比）。"""
    is_suite = bool(result.get("is_suite"))
    total_dur = sum(_case_duration_s(c) for c in cases if not c.get("error"))
    if is_suite:
        ok_cases = [c for c in cases if not c.get("error")]
        cmd_ok = sum(1 for c in ok_cases if not c.get("no_cmd"))
        hz_vals = [
            c["cards"]["LINK"]["metrics"]["hz"]
            for c in ok_cases
            if "LINK" in c.get("cards", {}) and "hz" in (c["cards"]["LINK"].get("metrics") or {})
        ]
        gap_vals = [
            c["cards"]["LINK"]["metrics"]["max_gap_ms"]
            for c in ok_cases
            if "LINK" in c.get("cards", {}) and "max_gap_ms" in (c["cards"]["LINK"].get("metrics") or {})
        ]
        parts = [f"{len(ok_cases)}/{len(cases)} 工况", f"总时长 {total_dur:.1f}s", f"有效指令 {cmd_ok}/{len(ok_cases)}"]
        if hz_vals:
            parts.append(f"/gimbal/state {float(np.median(hz_vals)):.1f} Hz (max_gap {max(gap_vals):.1f} ms)")
        return " | ".join(parts)

    c = cases[0]
    if c.get("error"):
        return f"读取错误: {c['error']}"
    topics = (c.get("raw") or {}).get("topics") or {}
    key_topics = [
        f"{k}({topics[k]})"
        for k in ("/gimbal/state", "/gimbal/cmd", "/sentry_bridge/status", "/debug", "/target", "/orientation")
        if topics.get(k, 0) > 0
    ]
    parts = [f"时长 {total_dur:.1f}s"]
    lk_m = (c.get("cards", {}).get("LINK") or {}).get("metrics") or {}
    if "hz" in lk_m:
        parts.append(f"/gimbal/state {lk_m['hz']:.1f} Hz (max_gap {lk_m.get('max_gap_ms', 0.0):.1f} ms)")
    elif c.get("ringbag_no_state"):
        parts.append("无 /gimbal/state (RingBag)")
    if key_topics:
        parts.append("话题: " + ", ".join(key_topics))
    return " | ".join(parts)


def _healthy_case_summary(cs: dict[str, Any]) -> str:
    """为全绿/无告警工况提炼高信息量实测指标。"""
    bits: list[str] = []
    pm = (cs.get("PITCH") or {}).get("metrics") or {}
    if "sine" in pm:
        sn = pm["sine"]
        bits.append(f"P正弦 {sn['lag_ms']:.0f}ms·{sn['gain']:.2f}x")
    elif "micro_step" in pm:
        bits.append(f"P微步 {pm['micro_step']['span_ratio']:.2f}x")
    elif "worst_static_err_deg" in pm:
        bits.append(f"P静差 {pm['worst_static_err_deg']:+.2f}°")
    ym = (cs.get("YAW") or {}).get("metrics") or {}
    if "sine" in ym:
        sn = ym["sine"]
        bits.append(f"Y正弦 {sn['lag_ms']:.0f}ms·{sn['gain']:.2f}x")
    elif "spin_track" in ym:
        sp = ym["spin_track"]
        bits.append(f"Y换板 {sp['eff_ratio']:.2f}x·{sp['xcorr_lag_ms']:.0f}ms")
    elif "step" in ym:
        st_y = ym["step"]
        bits.append(f"Y阶跃 t90={st_y['worst_t90_s']:.2f}s·v={st_y['min_peak_vel_rads']:.1f}")
    elif "micro_step" in ym:
        bits.append(f"Y微步 {ym['micro_step']['span_ratio']:.2f}x")
    elif "hysteresis_deg" in ym:
        bits.append(f"Y滞回 ±{ym['hysteresis_deg']:.2f}°")
    im = (cs.get("IMU-Q") or {}).get("metrics") or {}
    if (cs.get("IMU-Q") or {}).get("status") == "PASS" and "e_zyx_mean_deg" in im:
        bits.append(f"ZYX {im['e_zyx_mean_deg']:.2f}°")
    if bits:
        return " | ".join(bits)
    lm = (cs.get("LINK") or {}).get("metrics") or {}
    if "hz" in lm:
        return f"正常 ({lm['hz']:.0f} Hz, gap {lm.get('max_gap_ms', 0.0):.1f} ms)"
    return "PASS"


def _build_issue_summary(
    cases: list[dict[str, Any]],
    ff_pairs: list[dict[str, Any]],
    *,
    include_single_cards: bool = True,
) -> list[str]:
    """按物理故障维度聚合生成客观、可直接定位修改的异常与整改汇总。"""
    lines: list[str] = []

    # 1) 四元数问题（按严重度与最大角度差排序）
    imu_bad = [
        (c["name"], c["cards"]["IMU-Q"])
        for c in cases
        if "IMU-Q" in c.get("cards", {}) and c["cards"]["IMU-Q"]["status"] in ("FAIL", "WARN")
    ]
    if imu_bad:
        best_n, best_c = max(
            imu_bad,
            key=lambda x: (_STATUS_RANK.get(x[1]["status"], 0), x[1]["metrics"].get("e_zyx_max_deg", 0.0)),
        )
        m = best_c["metrics"]
        if m.get("reversed_order"):
            lines.append(
                f"· [P0][IMU-Q] 0xB1 四元数乘法反序 (Ry·Rz): ZYX {m.get('e_zyx_mean_deg', 0.0):.2f}°/"
                f"max {m.get('e_zyx_max_deg', 0.0):.2f}° vs Ry·Rz {m.get('e_rev_mean_deg', 0.0):.2f}° ({best_n}) "
                f"-> {m.get('fix_hint', '改为 q_yaw*q_pitch')}"
            )
        else:
            fix = f" -> {m['fix_hint']}" if m.get("fix_hint") else ""
            lines.append(f"· [IMU-Q] ({best_n}) {best_c['summary']}{fix}")

    # 2) Pitch 按 4 个物理故障维度全量聚合
    pitch_cases = [
        (c["name"], c["cards"]["PITCH"])
        for c in cases
        if "PITCH" in c.get("cards", {}) and c["cards"]["PITCH"]["status"] in ("FAIL", "WARN")
    ]
    if pitch_cases:
        p_dims: list[tuple[int, str]] = []
        stat_cands = []
        for cn, pc in pitch_cases:
            pm = pc.get("metrics") or {}
            if "worst_static_err_deg" in pm and abs(pm["worst_static_err_deg"]) >= 0.35:
                st_s = "FAIL" if abs(pm["worst_static_err_deg"]) >= 0.60 else "WARN"
                stat_cands.append((_STATUS_RANK[st_s], abs(pm["worst_static_err_deg"]), pm["worst_static_err_deg"], cn))
        if stat_cands:
            rk, _, err_v, cn = max(stat_cands, key=lambda x: (x[0], x[1]))
            p_dims.append((rk, f"静差 {err_v:+.2f}° ({cn})"))

        step_cands = []
        for cn, pc in pitch_cases:
            pm = pc.get("metrics") or {}
            if "worst_t90_s" in pm:
                t90 = pm["worst_t90_s"]
                stall = pm.get("worst_stall_ms", 0.0)
                if (not math.isfinite(t90)) or t90 >= 0.35 or stall >= 40.0:
                    st_step = "FAIL" if ((not math.isfinite(t90)) or t90 >= 0.80 or stall >= 40.0) else "WARN"
                    score = (999.0 if not math.isfinite(t90) else t90) + stall * 0.01
                    step_cands.append((_STATUS_RANK[st_step], score, t90, stall, cn))
        if step_cands:
            rk, _, t90, stall, cn = max(step_cands, key=lambda x: (x[0], x[1]))
            t90_s = f"{t90:.2f}s" if math.isfinite(t90) else "未达90%"
            seg = f"阶跃 t90={t90_s}"
            if stall >= 40.0:
                seg += f"/卡停 {stall:.0f}ms"
            p_dims.append((rk, f"{seg} ({cn})"))

        sine_cands = []
        for cn, pc in pitch_cases:
            pm = pc.get("metrics") or {}
            sn = pm.get("sine")
            if sn and sn.get("status") in ("FAIL", "WARN"):
                rk = _STATUS_RANK.get(sn["status"], 0)
                score = abs(sn.get("lag_ms", 0.0)) + sn.get("thd_pct", 0.0) * 10.0
                sine_cands.append((rk, score, sn, cn))
        if sine_cands:
            rk, _, sn, cn = max(sine_cands, key=lambda x: (x[0], x[1]))
            p_dims.append((
                rk,
                f"正弦 {sn['freq_hz']:.2f}Hz 滞后 {sn['lag_ms']:.0f}ms/增益 {sn['gain']:.2f}x/THD {sn['thd_pct']:.1f}% ({cn})",
            ))

        cpl_cands = []
        for cn, pc in pitch_cases:
            pm = pc.get("metrics") or {}
            cp = pm.get("coupling")
            if cp and cp.get("status") in ("FAIL", "WARN"):
                rk = _STATUS_RANK.get(cp["status"], 0)
                cpl_cands.append((rk, cp.get("dyn_pp_deg", 0.0), cp, cn))
        if cpl_cands:
            rk, dyn_pp, cp, cn = max(cpl_cands, key=lambda x: (x[0], x[1]))
            tilt_s = f", 静倾角 {cp['static_tilt_deg']:.2f}°" if cp.get("static_tilt_deg") is not None else ""
            p_dims.append((rk, f"Yaw→Pitch 耦合 {dyn_pp:.2f}°{tilt_s} ({cn})"))

        pmicro_cands = []
        for cn, pc in pitch_cases:
            pm = pc.get("metrics") or {}
            ms = pm.get("micro_step")
            if ms and ms.get("status") in ("FAIL", "WARN"):
                pmicro_cands.append((_STATUS_RANK[ms["status"]], 1.0 - ms["span_ratio"], ms, cn))
        if pmicro_cands:
            rk, _, ms, cn = max(pmicro_cands, key=lambda x: (x[0], x[1]))
            p_dims.append((rk, f"微阶跃死区 {ms['fb_span_deg']:.2f}°/{ms['cmd_span_deg']:.2f}° ({ms['span_ratio']:.2f}x, {cn})"))

        p_dims.sort(key=lambda x: x[0], reverse=True)
        if p_dims:
            p_fixes: list[str] = []
            if stat_cands:
                p_fixes.append("查重力前馈与积分限幅")
            if any(c[3] >= 40.0 for c in step_cands) or pmicro_cands:
                p_fixes.append("查机械阻尼与静摩擦死区")
            if sine_cands or any((not math.isfinite(c[2])) or c[2] >= 0.35 for c in step_cands):
                p_fixes.append("查位置/速度外环带宽")
            if cpl_cands:
                p_fixes.append("查 Yaw→Pitch 动力学耦合与结构刚度")
            p_fix_txt = "；".join(p_fixes) if p_fixes else "查重力前馈、机械阻尼与外环带宽"
            lines.append("· [PITCH] " + "；".join(txt for _, txt in p_dims) + f" -> {p_fix_txt}")

    # 3) Yaw 按全量一阶控制契约 + 专项异常维度聚合，并动态生成针对性根因指向
    yaw_cases = [
        (c["name"], c["cards"]["YAW"])
        for c in cases
        if "YAW" in c.get("cards", {}) and c["cards"]["YAW"]["status"] in ("FAIL", "WARN")
    ]
    if yaw_cases:
        y_dims: list[tuple[int, str]] = []
        st_cands, ms_cands, sn_cands, sp_cands = [], [], [], []
        mp_cands, cr_cands, hy_cands, po_cands, kb_cands, wr_cands = [], [], [], [], [], []
        for cn, yc in yaw_cases:
            ym = yc.get("metrics") or {}
            if "step" in ym and ym["step"].get("status") in ("FAIL", "WARN"):
                sy = ym["step"]
                score = sy.get("worst_tail_err_abs_deg", 0.0) * 10.0 + (20.0 if sy.get("stuck_overshoot_hits", 0) > 0 else 0.0) + max(0.0, 5.0 - sy.get("min_peak_vel_rads", 5.0))
                st_cands.append((_STATUS_RANK[sy["status"]], score, sy, cn))
            if "micro_step" in ym and ym["micro_step"].get("status") in ("FAIL", "WARN"):
                ms = ym["micro_step"]
                ms_cands.append((_STATUS_RANK[ms["status"]], 1.0 - ms["span_ratio"], ms, cn))
            if "sine" in ym and ym["sine"].get("status") in ("FAIL", "WARN"):
                sn = ym["sine"]
                score = abs(sn.get("lag_ms", 0.0)) + abs(sn.get("gain", 1.0) - 1.0) * 200.0 + sn.get("thd_pct", 0.0) * 10.0
                sn_cands.append((_STATUS_RANK[sn["status"]], score, sn, cn))
            if "spin_track" in ym and ym["spin_track"].get("status") in ("FAIL", "WARN"):
                sp = ym["spin_track"]
                score = (1.0 - sp.get("eff_ratio", 1.0)) * 200.0 + abs(sp.get("xcorr_lag_ms", 0.0))
                sp_cands.append((_STATUS_RANK[sp["status"]], score, sp, cn))
            if "m_peak" in ym and ym["m_peak"].get("status") in ("FAIL", "WARN"):
                mp = ym["m_peak"]
                mp_cands.append((_STATUS_RANK[mp["status"]], mp["ratio"], mp["hits"], mp["total"], mp.get("worst_rev_acc", 0.0), cn))
            if "cruise" in ym and ym["cruise"].get("status") in ("FAIL", "WARN"):
                cr = ym["cruise"]
                cr_cands.append((_STATUS_RANK[cr["status"]], cr["max_surges"], cr["avg_surges"], cr["max_ripple_pct"], cn))
            if "hysteresis_deg" in ym and ym["hysteresis_deg"] >= 0.20:
                st_h = "FAIL" if ym["hysteresis_deg"] >= 0.35 else "WARN"
                hy_cands.append((_STATUS_RANK[st_h], ym["hysteresis_deg"], cn))
            if "pushout" in ym and ym["pushout"].get("status") in ("FAIL", "WARN"):
                po = ym["pushout"]
                po_cands.append((_STATUS_RANK[po["status"]], po["hits"], po["total"], cn))
            if "kickback" in ym and ym["kickback"].get("status") in ("FAIL", "WARN"):
                kb = ym["kickback"]
                kb_cands.append((_STATUS_RANK[kb["status"]], kb["boundary_deg"], kb["freq_hz"], cn))
            if "wrap" in ym and ym["wrap"].get("status") == "FAIL":
                wr = ym["wrap"]
                wr_cands.append((_STATUS_RANK["FAIL"], wr["max_err_deg"], cn))

        if sp_cands:
            rk, _, sp, cn = max(sp_cands, key=lambda x: (x[0], x[1]))
            y_dims.append((rk, f"换板追踪塌缩 {sp['eff_ratio']:.2f}x/滞后 {sp['xcorr_lag_ms']:+.0f}ms ({cn})"))
        if sn_cands:
            rk, _, sn, cn = max(sn_cands, key=lambda x: (x[0], x[1]))
            y_dims.append((rk, f"正弦 {sn['freq_hz']:.2f}Hz 滞后 {sn['lag_ms']:.0f}ms/增益 {sn['gain']:.2f}x ({cn})"))
        if st_cands:
            rk, _, sy, cn = max(st_cands, key=lambda x: (x[0], x[1]))
            t90_y = f"{sy['worst_t90_s']:.2f}s" if math.isfinite(sy["worst_t90_s"]) else "inf"
            stuck_s = f"/过冲卡滞{sy['stuck_overshoot_hits']}次" if sy.get("stuck_overshoot_hits", 0) > 0 else ""
            y_dims.append((rk, f"阶跃 t90={t90_y}/vmax={sy['min_peak_vel_rads']:.2f}/残差{sy['worst_tail_err_deg']:+.2f}°{stuck_s} ({cn})"))
        if ms_cands:
            rk, _, ms, cn = max(ms_cands, key=lambda x: (x[0], x[1]))
            y_dims.append((rk, f"微步死区 {ms['fb_span_deg']:.2f}°/{ms['cmd_span_deg']:.2f}° ({ms['span_ratio']:.2f}x, {cn})"))
        if mp_cands:
            rk, _, hits, total, rev_a, cn = max(mp_cands, key=lambda x: (x[0], x[1], x[2]))
            y_dims.append((rk, f"反刹双峰 {hits}/{total} (最深 {rev_a:.0f} rad/s², {cn})"))
        if cr_cands:
            rk, _, avg_s, rip, cn = max(cr_cands, key=lambda x: (x[0], x[1], x[3]))
            y_dims.append((rk, f"匀速突冲 {avg_s:.1f} 次/纹波 {rip:.1f}% ({cn})"))
        if hy_cands:
            rk, hy, cn = max(hy_cands, key=lambda x: (x[0], x[1]))
            y_dims.append((rk, f"滞回 ±{hy:.2f}° ({cn})"))
        if po_cands:
            rk, hits, total, cn = max(po_cands, key=lambda x: (x[0], x[1]))
            y_dims.append((rk, f"二次外推 {hits}/{total} ({cn})"))
        if kb_cands:
            rk, bd, hz, cn = max(kb_cands, key=lambda x: (x[0], x[1]))
            y_dims.append((rk, f"边界回踢 ±{bd:.2f}°@{hz:.1f}Hz ({cn})"))
        if wr_cands:
            rk, err_w, cn = max(wr_cands, key=lambda x: (x[0], x[1]))
            y_dims.append((rk, f"跨 ±π 偏差 {err_w:.1f}° ({cn})"))

        y_dims.sort(key=lambda x: x[0], reverse=True)
        if y_dims:
            y_fixes: list[str] = []
            if sp_cands or sn_cands or any(c[2].get("min_peak_vel_rads", 9.9) < 3.0 for c in st_cands):
                y_fixes.append("查小 Yaw 电机使能/速度限幅与外环带宽")
            if ms_cands or hy_cands:
                y_fixes.append("查死区阈值/静摩擦与位置环最小输出")
            if any(c[2].get("stuck_overshoot_hits", 0) > 0 or c[2].get("worst_tail_err_abs_deg", 0.0) >= 0.70 for c in st_cands):
                y_fixes.append("查单向限幅/积分抗饱和与大-小 Yaw 分配")
            if mp_cands or cr_cands or po_cands or kb_cands:
                y_fixes.append("锁大 Yaw 跑 1 min 隔离专项定位大小 Yaw 协同")
            if wr_cands:
                y_fixes.append("核查 ±π 最短弧解算")
            y_fix_txt = "；".join(y_fixes) if y_fixes else "核查 Yaw 控制回路参数"
            lines.append("· [YAW] " + "；".join(txt for _, txt in y_dims) + f" -> {y_fix_txt}")

    # 4) LINK 问题
    link_bad = [
        (c["name"], c["cards"]["LINK"])
        for c in cases
        if "LINK" in c.get("cards", {}) and c["cards"]["LINK"]["status"] in ("FAIL", "WARN")
    ]
    if link_bad:
        best_n, best_c = max(link_bad, key=lambda x: _STATUS_RANK.get(x[1]["status"], 0))
        lines.append(f"· [LINK] ({best_n}) {best_c['summary']}")

    # 5) 速度前馈 [FF-AB]
    valid_ff = [p for p in ff_pairs if p.get("metrics", {}).get("a") and p.get("metrics", {}).get("b")]
    any_ff_bad = any(p["status"] in ("FAIL", "WARN") for p in ff_pairs)
    if valid_ff and (any_ff_bad or lines):
        ff_segs: list[str] = []
        for p in valid_ff:
            ra = p["metrics"]["a"]
            rb = p["metrics"]["b"]
            d_lag = p["metrics"]["cmp"]["d_lag_ms"]
            axis = ra["axis"]
            ff_segs.append(f"{axis} {ra['freq_hz']:.2f}Hz {ra['lag_ms']:+.1f}→{rb['lag_ms']:+.1f}ms (Δ{d_lag:+.1f}ms, {p['status']})")
        lines.append("· [FF-AB] k_v 对照: " + "；".join(ff_segs))

    # 6) 5-POSE 与 AUTOAIM 异常项（套包或 --brief 时汇总；单包详细模式上方已展示完整明细，避免重复）
    if include_single_cards:
        for c in cases:
            p5 = c.get("cards", {}).get("5-POSE")
            if p5 and p5["status"] in ("FAIL", "WARN", "INCONCLUSIVE"):
                lines.append(f"· [5-POSE] ({c['name']}) {p5['summary']}")
            am = c.get("cards", {}).get("AUTOAIM")
            if am and am["status"] in ("FAIL", "WARN"):
                lines.append(f"· [AUTOAIM] ({c['name']}) {am['summary']}")

    return [ln.replace("k_ff", "k_v") for ln in lines[:7]]


def _build_yaml_tuning_hints(cases: list[dict[str, Any]], elec_failed: bool) -> list[str]:
    """当包内包含视觉闭环 [AUTOAIM] 指标时，提炼可直接对照修改的 YAML 参数参考。"""
    hints: list[str] = []
    for c in cases:
        am = c.get("cards", {}).get("AUTOAIM")
        if not am:
            continue
        m = am.get("metrics") or {}
        if not m or not m.get("ok"):
            continue
        h = m.get("health") or {}
        ylag = m.get("yaw_lag")
        bl = m.get("ballistic_net_lag") or {}
        steady = bl.get("steady") if isinstance(bl, dict) else None
        has_health_warn = any(("FAIL" in d or "WARN" in d) for d in am.get("details", []) if d.startswith("[HEALTH]"))
        if elec_failed or has_health_warn:
            hints.append("[前置] 存在底层异常，以下数值仅供基线参考，整改复测后再写回 YAML。")
        if h.get("fb_yaw_acc_p95") is not None:
            acc = float(h["fb_yaw_acc_p95"])
            rec_acc = max(10, int(round(acc * 1.15)))
            hints.append(f"Planner.max_yaw_acc               : <= {rec_acc} rad/s²  （实测 |a_yaw| P95 = {acc:.1f} rad/s²）")
        if ylag is not None and ylag.get("lag_ms") is not None:
            lag = float(ylag["lag_ms"])
            init_dt = (lag + 2.0) * 1e-3
            note = f"comm_latency {lag:.1f} ms + 2 ms"
            if steady and "net_lead_ms" in steady:
                net = float(steady["net_lead_ms"])
                vr = steady.get("vel_ratio")
                if vr is not None and math.isfinite(float(vr)):
                    vrf = float(vr)
                    if vrf >= 0.85:
                        adj = "精准" if abs(net) < 8.0 else ("调大" if net < 0 else "调小")
                        note += f"; STEADY 净余量 {net:+.1f} ms (vel比 {vrf:.2f}, 建议{adj})"
                    else:
                        note += f"; STEADY vel比 {vrf:.2f}<0.85 (勿按净余量微调)"
            hints.append(f"Planner.{{low,high}}_speed_delay_time : ≈ {init_dt:.3f} s  （{note}）")
        if h.get("tau_vis_ms") is not None:
            tv = float(h["tau_vis_ms"])
            st = "正常" if tv <= 20.0 else ("偏高" if tv <= 30.0 else "超标，查曝光/推理帧率")
            hints.append(f"视觉管线延迟 τ_vis                : {tv:.1f} ms  （{st}，目标 8~20 ms）")
        break
    return hints


def _next_command_line(
    agg: dict[str, str],
    *,
    has_error: bool,
    imu_reversed: bool,
    ringbag_only: bool,
) -> str:
    if imu_reversed or agg.get("IMU-Q") in ("FAIL", "INCONCLUSIVE"):
        return "bash tools/latency/run_sentry_bench_suite.sh imu_quat --yes  # 复验 0xB1 四元数"
    if has_error or agg.get("LINK") == "FAIL" or agg.get("PITCH") == "FAIL" or agg.get("YAW") == "FAIL":
        return "bash tools/latency/run_sentry_bench_suite.sh gate --yes  # 整改后复验电控门禁"
    if agg.get("5-POSE") in ("FAIL", "INCONCLUSIVE"):
        return "bash tools/latency/run_sentry_bench_suite.sh record-5pose  # 重录 5 姿态外参"
    if ringbag_only or agg.get("AUTOAIM") in ("WARN", "FAIL", "INCONCLUSIVE"):
        return "bash tools/latency/run_sentry_bench_suite.sh record  # 录 5 话题做闭环分锅"
    if agg.get("5-POSE", "N/A") == "N/A":
        return "bash tools/latency/run_sentry_bench_suite.sh record-5pose  # 推进 5 姿态外参验收"
    return "bash tools/latency/run_sentry_bench_suite.sh record  # 推进视觉闭环验收"


def render_report(result: dict[str, Any], *, color: bool = False, brief: bool = False) -> str:
    width = 92
    sep = "=" * width
    sub = "-" * width
    out: list[str] = []

    is_suite = bool(result.get("is_suite"))
    cases = result["cases"] if is_suite else [result]
    ff_pairs = result.get("ff_pairs", []) if is_suite else []
    has_error = bool(result.get("has_error")) if is_suite else bool(result.get("error"))

    if is_suite:
        agg = result["agg_cards"]
    else:
        agg = {k: v["status"] for k, v in result.get("cards", {}).items()}

    imu_reversed = any(
        c.get("cards", {}).get("IMU-Q", {}).get("metrics", {}).get("reversed_order", False)
        for c in cases
    )
    ringbag_only = all(c.get("ringbag_no_state", False) for c in cases) and len(cases) > 0
    elec_failed = any(agg.get(k) == "FAIL" for k in ("LINK", "IMU-Q", "PITCH", "YAW"))

    # -------- 1. 头部：元信息 + 有效门禁状态 --------
    out.append(sep)
    out.append(f"  ITL_AutoAim 诊断报告 | {result['path']}")
    out.append(f"  数据: {_build_data_header(result, cases)}")
    out.append(sub)
    active_gates = [(lbl, st, note) for lbl, st, note in _stage_gates(agg) if st != "N/A"]
    if active_gates:
        for label, st, note in active_gates:
            out.append(f"  {_pad(label, 22)} {_pad(_fmt_status(st, color), 15)} {note}")
    else:
        out.append("  门禁状态: 无有效检测阶段（全部 N/A）")
    out.append(sub)
    out.append(f"  结论: {_next_step_advice(agg, imu_reversed, ringbag_only, has_error=has_error)}")
    out.append(sep)

    # -------- 2. 套包工况总览表 + FF-AB --------
    if is_suite:
        out.append("")
        out.append("【工况总览】")
        header = (
            f"  {_pad('工况', 23)} {_pad('时长', 6, 'right')} {_pad('LINK', 6)} "
            f"{_pad('IMU-Q', 14)} {_pad('PITCH', 6)} {_pad('YAW', 6)} 关键指标"
        )
        out.append(header)
        out.append("  " + "-" * (width - 2))
        for c in cases:
            if c.get("error"):
                out.append(f"  {_pad(c['name'], 23)} {'-':>6} {_fmt_status('ERROR', color)} [ERROR / EMPTY_BAG] {c['error']}")
                continue
            cs = c["cards"]
            dur_s = f"{_case_duration_s(c):.1f}s"
            lk = cs.get("LINK", {}).get("status", "N/A")
            iq = cs.get("IMU-Q", {}).get("status", "N/A")
            pt = cs.get("PITCH", {}).get("status", "N/A")
            yw = cs.get("YAW", {}).get("status", "N/A")
            fail_tags: list[str] = []
            warn_tags: list[str] = []
            if pt == "SKIP" and yw == "SKIP":
                warn_tags.append("无控制指令(SKIP)")
            for k in ("IMU-Q", "PITCH", "YAW", "LINK"):
                if k not in cs:
                    continue
                st_k = cs[k]["status"]
                if st_k == "FAIL":
                    fail_tags.append(_compact_card_tag(k, cs[k]))
                elif st_k == "WARN":
                    warn_tags.append(_compact_card_tag(k, cs[k]))
                elif st_k == "SKIP" and not (pt == "SKIP" and yw == "SKIP"):
                    warn_tags.append(_compact_card_tag(k, cs[k]))
            tags = fail_tags + warn_tags
            summary_col = " | ".join(tags) if tags else _healthy_case_summary(cs)
            out.append(
                f"  {_pad(c['name'], 23)} {_pad(dur_s, 6, 'right')} {_pad(_fmt_status(lk, color), 6)} "
                f"{_pad(_fmt_status(iq, color), 14)} {_pad(_fmt_status(pt, color), 6)} "
                f"{_pad(_fmt_status(yw, color), 6)} {summary_col}"
            )

    if ff_pairs:
        out.append("")
        out.append("【速度前馈 A/B 对比 [FF-AB]】")
        for p in ff_pairs:
            out.append(f"  {_pad(_fmt_status(p['status'], color), 15)} {p['pair']} : {p['summary']}")
            if not brief:
                for d in p["details"]:
                    out.append(f"                  · {d}")

    # -------- 3. 分层卡片详细取证 --------
    if not brief:
        out.append("")
        out.append("【卡片明细】")
        for c in cases:
            out.append(sub)
            out.append(f"  {c['name']}  ({c['path']})")
            if c.get("error"):
                out.append(f"    {_fmt_status('ERROR', color)} [ERROR / EMPTY_BAG] {c['error']}")
                continue
            if c.get("ringbag_no_state"):
                out.append("    注: 包内无 250 Hz /gimbal/state，LINK/IMU-Q/PITCH/YAW 已跳过（需全量诊断请用 `record`）")
            for k in ("LINK", "IMU-Q", "PITCH", "YAW", "5-POSE", "AUTOAIM"):
                if k not in c["cards"]:
                    continue
                card = c["cards"][k]
                if c.get("ringbag_no_state") and card["status"] == "N/A":
                    continue
                out.append(f"    {_pad('[' + k + ']', 10)} {_pad(_fmt_status(card['status'], color), 15)} {card['summary']}")
                for d in card.get("details", []):
                    out.append(f"               · {d}")
    elif not is_suite:
        c = cases[0]
        out.append("")
        if c.get("error"):
            out.append(f"  {_fmt_status('ERROR', color)} [ERROR / EMPTY_BAG] {c['error']}")
        else:
            if c.get("ringbag_no_state"):
                out.append("  注: 包内无 250 Hz /gimbal/state，已省略 250 Hz 伺服卡片")
            for k in ("LINK", "IMU-Q", "PITCH", "YAW", "5-POSE", "AUTOAIM"):
                if k not in c.get("cards", {}):
                    continue
                card = c["cards"][k]
                if c.get("ringbag_no_state") and card["status"] == "N/A":
                    continue
                out.append(f"  {_pad('[' + k + ']', 10)} {_pad(_fmt_status(card['status'], color), 15)} {card['summary']}")

    # -------- 4. 异常与整改项 + YAML 参数参考 --------
    issues = _build_issue_summary(cases, ff_pairs, include_single_cards=(is_suite or brief))
    yaml_hints = _build_yaml_tuning_hints(cases, elec_failed=elec_failed)
    if issues:
        out.append("")
        out.append(sep)
        out.append("【异常与整改项】")
        for line in issues:
            out.append(f"  {line}")
    if yaml_hints:
        if not issues:
            out.append("")
            out.append(sep)
        else:
            out.append(sub)
        out.append("【参数参考】")
        for h in yaml_hints:
            out.append(f"  {h}")

    if not issues and not yaml_hints:
        out.append("")
        out.append(sep)
    else:
        out.append(sub)
    out.append(f"  复验命令: {_next_command_line(agg, has_error=has_error, imu_reversed=imu_reversed, ringbag_only=ringbag_only)}")
    out.append(sep)

    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# 跨版本对比引擎 (analyze_sentry_bag.py diff <baseline> <current|latest>)
# ---------------------------------------------------------------------------

_DIFF_ANSI = {
    "IMPROVED": "\033[1;32m",
    "REGRESSION": "\033[1;31m",
    "SAME": "\033[0;37m",
    "CHANGED": "\033[1;33m",
}


def _fmt_diff_tag(verdict: str, color: bool) -> str:
    tag = f"[{verdict}]"
    if not color:
        return tag
    code = _DIFF_ANSI.get(verdict, "")
    return f"{code}{tag}{_ANSI['RESET']}" if code else tag


def _extract_case_metrics(case_res: dict[str, Any]) -> list[dict[str, Any]]:
    """从单个工况诊断结果提取可用于跨版本对比的结构化定量指标。"""
    cards = case_res.get("cards") or {}
    out: list[dict[str, Any]] = []

    def _add(
        key: str,
        label: str,
        val: Optional[float],
        unit: str,
        mode: str,
        tol: float,
        fmt: str = "{:.2f}",
        allow_inf: bool = False,
    ) -> None:
        if val is None:
            return
        fv = float(val)
        if math.isnan(fv) or (math.isinf(fv) and not allow_inf):
            return
        out.append({
            "key": key,
            "label": label,
            "val": fv,
            "unit": unit,
            "mode": mode,  # lower | higher | abs_lower | target_one
            "tol": float(tol),
            "fmt": fmt,
        })

    im = (cards.get("IMU-Q") or {}).get("metrics") or {}
    if (cards.get("IMU-Q") or {}).get("status") in ("PASS", "WARN", "FAIL"):
        _add("imu_zyx_mean", "IMU ZYX均值", im.get("e_zyx_mean_deg"), "°", "lower", 0.20)
        _add("imu_zyx_max", "IMU ZYX最大", im.get("e_zyx_max_deg"), "°", "lower", 0.30)

    lk = (cards.get("LINK") or {}).get("metrics") or {}
    if "hz" in lk:
        _add("link_max_gap", "链路最大gap", lk.get("max_gap_ms"), "ms", "lower", 2.0, "{:.1f}")

    pm = (cards.get("PITCH") or {}).get("metrics") or {}
    if "worst_static_err_deg" in pm:
        _add("p_static", "Pitch最坏静差", pm.get("worst_static_err_deg"), "°", "abs_lower", 0.10, "{:+.2f}")
    if "worst_t90_s" in pm:
        _add("p_t90", "Pitch阶跃t90", pm.get("worst_t90_s"), "s", "lower", 0.05, allow_inf=True)
    if "worst_stall_ms" in pm and pm.get("worst_stall_ms", 0.0) > 0.0:
        _add("p_stall", "Pitch黏滑卡停", pm.get("worst_stall_ms"), "ms", "lower", 20.0, "{:.0f}")
    if "micro_step" in pm:
        _add("p_micro_ratio", "Pitch微步跨度比", pm["micro_step"].get("span_ratio"), "x", "target_one", 0.08)
    if "sine" in pm:
        sn = pm["sine"]
        _add("p_sine_lag", "Pitch正弦滞后", sn.get("lag_ms"), "ms", "abs_lower", 8.0, "{:+.1f}")
        _add("p_sine_gain", "Pitch正弦增益", sn.get("gain"), "x", "target_one", 0.05)
        _add("p_sine_thd", "Pitch正弦THD", sn.get("thd_pct"), "%", "lower", 1.0, "{:.1f}")
    if "coupling" in pm:
        _add("p_coupling", "Yaw→Pitch耦合", pm["coupling"].get("dyn_pp_deg"), "°", "lower", 0.15)

    ym = (cards.get("YAW") or {}).get("metrics") or {}
    if "step" in ym:
        sy = ym["step"]
        _add("y_step_t90", "Yaw阶跃t90", sy.get("worst_t90_s"), "s", "lower", 0.05, allow_inf=True)
        _add("y_step_vmax", "Yaw阶跃峰值速度", sy.get("min_peak_vel_rads"), "rad/s", "higher", 0.30)
        _add("y_step_tail", "Yaw阶跃最大残差", sy.get("worst_tail_err_abs_deg"), "°", "lower", 0.15)
    if "micro_step" in ym:
        _add("y_micro_ratio", "Yaw微步跨度比", ym["micro_step"].get("span_ratio"), "x", "target_one", 0.08)
    if "sine" in ym:
        sn = ym["sine"]
        _add("y_sine_lag", "Yaw正弦滞后", sn.get("lag_ms"), "ms", "abs_lower", 8.0, "{:+.1f}")
        _add("y_sine_gain", "Yaw正弦增益", sn.get("gain"), "x", "target_one", 0.05)
        _add("y_sine_thd", "Yaw正弦THD", sn.get("thd_pct"), "%", "lower", 1.0, "{:.1f}")
    if "spin_track" in ym:
        sp = ym["spin_track"]
        _add("y_spin_ratio", "Yaw换板追踪比", sp.get("eff_ratio"), "x", "target_one", 0.08)
        _add("y_spin_lag", "Yaw换板滞后", sp.get("xcorr_lag_ms"), "ms", "abs_lower", 10.0, "{:+.0f}")
    if "m_peak" in ym:
        _add("y_mpeak_pct", "Yaw反刹双峰率", ym["m_peak"].get("ratio", 0.0) * 100.0, "%", "lower", 5.0, "{:.0f}")
    if "cruise" in ym:
        _add("y_cruise_lag", "Yaw匀速滞后", ym["cruise"].get("lag_ms"), "ms", "abs_lower", 8.0, "{:+.1f}")
        _add("y_cruise_surges", "Yaw匀速突冲", ym["cruise"].get("avg_surges"), "次", "lower", 0.5, "{:.1f}")
        _add("y_cruise_ripple", "Yaw匀速纹波", ym["cruise"].get("max_ripple_pct"), "%", "lower", 3.0, "{:.1f}")
    if "hysteresis_deg" in ym:
        _add("y_hyst", "Yaw滞回半宽", ym.get("hysteresis_deg"), "°", "lower", 0.05)

    p5 = (cards.get("5-POSE") or {}).get("metrics") or {}
    if "diam_cm" in p5:
        _add("pose5_diam", "5-POSE 3D直径", p5.get("diam_cm"), "cm", "lower", 0.50)

    return out


def _judge_metric_change(v_old: float, v_new: float, mode: str, tol: float) -> str:
    """判定标量指标变化方向: IMPROVED / REGRESSION / SAME（支持 +inf 达标/失标跳变）。"""
    o_inf, n_inf = math.isinf(v_old), math.isinf(v_new)
    if o_inf and n_inf:
        return "SAME"
    if o_inf or n_inf:
        if mode in ("lower", "abs_lower", "target_one"):
            return "IMPROVED" if o_inf else "REGRESSION"
        if mode == "higher":
            return "IMPROVED" if (n_inf and v_new > 0) else "REGRESSION"
        return "SAME"
    if mode == "lower":
        d = v_new - v_old
        if d <= -tol:
            return "IMPROVED"
        if d >= tol:
            return "REGRESSION"
        return "SAME"
    if mode == "higher":
        d = v_new - v_old
        if d >= tol:
            return "IMPROVED"
        if d <= -tol:
            return "REGRESSION"
        return "SAME"
    if mode == "abs_lower":
        d = abs(v_new) - abs(v_old)
        if d <= -tol:
            return "IMPROVED"
        if d >= tol:
            return "REGRESSION"
        return "SAME"
    if mode == "target_one":
        d = abs(v_new - 1.0) - abs(v_old - 1.0)
        if d <= -tol:
            return "IMPROVED"
        if d >= tol:
            return "REGRESSION"
        return "SAME"
    return "SAME"


def _judge_status_change(s_old: str, s_new: str) -> str:
    r_old = _STATUS_RANK.get(s_old, 0)
    r_new = _STATUS_RANK.get(s_new, 0)
    if s_old == s_new:
        return "SAME"
    if s_old in ("N/A", "SKIP", "INCONCLUSIVE") or s_new in ("N/A", "SKIP", "INCONCLUSIVE"):
        return "CHANGED"
    return "IMPROVED" if r_new < r_old else "REGRESSION"


def compare_results(base_res: dict[str, Any], curr_res: dict[str, Any]) -> dict[str, Any]:
    """比较两次诊断结果（支持套包 vs 套包、单包 vs 单包，以及套包 vs 单工况同口径精准对齐）。"""
    base_is_suite = bool(base_res.get("is_suite"))
    curr_is_suite = bool(curr_res.get("is_suite"))

    # 先对齐工况列表，套包 vs 单工况混传命中子工况时顶部 gate_changes 同步按该子工况 cards 对比
    matched_suite_case: Optional[dict[str, Any]] = None
    if base_is_suite and curr_is_suite:
        base_map = {c.get("canon_name", _canonical_case_name(c["name"])): c for c in base_res["cases"]}
        curr_map = {c.get("canon_name", _canonical_case_name(c["name"])): c for c in curr_res["cases"]}
        ordered_keys = list(curr_map.keys()) + [k for k in base_map.keys() if k not in curr_map]
        aligned: list[tuple[str, Optional[dict[str, Any]], Optional[dict[str, Any]]]] = [
            (k, base_map.get(k), curr_map.get(k)) for k in ordered_keys
        ]
    elif base_is_suite != curr_is_suite:
        suite_res = base_res if base_is_suite else curr_res
        single_res = curr_res if base_is_suite else base_res
        single_raw_name = str(single_res.get("name") or Path(str(single_res.get("path", "single"))).name)
        single_canon = _canonical_case_name(single_raw_name)
        for c in suite_res.get("cases") or []:
            c_canon = c.get("canon_name", _canonical_case_name(c["name"]))
            if c_canon == single_canon or c["name"] == single_raw_name:
                matched_suite_case = c
                break
        if base_is_suite:
            aligned = [(single_canon[:20], matched_suite_case, single_res)]
        else:
            aligned = [(single_canon[:20], single_res, matched_suite_case)]
    else:
        cname_single = str(curr_res.get("name", "curr"))
        if len(cname_single) > 20:
            cname_single = _canonical_case_name(cname_single)[:20]
        aligned = [(cname_single, base_res, curr_res)]

    def _agg_from(res: dict[str, Any], is_suite: bool, matched_override: Optional[dict[str, Any]]) -> dict[str, str]:
        if is_suite and matched_override is not None:
            return {k: v["status"] for k, v in (matched_override.get("cards") or {}).items()}
        return res["agg_cards"] if is_suite else {k: v["status"] for k, v in (res.get("cards") or {}).items()}

    base_agg = _agg_from(base_res, base_is_suite, matched_suite_case if base_is_suite else None)
    curr_agg = _agg_from(curr_res, curr_is_suite, matched_suite_case if curr_is_suite else None)

    base_gates = {lbl: st for lbl, st, _ in _stage_gates(base_agg)}
    curr_gates = {lbl: st for lbl, st, _ in _stage_gates(curr_agg)}
    gate_changes: list[dict[str, str]] = []
    for lbl in base_gates:
        so, sn = base_gates[lbl], curr_gates.get(lbl, "N/A")
        if so == "N/A" and sn == "N/A":
            continue
        gate_changes.append({
            "label": lbl,
            "old": so,
            "new": sn,
            "verdict": _judge_status_change(so, sn),
        })

    metric_rows: list[dict[str, Any]] = []
    only_in_base: list[str] = []
    only_in_curr: list[str] = []

    for cname, bc, cc in aligned:
        if bc is None:
            only_in_curr.append(cname)
            continue
        if cc is None:
            only_in_base.append(cname)
            continue
        if bc.get("error") or cc.get("error"):
            continue
        bm = {m["key"]: m for m in _extract_case_metrics(bc)}
        cm = {m["key"]: m for m in _extract_case_metrics(cc)}
        # 保留双方共有的指标；若某一方在步进/卡停为 0 时缺失（例如 worst_stall_ms 从 824 -> 0），按 0 补齐对比
        all_keys = list(bm.keys()) + [k for k in cm.keys() if k not in bm]
        for k in all_keys:
            if k in bm and k in cm:
                mo, mn = bm[k], cm[k]
                v_old, v_new = mo["val"], mn["val"]
            elif k == "p_stall":
                ref = bm.get(k) or cm[k]
                v_old = bm[k]["val"] if k in bm else 0.0
                v_new = cm[k]["val"] if k in cm else 0.0
                mo = ref
            else:
                continue
            verdict = _judge_metric_change(v_old, v_new, mo["mode"], mo["tol"])
            delta_val = 0.0 if (math.isinf(v_old) and math.isinf(v_new)) else (v_new - v_old)
            metric_rows.append({
                "case": cname,
                "key": k,
                "label": mo["label"],
                "unit": mo["unit"],
                "fmt": mo["fmt"],
                "old": v_old,
                "new": v_new,
                "delta": delta_val,
                "verdict": verdict,
            })

    regressions = [r for r in metric_rows if r["verdict"] == "REGRESSION"]
    improvements = [r for r in metric_rows if r["verdict"] == "IMPROVED"]
    return {
        "base_path": base_res["path"],
        "curr_path": curr_res["path"],
        "gate_changes": gate_changes,
        "metric_rows": metric_rows,
        "regressions": regressions,
        "improvements": improvements,
        "only_in_base": only_in_base,
        "only_in_curr": only_in_curr,
    }


def render_diff_report(diff_res: dict[str, Any], *, color: bool = False) -> str:
    width = 92
    sep = "=" * width
    sub = "-" * width
    out: list[str] = [
        sep,
        "  ITL_AutoAim 跨版本对比报告 (Before -> After)",
        f"  基线 (Base): {diff_res['base_path']}",
        f"  当前 (Curr): {diff_res['curr_path']}",
        sub,
    ]
    for g in diff_res["gate_changes"]:
        out.append(
            f"  {_pad(g['label'], 22)} {_pad(_fmt_status(g['old'], color), 14)} -> "
            f"{_pad(_fmt_status(g['new'], color), 14)} {_fmt_diff_tag(g['verdict'], color)}"
        )
    out.append(sub)
    n_reg = len(diff_res["regressions"])
    n_imp = len(diff_res["improvements"])
    out.append(f"  汇总: 退化 {n_reg} 项 | 改善 {n_imp} 项 | 共对比 {len(diff_res['metric_rows'])} 项指标")
    out.append(sep)

    def _fmt_val(v: float, fmt: str, unit: str) -> str:
        return "inf" if math.isinf(v) else (fmt.format(v) + unit)

    def _fmt_delta(d: float, unit: str) -> str:
        if math.isinf(d):
            return "+inf" if d > 0 else "-inf"
        return f"{d:+.2f}{unit}"

    if diff_res["regressions"]:
        out.append("")
        out.append("【退化项 REGRESSION（优先发给电控排查）】")
        for r in diff_res["regressions"]:
            vo = _fmt_val(r["old"], r["fmt"], r["unit"])
            vn = _fmt_val(r["new"], r["fmt"], r["unit"])
            dv = _fmt_delta(r["delta"], r["unit"])
            out.append(
                f"  · {_pad(r['case'], 20)} {_pad(r['label'], 16)} {vo:>10} -> {vn:<10} "
                f"(Δ{dv}) {_fmt_diff_tag('REGRESSION', color)}"
            )

    if diff_res["improvements"]:
        out.append("")
        out.append("【改善项 IMPROVED】")
        for r in diff_res["improvements"]:
            vo = _fmt_val(r["old"], r["fmt"], r["unit"])
            vn = _fmt_val(r["new"], r["fmt"], r["unit"])
            dv = _fmt_delta(r["delta"], r["unit"])
            out.append(
                f"  · {_pad(r['case'], 20)} {_pad(r['label'], 16)} {vo:>10} -> {vn:<10} "
                f"(Δ{dv}) {_fmt_diff_tag('IMPROVED', color)}"
            )

    if diff_res["metric_rows"]:
        out.append("")
        out.append("【全量指标对照表】")
        out.append(
            f"  {_pad('工况', 20)} {_pad('指标', 16)} {_pad('基线', 10, 'right')} "
            f"{_pad('当前', 10, 'right')} {_pad('变化', 11, 'right')}  判定"
        )
        out.append("  " + "-" * (width - 2))
        for r in diff_res["metric_rows"]:
            vo = _fmt_val(r["old"], r["fmt"], r["unit"])
            vn = _fmt_val(r["new"], r["fmt"], r["unit"])
            dv = _fmt_delta(r["delta"], r["unit"])
            out.append(
                f"  {_pad(r['case'], 20)} {_pad(r['label'], 16)} {_pad(vo, 10, 'right')} "
                f"{_pad(vn, 10, 'right')} {_pad(dv, 11, 'right')}  {_fmt_diff_tag(r['verdict'], color)}"
            )

    if diff_res["only_in_base"] or diff_res["only_in_curr"]:
        out.append("")
        if diff_res["only_in_base"]:
            out.append("  仅基线包含工况: " + ", ".join(diff_res["only_in_base"]))
        if diff_res["only_in_curr"]:
            out.append("  仅当前包含工况: " + ", ".join(diff_res["only_in_curr"]))

    out.append(sep)
    return "\n".join(out) + "\n"


def _analyze_target_path(
    target_path: Path,
    *,
    check_5pose: bool = False,
    decision_speed: float = 7.0,
) -> tuple[dict[str, Any], Path]:
    """统一按路径自动路由到单包或整批套包分析，返回 (result, default_report_path)。"""
    if target_path.is_file() or _resolve_db3_files(target_path):
        result = analyze_single_bag(target_path, check_5pose=check_5pose, decision_speed=decision_speed)
        save_target = (target_path.parent if target_path.is_file() else target_path) / "REPORT.txt"
        return result, save_target
    if _find_suite_subdirs(target_path):
        result = analyze_suite_dir(target_path, check_5pose=check_5pose, decision_speed=decision_speed)
        return result, target_path / "REPORT.txt"
    result = analyze_single_bag(target_path, check_5pose=check_5pose, decision_speed=decision_speed)
    save_target = target_path / "REPORT.txt" if target_path.is_dir() else (target_path.parent / "REPORT.txt")
    return result, save_target


def _resolve_target_arg(target_arg: str, repo_root: Path) -> tuple[Optional[Path], bool]:
    if target_arg == "latest":
        roots = [repo_root / "bags"]
        cwd_bags = Path.cwd() / "bags"
        if cwd_bags.resolve() != (repo_root / "bags").resolve():
            roots.insert(0, cwd_bags)
        found = find_latest_target(roots)
        return found, True
    p = Path(target_arg)
    return (p if p.exists() else None), False


def _run_diff_cli(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(
        prog="analyze_sentry_bag.py diff",
        description="对比两次录包/套包的门禁迁移与全部定量指标变化（Before -> After）",
    )
    p.add_argument("baseline", help="基线录包/套包路径")
    p.add_argument("current", nargs="?", default="latest", help="当前录包/套包路径（默认 latest）")
    p.add_argument("--check-5pose", action="store_true", help="强制启用 5-POSE 卡片对比")
    p.add_argument("--decision-speed", type=float, default=7.0, help="视觉闭环高速/低速分档阈值 rad/s")
    p.add_argument("--report", default=None, help="写入纯文本对比报告到指定路径")
    p.add_argument("--no-color", action="store_true", help="禁用 ANSI 终端着色")
    args = p.parse_args(argv)

    repo_root = Path(_THIS_DIR).resolve().parents[1]
    base_path, _ = _resolve_target_arg(args.baseline, repo_root)
    if base_path is None:
        sys.stderr.write(f"[ERROR] 基线路径不存在: {args.baseline}\n")
        return 2
    curr_path, curr_from_latest = _resolve_target_arg(args.current or "latest", repo_root)
    if curr_path is None:
        sys.stderr.write(f"[ERROR] 当前路径不存在或未找到 latest: {args.current}\n")
        return 2
    if curr_from_latest:
        mtime_str = datetime.fromtimestamp(curr_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        print(f"解析 current=latest -> {curr_path} (修改时间: {mtime_str})")
    if base_path.resolve() == curr_path.resolve():
        sys.stderr.write(f"[WARN] baseline 与 current 指向同一路径: {base_path}\n")

    base_res, _ = _analyze_target_path(base_path, check_5pose=args.check_5pose, decision_speed=args.decision_speed)
    curr_res, _ = _analyze_target_path(curr_path, check_5pose=args.check_5pose, decision_speed=args.decision_speed)
    diff_res = compare_results(base_res, curr_res)

    use_color = (not args.no_color) and sys.stdout.isatty()
    sys.stdout.write(render_diff_report(diff_res, color=use_color))

    if args.report is not None:
        rp = Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(render_diff_report(diff_res, color=False), encoding="utf-8")
        print(f"已写入纯文本对比报告: {rp}")
    return 0


# ---------------------------------------------------------------------------
# CLI 主入口
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="哨兵五阶段台架与真视觉闭环统一离线红绿灯分锅诊断工具（默认只读不覆写历史 REPORT.txt；支持 diff <base> <curr|latest>）"
    )
    p.add_argument(
        "target",
        nargs="?",
        default="latest",
        help="rosbag2 目录 / .db3 文件 / 单工况目录 / 整批套包目录，或省略/传 latest 自动查找最新包（亦可用首参 diff 进入跨版本对比）",
    )
    p.add_argument("--check-5pose", action="store_true", help="强制启用 Stage 2B 5 姿态静态外参验收卡片")
    p.add_argument("--brief", action="store_true", help="精简输出（省略逐包详细卡片明细，保留门禁、总览表与异常汇总）")
    p.add_argument("--save-report", action="store_true", help="显式将纯文本报告写入 <目标目录>/REPORT.txt（默认只读不落盘）")
    p.add_argument("--report", default=None, help="写入纯文本报告到指定路径")
    p.add_argument("--decision-speed", type=float, default=7.0, help="视觉闭环高速/低速分档阈值 rad/s（默认 7.0）")
    p.add_argument("--no-color", action="store_true", help="禁用 ANSI 终端着色")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "diff":
        return _run_diff_cli(raw_argv[1:])

    parser = build_arg_parser()
    args = parser.parse_args(raw_argv)

    repo_root = Path(_THIS_DIR).resolve().parents[1]
    target_arg = args.target or "latest"
    target_path, resolved_from_latest = _resolve_target_arg(target_arg, repo_root)
    if target_path is None:
        if resolved_from_latest:
            sys.stderr.write("[ERROR] 未在 bags/ 下找到任何有效 rosbag 或套包目录。\n")
        else:
            sys.stderr.write(f"[ERROR] 路径不存在: {target_arg}\n")
        return 2

    if resolved_from_latest:
        mtime_str = datetime.fromtimestamp(target_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        print(f"解析 latest -> {target_path} (修改时间: {mtime_str})")

    # 判断是单包还是整批套包目录（CLI 默认只读不覆写历史 REPORT.txt）
    result, save_target = _analyze_target_path(
        target_path,
        check_5pose=args.check_5pose,
        decision_speed=args.decision_speed,
    )

    use_color = (not args.no_color) and sys.stdout.isatty()
    text_term = render_report(result, color=use_color, brief=args.brief)
    sys.stdout.write(text_term)

    report_path: Optional[Path] = None
    if args.report is not None:
        report_path = Path(args.report)
    elif args.save_report:
        report_path = save_target

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        plain = render_report(result, color=False, brief=False)
        report_path.write_text(plain, encoding="utf-8")
        print(f"已写入纯文本报告: {report_path}")

    has_err = bool(result.get("has_error")) if result.get("is_suite") else bool(result.get("error"))
    return 1 if has_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
