#!/usr/bin/env python3
"""哨兵台架纯数学无状态轨迹库、四元数同源数学工具与内置预设表（零 ROS 依赖）。

设计要点
--------
1. 纯函数采样：`TrajectoryGenerator.sample(t)` 不读写任何随调用顺序变化的实例状态，
   乱序采样与顺序采样逐位一致；`spin` 原地解析计算、`move_spin` 预建只读换板时刻表。
2. 硬件符号约定（对齐 SERIAL_PROTOCOL_V4.md）：Pitch 抬头为负、低头为正，
   绝对硬红线 [-28°, +20°]，默认软限位 [-22°, +15°]。
3. 严格异常分层：
   - `ConfigArgError(ValueError)`：静态 CLI / 参数白名单错误（CLI 退出码 2，套包中止）；
   - `SafetyPrecheckError(ValueError)`：运行期依赖当前锚点的物理安全预检失败（CLI 退出码 10，套包跳过继续）。
4. 同源四元数工具：`quat_to_rotmat`、`rotmat_zyx`、`rotmat_rev_yz`、`rotmat_angle_diff_deg`、
   `rotmat_to_zyx_eulers`、`quat_order_separation_deg` 供在线拦截与离线体检共用。
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, fields
from typing import Any, Optional, Sequence

import numpy as np

# 硬件安全常量（单位：deg / rad/s / s）
HARD_PITCH_MIN_DEG = -28.0       # 抬头（负）绝对红线
HARD_PITCH_MAX_DEG = 20.0        # 低头（正）绝对红线
DEFAULT_PITCH_MIN_DEG = -22.0    # 默认抬头软限位
DEFAULT_PITCH_MAX_DEG = 15.0     # 默认低头软限位
HARD_MAX_YAW_VEL = 8.0           # rad/s
DEFAULT_MAX_YAW_VEL = 6.0        # rad/s（哨兵契约 §4.1 建议）
HARD_MAX_PITCH_VEL = 5.0         # rad/s
DEFAULT_MAX_PITCH_VEL = 3.0      # rad/s
HARD_MAX_PITCH_STEP_DEG = 10.0   # 契约 §5.2：Pitch 仅允许小幅单向偏置阶跃
DEFAULT_RX_TIMEOUT_S = 0.25      # BL-16 P0：运行期反馈断流看门狗
RAMP_SEC = 0.5                   # 余弦平方软启动时长
FADE_OUT_SEC = 0.5               # 正弦/双频尾段软淡出归锚时长
SPIN_VEL_FF_RAMP_SEC = 0.05      # 换板速度前馈软渐入（对齐 Planner）

DEFAULT_MICRO_LEVELS_DEG: tuple[float, ...] = (0.3, -0.3, 0.6, -0.6, 1.0, -1.0, 2.0, -2.0)

MODES: tuple[str, ...] = (
    "static_hold",
    "step",
    "micro_step",
    "sine",
    "cruise",
    "spin",
    "dualsine",
    "wrap",
    "imu_quat",
)


class ConfigArgError(ValueError):
    """CLI 参数或跨模式参数白名单校验错误（CLI 退出码 2）。"""


class SafetyPrecheckError(ValueError):
    """依赖当前云台锚点的物理安全预检失败（CLI 退出码 10）。"""


# ---------------------------------------------------------------------------
# 基础角度与窗函数
# ---------------------------------------------------------------------------


def wrap_pi(angle: float) -> float:
    """将弧度角规范化到 (-pi, pi]（对齐 SERIAL_PROTOCOL_V4.md §6.2）。"""
    res = math.remainder(angle, 2.0 * math.pi)
    if res <= -math.pi:
        res += 2.0 * math.pi
    return res


def valid_gimbal_state(yaw: float, pitch: float, yaw_vel: float, pitch_vel: float) -> bool:
    """校验上行 GimbalState 角度与角速度有限且在物理合理区间内。"""
    vals = (yaw, pitch, yaw_vel, pitch_vel)
    if not all(math.isfinite(v) for v in vals):
        return False
    return abs(yaw) <= (2.0 * math.pi + 0.1) and abs(pitch) <= math.radians(40.0)


def raised_cosine_env(t: float, ramp_s: float = RAMP_SEC) -> tuple[float, float]:
    """余弦平方软启动包络 e(t) 及解析导数 de/dt，t in [0, ramp_s] 连续零跳变。"""
    if ramp_s <= 0.0 or t >= ramp_s:
        return 1.0, 0.0
    if t <= 0.0:
        return 0.0, 0.0
    u = t / ramp_s
    env = 0.5 * (1.0 - math.cos(math.pi * u))
    env_dot = 0.5 * (math.pi / ramp_s) * math.sin(math.pi * u)
    return env, env_dot


def compute_return_home_duration(
    dy: float,
    dp: float,
    max_yaw_vel: float = DEFAULT_MAX_YAW_VEL,
    max_pitch_vel: float = DEFAULT_MAX_PITCH_VEL,
) -> float:
    """计算低速归中 raised_cosine_env 时长，确保峰值速度严格 <= 30°/s 且不超用户限速。"""
    if not (math.isfinite(dy) and math.isfinite(dp)):
        raise ConfigArgError("归中角位移必须为有限实数")
    if not (math.isfinite(max_yaw_vel) and max_yaw_vel > 0.0 and math.isfinite(max_pitch_vel) and max_pitch_vel > 0.0):
        raise ConfigArgError("归中速度上限必须为有限正数")
    max_yv = min(math.radians(30.0), float(max_yaw_vel))
    max_pv = min(math.radians(30.0), float(max_pitch_vel))
    return max(0.5, 0.5 * math.pi * abs(dy) / max_yv, 0.5 * math.pi * abs(dp) / max_pv)


def raised_cosine_window(
    t: float,
    duration: float,
    ramp_in: float = RAMP_SEC,
    ramp_out: float = FADE_OUT_SEC,
) -> tuple[float, float]:
    """两端 C1 连续余弦平方窗 w(t) 与解析导数 dw/dt（起止均平滑归零、归锚）。"""
    if duration <= 0.0 or t <= 0.0 or t >= duration:
        return 0.0, 0.0
    r_in = min(max(0.0, ramp_in), 0.45 * duration)
    r_out = min(max(0.0, ramp_out), 0.45 * duration)
    if r_in > 0.0 and t < r_in:
        u = t / r_in
        env = 0.5 * (1.0 - math.cos(math.pi * u))
        env_dot = 0.5 * (math.pi / r_in) * math.sin(math.pi * u)
        return env, env_dot
    if r_out > 0.0 and t > duration - r_out:
        u = (duration - t) / r_out
        env = 0.5 * (1.0 - math.cos(math.pi * u))
        env_dot = -0.5 * (math.pi / r_out) * math.sin(math.pi * u)
        return env, env_dot
    return 1.0, 0.0


# ---------------------------------------------------------------------------
# 同源纯 NumPy 四元数与旋转矩阵工具（在线拦截 + 离线体检共用）
# ---------------------------------------------------------------------------


def quat_order_separation_deg(yaw_rad: Any, pitch_rad: Any) -> Any:
    """精确理论分离度：Rz(y)·Ry(p) 与 Ry(p)·Rz(y) 的 3D 轴角差（deg）。

    公式: 4 * asin(min(1, |sin(yaw/2) * sin(pitch/2)|)) (deg)。
    支持标量（返回 float）或 NumPy 数组（返回 np.ndarray）。
    """
    if np.isscalar(yaw_rad) and np.isscalar(pitch_rad):
        s = min(1.0, abs(math.sin(0.5 * float(yaw_rad)) * math.sin(0.5 * float(pitch_rad))))
        return math.degrees(4.0 * math.asin(s))
    y = np.asarray(yaw_rad, dtype=float)
    p = np.asarray(pitch_rad, dtype=float)
    s = np.clip(np.abs(np.sin(0.5 * y) * np.sin(0.5 * p)), 0.0, 1.0)
    return np.degrees(4.0 * np.arcsin(s))


def quat_to_rotmat(w: Any, x: Any, y: Any, z: Any) -> np.ndarray:
    """四元数 (w, x, y, z) 转旋转矩阵，支持标量 -> (3, 3) 或 1D 数组 -> (N, 3, 3)。"""
    scalar = all(np.isscalar(v) for v in (w, x, y, z))
    wa = np.atleast_1d(np.asarray(w, dtype=float))
    xa = np.atleast_1d(np.asarray(x, dtype=float))
    ya = np.atleast_1d(np.asarray(y, dtype=float))
    za = np.atleast_1d(np.asarray(z, dtype=float))
    norm = np.sqrt(wa * wa + xa * xa + ya * ya + za * za)
    safe = np.where(norm > 1e-12, norm, 1.0)
    wn, xn, yn, zn = wa / safe, xa / safe, ya / safe, za / safe

    n = len(wn)
    R = np.empty((n, 3, 3), dtype=float)
    R[:, 0, 0] = 1.0 - 2.0 * (yn * yn + zn * zn)
    R[:, 0, 1] = 2.0 * (xn * yn - zn * wn)
    R[:, 0, 2] = 2.0 * (xn * zn + yn * wn)
    R[:, 1, 0] = 2.0 * (xn * yn + zn * wn)
    R[:, 1, 1] = 1.0 - 2.0 * (xn * xn + zn * zn)
    R[:, 1, 2] = 2.0 * (yn * zn - xn * wn)
    R[:, 2, 0] = 2.0 * (xn * zn - yn * wn)
    R[:, 2, 1] = 2.0 * (yn * zn + xn * wn)
    R[:, 2, 2] = 1.0 - 2.0 * (xn * xn + yn * yn)
    return R[0] if scalar else R


def rotmat_zyx(yaw: Any, pitch: Any, roll: Any = 0.0) -> np.ndarray:
    """标准 ZYX 旋转矩阵 R_z(yaw) @ R_y(pitch) @ R_x(roll)。"""
    scalar = np.isscalar(yaw) and np.isscalar(pitch) and np.isscalar(roll)
    ya, pa, ra = np.broadcast_arrays(
        np.atleast_1d(np.asarray(yaw, dtype=float)),
        np.atleast_1d(np.asarray(pitch, dtype=float)),
        np.atleast_1d(np.asarray(roll, dtype=float)),
    )
    cy, sy = np.cos(ya), np.sin(ya)
    cp, sp = np.cos(pa), np.sin(pa)
    cr, sr = np.cos(ra), np.sin(ra)
    n = len(ya)
    R = np.empty((n, 3, 3), dtype=float)
    R[:, 0, 0] = cy * cp
    R[:, 0, 1] = cy * sp * sr - sy * cr
    R[:, 0, 2] = cy * sp * cr + sy * sr
    R[:, 1, 0] = sy * cp
    R[:, 1, 1] = sy * sp * sr + cy * cr
    R[:, 1, 2] = sy * sp * cr - cy * sr
    R[:, 2, 0] = -sp
    R[:, 2, 1] = cp * sr
    R[:, 2, 2] = cp * cr
    return R[0] if scalar else R


def rotmat_rev_yz(yaw: Any, pitch: Any, roll: Any = 0.0) -> np.ndarray:
    """反序旋转矩阵 R_y(pitch) @ R_z(yaw) @ R_x(roll)（用于检验 0xB1 四元数反序）。"""
    scalar = np.isscalar(yaw) and np.isscalar(pitch) and np.isscalar(roll)
    ya, pa, ra = np.broadcast_arrays(
        np.atleast_1d(np.asarray(yaw, dtype=float)),
        np.atleast_1d(np.asarray(pitch, dtype=float)),
        np.atleast_1d(np.asarray(roll, dtype=float)),
    )
    cy, sy = np.cos(ya), np.sin(ya)
    cp, sp = np.cos(pa), np.sin(pa)
    cr, sr = np.cos(ra), np.sin(ra)
    # R_y(p) @ R_z(y) = [[cp*cy, -cp*sy, sp], [sy, cy, 0], [-sp*cy, sp*sy, cp]]
    # 再右乘 R_x(r)
    n = len(ya)
    R = np.empty((n, 3, 3), dtype=float)
    R[:, 0, 0] = cp * cy
    R[:, 0, 1] = -cp * sy * cr + sp * sr
    R[:, 0, 2] = cp * sy * sr + sp * cr
    R[:, 1, 0] = sy
    R[:, 1, 1] = cy * cr
    R[:, 1, 2] = -cy * sr
    R[:, 2, 0] = -sp * cy
    R[:, 2, 1] = sp * sy * cr + cp * sr
    R[:, 2, 2] = -sp * sy * sr + cp * cr
    return R[0] if scalar else R


def rotmat_angle_diff_deg(R1: np.ndarray, R2: np.ndarray) -> Any:
    """两个旋转矩阵之间的 3D 轴角差（deg），支持 (3,3) 或 (N,3,3)。"""
    a1 = np.asarray(R1, dtype=float)
    a2 = np.asarray(R2, dtype=float)
    if a1.ndim == 2 and a2.ndim == 2:
        tr = float(np.sum(a1 * a2))
        c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
        return math.degrees(math.acos(c))
    tr = np.sum(a1 * a2, axis=(-2, -1))
    c = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
    return np.degrees(np.arccos(c))


def rotmat_to_zyx_eulers(R: np.ndarray) -> tuple[Any, Any, Any]:
    """将旋转矩阵按标准 ZYX (R_z(y) R_y(p) R_x(r)) 分解为 (yaw, pitch, roll) 弧度。"""
    arr = np.asarray(R, dtype=float)
    if arr.ndim == 2:
        pitch = math.asin(max(-1.0, min(1.0, float(-arr[2, 0]))))
        yaw = math.atan2(float(arr[1, 0]), float(arr[0, 0]))
        roll = math.atan2(float(arr[2, 1]), float(arr[2, 2]))
        return yaw, pitch, roll
    pitch = np.arcsin(np.clip(-arr[:, 2, 0], -1.0, 1.0))
    yaw = np.arctan2(arr[:, 1, 0], arr[:, 0, 0])
    roll = np.arctan2(arr[:, 2, 1], arr[:, 2, 2])
    return yaw, pitch, roll


# ---------------------------------------------------------------------------
# 配置、参数白名单与轨迹数据结构
# ---------------------------------------------------------------------------


@dataclass
class BenchConfig:
    mode: str = "sine"
    axis: str = "yaw"                       # yaw / pitch（step/micro_step/sine/cruise 使用）
    duration_s: float = 15.0
    tx_rate_hz: float = 100.0
    ff_vel: bool = False                    # 是否下发 yaw_vel/pitch_vel 速度前馈

    # 通用幅值 / 频率 / 保持时间
    amp_deg: Optional[float] = None         # None 时按 mode + axis 取安全默认值
    freq_hz: Optional[float] = None         # None 时按 mode 取安全默认值
    hold_sec: Optional[float] = None        # None 时按 mode 取默认（step/static_hold: 2.0, micro_step: 1.5, imu_quat: 1.6）
    transition_sec: float = 1.0             # static_hold / imu_quat 平滑过渡时长
    pitch_levels_deg: Optional[tuple[float, ...]] = None  # static_hold 自定义绝对俯仰台阶
    micro_levels_deg: Optional[tuple[float, ...]] = None  # micro_step 自定义小幅阶梯（deg）

    # cruise 参数
    speed_deg_s: Optional[float] = None     # None 时按 axis 取安全默认值
    accel_sec: float = 0.30
    pause_sec: float = 0.40

    # spin 小陀螺几何参数（支持叠加横向平移）
    distance_m: float = 3.5
    radius_m: float = 0.26
    spin_omega: float = 6.0                 # rad/s（允许正负方向）
    n_plates: int = 4
    spin_pitch_amp_deg: float = 0.0         # 可选轻微 Pitch 起伏模拟
    trans_speed_mps: float = 0.0            # 横向平移速度 m/s（0 表示原地小陀螺）
    trans_span_m: float = 1.2               # 单侧平移半程 m（±trans_span_m 往返）

    # dualsine 第二频率与联动 Pitch 参数
    freq2_hz: float = 1.3
    amp2_deg: float = 4.0
    pitch_amp_deg: float = 4.0
    pitch_freq_hz: float = 0.35

    # wrap / imu_quat 参数
    allow_slew_to_pi: bool = False
    slew_speed_deg_s: float = 20.0

    # 安全边界与护栏参数
    pitch_min_deg: float = DEFAULT_PITCH_MIN_DEG
    pitch_max_deg: float = DEFAULT_PITCH_MAX_DEG
    max_yaw_vel: float = DEFAULT_MAX_YAW_VEL
    max_pitch_vel: float = DEFAULT_MAX_PITCH_VEL
    rx_timeout_s: float = DEFAULT_RX_TIMEOUT_S
    anchor_timeout_s: float = 3.0
    discovery_wait_s: float = 0.5
    allow_no_bridge: bool = False

    # 话题与输出
    cmd_topic: str = "/gimbal/cmd"
    state_topic: str = "/gimbal/state"
    debug_topic: str = "/debug"
    csv_path: str = ""
    log_period_s: float = 1.0


_DEFAULT_CFG = BenchConfig()

COMMON_ALLOWED_FIELDS: frozenset[str] = frozenset({
    "mode",
    "duration_s",
    "tx_rate_hz",
    "ff_vel",
    "pitch_min_deg",
    "pitch_max_deg",
    "max_yaw_vel",
    "max_pitch_vel",
    "rx_timeout_s",
    "anchor_timeout_s",
    "discovery_wait_s",
    "allow_no_bridge",
    "cmd_topic",
    "state_topic",
    "debug_topic",
    "csv_path",
    "log_period_s",
})

MODE_ALLOWED_FIELDS: dict[str, frozenset[str]] = {
    "static_hold": frozenset({"hold_sec", "transition_sec", "pitch_levels_deg"}),
    "step": frozenset({"axis", "amp_deg", "hold_sec"}),
    "micro_step": frozenset({"axis", "hold_sec", "micro_levels_deg"}),
    "sine": frozenset({"axis", "amp_deg", "freq_hz"}),
    "cruise": frozenset({"axis", "amp_deg", "speed_deg_s", "accel_sec", "pause_sec"}),
    "spin": frozenset({
        "distance_m",
        "radius_m",
        "spin_omega",
        "n_plates",
        "spin_pitch_amp_deg",
        "trans_speed_mps",
        "trans_span_m",
        "accel_sec",
        "pause_sec",
    }),
    "dualsine": frozenset({"amp_deg", "freq_hz", "freq2_hz", "amp2_deg", "pitch_amp_deg", "pitch_freq_hz"}),
    "wrap": frozenset({"amp_deg", "freq_hz", "allow_slew_to_pi", "slew_speed_deg_s"}),
    "imu_quat": frozenset({"hold_sec", "transition_sec", "allow_slew_to_pi"}),
}

_ALL_MODE_SPECIFIC_FIELDS: frozenset[str] = frozenset().union(*MODE_ALLOWED_FIELDS.values())


def validate_mode_args(cfg: BenchConfig, explicit_fields: Optional[set[str]] = None) -> None:
    """严格白名单校验：拒绝与当前 mode 无关的显式或非默认参数（抛 ConfigArgError）。"""
    if cfg.mode not in MODES:
        raise ConfigArgError(f"不支持的 --mode={cfg.mode!r}，可选: {', '.join(MODES)}")
    allowed = COMMON_ALLOWED_FIELDS | MODE_ALLOWED_FIELDS[cfg.mode]
    bad: list[str] = []

    if explicit_fields:
        for f in sorted(explicit_fields):
            if f in _ALL_MODE_SPECIFIC_FIELDS and f not in allowed:
                bad.append(f)

    for fld in fields(BenchConfig):
        name = fld.name
        if name in allowed or name in bad:
            continue
        if name in _ALL_MODE_SPECIFIC_FIELDS:
            if getattr(cfg, name) != getattr(_DEFAULT_CFG, name):
                bad.append(name)

    if bad:
        allowed_mode_only = sorted(MODE_ALLOWED_FIELDS[cfg.mode])
        raise ConfigArgError(
            f"--mode {cfg.mode} 不支持参数: {', '.join(bad)}；"
            f"该模式仅允许专用参数: {', '.join(allowed_mode_only) or '(无)'}"
        )


@dataclass(frozen=True)
class TrajectoryPoint:
    yaw: float              # (-pi, pi] rad
    pitch: float            # rad
    yaw_vel: float          # 实际发往电控的速度前馈（ff_vel=False 或 step/micro_step 时为 0）
    pitch_vel: float        # 实际发往电控的速度前馈
    true_yaw_vel: float     # 理论轨迹解析角速度（rad/s）
    true_pitch_vel: float   # 理论轨迹解析角速度（rad/s）
    aim_plate_index: int = 0
    omega: float = 0.0
    radius: float = 0.0
    theta: float = 0.0


def _resolve_defaults(cfg: BenchConfig) -> tuple[float, float, float, float]:
    """按 mode 与 axis 解析 amp_deg / freq_hz / speed_deg_s / hold_sec 默认值。"""
    if cfg.amp_deg is not None:
        amp_deg = cfg.amp_deg
    elif cfg.mode == "step":
        amp_deg = 15.0 if cfg.axis == "yaw" else 6.0
    elif cfg.mode == "sine":
        amp_deg = 10.0 if cfg.axis == "yaw" else 6.0
    elif cfg.mode == "cruise":
        amp_deg = 20.0 if cfg.axis == "yaw" else 6.0
    elif cfg.mode == "dualsine":
        amp_deg = 8.0
    elif cfg.mode == "wrap":
        amp_deg = 18.0
    else:
        amp_deg = 0.0

    if cfg.freq_hz is not None:
        freq_hz = cfg.freq_hz
    elif cfg.mode == "wrap":
        freq_hz = 0.25
    else:
        freq_hz = 0.5

    if cfg.speed_deg_s is not None:
        speed_deg_s = cfg.speed_deg_s
    else:
        speed_deg_s = 30.0 if cfg.axis == "yaw" else 15.0

    if cfg.hold_sec is not None:
        hold_sec = cfg.hold_sec
    elif cfg.mode == "imu_quat":
        hold_sec = 1.6
    elif cfg.mode == "micro_step":
        hold_sec = 1.5
    else:
        hold_sec = 2.0

    return amp_deg, freq_hz, speed_deg_s, hold_sec


def validate_static_args(cfg: BenchConfig) -> None:
    """不依赖运行期锚点的静态参数范围校验（失败抛 ConfigArgError，CLI 退出码 2）。"""
    c = cfg
    amp_deg, freq_hz, speed_deg_s, hold_sec = _resolve_defaults(c)
    if c.axis not in ("yaw", "pitch"):
        raise ConfigArgError(f"不支持的 --axis={c.axis!r}，可选: yaw, pitch")
    if not (math.isfinite(c.duration_s) and 1.0 <= c.duration_s <= 300.0):
        raise ConfigArgError("--duration 必须在 [1, 300] s 内")
    if not (math.isfinite(c.tx_rate_hz) and 10.0 <= c.tx_rate_hz <= 500.0):
        raise ConfigArgError("--tx-rate 必须在 [10, 500] Hz 内")
    if not (math.isfinite(c.rx_timeout_s) and 0.05 <= c.rx_timeout_s <= 2.0):
        raise ConfigArgError("--rx-timeout 必须在 [0.05, 2.0] s 内")
    if not (math.isfinite(c.pitch_min_deg) and math.isfinite(c.pitch_max_deg)):
        raise ConfigArgError("Pitch 限位必须为有限实数")
    if c.pitch_min_deg < HARD_PITCH_MIN_DEG or c.pitch_max_deg > HARD_PITCH_MAX_DEG:
        raise ConfigArgError(
            f"Pitch 限位 [{c.pitch_min_deg:.1f}°, {c.pitch_max_deg:.1f}°] 超出硬安全红线 "
            f"[{HARD_PITCH_MIN_DEG:.1f}°, {HARD_PITCH_MAX_DEG:.1f}°]（抬头负、低头正）"
        )
    if c.pitch_min_deg >= c.pitch_max_deg - 2.0:
        raise ConfigArgError("pitch_min_deg 必须至少比 pitch_max_deg 小 2°")
    if not (math.isfinite(c.max_yaw_vel) and 0.2 <= c.max_yaw_vel <= HARD_MAX_YAW_VEL):
        raise ConfigArgError(f"--max-yaw-vel 必须在 [0.2, {HARD_MAX_YAW_VEL}] rad/s 内")
    if not (math.isfinite(c.max_pitch_vel) and 0.1 <= c.max_pitch_vel <= HARD_MAX_PITCH_VEL):
        raise ConfigArgError(f"--max-pitch-vel 必须在 [0.1, {HARD_MAX_PITCH_VEL}] rad/s 内")

    if c.mode in ("step", "sine", "cruise", "dualsine", "wrap"):
        if not (math.isfinite(amp_deg) and amp_deg > 0.0):
            raise ConfigArgError("--amp-deg 必须为有限正数")

    if c.mode == "static_hold":
        if not (math.isfinite(hold_sec) and 0.5 <= hold_sec <= 20.0):
            raise ConfigArgError("--hold-sec 必须在 [0.5, 20.0] s 内")
        if not (math.isfinite(c.transition_sec) and 0.2 <= c.transition_sec <= 5.0):
            raise ConfigArgError("--transition-sec 必须在 [0.2, 5.0] s 内")
    elif c.mode == "step":
        if not (math.isfinite(hold_sec) and 0.5 <= hold_sec <= 20.0):
            raise ConfigArgError("--hold-sec 必须在 [0.5, 20.0] s 内")
        if c.axis == "yaw" and amp_deg > 30.0:
            raise ConfigArgError("Yaw 阶跃 --amp-deg 不能超过 30.0°")
        if c.axis == "pitch" and amp_deg > HARD_MAX_PITCH_STEP_DEG:
            raise ConfigArgError(
                f"Pitch 阶跃 --amp-deg={amp_deg:.1f}° 超过安全上限 "
                f"{HARD_MAX_PITCH_STEP_DEG:.1f}°（契约 §5.2 禁大对称阶跃）"
            )
    elif c.mode == "micro_step":
        if not (math.isfinite(hold_sec) and 0.5 <= hold_sec <= 10.0):
            raise ConfigArgError("micro_step --hold-sec 必须在 [0.5, 10.0] s 内")
        levels = c.micro_levels_deg if c.micro_levels_deg is not None else DEFAULT_MICRO_LEVELS_DEG
        if not levels or any((not math.isfinite(v) or abs(v) > 5.0) for v in levels):
            raise ConfigArgError("micro_step --micro-levels 每个阶梯幅值必须有限且 |v| <= 5.0°")
    elif c.mode == "imu_quat":
        if not (math.isfinite(hold_sec) and 0.5 <= hold_sec <= 10.0):
            raise ConfigArgError("imu_quat --hold-sec 必须在 [0.5, 10.0] s 内")
        if not (math.isfinite(c.transition_sec) and 0.5 <= c.transition_sec <= 4.0):
            raise ConfigArgError("imu_quat --transition-sec 必须在 [0.5, 4.0] s 内")
        min_dur = 4.0 * (c.transition_sec + hold_sec) + max(1.0, c.transition_sec)
        if c.duration_s < min_dur:
            raise ConfigArgError(
                f"imu_quat --duration={c.duration_s:.1f}s 不足，需至少 {min_dur:.1f}s 以覆盖 4 个斜角停稳点与归锚"
            )
    elif c.mode == "sine":
        max_amp = 30.0 if c.axis == "yaw" else 12.0
        if amp_deg > max_amp:
            raise ConfigArgError(f"{c.axis} 正弦 --amp-deg 不能超过 {max_amp:.1f}°")
        if not (math.isfinite(freq_hz) and 0.05 <= freq_hz <= 2.0):
            raise ConfigArgError("--freq-hz 必须在 [0.05, 2.0] Hz 内")
    elif c.mode == "cruise":
        max_amp = 45.0 if c.axis == "yaw" else 12.0
        if amp_deg > max_amp:
            raise ConfigArgError(f"{c.axis} 梯形匀速 --amp-deg 不能超过 {max_amp:.1f}°")
        if not (math.isfinite(speed_deg_s) and speed_deg_s > 1.0):
            raise ConfigArgError("--speed-deg-s 必须 > 1.0 deg/s")
        if c.axis == "pitch" and math.radians(speed_deg_s) > 0.8:
            raise ConfigArgError("Pitch 梯形匀速 --speed-deg-s 不能超过 45.8°/s (0.8 rad/s)")
        if not (math.isfinite(c.accel_sec) and 0.1 <= c.accel_sec <= 2.0):
            raise ConfigArgError("--accel-sec 必须在 [0.1, 2.0] s 内")
        if not (math.isfinite(c.pause_sec) and 0.0 <= c.pause_sec <= 5.0):
            raise ConfigArgError("--pause-sec 必须在 [0.0, 5.0] s 内")
    elif c.mode == "spin":
        if not (math.isfinite(c.distance_m) and 1.2 <= c.distance_m <= 12.0):
            raise ConfigArgError("--distance-m 必须在 [1.2, 12.0] m 内")
        if not (math.isfinite(c.radius_m) and 0.12 <= c.radius_m <= 0.45):
            raise ConfigArgError("--radius-m 必须在 [0.12, 0.45] m 内")
        if c.radius_m >= 0.4 * c.distance_m:
            raise ConfigArgError("--radius-m 相对 --distance-m 过大")
        if not (math.isfinite(c.spin_omega) and 0.5 <= abs(c.spin_omega) <= 15.0):
            raise ConfigArgError("|--spin-omega| 必须在 [0.5, 15.0] rad/s 内")
        if c.n_plates not in (2, 3, 4):
            raise ConfigArgError("--n-plates 必须为 2/3/4")
        if not (math.isfinite(c.spin_pitch_amp_deg) and 0.0 <= c.spin_pitch_amp_deg <= 6.0):
            raise ConfigArgError("--spin-pitch-amp-deg 必须在 [0.0, 6.0]° 内")
        if not (math.isfinite(c.trans_speed_mps) and 0.0 <= c.trans_speed_mps <= 4.0):
            raise ConfigArgError("--trans-speed-mps 必须在 [0.0, 4.0] m/s 内")
        if not (math.isfinite(c.accel_sec) and 0.1 <= c.accel_sec <= 2.0):
            raise ConfigArgError("--accel-sec 必须在 [0.1, 2.0] s 内")
        if not (math.isfinite(c.pause_sec) and 0.0 <= c.pause_sec <= 5.0):
            raise ConfigArgError("--pause-sec 必须在 [0.0, 5.0] s 内")
        if c.trans_speed_mps > 0.0:
            if not (math.isfinite(c.trans_span_m) and 0.3 <= c.trans_span_m <= 3.0):
                raise ConfigArgError("--trans-span-m 必须在 [0.3, 3.0] m 内")
            if math.degrees(math.atan2(c.trans_span_m + c.radius_m, c.distance_m)) > 50.0:
                raise ConfigArgError("平移半程相对距离过大（方位角超 ±50°），请减小 --trans-span-m 或增大 --distance-m")
    elif c.mode == "dualsine":
        if amp_deg > 18.0 or not (0.0 <= c.amp2_deg <= 10.0):
            raise ConfigArgError("dualsine 要求 --amp-deg <= 18° 且 --amp2-deg in [0, 10]°")
        if not (0.05 <= freq_hz <= 2.0 and 0.05 <= c.freq2_hz <= 2.5):
            raise ConfigArgError("dualsine 频率超出安全范围")
        if not (0.0 <= c.pitch_amp_deg <= 8.0 and 0.05 <= c.pitch_freq_hz <= 1.0):
            raise ConfigArgError("dualsine Pitch 联动参数超出安全范围")
    elif c.mode == "wrap":
        if not (5.0 <= amp_deg <= 35.0):
            raise ConfigArgError("wrap --amp-deg 必须在 [5, 35]° 内")
        if not (0.05 <= freq_hz <= 0.8):
            raise ConfigArgError("wrap --freq-hz 必须在 [0.05, 0.8] Hz 内")
        if not (5.0 <= c.slew_speed_deg_s <= 40.0):
            raise ConfigArgError("--slew-speed-deg-s 必须在 [5, 40] deg/s 内")


# ---------------------------------------------------------------------------
# 确定性纯函数轨迹发生器
# ---------------------------------------------------------------------------


class TrajectoryGenerator:
    """确定性无状态多工况轨迹发生器（零 ROS 依赖，启动前预扫描全时段安全包络）。"""

    def __init__(
        self,
        cfg: BenchConfig,
        fb_yaw0: float,
        fb_pitch0: float,
        *,
        explicit_fields: Optional[set[str]] = None,
    ) -> None:
        validate_mode_args(cfg, explicit_fields=explicit_fields)
        self.cfg = cfg
        self.fb_yaw0 = wrap_pi(fb_yaw0)
        self.fb_pitch0 = float(fb_pitch0)
        self.amp_deg, self.freq_hz, self.speed_deg_s, self.hold_sec = _resolve_defaults(cfg)

        self._validate_static_args()
        self._validate_anchor()

        # 只读预计算表（sample() 期间绝不修改）
        self._pitch_levels_rad: tuple[float, ...] = ()
        self._step_offsets_rad: tuple[float, ...] = ()
        self._step_init_hold_s: float = 1.0
        self._cruise_plan: tuple[tuple[float, float, float, float, float, float], ...] = ()
        self._spin_trans_plan: tuple[tuple[float, float, float, float, float, float], ...] = ()
        self._switch_times: tuple[float, ...] = ()
        self._wrap_delta_rad: float = 0.0
        self._wrap_slew_s: float = 0.0
        self._wrap_pause_s: float = 0.5
        # imu_quat 分段表: (t0, t1, y0_rad, y1_rad, p0_rad, p1_rad, is_trans)
        self._imu_quat_plan: tuple[tuple[float, float, float, float, float, float, bool], ...] = ()
        self._imu_quat_waypoints_deg: tuple[tuple[float, float], ...] = ()
        self.summary_imu_quat_max_sep_deg: float = 0.0

        self._prepare_mode()
        self._prescan_safety()

    def _validate_static_args(self) -> None:
        validate_static_args(self.cfg)

    def _validate_anchor(self) -> None:
        c = self.cfg
        p0_deg = math.degrees(self.fb_pitch0)
        if p0_deg < c.pitch_min_deg - 0.5 or p0_deg > c.pitch_max_deg + 0.5:
            raise SafetyPrecheckError(
                f"当前锚定 Pitch={p0_deg:+.2f}° 已超出安全限位 "
                f"[{c.pitch_min_deg:+.1f}°, {c.pitch_max_deg:+.1f}°]（抬头负、低头正），拒绝启动！"
            )

    def _prepare_imu_quat(self) -> None:
        """构造 4 点双轴斜角四元数专验轨迹，确保 max(θ_sep) >= 6.0° 且不跨 ±170°。"""
        c = self.cfg
        y0_deg = math.degrees(self.fb_yaw0)

        if abs(y0_deg) > 168.0 and not c.allow_slew_to_pi:
            raise SafetyPrecheckError(
                f"imu_quat 当前锚定 Yaw={y0_deg:+.1f}° 过于贴近 ±180° 边界；"
                "请手动将云台 Yaw 转离 ±180° 至 [-155°, +155°] 后重试。"
            )

        # 1) 绝对 Pitch 目标（优先 +10° / -10° 均保留 |p| >= 7°）
        p_hi = min(c.pitch_max_deg - 2.0, 10.0)
        p_lo = max(c.pitch_min_deg + 2.0, -10.0)
        pitch_cands = [
            p for p in (p_hi, p_lo)
            if abs(p) >= 7.0 and c.pitch_min_deg <= p <= c.pitch_max_deg
        ]
        if not pitch_cands:
            raise SafetyPrecheckError(
                f"imu_quat 在 Pitch 限位 [{c.pitch_min_deg:+.1f}°, {c.pitch_max_deg:+.1f}°] 内"
                "无法选出 |pitch| >= 7.0° 的安全停稳角，请放宽 Pitch 软限位或调整机械零位。"
            )
        p_a = pitch_cands[0]
        p_b = pitch_cands[1] if len(pitch_cands) >= 2 else pitch_cands[0]

        # 2) 防跨 ±π 安全区间内选择 2 个远离 0° 的 Yaw 停稳角
        lo_y = max(-165.0, y0_deg - 48.0)
        hi_y = min(165.0, y0_deg + 48.0)
        if hi_y - lo_y < 30.0:
            raise SafetyPrecheckError(
                f"imu_quat 当前 Yaw={y0_deg:+.1f}° 可用安全区间 [{lo_y:+.1f}°, {hi_y:+.1f}°] 过窄，"
                "请将 Yaw 调整至 [-155°, +155°] 内。"
            )

        if lo_y <= -30.0 and hi_y >= 30.0:
            # 锚点接近 0°：取对称远离 0° 的两点（fb_yaw0≈0° -> +42°, -42°）
            y1 = min(hi_y - 3.0, 42.0)
            y2 = max(lo_y + 3.0, -42.0)
        elif y0_deg >= 0.0:
            eff_lo = max(lo_y + 3.0, 28.0) if (hi_y - 3.0 - max(lo_y + 3.0, 28.0)) >= 20.0 else (lo_y + 3.0)
            eff_hi = hi_y - 3.0
            span = eff_hi - eff_lo
            y1 = eff_lo + 0.20 * span
            y2 = eff_lo + 0.78 * span
        else:
            eff_hi = min(hi_y - 3.0, -28.0) if (min(hi_y - 3.0, -28.0) - (lo_y + 3.0)) >= 20.0 else (hi_y - 3.0)
            eff_lo = lo_y + 3.0
            span = eff_hi - eff_lo
            y1 = eff_hi - 0.20 * span
            y2 = eff_hi - 0.78 * span

        waypoints_deg = (
            (y1, p_a),
            (y2, p_a),
            (y2, p_b),
            (y1, p_b),
        )
        seps = [quat_order_separation_deg(math.radians(yw), math.radians(pw)) for yw, pw in waypoints_deg]
        max_sep = max(seps)
        if max_sep < 6.0:
            raise SafetyPrecheckError(
                f"imu_quat 双轴四元数理论分离度最大仅 {max_sep:.2f}° (< 6.0°)，"
                "无法可靠区分 ZYX 与 Ry·Rz！请将云台初始 Yaw/Pitch 移至远离限位处后重测。"
            )
        self._imu_quat_waypoints_deg = waypoints_deg
        self.summary_imu_quat_max_sep_deg = max_sep

        # 3) 构造 C1 平滑过渡 + 停稳分段表，末尾平滑归锚
        trans_s = c.transition_sec
        hold_s = self.hold_sec
        segs: list[tuple[float, float, float, float, float, float, bool]] = []
        t_cur = 0.0
        cur_y = self.fb_yaw0
        cur_p = self.fb_pitch0
        for yw_deg, pw_deg in waypoints_deg:
            ty = math.radians(yw_deg)
            tp = math.radians(pw_deg)
            segs.append((t_cur, t_cur + trans_s, cur_y, ty, cur_p, tp, True))
            t_cur += trans_s
            segs.append((t_cur, t_cur + hold_s, ty, ty, tp, tp, False))
            t_cur += hold_s
            cur_y, cur_p = ty, tp
        # 末尾 1.0 s 平滑回到起始锚点
        ret_s = max(1.0, trans_s)
        segs.append((t_cur, t_cur + ret_s, cur_y, self.fb_yaw0, cur_p, self.fb_pitch0, True))
        t_cur += ret_s
        if c.duration_s < t_cur:
            raise ConfigArgError(
                f"imu_quat --duration={c.duration_s:.1f}s 不足，需至少 {t_cur:.1f}s 以覆盖 4 个斜角停稳点与归锚"
            )
        if t_cur < c.duration_s:
            segs.append((t_cur, c.duration_s, self.fb_yaw0, self.fb_yaw0, self.fb_pitch0, self.fb_pitch0, False))
        self._imu_quat_plan = tuple(segs)

    def _prepare_mode(self) -> None:
        c = self.cfg
        p_min = math.radians(c.pitch_min_deg)
        p_max = math.radians(c.pitch_max_deg)

        if c.mode == "static_hold":
            if c.pitch_levels_deg:
                raw_levels = [math.degrees(self.fb_pitch0), *c.pitch_levels_deg, math.degrees(self.fb_pitch0)]
                for lv in raw_levels:
                    if not (c.pitch_min_deg <= lv <= c.pitch_max_deg):
                        raise SafetyPrecheckError(
                            f"static_hold 目标俯仰角 {lv:+.1f}° 超出安全限位 "
                            f"[{c.pitch_min_deg:+.1f}°, {c.pitch_max_deg:+.1f}°]"
                        )
            else:
                lo_safe = max(c.pitch_min_deg + 1.0, -10.0)
                hi_safe = min(c.pitch_max_deg - 1.0, 8.0)
                candidates = [math.degrees(self.fb_pitch0), lo_safe, 0.0, hi_safe, math.degrees(self.fb_pitch0)]
                raw_levels = [
                    min(max(lv, c.pitch_min_deg + 0.5), c.pitch_max_deg - 0.5)
                    for lv in candidates
                ]
            levels = [math.radians(raw_levels[0])]
            for lv in raw_levels[1:]:
                lv_r = math.radians(lv)
                if abs(lv_r - levels[-1]) >= math.radians(0.5):
                    levels.append(lv_r)
            self._pitch_levels_rad = tuple(levels)

        elif c.mode == "step":
            amp_r = math.radians(self.amp_deg)
            if c.axis == "yaw":
                self._step_offsets_rad = (0.0, amp_r, 0.0, -amp_r, 0.0)
            else:
                if self.fb_pitch0 - amp_r >= p_min:
                    step_dir = -1.0
                elif self.fb_pitch0 + amp_r <= p_max:
                    step_dir = 1.0
                else:
                    raise SafetyPrecheckError(
                        f"当前 Pitch={math.degrees(self.fb_pitch0):+.1f}° 无论抬头或低头阶跃 "
                        f"{self.amp_deg:.1f}° 均会超出 [{c.pitch_min_deg:+.1f}°, {c.pitch_max_deg:+.1f}°]，"
                        "请先微调 Pitch 或减小 --amp-deg"
                    )
                self._step_offsets_rad = (0.0, step_dir * amp_r, 0.0)

        elif c.mode == "micro_step":
            raw_micro = c.micro_levels_deg if c.micro_levels_deg is not None else DEFAULT_MICRO_LEVELS_DEG
            self._step_offsets_rad = (0.0, *(math.radians(v) for v in raw_micro), 0.0)

        elif c.mode == "imu_quat":
            self._prepare_imu_quat()

        elif c.mode == "cruise":
            amp_r = math.radians(self.amp_deg)
            v_c = math.radians(self.speed_deg_s)
            t_a = c.accel_sec
            if amp_r < v_c * t_a:
                raise ConfigArgError(
                    f"cruise 行程过短：单边幅值 {self.amp_deg:.1f}° 小于加速段位移 "
                    f"{math.degrees(v_c * t_a):.1f}°，请增大 --amp-deg 或减小 --speed-deg-s / --accel-sec"
                )
            self._cruise_plan = tuple(
                self._build_trapezoid_plan(
                    amp=amp_r, v_c=v_c, t_a=t_a, pause_s=c.pause_sec, duration_s=c.duration_s
                )
            )

        elif c.mode == "spin":
            if c.trans_speed_mps > 0.0:
                t_a = c.accel_sec
                if c.trans_span_m < c.trans_speed_mps * t_a:
                    raise ConfigArgError(
                        f"spin 平移半程 {c.trans_span_m:.2f}m 小于加速段位移 "
                        f"{c.trans_speed_mps * t_a:.2f}m，请增大 --trans-span-m 或减小 --accel-sec"
                    )
                self._spin_trans_plan = tuple(
                    self._build_trapezoid_plan(
                        amp=c.trans_span_m,
                        v_c=c.trans_speed_mps,
                        t_a=t_a,
                        pause_s=c.pause_sec,
                        duration_s=c.duration_s,
                    )
                )
                # 预计算只读换板时刻表（采样期 bisect_right 只读查询，彻底无状态）
                self._switch_times = self._precompute_move_spin_switches()

        elif c.mode == "wrap":
            delta = wrap_pi(math.pi - self.fb_yaw0)
            dist_deg = abs(math.degrees(delta))
            if dist_deg > 30.0 and not c.allow_slew_to_pi:
                raise SafetyPrecheckError(
                    f"当前 Yaw={math.degrees(self.fb_yaw0):+.1f}° 距离 ±180° 边界为 {dist_deg:.1f}° (>30°)。"
                    "为防长行程撞线，请先手动将云台转至 ±160°~±180° 附近再测 wrap，"
                    "或确认滑环/线束安全后显式加 --allow-slew-to-pi 以慢速过渡。"
                )
            v_slew = math.radians(c.slew_speed_deg_s)
            self._wrap_delta_rad = delta
            self._wrap_slew_s = max(0.8, 0.5 * math.pi * abs(delta) / v_slew) if dist_deg > 0.5 else 0.0
            if c.duration_s <= self._wrap_slew_s + self._wrap_pause_s + 4.0:
                raise SafetyPrecheckError(
                    f"wrap 过渡耗时 {self._wrap_slew_s:.1f}s，请将 --duration 至少设为 "
                    f"{math.ceil(self._wrap_slew_s + 8.0)} s 以便完成多次跨 ±π 往返"
                )

    def _spin_plate_at(self, t: float) -> tuple[int, float, float, float]:
        """纯函数：返回时刻 t 的 (best_k, best_alpha, y_c, vy_c)。"""
        c = self.cfg
        d = c.distance_m
        w = c.spin_omega
        n_p = c.n_plates
        step_ang = 2.0 * math.pi / n_p
        if self._spin_trans_plan:
            y_c, vy_c = self._eval_trapezoid(self._spin_trans_plan, t)
        else:
            y_c, vy_c = 0.0, 0.0
        theta_c = math.atan2(y_c, d)

        best_k = 0
        best_alpha = 0.0
        best_rel = 1e9
        for k in range(n_p):
            alpha = wrap_pi(w * t + k * step_ang)
            # 板外法向 (-cos(alpha), sin(alpha)) 与指向云台方向 (-cos(theta_c), -sin(theta_c)) 夹角为 |wrap(alpha + theta_c)|
            rel = abs(wrap_pi(alpha + theta_c))
            if rel < best_rel:
                best_rel = rel
                best_alpha = alpha
                best_k = k
        return best_k, best_alpha, y_c, vy_c

    def _precompute_move_spin_switches(self) -> tuple[float, ...]:
        """在 __init__ 中固定细步长 + 二分精化预建只读换板时刻表。"""
        dt_scan = 0.002
        t_end = self.cfg.duration_s + 0.1
        switches: list[float] = []
        prev_k, _, _, _ = self._spin_plate_at(0.0)
        n_steps = int(math.ceil(t_end / dt_scan))
        for i in range(1, n_steps + 1):
            t_hi = min(i * dt_scan, t_end)
            cur_k, _, _, _ = self._spin_plate_at(t_hi)
            if cur_k != prev_k:
                lo = (i - 1) * dt_scan
                hi = t_hi
                for _ in range(10):
                    mid = 0.5 * (lo + hi)
                    mk, _, _, _ = self._spin_plate_at(mid)
                    if mk == prev_k:
                        lo = mid
                    else:
                        hi = mid
                switches.append(hi)
                prev_k = cur_k
        return tuple(switches)

    def _prescan_safety(self) -> None:
        """启动前以 100 Hz 预扫描全时段轨迹，拦截任何 Pitch 越限、超速或非法跨 ±π。"""
        c = self.cfg
        p_min = math.radians(c.pitch_min_deg) - 1e-4
        p_max = math.radians(c.pitch_max_deg) + 1e-4
        n_steps = int(math.ceil(c.duration_s * 100.0)) + 1
        min_p = float("inf")
        max_p = -float("inf")
        max_yv = 0.0
        max_pv = 0.0
        max_abs_yaw_deg = 0.0

        for i in range(n_steps):
            t = min(i * 0.01, c.duration_s)
            pt, raw_pitch = self._sample_internal(t)
            vals = (pt.yaw, raw_pitch, pt.yaw_vel, pt.pitch_vel, pt.true_yaw_vel, pt.true_pitch_vel)
            if not all(math.isfinite(v) for v in vals):
                raise SafetyPrecheckError(f"预扫描在 t={t:.2f}s 发现非有限值，拒绝启动")
            min_p = min(min_p, raw_pitch)
            max_p = max(max_p, raw_pitch)
            max_yv = max(max_yv, abs(pt.true_yaw_vel))
            max_pv = max(max_pv, abs(pt.true_pitch_vel))
            max_abs_yaw_deg = max(max_abs_yaw_deg, abs(math.degrees(pt.yaw)))

        if min_p < p_min or max_p > p_max:
            raise SafetyPrecheckError(
                f"轨迹预扫描 Pitch 范围 [{math.degrees(min_p):+.2f}°, {math.degrees(max_p):+.2f}°] "
                f"超出安全限位 [{c.pitch_min_deg:+.1f}°, {c.pitch_max_deg:+.1f}°]（抬头负、低头正）；"
                "请先调整初始 Pitch 或减小 --amp-deg"
            )
        if max_yv > c.max_yaw_vel + 1e-4:
            raise SafetyPrecheckError(
                f"轨迹预扫描 Yaw 峰值角速度 {max_yv:.2f} rad/s 超过安全上限 {c.max_yaw_vel:.2f} rad/s，"
                "请减小幅值或频率"
            )
        if max_pv > c.max_pitch_vel + 1e-4:
            raise SafetyPrecheckError(
                f"轨迹预扫描 Pitch 峰值角速度 {max_pv:.2f} rad/s 超过安全上限 {c.max_pitch_vel:.2f} rad/s，"
                "请减小幅值或频率"
            )
        if c.mode == "imu_quat" and not c.allow_slew_to_pi and max_abs_yaw_deg > 170.0 + 1e-3:
            raise SafetyPrecheckError(
                f"imu_quat 轨迹峰值 |Yaw|={max_abs_yaw_deg:.1f}° 超过 ±170° 防跨边界红线，"
                "请调整初始 Yaw 位置后重测。"
            )

        self.summary_pitch_range_deg = (math.degrees(min_p), math.degrees(max_p))
        self.summary_peak_yaw_vel = max_yv
        self.summary_peak_pitch_vel = max_pv

    @staticmethod
    def _build_trapezoid_plan(
        *,
        amp: float,
        v_c: float,
        t_a: float,
        pause_s: float,
        duration_s: float,
    ) -> list[tuple[float, float, float, float, float, float]]:
        """构造 C1 连续余弦加减速梯形往返分段表: (t0, t1, x0, x1, v_signed, t_acc)。"""
        segs: list[tuple[float, float, float, float, float, float]] = []
        t_cur = 0.0
        if pause_s > 0.0:
            segs.append((t_cur, t_cur + pause_s, 0.0, 0.0, 0.0, 0.0))
            t_cur += pause_s

        def _add_stroke(x0: float, x1: float) -> None:
            nonlocal t_cur
            dist = abs(x1 - x0)
            sgn = 1.0 if x1 >= x0 else -1.0
            t_c = max(0.0, dist / v_c - t_a)
            t_dur = 2.0 * t_a + t_c
            segs.append((t_cur, t_cur + t_dur, x0, x1, sgn * v_c, t_a))
            t_cur += t_dur
            if pause_s > 0.0:
                segs.append((t_cur, t_cur + pause_s, x1, x1, 0.0, 0.0))
                t_cur += pause_s

        pos = 0.0
        target = amp
        while t_cur < duration_s + 1.0:
            _add_stroke(pos, target)
            pos = target
            target = -amp if pos > 0.0 else amp
        return segs

    @staticmethod
    def _eval_trapezoid(
        plan: Sequence[tuple[float, float, float, float, float, float]], t: float
    ) -> tuple[float, float]:
        for t0, t1, x0, x1, v_s, t_a in plan:
            if t <= t1:
                if x0 == x1 or t_a <= 0.0:
                    return x0, 0.0
                dt = max(0.0, t - t0)
                dur = t1 - t0
                t_c = max(0.0, dur - 2.0 * t_a)
                if dt <= t_a:
                    u = dt / t_a
                    vel = 0.5 * v_s * (1.0 - math.cos(math.pi * u))
                    pos = x0 + 0.5 * v_s * (dt - (t_a / math.pi) * math.sin(math.pi * u))
                    return pos, vel
                if dt <= t_a + t_c:
                    pos = x0 + 0.5 * v_s * t_a + v_s * (dt - t_a)
                    return pos, v_s
                dt2 = min(dt - (t_a + t_c), t_a)
                u2 = dt2 / t_a
                vel = 0.5 * v_s * (1.0 + math.cos(math.pi * u2))
                pos = (
                    x0
                    + 0.5 * v_s * t_a
                    + v_s * t_c
                    + 0.5 * v_s * (dt2 + (t_a / math.pi) * math.sin(math.pi * u2))
                )
                return pos, vel
        last = plan[-1]
        return last[3], 0.0

    def sample(self, t: float) -> TrajectoryPoint:
        """纯函数采样：绝不修改实例状态。"""
        pt, _ = self._sample_internal(t)
        return pt

    def _sample_internal(self, t: float) -> tuple[TrajectoryPoint, float]:
        c = self.cfg
        t = max(0.0, float(t))
        yaw_abs: Optional[float] = None
        yaw_off = 0.0
        pitch = self.fb_pitch0
        tyv = 0.0
        tpv = 0.0
        send_yv = 0.0
        send_pv = 0.0
        aim_plate = 0
        omega_out = 0.0
        radius_out = 0.0
        theta_out = 0.0

        if c.mode == "static_hold":
            levels = self._pitch_levels_rad
            if len(levels) == 1:
                pitch = levels[0]
            else:
                hold_s = self.hold_sec
                trans_s = c.transition_sec
                if t <= hold_s:
                    pitch = levels[0]
                else:
                    rem = t - hold_s
                    seg_len = trans_s + hold_s
                    idx = int(rem // seg_len)
                    if idx >= len(levels) - 1:
                        pitch = levels[-1]
                    else:
                        local = rem - idx * seg_len
                        p_a, p_b = levels[idx], levels[idx + 1]
                        if local < trans_s and trans_s > 0.0:
                            env, env_dot = raised_cosine_env(local, trans_s)
                            pitch = p_a + (p_b - p_a) * env
                            tpv = (p_b - p_a) * env_dot
                        else:
                            pitch = p_b
            if c.ff_vel:
                send_pv = tpv

        elif c.mode in ("step", "micro_step"):
            seq = self._step_offsets_rad
            if t < self._step_init_hold_s:
                off = seq[0]
            else:
                k = int((t - self._step_init_hold_s) // self.hold_sec) + 1
                if c.mode == "micro_step":
                    off = seq[min(k, len(seq) - 1)]
                else:
                    off = seq[k % len(seq)]
            if c.axis == "yaw":
                yaw_off = off
            else:
                pitch = self.fb_pitch0 + off
            # 阶跃与微阶跃模式严禁发速度前馈脉冲
            send_yv = 0.0
            send_pv = 0.0

        elif c.mode == "imu_quat":
            plan = self._imu_quat_plan
            chosen = plan[-1]
            for seg in plan:
                if t <= seg[1]:
                    chosen = seg
                    break
            t0, t1, y0, y1, p0, p1, is_trans = chosen
            if is_trans and (t1 - t0) > 0.0:
                env, env_dot = raised_cosine_env(t - t0, t1 - t0)
                dy = y1 - y0
                dp = p1 - p0
                yaw_abs = y0 + dy * env
                pitch = p0 + dp * env
                tyv = dy * env_dot
                tpv = dp * env_dot
            else:
                yaw_abs = y1
                pitch = p1
            if c.ff_vel:
                send_yv = tyv
                send_pv = tpv

        elif c.mode == "sine":
            amp_r = math.radians(self.amp_deg)
            w = 2.0 * math.pi * self.freq_hz
            env, env_dot = raised_cosine_window(t, c.duration_s, ramp_in=RAMP_SEC, ramp_out=FADE_OUT_SEC)
            s = math.sin(w * t)
            co = math.cos(w * t)
            off = amp_r * env * s
            vel = amp_r * (env_dot * s + env * w * co)
            if c.axis == "yaw":
                yaw_off = off
                tyv = vel
                if c.ff_vel:
                    send_yv = vel
            else:
                pitch = self.fb_pitch0 + off
                tpv = vel
                if c.ff_vel:
                    send_pv = vel

        elif c.mode == "cruise":
            off, vel = self._eval_trapezoid(self._cruise_plan, t)
            if c.axis == "yaw":
                yaw_off = off
                tyv = vel
                if c.ff_vel:
                    send_yv = vel
            else:
                pitch = self.fb_pitch0 + off
                tpv = vel
                if c.ff_vel:
                    send_pv = vel

        elif c.mode == "spin":
            d = c.distance_m
            r = c.radius_m
            w = c.spin_omega
            n_p = c.n_plates
            step_ang = 2.0 * math.pi / n_p

            best_k, best_alpha, y_c, vy_c = self._spin_plate_at(t)
            aim_plate = best_k
            omega_out = w
            radius_out = r
            theta_out = wrap_pi(w * t)

            x = d - r * math.cos(best_alpha)
            y = y_c + r * math.sin(best_alpha)
            vx = r * w * math.sin(best_alpha)
            vy = vy_c + r * w * math.cos(best_alpha)
            theta_plate = math.atan2(y, x)
            denom = x * x + y * y
            vel_plate = (x * vy - y * vx) / max(denom, 1e-9)

            env, env_dot = raised_cosine_env(t, RAMP_SEC)
            yaw_off = env * theta_plate
            tyv = env_dot * theta_plate + env * vel_plate

            # 无状态换板后 0.05 s 速度前馈软渐入（首次换板前 sw_scale = 1.0）
            if self._spin_trans_plan:
                idx = bisect.bisect_right(self._switch_times, t)
                if idx == 0:
                    sw_scale = 1.0
                else:
                    sw_dt = t - self._switch_times[idx - 1]
                    sw_scale = min(1.0, max(0.0, sw_dt / SPIN_VEL_FF_RAMP_SEC))
            else:
                t_first_sw = 0.5 * step_ang / abs(w)
                if t < t_first_sw:
                    sw_scale = 1.0
                else:
                    t_period = step_ang / abs(w)
                    sw_dt = (t - t_first_sw) % t_period
                    sw_scale = min(1.0, max(0.0, sw_dt / SPIN_VEL_FF_RAMP_SEC))

            if c.ff_vel:
                send_yv = tyv * sw_scale

            if c.spin_pitch_amp_deg > 0.0:
                ap = math.radians(c.spin_pitch_amp_deg)
                wp = 2.0 * math.pi * 0.4
                sp = math.sin(wp * t)
                cp = math.cos(wp * t)
                pitch = self.fb_pitch0 + ap * env * sp
                tpv = ap * (env_dot * sp + env * wp * cp)
                if c.ff_vel:
                    send_pv = tpv

        elif c.mode == "dualsine":
            env, env_dot = raised_cosine_window(t, c.duration_s, ramp_in=RAMP_SEC, ramp_out=FADE_OUT_SEC)
            a1 = math.radians(self.amp_deg)
            w1 = 2.0 * math.pi * self.freq_hz
            a2 = math.radians(c.amp2_deg)
            w2 = 2.0 * math.pi * c.freq2_hz
            y_base = a1 * math.sin(w1 * t) + a2 * math.sin(w2 * t)
            yv_base = a1 * w1 * math.cos(w1 * t) + a2 * w2 * math.cos(w2 * t)
            yaw_off = env * y_base
            tyv = env_dot * y_base + env * yv_base

            if c.pitch_amp_deg > 0.0:
                ap = math.radians(c.pitch_amp_deg)
                wp = 2.0 * math.pi * c.pitch_freq_hz
                p_base = ap * math.sin(wp * t)
                pv_base = ap * wp * math.cos(wp * t)
                pitch = self.fb_pitch0 + env * p_base
                tpv = env_dot * p_base + env * pv_base

            if c.ff_vel:
                send_yv = tyv
                send_pv = tpv

        elif c.mode == "wrap":
            if t < self._wrap_slew_s and self._wrap_slew_s > 0.0:
                env, env_dot = raised_cosine_env(t, self._wrap_slew_s)
                yaw_off = self._wrap_delta_rad * env
                tyv = self._wrap_delta_rad * env_dot
            elif t < self._wrap_slew_s + self._wrap_pause_s:
                yaw_off = self._wrap_delta_rad
                tyv = 0.0
            else:
                t2 = t - (self._wrap_slew_s + self._wrap_pause_s)
                env, env_dot = raised_cosine_env(t2, RAMP_SEC)
                amp_r = math.radians(self.amp_deg)
                w = 2.0 * math.pi * self.freq_hz
                s = math.sin(w * t2)
                co = math.cos(w * t2)
                yaw_off = self._wrap_delta_rad + amp_r * env * s
                tyv = amp_r * (env_dot * s + env * w * co)
            if c.ff_vel:
                send_yv = tyv

        # 第二层纵深防御硬限幅
        send_yv = max(-c.max_yaw_vel, min(c.max_yaw_vel, send_yv))
        send_pv = max(-c.max_pitch_vel, min(c.max_pitch_vel, send_pv))
        pitch_clamped = max(
            math.radians(c.pitch_min_deg),
            min(math.radians(c.pitch_max_deg), pitch),
        )
        yaw_out = wrap_pi(yaw_abs if yaw_abs is not None else (self.fb_yaw0 + yaw_off))
        return (
            TrajectoryPoint(
                yaw=yaw_out,
                pitch=pitch_clamped,
                yaw_vel=send_yv,
                pitch_vel=send_pv,
                true_yaw_vel=tyv,
                true_pitch_vel=tpv,
                aim_plate_index=aim_plate,
                omega=omega_out,
                radius=radius_out,
                theta=theta_out,
            ),
            pitch,
        )


# ---------------------------------------------------------------------------
# 内置 5 套结构化预设表 + 单工况字典（单一真源）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CaseSpec:
    name: str
    desc: str
    params: dict[str, Any]


CASE_SPECS: dict[str, CaseSpec] = {
    "imu_quat": CaseSpec(
        name="imu_quat",
        desc="双轴斜角四元数专验（13s 检验 0xB1 ZYX vs Ry·Rz，解锁 Stage 2）",
        params={"mode": "imu_quat", "duration_s": 13.0, "hold_sec": 1.6, "transition_sec": 1.0, "ff_vel": False},
    ),
    "static_hold": CaseSpec(
        name="static_hold",
        desc="静态多俯仰角保持（分平台 Pitch 重力前馈/静差与 IMU 零偏）",
        params={"mode": "static_hold", "duration_s": 16.0, "hold_sec": 2.5, "transition_sec": 1.0, "ff_vel": False},
    ),
    "step_yaw": CaseSpec(
        name="step_yaw",
        desc="Yaw ±15° 对称阶跃（250Hz 反刹双峰、二次外推与稳态回踢）",
        params={"mode": "step", "axis": "yaw", "amp_deg": 15.0, "hold_sec": 2.0, "duration_s": 14.0, "ff_vel": False},
    ),
    "micro_step_yaw": CaseSpec(
        name="micro_step_yaw",
        desc="Yaw 小幅死区/滞回微阶跃（±0.3/0.6/1.0/2.0°，锁大 Yaw 隔离专验）",
        params={"mode": "micro_step", "axis": "yaw", "hold_sec": 1.5, "duration_s": 15.0, "ff_vel": False},
    ),
    "micro_step_pitch": CaseSpec(
        name="micro_step_pitch",
        desc="Pitch 小幅死区/黏滑微阶跃（±0.3/0.6/1.0/2.0°）",
        params={"mode": "micro_step", "axis": "pitch", "hold_sec": 1.5, "duration_s": 15.0, "ff_vel": False},
    ),
    "step_pitch": CaseSpec(
        name="step_pitch",
        desc="Pitch 6° 单向安全阶跃（t90、黏滑卡停、阻尼与重力静差）",
        params={"mode": "step", "axis": "pitch", "amp_deg": 6.0, "hold_sec": 2.0, "duration_s": 14.0, "ff_vel": False},
    ),
    "sine_yaw_0p5hz_ff0": CaseSpec(
        name="sine_yaw_0p5hz_ff0",
        desc="Yaw 0.5 Hz ±15° 正弦（关速度前馈 A 组基线）",
        params={"mode": "sine", "axis": "yaw", "amp_deg": 15.0, "freq_hz": 0.5, "duration_s": 15.0, "ff_vel": False},
    ),
    "sine_yaw_0p5hz_ff1": CaseSpec(
        name="sine_yaw_0p5hz_ff1",
        desc="Yaw 0.5 Hz ±15° 正弦（开速度前馈 B 组对比）",
        params={"mode": "sine", "axis": "yaw", "amp_deg": 15.0, "freq_hz": 0.5, "duration_s": 15.0, "ff_vel": True},
    ),
    "sine_yaw_1p2hz_ff0": CaseSpec(
        name="sine_yaw_1p2hz_ff0",
        desc="Yaw 1.2 Hz ±8° 高频正弦（关速度前馈 A 组基线）",
        params={"mode": "sine", "axis": "yaw", "amp_deg": 8.0, "freq_hz": 1.2, "duration_s": 15.0, "ff_vel": False},
    ),
    "sine_yaw_1p2hz_ff1": CaseSpec(
        name="sine_yaw_1p2hz_ff1",
        desc="Yaw 1.2 Hz ±8° 高频正弦（开速度前馈 B 组对比）",
        params={"mode": "sine", "axis": "yaw", "amp_deg": 8.0, "freq_hz": 1.2, "duration_s": 15.0, "ff_vel": True},
    ),
    "sine_pitch_0p5hz_ff0": CaseSpec(
        name="sine_pitch_0p5hz_ff0",
        desc="Pitch 0.5 Hz ±6° 正弦（关速度前馈 A 组基线，测滞后/增益/THD）",
        params={"mode": "sine", "axis": "pitch", "amp_deg": 6.0, "freq_hz": 0.5, "duration_s": 15.0, "ff_vel": False},
    ),
    "sine_pitch_0p5hz_ff1": CaseSpec(
        name="sine_pitch_0p5hz_ff1",
        desc="Pitch 0.5 Hz ±6° 正弦（开速度前馈 B 组对比）",
        params={"mode": "sine", "axis": "pitch", "amp_deg": 6.0, "freq_hz": 0.5, "duration_s": 15.0, "ff_vel": True},
    ),
    "cruise_yaw_ff0": CaseSpec(
        name="cruise_yaw_ff0",
        desc="Yaw 梯形匀速横移 45°/s ±30°（关速度前馈，测匀速突冲与底座倾角）",
        params={"mode": "cruise", "axis": "yaw", "amp_deg": 30.0, "speed_deg_s": 45.0, "duration_s": 18.0, "ff_vel": False},
    ),
    "cruise_yaw_ff1": CaseSpec(
        name="cruise_yaw_ff1",
        desc="Yaw 梯形匀速横移 45°/s ±30°（开速度前馈）",
        params={"mode": "cruise", "axis": "yaw", "amp_deg": 30.0, "speed_deg_s": 45.0, "duration_s": 18.0, "ff_vel": True},
    ),
    "spin_6rads_ff0": CaseSpec(
        name="spin_6rads_ff0",
        desc="6 rad/s 原地小陀螺四板切换（d=3.0m, r=0.26m，关速度前馈）",
        params={"mode": "spin", "distance_m": 3.0, "radius_m": 0.26, "spin_omega": 6.0, "duration_s": 15.0, "ff_vel": False},
    ),
    "spin_6rads_ff1": CaseSpec(
        name="spin_6rads_ff1",
        desc="6 rad/s 原地小陀螺四板切换（开速度前馈 + 0.05s 渐入）",
        params={"mode": "spin", "distance_m": 3.0, "radius_m": 0.26, "spin_omega": 6.0, "duration_s": 15.0, "ff_vel": True},
    ),
    "move_spin": CaseSpec(
        name="move_spin",
        desc="3m 距离 + 1.0 m/s 横向平移 + 0.4 转/s 移动小陀螺（关速度前馈）",
        params={
            "mode": "spin",
            "distance_m": 3.0,
            "radius_m": 0.26,
            "spin_omega": 2.0 * math.pi * 0.4,
            "trans_speed_mps": 1.0,
            "trans_span_m": 1.2,
            "duration_s": 18.0,
            "ff_vel": False,
        },
    ),
    "move_spin_ff1": CaseSpec(
        name="move_spin_ff1",
        desc="3m 距离 + 1.0 m/s 横向平移 + 0.4 转/s 移动小陀螺（开速度前馈）",
        params={
            "mode": "spin",
            "distance_m": 3.0,
            "radius_m": 0.26,
            "spin_omega": 2.0 * math.pi * 0.4,
            "trans_speed_mps": 1.0,
            "trans_span_m": 1.2,
            "duration_s": 18.0,
            "ff_vel": True,
        },
    ),
    "dualsine_2axis_ff1": CaseSpec(
        name="dualsine_2axis_ff1",
        desc="非谐波双频 Yaw(0.5+1.3Hz) + 慢速 Pitch(0.35Hz) 双轴联动",
        params={
            "mode": "dualsine",
            "amp_deg": 10.0,
            "freq_hz": 0.5,
            "amp2_deg": 5.0,
            "freq2_hz": 1.3,
            "pitch_amp_deg": 4.0,
            "pitch_freq_hz": 0.35,
            "duration_s": 15.0,
            "ff_vel": True,
        },
    ),
    "wrap_pi": CaseSpec(
        name="wrap_pi",
        desc="跨 ±π 边界慢速往返（专项验收电控 wrap_pi 最短弧）",
        params={"mode": "wrap", "amp_deg": 18.0, "freq_hz": 0.25, "duration_s": 24.0, "ff_vel": False},
    ),
}

CASE_ALIASES: dict[str, str] = {
    "micro_step": "micro_step_yaw",
    "spin_move_3m_1mps_0p4rps_ff0": "move_spin",
    "spin_move_3m_1mps_0p4rps_ff1": "move_spin_ff1",
    "wrap": "wrap_pi",
}


def _dedup_ordered(items: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return tuple(out)


_GATE_CASES: tuple[str, ...] = (
    "imu_quat",
    "static_hold",
    "step_yaw",
    "micro_step_yaw",
    "step_pitch",
    "sine_yaw_0p5hz_ff0",
    "sine_pitch_0p5hz_ff0",
    "cruise_yaw_ff0",
    "spin_6rads_ff0",
)

_AB_CASES: tuple[str, ...] = (
    "sine_yaw_0p5hz_ff0",
    "sine_yaw_0p5hz_ff1",
    "sine_yaw_1p2hz_ff0",
    "sine_yaw_1p2hz_ff1",
    "sine_pitch_0p5hz_ff0",
    "sine_pitch_0p5hz_ff1",
)

PRESETS: dict[str, tuple[str, ...]] = {
    "imu_quat": ("imu_quat",),
    "gate": _GATE_CASES,
    "ab": _AB_CASES,
    "full": _dedup_ordered((
        *_GATE_CASES,
        *_AB_CASES,
        "cruise_yaw_ff1",
        "spin_6rads_ff1",
        "move_spin",
        "dualsine_2axis_ff1",
    )),
    "wrap": ("wrap_pi",),
}


def expand_suite_cases(tokens: Sequence[str]) -> list[CaseSpec]:
    """将预设名或单工况名序列展开为去重保序的 CaseSpec 列表。"""
    if not tokens:
        raise ConfigArgError("套包/工况列表不能为空")
    expanded: list[str] = []
    for raw in tokens:
        key = raw.strip()
        if key in PRESETS:
            expanded.extend(PRESETS[key])
        elif key in CASE_SPECS:
            expanded.append(key)
        elif key in CASE_ALIASES:
            expanded.append(CASE_ALIASES[key])
        else:
            known = sorted(set(PRESETS.keys()) | set(CASE_SPECS.keys()) | set(CASE_ALIASES.keys()))
            raise ConfigArgError(f"未知预设或工况名 {raw!r}；可选: {', '.join(known)}")
    return [CASE_SPECS[name] for name in _dedup_ordered(expanded)]
