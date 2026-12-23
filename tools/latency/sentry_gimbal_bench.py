#!/usr/bin/env python3
"""哨兵 wire v4（sentry_bridge）无相机云台多工况执行器、套包编排与在线 250 Hz P0 拦截工具。

核心能力
--------
1. 单工况与套包统一执行：支持 `--mode <mode>` 单跑或 `--suite <preset_or_cases...>` 批量跑
   （复用单个常驻 `BenchNode`，零线程竞态，自动生成 `bags/sentry_bench_<ts>/` 与 `%02d_%s` 子目录）。
2. 先预检后录包（零废包）：锚定连续 2 帧一致反馈 → `TrajectoryGenerator` 完整预检（不通过返 10，
   套包记录 `[SKIP: safety_precheck]` 继续后续工况，不启 `ros2 bag record`）→ 轮询 `.db3` 与订阅者
   就绪（超时 4 s）→ 100 Hz 发包 → 5 帧 `control=False` 停控尾包 → `SIGINT` 优雅停录写 `metadata.yaml`。
3. 250 Hz 回调真加速度 + 在线双轴 `[IMU-Q]` P0 拦截 + 2 Hz 降频 DDS 巡检：
   - `_on_state` 直接按相邻 `header.stamp`（`1 ms <= dt <= 20 ms`）算 250 Hz 真加速度；
   - 满足双轴门禁 (`sep>=5° & |yaw|>=25° & |pitch|>=7°`) 连续 10 帧命中 `Ry·Rz` 反序立即红字告警并锁存。
4. 退出码分层：
   - `0` : 正常完成
   - `2` : CLI / 模式参数白名单错误（`ConfigArgError`）— 套包立即中止
   - `10`: 运行期物理安全预检不通过（`SafetyPrecheckError`）— 套包跳过本项继续
   - `3/4/5/6/7/8/9`: DDS 冲突 / 礼让 / RX 断流 / 无 bridge / 锚定超时 / 归中卡滞 / 录包失败 — 套包立即中止
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import select
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from bench_trajectories import (  # noqa: F401 (re-exported for callers & tests)
    CASE_ALIASES,
    CASE_SPECS,
    DEFAULT_MAX_PITCH_VEL,
    DEFAULT_MAX_YAW_VEL,
    DEFAULT_MICRO_LEVELS_DEG,
    DEFAULT_PITCH_MAX_DEG,
    DEFAULT_PITCH_MIN_DEG,
    DEFAULT_RX_TIMEOUT_S,
    FADE_OUT_SEC,
    HARD_MAX_PITCH_STEP_DEG,
    HARD_MAX_PITCH_VEL,
    HARD_MAX_YAW_VEL,
    HARD_PITCH_MAX_DEG,
    HARD_PITCH_MIN_DEG,
    MODES,
    PRESETS,
    RAMP_SEC,
    SPIN_VEL_FF_RAMP_SEC,
    BenchConfig,
    CaseSpec,
    ConfigArgError,
    SafetyPrecheckError,
    TrajectoryGenerator,
    TrajectoryPoint,
    compute_return_home_duration,
    expand_suite_cases,
    quat_order_separation_deg,
    quat_to_rotmat,
    raised_cosine_env,
    raised_cosine_window,
    rotmat_angle_diff_deg,
    rotmat_rev_yz,
    rotmat_to_zyx_eulers,
    rotmat_zyx,
    valid_gimbal_state,
    validate_mode_args,
    validate_static_args,
    wrap_pi,
)

RC_OK = 0
RC_IMPORT_ERR = 1
RC_CONFIG_ERR = 2
RC_CONFLICT_START = 3
RC_CONFLICT_RUN = 4
RC_RX_WATCHDOG = 5
RC_NO_BRIDGE = 6
RC_ANCHOR_TIMEOUT = 7
RC_RETURN_HOME_STUCK = 8
RC_BAG_FAIL = 9
RC_PRECHECK_FAIL = 10

_RED_BOLD = "\033[1;31m"
_RESET = "\033[0m"
_BAG_TOPICS = ("/debug", "/gimbal/cmd", "/gimbal/state", "/sentry_bridge/status")
_CORE_READY_TOPICS = ("/debug", "/gimbal/cmd", "/gimbal/state")


def write_csv_header(writer: csv.writer) -> None:
    writer.writerow([
        "t",
        "cmd_yaw",
        "cmd_yaw_vel",
        "fb_yaw",
        "fb_yaw_vel",
        "cmd_pitch",
        "cmd_pitch_vel",
        "fb_pitch",
        "fb_pitch_vel",
    ])


def _start_bag_record(
    node: Any,
    rclpy_mod: Any,
    bag_dir: Path,
    log_path: Path,
    stop_flag: Any,
    timeout_s: float = 4.0,
) -> Optional[subprocess.Popen]:
    """启动独立进程组 ros2 bag record 并轮询 .db3 与核心话题订阅数就绪；失败或超时必清理返 None。"""
    base_subs = {tp: node.count_subscribers(tp) for tp in _CORE_READY_TOPICS}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            ["ros2", "bag", "record", "-o", str(bag_dir), *_BAG_TOPICS],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except OSError as exc:
        try:
            log_f.close()
        except Exception:
            pass
        node.get_logger().error(f"启动 ros2 bag record 失败: {exc}")
        return None
    proc._bench_log_f = log_f  # type: ignore[attr-defined]

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and rclpy_mod.ok() and not stop_flag():
        rclpy_mod.spin_once(node, timeout_sec=0.05)
        if proc.poll() is not None:
            node.get_logger().error(f"ros2 bag record 启动即退出 (rc={proc.returncode})，详看 {log_path}")
            _stop_bag_record(proc)
            return None
        db3_ok = bag_dir.is_dir() and any(bag_dir.glob("*.db3"))
        subs_ok = all(node.count_subscribers(tp) >= base_subs[tp] + 1 for tp in _CORE_READY_TOPICS)
        if db3_ok and subs_ok:
            return proc

    if stop_flag() or not rclpy_mod.ok():
        _stop_bag_record(proc)
        return None
    if proc.poll() is not None:
        node.get_logger().error(f"ros2 bag record 异常退出 (rc={proc.returncode})，详看 {log_path}")
    else:
        node.get_logger().error(
            f"ros2 bag record 等待 {timeout_s:.1f}s 未检测到 .db3 与核心订阅者就绪，终止录包（详看 {log_path}）"
        )
    _stop_bag_record(proc)
    return None


def _send_pg_signal(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.send_signal(sig)
        except (ProcessLookupError, OSError):
            pass


def _stop_bag_record(proc: Optional[subprocess.Popen]) -> None:
    """向隔离进程组发送单次 SIGINT 并等待 ros2 bag record 写完 metadata.yaml 退出。"""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            _send_pg_signal(proc, signal.SIGINT)
            try:
                proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                _send_pg_signal(proc, signal.SIGTERM)
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    _send_pg_signal(proc, signal.SIGKILL)
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
    finally:
        log_f = getattr(proc, "_bench_log_f", None)
        if log_f is not None:
            try:
                log_f.close()
            except Exception:
                pass


def _classify_online_imu_quat(
    y_r: float, p_r: float, qw: float, qx: float, qy: float, qz: float
) -> tuple[str, float, float, float, float]:
    """在线单帧双轴 [IMU-Q] 分类：返回 (kind, e_zyx, e_rev_eff, e_deroll, r_cur_deg)。

    kind ∈ {'rev', 'mismatch', 'tilt', 'ok'}；严格对齐离线规则：
      - |roll| > 5.0° 必判 'mismatch'（FAIL），绝不误降级为 'tilt'（WARN）；
      - 对称计算 Ry·Rz 剥离局部静倾角误差 e_rev_deroll，防止「Ry·Rz + 同号静倾」误降级为 WARN。
    """
    R_m = quat_to_rotmat(float(qw), float(qx), float(qy), float(qz))
    R_zyx = rotmat_zyx(y_r, p_r)
    R_rev = rotmat_rev_yz(y_r, p_r)
    e_zyx = float(rotmat_angle_diff_deg(R_m, R_zyx))
    e_rev = float(rotmat_angle_diff_deg(R_m, R_rev))
    _, _, r_cur = rotmat_to_zyx_eulers(R_m)
    r_cur_deg = math.degrees(float(r_cur))
    e_deroll = float(rotmat_angle_diff_deg(R_m, rotmat_zyx(y_r, p_r, float(r_cur))))

    M_rev = R_rev.T @ R_m
    r_rev = math.atan2(float(M_rev[2, 1]), float(M_rev[2, 2]))
    r_rev_deg = math.degrees(r_rev)
    cr_r, sr_r = math.cos(r_rev), math.sin(r_rev)
    R_rev_r = R_rev @ np.array(
        [[1.0, 0.0, 0.0], [0.0, cr_r, -sr_r], [0.0, sr_r, cr_r]], dtype=float
    )
    e_rev_deroll = float(rotmat_angle_diff_deg(R_m, R_rev_r))

    is_rev_plain = (e_rev < 1.5) and (e_zyx > 2.5 * e_rev) and (e_zyx >= 2.0)
    is_rev_tilted = (
        (e_rev_deroll < 1.5)
        and (abs(r_rev_deg) <= 5.0)
        and (e_deroll >= 1.5)
        and (e_deroll > 1.8 * max(e_rev_deroll, 0.1))
    )
    if is_rev_plain or is_rev_tilted:
        return "rev", e_zyx, min(e_rev, e_rev_deroll), e_deroll, r_cur_deg
    if e_deroll >= 3.5 or abs(r_cur_deg) > 5.0:
        return "mismatch", e_zyx, e_rev, e_deroll, r_cur_deg
    if e_zyx >= 3.5:
        return "tilt", e_zyx, e_rev, e_deroll, r_cur_deg
    return "ok", e_zyx, e_rev, e_deroll, r_cur_deg


def _make_bench_node_class(rclpy_mod: Any, NodeCls: Any, QoSProfile: Any, ReliabilityPolicy: Any, qos_sensor: Any, msg_cls: tuple):
    Debug, GimbalCmd, GimbalState = msg_cls

    class BenchNode(NodeCls):
        def __init__(self, cmd_topic: str, state_topic: str, debug_topic: str) -> None:
            super().__init__("sentry_gimbal_bench")
            self.cmd_topic = cmd_topic
            self.state_topic = state_topic
            self.debug_topic = debug_topic

            self.latest_state: Optional[Any] = None
            self.last_rx_mono: float = 0.0
            self.rx_count: int = 0
            self.rx_invalid: int = 0
            self.max_rx_gap_s: float = 0.0
            self.first_rx_mono: float = 0.0
            self.anchor_prev: Optional[tuple[float, float]] = None
            self.anchored: Optional[tuple[float, float]] = None

            # 250 Hz 回调真实角加速度状态
            self._prev_state_ts: Optional[float] = None
            self._prev_yv: float = 0.0
            self._prev_pv: float = 0.0
            self.yaw_acc_250hz: float = 0.0
            self.pitch_acc_250hz: float = 0.0

            # 在线双轴 [IMU-Q] 实时 P0 拦截状态
            self._imu_hit_streak: int = 0
            self._imu_mismatch_streak: int = 0
            self._imu_tilt_streak: int = 0
            self._imu_last_alert_mono: float = -1e9
            self.imu_quat_alert_latched: bool = False
            self.imu_quat_mismatch_latched: bool = False
            self.imu_quat_tilt_latched: bool = False
            self.imu_quat_worst_zyx_deg: float = 0.0
            self.imu_quat_last_rev_deg: float = 0.0
            self.imu_quat_worst_deroll_deg: float = 0.0

            self.state_sub = self.create_subscription(
                GimbalState,
                state_topic,
                self._on_state,
                qos_sensor,
            )
            self.cmd_pub = None
            self.debug_pub = None
            self.publishers_created: bool = False

        def reset_case_stats(self) -> None:
            self.anchor_prev = None
            self.anchored = None
            self.rx_count = 0
            self.rx_invalid = 0
            self.max_rx_gap_s = 0.0
            self.first_rx_mono = 0.0
            self._imu_hit_streak = 0
            self._imu_mismatch_streak = 0
            self._imu_tilt_streak = 0
            self._imu_last_alert_mono = -1e9
            self.imu_quat_alert_latched = False
            self.imu_quat_mismatch_latched = False
            self.imu_quat_tilt_latched = False
            self.imu_quat_worst_zyx_deg = 0.0
            self.imu_quat_last_rev_deg = 0.0
            self.imu_quat_worst_deroll_deg = 0.0

        def conflict_threshold(self) -> int:
            return 1 if self.publishers_created else 0

        def has_peer_conflict(self) -> bool:
            return self.count_publishers(self.cmd_topic) > self.conflict_threshold()

        def _on_state(self, msg: Any) -> None:
            now = time.monotonic()
            if not valid_gimbal_state(msg.yaw, msg.pitch, msg.yaw_vel, msg.pitch_vel):
                self.rx_invalid += 1
                return

            # 1) 250 Hz 真实相邻差分角加速度（stamp==0 回退 monotonic，仅 1ms<=dt<=20ms 更新）
            hdr_t = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            ts_use = hdr_t if (hdr_t > 0.0 and math.isfinite(hdr_t)) else now
            if self._prev_state_ts is not None:
                dt = ts_use - self._prev_state_ts
                if 0.001 <= dt <= 0.020:
                    self.yaw_acc_250hz = (float(msg.yaw_vel) - self._prev_yv) / dt
                    self.pitch_acc_250hz = (float(msg.pitch_vel) - self._prev_pv) / dt
            self._prev_state_ts = ts_use
            self._prev_yv = float(msg.yaw_vel)
            self._prev_pv = float(msg.pitch_vel)

            if self.rx_count > 0:
                self.max_rx_gap_s = max(self.max_rx_gap_s, now - self.last_rx_mono)
            else:
                self.first_rx_mono = now
            self.last_rx_mono = now
            self.rx_count += 1
            self.latest_state = msg

            # 2) 连续 2 帧一致绝对角锚定
            if self.anchored is None:
                if (
                    self.anchor_prev is not None
                    and abs(wrap_pi(msg.yaw - self.anchor_prev[0])) < 0.15
                    and abs(msg.pitch - self.anchor_prev[1]) < 0.15
                ):
                    self.anchored = (float(msg.yaw), float(msg.pitch))
                else:
                    self.anchor_prev = (float(msg.yaw), float(msg.pitch))

            # 3) 在线双轴 [IMU-Q] 实时 P0 拦截
            y_r = float(msg.yaw)
            p_r = float(msg.pitch)
            if (
                abs(math.degrees(y_r)) >= 25.0
                and abs(math.degrees(p_r)) >= 7.0
                and quat_order_separation_deg(y_r, p_r) >= 5.0
            ):
                q = msg.orientation
                qn = math.sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z)
                if math.isfinite(qn) and qn > 0.5:
                    kind, e_zyx, e_rev, e_deroll, r_cur_deg = _classify_online_imu_quat(
                        y_r, p_r, float(q.w), float(q.x), float(q.y), float(q.z)
                    )
                    if kind == "rev":
                        self._imu_hit_streak += 1
                        self._imu_mismatch_streak = 0
                        self._imu_tilt_streak = 0
                        if e_zyx > self.imu_quat_worst_zyx_deg:
                            self.imu_quat_worst_zyx_deg = e_zyx
                            self.imu_quat_last_rev_deg = e_rev
                        if self._imu_hit_streak >= 10:
                            self.imu_quat_alert_latched = True
                            if now - self._imu_last_alert_mono >= 2.0:
                                self._imu_last_alert_mono = now
                                msg_txt = (
                                    f"[FAIL][IMU-Q] 实时检测到 0xB1 四元数反序 (Ry·Rz)，严禁进入手眼标定！"
                                    f" (ZYX={e_zyx:.2f}° vs Ry·Rz={e_rev:.2f}°)"
                                )
                                if sys.stderr.isatty():
                                    sys.stderr.write(f"{_RED_BOLD}{msg_txt}{_RESET}\n")
                                else:
                                    sys.stderr.write(f"{msg_txt}\n")
                                sys.stderr.flush()
                    elif kind == "mismatch":
                        self._imu_mismatch_streak += 1
                        self._imu_hit_streak = 0
                        self._imu_tilt_streak = 0
                        if e_deroll > self.imu_quat_worst_deroll_deg:
                            self.imu_quat_worst_deroll_deg = e_deroll
                        if self._imu_mismatch_streak >= 10:
                            self.imu_quat_mismatch_latched = True
                            if now - self._imu_last_alert_mono >= 2.0:
                                self._imu_last_alert_mono = now
                                msg_txt = (
                                    f"[FAIL][IMU-Q] 实时检测到 0xB1 四元数与标量姿态严重失配（非 Ry·Rz 反序），严禁进入手眼标定！"
                                    f" (扣静roll={r_cur_deg:+.1f}°后残差={e_deroll:.2f}°, ZYX={e_zyx:.2f}°)"
                                )
                                if sys.stderr.isatty():
                                    sys.stderr.write(f"{_RED_BOLD}{msg_txt}{_RESET}\n")
                                else:
                                    sys.stderr.write(f"{msg_txt}\n")
                                sys.stderr.flush()
                    elif kind == "tilt":
                        self._imu_tilt_streak += 1
                        self._imu_hit_streak = 0
                        self._imu_mismatch_streak = 0
                        if self._imu_tilt_streak >= 10:
                            self.imu_quat_tilt_latched = True
                            if now - self._imu_last_alert_mono >= 2.0:
                                self._imu_last_alert_mono = now
                                msg_txt = (
                                    f"[WARN][IMU-Q] 实时检测到疑似静态底座倾角 (roll≈{r_cur_deg:+.1f}°, ZYX={e_zyx:.2f}° -> 扣roll后 {e_deroll:.2f}°)"
                                )
                                sys.stderr.write(f"{msg_txt}\n")
                                sys.stderr.flush()
                    else:
                        self._imu_hit_streak = 0
                        self._imu_mismatch_streak = 0
                        self._imu_tilt_streak = 0

        def ensure_publishers(self) -> None:
            if self.publishers_created:
                return
            reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
            self.cmd_pub = self.create_publisher(GimbalCmd, self.cmd_topic, reliable_qos)
            self.debug_pub = self.create_publisher(Debug, self.debug_topic, reliable_qos)
            self.publishers_created = True

        def publish_pair(
            self,
            *,
            control: bool,
            pt: TrajectoryPoint,
            gs: Any,
        ) -> None:
            if self.cmd_pub is None or self.debug_pub is None:
                return
            cmd = GimbalCmd()
            cmd.header.stamp = self.get_clock().now().to_msg()
            cmd.control = bool(control)
            cmd.fire_advice = False  # 永远禁火
            cmd.yaw = float(pt.yaw)
            cmd.pitch = float(pt.pitch)
            cmd.yaw_vel = float(pt.yaw_vel) if control else 0.0
            cmd.pitch_vel = float(pt.pitch_vel) if control else 0.0
            cmd.yaw_acc = 0.0        # BL-16 永远不发加速度前馈
            cmd.pitch_acc = 0.0
            self.cmd_pub.publish(cmd)

            dbg = Debug()
            dbg.enable_control = bool(control)
            dbg.fire = False
            dbg.fire_rate = 0.0
            dbg.yaw_offest = float(wrap_pi(cmd.yaw - gs.yaw))
            dbg.pitch_offset = float(cmd.pitch - gs.pitch)
            dbg.yaw = cmd.yaw
            dbg.pitch = cmd.pitch
            dbg.yaw_gimbal = float(gs.yaw)
            dbg.pitch_gimbal = float(gs.pitch)
            dbg.bullet_speed = float(gs.bullet_speed)
            dbg.yaw_vel = cmd.yaw_vel
            dbg.pitch_vel = cmd.pitch_vel
            dbg.yaw_acc = 0.0
            dbg.pitch_acc = 0.0
            dbg.yaw_vel_gimbal = float(gs.yaw_vel)
            dbg.pitch_vel_gimbal = float(gs.pitch_vel)
            dbg.yaw_acc_gimbal = float(self.yaw_acc_250hz)
            dbg.pitch_acc_gimbal = float(self.pitch_acc_250hz)
            if hasattr(dbg, "target_valid"):
                dbg.target_valid = bool(control)
            if hasattr(dbg, "aim_plate_index"):
                dbg.aim_plate_index = int(pt.aim_plate_index)
            if hasattr(dbg, "target_yaw"):
                dbg.target_yaw = cmd.yaw
            if hasattr(dbg, "theta"):
                dbg.theta = float(pt.theta)
            if hasattr(dbg, "omega"):
                dbg.omega = float(pt.omega)
            if hasattr(dbg, "center_yaw"):
                dbg.center_yaw = float(pt.yaw)
            if hasattr(dbg, "radius"):
                dbg.radius = float(pt.radius)
            if hasattr(dbg, "single_plate"):
                dbg.single_plate = False
            if hasattr(dbg, "raw_armor_valid"):
                dbg.raw_armor_valid = False
            if hasattr(dbg, "raw_armor_yaw"):
                dbg.raw_armor_yaw = 0.0
            if hasattr(dbg, "raw_gimbal_yaw"):
                dbg.raw_gimbal_yaw = 0.0
            self.debug_pub.publish(dbg)

        def flush_stop_tail(self, yielded_to_peer: bool) -> None:
            if (
                self.publishers_created
                and not yielded_to_peer
                and rclpy_mod.ok()
                and self.latest_state is not None
                and not self.has_peer_conflict()
            ):
                gs = self.latest_state
                hold_pt = TrajectoryPoint(
                    yaw=wrap_pi(float(gs.yaw)),
                    pitch=float(gs.pitch),
                    yaw_vel=0.0,
                    pitch_vel=0.0,
                    true_yaw_vel=0.0,
                    true_pitch_vel=0.0,
                )
                self.get_logger().info(
                    f"刷出 5 帧 control=False 停控尾包 (hold yaw={math.degrees(hold_pt.yaw):+.2f}°, "
                    f"pitch={math.degrees(hold_pt.pitch):+.2f}°)"
                )
                t_tail0 = time.monotonic()
                for idx_f in range(5):
                    self.publish_pair(control=False, pt=hold_pt, gs=gs)
                    t_next = t_tail0 + (idx_f + 1) * 0.01
                    while rclpy_mod.ok():
                        rem = t_next - time.monotonic()
                        if rem <= 0.0:
                            break
                        rclpy_mod.spin_once(self, timeout_sec=min(rem, 0.005))

    return BenchNode


def _execute_return_home(
    node: Any,
    rclpy_mod: Any,
    home_yaw: float,
    home_pitch: float,
    cfg: BenchConfig,
    stop_flag: Any,
) -> int:
    """低速安全归中（仅显式 --return-home 启用，带新鲜反馈等待、严格 <=30°/s、防跨 ±170° 与卡滞熔断）。"""
    if node.has_peer_conflict():
        node.get_logger().error("[return-home] 检测到外部发布者上线，拒绝归中！")
        return RC_CONFLICT_RUN
    if not node.publishers_created:
        return RC_OK

    # 先排空停录期间 DDS 队列中的历史滞留帧，再等待至少 1 帧新鲜 /gimbal/state
    for _ in range(16):
        rclpy_mod.spin_once(node, timeout_sec=0.0)
    t_enter = time.monotonic()
    fresh_deadline = t_enter + cfg.rx_timeout_s
    while node.last_rx_mono <= t_enter and time.monotonic() < fresh_deadline and rclpy_mod.ok() and not stop_flag():
        rclpy_mod.spin_once(node, timeout_sec=0.01)
    if stop_flag() or not rclpy_mod.ok():
        return RC_OK
    if node.has_peer_conflict():
        node.get_logger().error("[return-home] 等待反馈期间检测到外部发布者上线，立即礼让退出！")
        return RC_CONFLICT_RUN
    if node.last_rx_mono <= t_enter or node.latest_state is None:
        node.get_logger().error(
            f"[return-home] 在 {cfg.rx_timeout_s:.2f}s 内未收到新鲜 {cfg.state_topic} 反馈，触发 RX 看门狗拒启归中！"
        )
        return RC_RX_WATCHDOG

    gs0 = node.latest_state
    cur_y = wrap_pi(float(gs0.yaw))
    cur_p = float(gs0.pitch)
    dy = wrap_pi(home_yaw - cur_y)
    dp = max(math.radians(cfg.pitch_min_deg), min(math.radians(cfg.pitch_max_deg), home_pitch)) - cur_p

    # 防跨 ±170° 检查（未经 allow_slew_to_pi 禁止最短弧穿过 ±170°）
    if not cfg.allow_slew_to_pi:
        for i in range(51):
            y_mid = wrap_pi(cur_y + dy * (i / 50.0))
            if abs(math.degrees(y_mid)) > 170.0:
                node.get_logger().warn(
                    f"[return-home] 最短弧将穿过 ±170°（mid={math.degrees(y_mid):+.1f}°），未授权 --allow-slew-to-pi，跳过归中。"
                )
                return RC_OK

    dur_move = compute_return_home_duration(dy, dp, cfg.max_yaw_vel, cfg.max_pitch_vel)
    timeout_s = dur_move + 2.0

    node.get_logger().info(
        f"[return-home] 低速归中 (峰值<=30°/s, dur={dur_move:.2f}s) -> "
        f"(yaw={math.degrees(home_yaw):+.2f}°, pitch={math.degrees(home_pitch):+.2f}°)"
    )
    period_s = 1.0 / cfg.tx_rate_hz
    t0 = time.monotonic()
    next_tick = t0
    last_dds_check = t0
    stuck_since: Optional[float] = None
    settled_since: Optional[float] = None
    yielded = False
    rc = RC_OK

    try:
        while rclpy_mod.ok() and not stop_flag():
            for _ in range(16):
                rclpy_mod.spin_once(node, timeout_sec=0.0)
            now = time.monotonic()
            el = now - t0
            if el >= timeout_s:
                node.get_logger().warn(f"[return-home] 归中超时 {timeout_s:.1f} s，停控退出。")
                break
            if now - last_dds_check >= 0.5:
                last_dds_check = now
                if node.has_peer_conflict():
                    node.get_logger().error("[return-home] 检测到外部发布者上线，立即礼让退出！")
                    yielded = True
                    rc = RC_CONFLICT_RUN
                    break
            if now - node.last_rx_mono > cfg.rx_timeout_s:
                node.get_logger().error("[return-home] RX 断流看门狗触发，立即熔断！")
                rc = RC_RX_WATCHDOG
                break

            gs = node.latest_state
            env, _ = raised_cosine_env(min(el, dur_move), dur_move)
            cmd_y = wrap_pi(cur_y + dy * env)
            cmd_p = max(
                math.radians(cfg.pitch_min_deg),
                min(math.radians(cfg.pitch_max_deg), cur_p + dp * env),
            )
            pt = TrajectoryPoint(yaw=cmd_y, pitch=cmd_p, yaw_vel=0.0, pitch_vel=0.0, true_yaw_vel=0.0, true_pitch_vel=0.0)
            node.publish_pair(control=True, pt=pt, gs=gs)

            err_y_deg = abs(math.degrees(wrap_pi(cmd_y - float(gs.yaw))))
            err_p_deg = abs(math.degrees(cmd_p - float(gs.pitch)))
            if err_p_deg > 8.0 or err_y_deg > 20.0:
                if stuck_since is None:
                    stuck_since = now
                elif now - stuck_since > 0.5:
                    node.get_logger().error(
                        f"[return-home] 卡滞偏差熔断触发 (err_yaw={err_y_deg:.1f}°, err_pitch={err_p_deg:.1f}° >0.5s)，立即停控中止！"
                    )
                    rc = RC_RETURN_HOME_STUCK
                    break
            else:
                stuck_since = None

            final_ey = abs(math.degrees(wrap_pi(home_yaw - float(gs.yaw))))
            final_ep = abs(math.degrees((cur_p + dp) - float(gs.pitch)))
            if el >= dur_move and final_ey < 1.0 and final_ep < 1.0:
                if settled_since is None:
                    settled_since = now
                elif now - settled_since >= 0.3:
                    node.get_logger().info("[return-home] 已平稳到达安全锚点。")
                    break
            else:
                settled_since = None

            next_tick += period_s
            sleep_s = next_tick - time.monotonic()
            if sleep_s <= 0.0:
                next_tick = time.monotonic()
            else:
                while sleep_s > 0.0 and not stop_flag() and rclpy_mod.ok():
                    rclpy_mod.spin_once(node, timeout_sec=min(sleep_s, 0.005))
                    sleep_s = next_tick - time.monotonic()
    finally:
        node.flush_stop_tail(yielded_to_peer=yielded)
    return rc


def _execute_single_case(
    node: Any,
    rclpy_mod: Any,
    cfg: BenchConfig,
    stop_flag: Any,
    *,
    explicit_fields: Optional[set[str]] = None,
    bag_dir: Optional[Path] = None,
    bag_log: Optional[Path] = None,
) -> int:
    """在已初始化的常驻 BenchNode 上严格执行「锚定 → 预检 → 启录包 → 发包 → 尾包 → 停录包」。"""
    node.reset_case_stats()

    # 1) 冲突与 bridge 检查
    if node.has_peer_conflict():
        node.get_logger().error(f"检测到 {cfg.cmd_topic} 存在其他发布者，拒绝启动！")
        return RC_CONFLICT_START
    if not cfg.allow_no_bridge and node.count_subscribers(cfg.cmd_topic) == 0:
        node.get_logger().error(
            f"未检测到 {cfg.cmd_topic} 订阅者（sentry_bridge）！请先启动 autoaim_debug.launch.py。"
        )
        return RC_NO_BRIDGE

    # 2) 等待连续 2 帧一致的绝对角锚定
    anchor_deadline = time.monotonic() + cfg.anchor_timeout_s
    while node.anchored is None and time.monotonic() < anchor_deadline and rclpy_mod.ok() and not stop_flag():
        rclpy_mod.spin_once(node, timeout_sec=0.02)
    if stop_flag() or not rclpy_mod.ok():
        return RC_OK
    if node.anchored is None or node.latest_state is None:
        node.get_logger().error(
            f"等待 {cfg.anchor_timeout_s:.1f}s 未收到连续 2 帧一致的 {cfg.state_topic} 反馈"
            f"（rx_ok={node.rx_count}, rx_invalid={node.rx_invalid}）；拒绝盲发 control=True！"
        )
        return RC_ANCHOR_TIMEOUT

    fb_yaw0, fb_pitch0 = node.anchored

    # 3) 完整轨迹与物理安全预检（不通过直接返回 2 或 10，绝不启录包！）
    try:
        gen = TrajectoryGenerator(cfg, fb_yaw0, fb_pitch0, explicit_fields=explicit_fields)
    except ConfigArgError as exc:
        node.get_logger().error(f"参数校验失败：{exc}")
        return RC_CONFIG_ERR
    except SafetyPrecheckError as exc:
        node.get_logger().error(f"物理安全预检未通过（未启录包）：{exc}")
        return RC_PRECHECK_FAIL

    if node.has_peer_conflict():
        node.get_logger().error(f"创建发布者前检测到外部 {cfg.cmd_topic} 发布者，拒绝启动。")
        return RC_CONFLICT_START

    node.ensure_publishers()

    # 4) 预检通过后再建工况目录并启动 ros2 bag record，轮询 .db3 + 订阅者就绪
    bag_proc: Optional[subprocess.Popen] = None
    if bag_dir is not None:
        log_target = bag_log or (bag_dir.parent / "bag_record.log")
        bag_dir.parent.mkdir(parents=True, exist_ok=True)
        bag_proc = _start_bag_record(
            node,
            rclpy_mod,
            bag_dir,
            log_target,
            stop_flag,
            timeout_s=4.0,
        )
        if bag_proc is None:
            if stop_flag() or not rclpy_mod.ok():
                return RC_OK
            node.get_logger().error("ros2 bag record 启动或就绪超时失败，拒绝下发 control=True，中止套包！")
            return RC_BAG_FAIL

    csv_file = None
    csv_writer = None
    exit_code = RC_OK
    yielded_to_peer = False
    tx_count = 0
    yaw_err_sq_sum = 0.0
    pitch_err_sq_sum = 0.0
    yaw_err_max_deg = 0.0
    pitch_err_max_deg = 0.0
    err_samples = 0

    try:
        if cfg.csv_path:
            csv_p = Path(cfg.csv_path)
            csv_p.parent.mkdir(parents=True, exist_ok=True)
            csv_file = open(csv_p, "w", encoding="utf-8", newline="")
            csv_writer = csv.writer(csv_file)
            write_csv_header(csv_writer)

        extra_info = (
            f" | max_sep={gen.summary_imu_quat_max_sep_deg:.1f}°" if cfg.mode == "imu_quat" else ""
        )
        node.get_logger().info(
            f"[START] mode={cfg.mode} axis={cfg.axis} ff_vel={int(cfg.ff_vel)} "
            f"duration={cfg.duration_s:.1f}s rate={cfg.tx_rate_hz:.0f}Hz | "
            f"anchor=(yaw={math.degrees(fb_yaw0):+.2f}°, pitch={math.degrees(fb_pitch0):+.2f}°) | "
            f"pitch_span=[{gen.summary_pitch_range_deg[0]:+.1f}°, {gen.summary_pitch_range_deg[1]:+.1f}°] "
            f"peak_vel=(yaw {gen.summary_peak_yaw_vel:.2f}, pitch {gen.summary_peak_pitch_vel:.2f}) rad/s"
            f"{extra_info} | fire_advice=FALSE"
        )

        # 5) 100 Hz 单调时钟主循环（DDS 冲突巡检降至 2 Hz）
        period_s = 1.0 / cfg.tx_rate_hz
        start_mono = time.monotonic()
        next_tick = start_mono
        last_log = start_mono
        last_dds_check = start_mono
        last_csv_t = -1.0

        while rclpy_mod.ok() and not stop_flag():
            for _ in range(16):
                rclpy_mod.spin_once(node, timeout_sec=0.0)

            now = time.monotonic()
            t = now - start_mono
            if t >= cfg.duration_s:
                break

            # 2 Hz 降频 DDS 冲突巡检
            if now - last_dds_check >= 0.5:
                last_dds_check = now
                if node.has_peer_conflict():
                    node.get_logger().error(f"运行期检测到其他 {cfg.cmd_topic} 发布者上线，立即礼让退出！")
                    yielded_to_peer = True
                    exit_code = RC_CONFLICT_RUN
                    break

            if now - node.last_rx_mono > cfg.rx_timeout_s:
                node.get_logger().error(
                    f"{cfg.state_topic} 断流超过 {cfg.rx_timeout_s:.2f}s（RX 看门狗触发），立即熔断停控！"
                )
                exit_code = RC_RX_WATCHDOG
                break

            gs = node.latest_state
            assert gs is not None
            pt = gen.sample(t)
            node.publish_pair(control=True, pt=pt, gs=gs)
            tx_count += 1

            ye = abs(math.degrees(wrap_pi(pt.yaw - float(gs.yaw))))
            pe = abs(math.degrees(pt.pitch - float(gs.pitch)))
            yaw_err_sq_sum += ye * ye
            pitch_err_sq_sum += pe * pe
            yaw_err_max_deg = max(yaw_err_max_deg, ye)
            pitch_err_max_deg = max(pitch_err_max_deg, pe)
            err_samples += 1

            if csv_writer is not None and t > last_csv_t:
                csv_writer.writerow([
                    f"{t:.6f}",
                    f"{pt.yaw:.6f}",
                    f"{pt.yaw_vel:.6f}",
                    f"{float(gs.yaw):.6f}",
                    f"{float(gs.yaw_vel):.6f}",
                    f"{pt.pitch:.6f}",
                    f"{pt.pitch_vel:.6f}",
                    f"{float(gs.pitch):.6f}",
                    f"{float(gs.pitch_vel):.6f}",
                ])
                last_csv_t = t

            if now - last_log >= cfg.log_period_s:
                node.get_logger().info(
                    f"[{cfg.mode}] t={t:5.1f}/{cfg.duration_s:.1f}s tx={tx_count} rx={node.rx_count} "
                    f"cmd=({math.degrees(pt.yaw):+6.2f}°,{math.degrees(pt.pitch):+5.2f}°) "
                    f"fb=({math.degrees(gs.yaw):+6.2f}°,{math.degrees(gs.pitch):+5.2f}°) "
                    f"err=({ye:4.2f}°,{pe:4.2f}°)"
                )
                last_log = now

            next_tick += period_s
            sleep_s = next_tick - time.monotonic()
            if sleep_s <= 0.0:
                next_tick = time.monotonic()
            else:
                while sleep_s > 0.0 and not stop_flag() and rclpy_mod.ok():
                    rclpy_mod.spin_once(node, timeout_sec=min(sleep_s, 0.005))
                    sleep_s = next_tick - time.monotonic()
    finally:
        # 6) 嵌套 try...finally 保证刷 5 帧尾包、停录包与关 CSV 在任意异常下均必然执行
        try:
            try:
                node.flush_stop_tail(yielded_to_peer=yielded_to_peer)
            finally:
                if bag_proc is not None:
                    try:
                        t_wait_end = time.monotonic() + 0.25
                        while time.monotonic() < t_wait_end and rclpy_mod.ok():
                            rclpy_mod.spin_once(node, timeout_sec=0.02)
                    finally:
                        _stop_bag_record(bag_proc)
        finally:
            if csv_file is not None:
                try:
                    csv_file.flush()
                finally:
                    csv_file.close()

        if err_samples > 0:
            y_rms = math.sqrt(yaw_err_sq_sum / err_samples)
            p_rms = math.sqrt(pitch_err_sq_sum / err_samples)
            rx_span = max(node.last_rx_mono - node.first_rx_mono, 1e-6)
            rx_hz = (node.rx_count - 1) / rx_span if node.rx_count > 1 else 0.0
            node.get_logger().info(
                f"[DONE] mode={cfg.mode} tx={tx_count} rx={node.rx_count} ({rx_hz:.1f}Hz, "
                f"max_gap={node.max_rx_gap_s * 1e3:.1f}ms, invalid={node.rx_invalid}) | "
                f"Yaw RMS={y_rms:.2f}° (max {yaw_err_max_deg:.2f}°) | "
                f"Pitch RMS={p_rms:.2f}° (max {pitch_err_max_deg:.2f}°)"
            )
        if node.imu_quat_alert_latched:
            node.get_logger().error(
                f"[FAIL][IMU-Q] 本次运行已锁存 0xB1 四元数反序 (Ry·Rz) 告警"
                f"（最差 ZYX={node.imu_quat_worst_zyx_deg:.2f}° vs Ry·Rz={node.imu_quat_last_rev_deg:.2f}°），严禁进入手眼标定！"
            )
        elif node.imu_quat_mismatch_latched:
            node.get_logger().error(
                f"[FAIL][IMU-Q] 本次运行已锁存 0xB1 四元数严重失配告警"
                f"（扣静 roll 后最差残差 {node.imu_quat_worst_deroll_deg:.2f}°），请查看下方离线反演公式！"
            )

    return exit_code


def _run_post_diagnosis(target_path: Path, report_path: Optional[Path] = None) -> None:
    try:
        import analyze_sentry_bag as asb

        argv = [str(target_path)]
        if report_path is not None:
            argv.extend(["--report", str(report_path)])
        asb.main(argv)
    except Exception as exc:
        sys.stderr.write(f"[WARN] 自动离线体检调用失败 ({exc})，可手动执行:\n")
        sys.stderr.write(f"  python3 -s tools/latency/analyze_sentry_bag.py {target_path}\n")
    print("PlotJuggler 250 Hz 诊断模板: tools/plotjuggler/sentry_bench_diag.xml")


def _import_ros2():
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from rclpy.signals import SignalHandlerOptions
        from autoaim_msgs.msg import Debug, GimbalCmd, GimbalState

        return rclpy, Node, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data, SignalHandlerOptions, (Debug, GimbalCmd, GimbalState)
    except ImportError as exc:
        sys.stderr.write(
            f"[错误] 无法导入 ROS 2 或 autoaim_msgs ({exc})。\n"
            "请先 source ROS 2 / cohost_env.sh / install/setup.bash 并用 python3 -s 运行。\n"
        )
        return None


def run_ros_bench(
    cfg: BenchConfig,
    ros_args: Sequence[str] = (),
    *,
    explicit_fields: Optional[set[str]] = None,
    bag_dir: Optional[Path] = None,
) -> int:
    """运行单个台架工况（保留原函数签名供外部调用）。"""
    try:
        validate_mode_args(cfg, explicit_fields=explicit_fields)
        validate_static_args(cfg)
    except ConfigArgError as exc:
        sys.stderr.write(f"[错误] 参数校验失败：{exc}\n")
        return RC_CONFIG_ERR

    ros = _import_ros2()
    if ros is None:
        return RC_IMPORT_ERR
    rclpy, Node, QoSProfile, ReliabilityPolicy, qos_sensor, SignalHandlerOptions, msg_cls = ros

    stop_requested = False

    def _on_signal(_signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    rclpy.init(args=list(ros_args), signal_handler_options=SignalHandlerOptions.NO)

    BenchNode = _make_bench_node_class(rclpy, Node, QoSProfile, ReliabilityPolicy, qos_sensor, msg_cls)
    node = BenchNode(cfg.cmd_topic, cfg.state_topic, cfg.debug_topic)
    try:
        # 初始 DDS 发现窗口
        disc_deadline = time.monotonic() + max(0.0, cfg.discovery_wait_s)
        while time.monotonic() < disc_deadline and rclpy.ok() and not stop_requested:
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.has_peer_conflict():
                node.get_logger().error(
                    f"检测到 {cfg.cmd_topic} 已有其他发布者（如 sentry_node）！已拒绝启动。"
                )
                return RC_CONFLICT_START
        if stop_requested or not rclpy.ok():
            return RC_OK

        rc = _execute_single_case(
            node,
            rclpy,
            cfg,
            lambda: stop_requested,
            explicit_fields=explicit_fields,
            bag_dir=bag_dir,
        )
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    if rc == RC_OK and bag_dir is not None and bag_dir.is_dir():
        _run_post_diagnosis(bag_dir)
    return rc


def _prompt_user_interruptible(
    prompt: str,
    node: Any,
    rclpy_mod: Any,
    stop_flag: Any,
) -> Optional[str]:
    """用 select 轮询 stop_flag 读取用户输入，确保 Ctrl-C/SIGTERM 立即中断且兼容非 tty。"""
    sys.stdout.write(prompt)
    sys.stdout.flush()
    while not stop_flag() and rclpy_mod.ok():
        rclpy_mod.spin_once(node, timeout_sec=0.0)
        try:
            ready, _, _ = select.select([sys.stdin], [], [], 0.1)
        except (InterruptedError, OSError, ValueError):
            if stop_flag() or not rclpy_mod.ok():
                sys.stdout.write("\n")
                sys.stdout.flush()
                return None
            return "q"
        if ready:
            line = sys.stdin.readline()
            if line == "":
                return "q"
            return line.strip().lower()
    sys.stdout.write("\n")
    sys.stdout.flush()
    return None


def run_ros_suite(
    cases: Sequence[CaseSpec],
    base_cfg: BenchConfig,
    *,
    out_dir: Path,
    no_bag: bool = False,
    return_home: bool = False,
    auto_yes: bool = False,
    ros_args: Sequence[str] = (),
) -> int:
    """套包模式：复用单个常驻 BenchNode 顺序执行多个工况，先预检后录包，结束自动体检。"""
    ros = _import_ros2()
    if ros is None:
        return RC_IMPORT_ERR
    rclpy, Node, QoSProfile, ReliabilityPolicy, qos_sensor, SignalHandlerOptions, msg_cls = ros

    stop_requested = False

    def _on_signal(_signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    rclpy.init(args=list(ros_args), signal_handler_options=SignalHandlerOptions.NO)

    out_dir.mkdir(parents=True, exist_ok=True)
    BenchNode = _make_bench_node_class(rclpy, Node, QoSProfile, ReliabilityPolicy, qos_sensor, msg_cls)
    node = BenchNode(base_cfg.cmd_topic, base_cfg.state_topic, base_cfg.debug_topic)

    overall_rc = RC_OK
    skipped_cases: list[str] = []
    home_anchor: Optional[tuple[float, float]] = None

    try:
        # 1) 套包启动前统一 DDS 发现检查
        disc_deadline = time.monotonic() + max(0.0, base_cfg.discovery_wait_s)
        while time.monotonic() < disc_deadline and rclpy.ok() and not stop_requested:
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.has_peer_conflict():
                node.get_logger().error(
                    f"检测到 {base_cfg.cmd_topic} 已有其他发布者（如 sentry_node）！已拒绝启动。"
                )
                return RC_CONFLICT_START
        if stop_requested or not rclpy.ok():
            return RC_OK

        if not base_cfg.allow_no_bridge and node.count_subscribers(base_cfg.cmd_topic) == 0:
            node.get_logger().error(
                f"未检测到 {base_cfg.cmd_topic} 订阅者（sentry_bridge）！请先启动 autoaim_debug.launch.py。"
            )
            return RC_NO_BRIDGE

        print("=" * 88)
        print(f"  哨兵台架套包执行 | 输出目录: {out_dir}")
        print(f"  Pitch 限位: [{base_cfg.pitch_min_deg:+.1f}°, {base_cfg.pitch_max_deg:+.1f}°] | 录包: {'OFF' if no_bag else 'ON'} | 归中: {'ON' if return_home else 'OFF'}")
        print(f"  共 {len(cases)} 项工况: {' '.join(c.name for c in cases)}")
        print("=" * 88)

        for idx, spec in enumerate(cases, start=1):
            if stop_requested or not rclpy.ok():
                break
            prefix = f"{idx:02d}_{spec.name}"
            case_dir = out_dir / prefix
            print(f"\n[{idx}/{len(cases)}] 工况: {spec.name} — {spec.desc}")

            if auto_yes:
                print("  2 秒后开始（Ctrl-C 随时安全停控）...")
                t_end = time.monotonic() + 2.0
                while time.monotonic() < t_end and rclpy.ok() and not stop_requested:
                    rclpy.spin_once(node, timeout_sec=0.05)
                if stop_requested or not rclpy.ok():
                    break
            else:
                ans = _prompt_user_interruptible(
                    "  确认周界安全按 Enter 开始（s 跳过本项，q 终止全套）: ",
                    node,
                    rclpy,
                    lambda: stop_requested,
                )
                if ans is None or stop_requested or not rclpy.ok():
                    print("[bench_suite] 收到中断信号，安全退出。")
                    break
                if ans == "q":
                    print("[bench_suite] 用户主动终止。")
                    break
                if ans == "s":
                    print(f"  [SKIP] 用户跳过 {spec.name}")
                    skipped_cases.append(f"{prefix} (user)")
                    continue

            # 组装单工况配置（继承公共安全参数；预检通过后再建目录）
            cfg_kwargs: dict[str, Any] = {
                "pitch_min_deg": base_cfg.pitch_min_deg,
                "pitch_max_deg": base_cfg.pitch_max_deg,
                "max_yaw_vel": base_cfg.max_yaw_vel,
                "max_pitch_vel": base_cfg.max_pitch_vel,
                "rx_timeout_s": base_cfg.rx_timeout_s,
                "anchor_timeout_s": base_cfg.anchor_timeout_s,
                "allow_no_bridge": base_cfg.allow_no_bridge,
                "cmd_topic": base_cfg.cmd_topic,
                "state_topic": base_cfg.state_topic,
                "debug_topic": base_cfg.debug_topic,
                "tx_rate_hz": base_cfg.tx_rate_hz,
                "log_period_s": base_cfg.log_period_s,
                **spec.params,
            }
            if spec.params.get("mode") in ("wrap", "imu_quat") and base_cfg.allow_slew_to_pi:
                cfg_kwargs["allow_slew_to_pi"] = True
            cfg_kwargs["csv_path"] = str(case_dir / "trace.csv")
            case_cfg = BenchConfig(**cfg_kwargs)

            rc = _execute_single_case(
                node,
                rclpy,
                case_cfg,
                lambda: stop_requested,
                bag_dir=(None if no_bag else (case_dir / "bag")),
                bag_log=(case_dir / "bag_record.log"),
            )
            if home_anchor is None and node.anchored is not None:
                home_anchor = node.anchored

            if rc == RC_PRECHECK_FAIL:
                print(f"  [SKIP: safety_precheck] 工况 {spec.name} 物理安全预检未通过（未录废包），继续执行下一工况。")
                skipped_cases.append(f"{prefix} (safety_precheck)")
                continue
            if rc != RC_OK:
                print(f"  [ABORT] 工况 {spec.name} 遇到硬故障/参数错误 (rc={rc})，已中止后续工况。")
                overall_rc = rc
                break

            # 仅显式 --return-home 时在工况间执行低速安全归中
            if return_home and home_anchor is not None and idx < len(cases) and not stop_requested and rclpy.ok():
                rh_rc = _execute_return_home(node, rclpy, home_anchor[0], home_anchor[1], base_cfg, lambda: stop_requested)
                if rh_rc != RC_OK:
                    print(f"  [ABORT] 安全归中异常退出 (rc={rh_rc})，已中止后续工况。")
                    overall_rc = rh_rc
                    break
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    if skipped_cases:
        print(f"\n[bench_suite] 已跳过工况: {', '.join(skipped_cases)}")

    if not no_bag and out_dir.is_dir():
        _run_post_diagnosis(out_dir, report_path=(out_dir / "REPORT.txt"))

    return overall_rc


# ---------------------------------------------------------------------------
# CLI 解析与显式参数白名单追踪
# ---------------------------------------------------------------------------


def _parse_bool_flag(value: str) -> bool:
    v = value.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"非法布尔值 {value!r}，请填 0 或 1")


def _parse_float_tuple(value: str) -> tuple[float, ...]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("列表不能为空")
    return tuple(float(p) for p in parts)


class _TrackExplicitAction(argparse.Action):
    """记录被用户在命令行显式传入的参数对应的 BenchConfig 字段名。"""

    def __init__(self, option_strings, dest, cfg_field: Optional[str] = None, **kwargs):
        self.cfg_field = cfg_field or dest
        super().__init__(option_strings, dest, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        exp = getattr(namespace, "_explicit_fields", None)
        if exp is None:
            exp = set()
            setattr(namespace, "_explicit_fields", exp)
        exp.add(self.cfg_field)


class _TrackExplicitStoreTrue(argparse.Action):
    def __init__(self, option_strings, dest, cfg_field: Optional[str] = None, **kwargs):
        self.cfg_field = cfg_field or dest
        super().__init__(option_strings, dest, nargs=0, default=False, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, True)
        exp = getattr(namespace, "_explicit_fields", None)
        if exp is None:
            exp = set()
            setattr(namespace, "_explicit_fields", exp)
        exp.add(self.cfg_field)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="哨兵 wire v4（sentry_bridge）无相机云台多工况激励、套包编排与在线 250 Hz P0 拦截工具"
    )
    # 套包编排参数
    p.add_argument(
        "--suite",
        nargs="+",
        default=None,
        help=f"一键运行预设套包或单工况序列（预设: {', '.join(PRESETS.keys())}；单工况: {', '.join(CASE_SPECS.keys())}）",
    )
    p.add_argument("--out-dir", default="", help="套包输出目录（默认 bags/sentry_bench_<时间戳>）")
    p.add_argument("--no-bag", action="store_true", help="禁用自动 ros2 bag record 录包")
    p.add_argument("--return-home", action="store_true", help="工况间启用 <=30°/s 安全低速归中（默认关闭）")
    p.add_argument("--yes", "-y", action="store_true", help="套包模式跳过 Enter 确认（改为 2 s 倒计时）")

    # 单工况通用参数
    p.add_argument("--mode", choices=MODES, default="sine", help="测试工况模式（默认 sine）")
    p.add_argument("--axis", choices=("yaw", "pitch"), default="yaw", action=_TrackExplicitAction, cfg_field="axis", help="单轴工况主轴")
    p.add_argument("--duration", type=float, default=15.0, help="运行时长 s（默认 15.0）")
    p.add_argument("--tx-rate", type=float, default=100.0, help="指令发布频率 Hz（默认 100.0）")
    p.add_argument("--ff-vel", type=_parse_bool_flag, default=False, help="是否下发速度前馈 0|1（默认 0）")

    # 模式专用参数（全部受严格白名单校验）
    p.add_argument("--amp-deg", type=float, default=None, action=_TrackExplicitAction, cfg_field="amp_deg", help="幅值 deg")
    p.add_argument("--freq-hz", type=float, default=None, action=_TrackExplicitAction, cfg_field="freq_hz", help="主频率 Hz")
    p.add_argument("--hold-sec", type=float, default=None, action=_TrackExplicitAction, cfg_field="hold_sec", help="单级保持秒数")
    p.add_argument("--transition-sec", type=float, default=1.0, action=_TrackExplicitAction, cfg_field="transition_sec", help="平滑过渡秒数")
    p.add_argument("--pitch-levels", type=_parse_float_tuple, default=None, action=_TrackExplicitAction, cfg_field="pitch_levels_deg", help="static_hold 绝对俯仰台阶 deg")
    p.add_argument("--micro-levels", type=_parse_float_tuple, default=None, action=_TrackExplicitAction, cfg_field="micro_levels_deg", help="micro_step 小幅阶梯 deg")

    p.add_argument("--speed-deg-s", type=float, default=None, action=_TrackExplicitAction, cfg_field="speed_deg_s", help="cruise 恒速 deg/s")
    p.add_argument("--accel-sec", type=float, default=0.30, action=_TrackExplicitAction, cfg_field="accel_sec", help="cruise/spin 加减速秒数")
    p.add_argument("--pause-sec", type=float, default=0.40, action=_TrackExplicitAction, cfg_field="pause_sec", help="cruise/spin 折返停顿秒数")

    p.add_argument("--distance-m", type=float, default=3.5, action=_TrackExplicitAction, cfg_field="distance_m", help="spin 目标距离 m")
    p.add_argument("--radius-m", type=float, default=0.26, action=_TrackExplicitAction, cfg_field="radius_m", help="spin 旋转半径 m")
    p.add_argument("--spin-omega", type=float, default=6.0, action=_TrackExplicitAction, cfg_field="spin_omega", help="spin 自转角速度 rad/s")
    p.add_argument("--spin-rps", type=float, default=None, action=_TrackExplicitAction, cfg_field="spin_omega", help="spin 自转转速 转/s")
    p.add_argument("--n-plates", type=int, default=4, action=_TrackExplicitAction, cfg_field="n_plates", help="spin 装甲板数量")
    p.add_argument("--spin-pitch-amp-deg", type=float, default=0.0, action=_TrackExplicitAction, cfg_field="spin_pitch_amp_deg", help="spin 慢速 Pitch 起伏 deg")
    p.add_argument("--trans-speed-mps", type=float, default=0.0, action=_TrackExplicitAction, cfg_field="trans_speed_mps", help="spin 横向平移速度 m/s")
    p.add_argument("--trans-span-m", type=float, default=1.2, action=_TrackExplicitAction, cfg_field="trans_span_m", help="spin 横向平移半程 m")

    p.add_argument("--freq2-hz", type=float, default=1.3, action=_TrackExplicitAction, cfg_field="freq2_hz", help="dualsine 第二频率 Hz")
    p.add_argument("--amp2-deg", type=float, default=4.0, action=_TrackExplicitAction, cfg_field="amp2_deg", help="dualsine 第二幅值 deg")
    p.add_argument("--pitch-amp-deg", type=float, default=4.0, action=_TrackExplicitAction, cfg_field="pitch_amp_deg", help="dualsine Pitch 联动幅值 deg")
    p.add_argument("--pitch-freq-hz", type=float, default=0.35, action=_TrackExplicitAction, cfg_field="pitch_freq_hz", help="dualsine Pitch 联动频率 Hz")

    p.add_argument("--allow-slew-to-pi", action=_TrackExplicitStoreTrue, cfg_field="allow_slew_to_pi", help="允许 wrap/imu_quat/return-home 靠近或跨 ±π")
    p.add_argument("--slew-speed-deg-s", type=float, default=20.0, action=_TrackExplicitAction, cfg_field="slew_speed_deg_s", help="wrap 过渡最大角速度 deg/s")

    # 安全边界与护栏参数
    p.add_argument("--pitch-min-deg", type=float, default=DEFAULT_PITCH_MIN_DEG, help="抬头(负)软限位 deg（默认 -28）")
    p.add_argument("--pitch-max-deg", type=float, default=DEFAULT_PITCH_MAX_DEG, help="低头(正)软限位 deg（默认 +25）")
    p.add_argument("--max-yaw-vel", type=float, default=DEFAULT_MAX_YAW_VEL, help="Yaw 峰值速度上限 rad/s（默认 6.0）")
    p.add_argument("--max-pitch-vel", type=float, default=DEFAULT_MAX_PITCH_VEL, help="Pitch 峰值速度上限 rad/s（默认 3.0）")
    p.add_argument("--rx-timeout", type=float, default=DEFAULT_RX_TIMEOUT_S, help="/gimbal/state 断流看门狗 s（默认 0.25）")
    p.add_argument("--anchor-timeout", type=float, default=3.0, help="启动等待连续 2 帧反馈超时 s（默认 3.0）")
    p.add_argument("--discovery-wait", type=float, default=0.5, help="DDS 冲突发现等待秒数（默认 0.5）")
    p.add_argument("--allow-no-bridge", action="store_true", help="跳过 /gimbal/cmd 订阅者检查（仅离线仿真调试）")

    p.add_argument("--csv", default="", help="导出 9 列 CSV（兼容 analyze_sine_ab.py）")
    p.add_argument("--log-period", type=float, default=1.0, help="状态打印周期 s（默认 1.0）")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args, ros_args = parser.parse_known_args(argv)
    explicit_fields: set[str] = getattr(args, "_explicit_fields", set())
    spin_omega = (2.0 * math.pi * args.spin_rps) if args.spin_rps is not None else args.spin_omega

    cfg = BenchConfig(
        mode=args.mode,
        axis=args.axis,
        duration_s=args.duration,
        tx_rate_hz=args.tx_rate,
        ff_vel=args.ff_vel,
        amp_deg=args.amp_deg,
        freq_hz=args.freq_hz,
        hold_sec=args.hold_sec,
        transition_sec=args.transition_sec,
        pitch_levels_deg=args.pitch_levels,
        micro_levels_deg=args.micro_levels,
        speed_deg_s=args.speed_deg_s,
        accel_sec=args.accel_sec,
        pause_sec=args.pause_sec,
        distance_m=args.distance_m,
        radius_m=args.radius_m,
        spin_omega=spin_omega,
        n_plates=args.n_plates,
        spin_pitch_amp_deg=args.spin_pitch_amp_deg,
        trans_speed_mps=args.trans_speed_mps,
        trans_span_m=args.trans_span_m,
        freq2_hz=args.freq2_hz,
        amp2_deg=args.amp2_deg,
        pitch_amp_deg=args.pitch_amp_deg,
        pitch_freq_hz=args.pitch_freq_hz,
        allow_slew_to_pi=args.allow_slew_to_pi,
        slew_speed_deg_s=args.slew_speed_deg_s,
        pitch_min_deg=args.pitch_min_deg,
        pitch_max_deg=args.pitch_max_deg,
        max_yaw_vel=args.max_yaw_vel,
        max_pitch_vel=args.max_pitch_vel,
        rx_timeout_s=args.rx_timeout,
        anchor_timeout_s=args.anchor_timeout,
        discovery_wait_s=args.discovery_wait,
        allow_no_bridge=args.allow_no_bridge,
        csv_path=args.csv,
        log_period_s=args.log_period,
    )

    repo_root = Path(_THIS_DIR).resolve().parents[1]

    if args.suite:
        try:
            cases = expand_suite_cases(args.suite)
        except ConfigArgError as exc:
            sys.stderr.write(f"[错误] {exc}\n")
            return RC_CONFIG_ERR
        out_dir = (
            Path(args.out_dir)
            if args.out_dir
            else (repo_root / "bags" / f"sentry_bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        )
        return run_ros_suite(
            cases,
            cfg,
            out_dir=out_dir,
            no_bag=args.no_bag,
            return_home=args.return_home,
            auto_yes=args.yes,
            ros_args=ros_args,
        )

    # 单工况模式：先做静态白名单与范围校验（无 ROS 也可立即返 rc=2）
    try:
        validate_mode_args(cfg, explicit_fields=explicit_fields)
        validate_static_args(cfg)
    except ConfigArgError as exc:
        sys.stderr.write(f"[错误] 参数校验失败：{exc}\n")
        return RC_CONFIG_ERR

    bag_dir: Optional[Path] = None
    if args.out_dir and not args.no_bag:
        bag_dir = Path(args.out_dir) / "bag"
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    return run_ros_bench(cfg, ros_args=ros_args, explicit_fields=explicit_fields, bag_dir=bag_dir)


if __name__ == "__main__":
    raise SystemExit(main())
