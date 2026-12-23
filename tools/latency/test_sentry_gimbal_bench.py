#!/usr/bin/env python3
"""哨兵五阶段台架诊断工具链全面单元测试（轨迹纯函数、安全护栏、合成故障分锅体检、CDR 解码与 NaN 回归）。"""

from __future__ import annotations

import csv
import io
import math
import os
import random
import sqlite3
import struct
import sys
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_sentry_bag as asb
from analyze_sine_ab import analyze_sine_run, compare_ab, load_sine_csv
from bench_trajectories import (
    CASE_SPECS,
    DEFAULT_MICRO_LEVELS_DEG,
    MODES,
    PRESETS,
    BenchConfig,
    ConfigArgError,
    SafetyPrecheckError,
    TrajectoryGenerator,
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
    wrap_pi,
)
import sentry_gimbal_bench as sgb


def _rotmat_to_quat_wxyz(R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """从 (N, 3, 3) 旋转矩阵构造单位四元数 (w, x, y, z) 供合成夹具使用。"""
    n = R.shape[0]
    w = np.empty(n)
    x = np.empty(n)
    y = np.empty(n)
    z = np.empty(n)
    for i in range(n):
        m = R[i]
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0.0:
            s = 2.0 * math.sqrt(tr + 1.0)
            w[i] = 0.25 * s
            x[i] = (m[2, 1] - m[1, 2]) / s
            y[i] = (m[0, 2] - m[2, 0]) / s
            z[i] = (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
            w[i] = (m[2, 1] - m[1, 2]) / s
            x[i] = 0.25 * s
            y[i] = (m[0, 1] + m[1, 0]) / s
            z[i] = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
            w[i] = (m[0, 2] - m[2, 0]) / s
            x[i] = (m[0, 1] + m[1, 0]) / s
            y[i] = 0.25 * s
            z[i] = (m[1, 2] + m[2, 1]) / s
        else:
            s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
            w[i] = (m[1, 0] - m[0, 1]) / s
            x[i] = (m[0, 2] + m[2, 0]) / s
            y[i] = (m[1, 2] + m[2, 1]) / s
            z[i] = 0.25 * s
    return w, x, y, z


def _encode_bridge_status_cdr(
    sec: int,
    nsec: int,
    frame_id: str,
    mode: int,
    online: bool,
    degraded: bool,
    diagnostic: str,
    *,
    big_endian: bool = False,
) -> bytes:
    """编码标准 CDR 小端/大端 sentry_interfaces/msg/BridgeStatus 字节流。"""
    endian = ">" if big_endian else "<"
    hdr = b"\x00\x00\x00\x00" if big_endian else b"\x00\x01\x00\x00"
    fid_b = (frame_id.encode("utf-8") + b"\x00") if frame_id else b""
    diag_b = diagnostic.encode("utf-8") + b"\x00"
    payload = bytearray()
    payload += struct.pack(endian + "iII", sec, nsec, len(fid_b))
    payload += fid_b
    payload += struct.pack(endian + "BBB", mode, int(online), int(degraded))
    while len(payload) % 4 != 0:
        payload.append(0)
    payload += struct.pack(endian + "I", len(diag_b))
    payload += diag_b
    return hdr + bytes(payload)


class TestBenchTrajectories(unittest.TestCase):
    def test_wrap_pi_range(self):
        self.assertAlmostEqual(wrap_pi(0.0), 0.0, places=9)
        self.assertAlmostEqual(wrap_pi(math.pi), math.pi, places=9)
        self.assertAlmostEqual(wrap_pi(-math.pi), math.pi, places=9)
        self.assertAlmostEqual(wrap_pi(3.0 * math.pi), math.pi, places=9)
        self.assertAlmostEqual(wrap_pi(math.pi + 0.1), -math.pi + 0.1, places=6)
        self.assertAlmostEqual(wrap_pi(-math.pi - 0.1), math.pi - 0.1, places=6)

    def test_valid_gimbal_state(self):
        self.assertTrue(valid_gimbal_state(1.2, -0.1, 0.5, -0.2))
        self.assertFalse(valid_gimbal_state(float("nan"), 0.0, 0.0, 0.0))
        self.assertFalse(valid_gimbal_state(0.0, math.radians(50.0), 0.0, 0.0))
        self.assertFalse(valid_gimbal_state(10.0, 0.0, 0.0, 0.0))

    def test_pitch_asymmetric_safety_limits_enforced(self):
        with self.assertRaises(ConfigArgError):
            TrajectoryGenerator(BenchConfig(mode="sine", pitch_max_deg=35.0), 0.0, 0.0)
        with self.assertRaises(ConfigArgError):
            TrajectoryGenerator(BenchConfig(mode="sine", pitch_min_deg=-40.0), 0.0, 0.0)

        # 低头初角 +22° 做 ±6° Pitch 正弦越过 +25° 限位 -> SafetyPrecheckError
        with self.assertRaises(SafetyPrecheckError):
            TrajectoryGenerator(
                BenchConfig(mode="sine", axis="pitch", amp_deg=6.0, freq_hz=0.5),
                fb_yaw0=0.0,
                fb_pitch0=math.radians(22.0),
            )

        with self.assertRaises(ConfigArgError):
            TrajectoryGenerator(
                BenchConfig(mode="step", axis="pitch", amp_deg=12.0),
                fb_yaw0=0.0,
                fb_pitch0=0.0,
            )

    def test_pitch_step_chooses_safe_single_sided_direction(self):
        gen = TrajectoryGenerator(
            BenchConfig(mode="step", axis="pitch", amp_deg=6.0, hold_sec=2.0, duration_s=8.0),
            fb_yaw0=0.0,
            fb_pitch0=math.radians(-25.0),
        )
        self.assertAlmostEqual(math.degrees(gen.sample(0.5).pitch), -25.0, places=3)
        self.assertAlmostEqual(math.degrees(gen.sample(1.5).pitch), -19.0, places=3)
        self.assertEqual(gen.sample(1.5).pitch_vel, 0.0)

    def test_peak_velocity_safety_guard(self):
        with self.assertRaises(SafetyPrecheckError):
            TrajectoryGenerator(
                BenchConfig(mode="sine", axis="yaw", amp_deg=25.0, freq_hz=1.5, max_yaw_vel=3.0),
                0.0,
                0.0,
            )

    def test_sine_soft_ramp_and_tail_fadeout_derivative_consistency(self):
        cfg = BenchConfig(mode="sine", axis="yaw", amp_deg=10.0, freq_hz=0.5, ff_vel=True, duration_s=6.0)
        gen = TrajectoryGenerator(cfg, fb_yaw0=0.3, fb_pitch0=-0.05)
        dt = 1e-4
        # 覆盖软启动段、平顶段与末尾 0.5s 淡出归锚段
        for t in (0.05, 0.25, 0.45, 0.55, 1.2, 2.3, 5.55, 5.75, 5.95):
            p_m = gen.sample(t - dt)
            p_0 = gen.sample(t)
            p_p = gen.sample(t + dt)
            num_vel = wrap_pi(p_p.yaw - p_m.yaw) / (2.0 * dt)
            self.assertAlmostEqual(p_0.yaw_vel, num_vel, delta=0.015)
        # 尾段平滑回到锚点且速度归零
        p_end = gen.sample(6.0)
        self.assertAlmostEqual(wrap_pi(p_end.yaw - 0.3), 0.0, places=6)
        self.assertAlmostEqual(p_end.yaw_vel, 0.0, places=6)

        # dualsine 尾段同样归锚
        cfg_d = BenchConfig(mode="dualsine", duration_s=6.0, ff_vel=True)
        gen_d = TrajectoryGenerator(cfg_d, fb_yaw0=-0.2, fb_pitch0=0.05)
        pd_end = gen_d.sample(6.0)
        self.assertAlmostEqual(wrap_pi(pd_end.yaw - (-0.2)), 0.0, places=6)
        self.assertAlmostEqual(pd_end.pitch, 0.05, places=6)
        self.assertAlmostEqual(pd_end.yaw_vel, 0.0, places=6)
        self.assertAlmostEqual(pd_end.pitch_vel, 0.0, places=6)

    def test_cruise_constant_velocity_plateau_and_continuity(self):
        cfg = BenchConfig(
            mode="cruise", axis="yaw", amp_deg=20.0, speed_deg_s=30.0,
            accel_sec=0.3, pause_sec=0.4, ff_vel=True, duration_s=10.0,
        )
        gen = TrajectoryGenerator(cfg, fb_yaw0=0.0, fb_pitch0=0.0)
        target_v = math.radians(30.0)
        ts = np.arange(0.0, 10.0, 0.01)
        vels = np.array([gen.sample(float(t)).yaw_vel for t in ts])
        pos = np.unwrap([gen.sample(float(t)).yaw for t in ts])

        const_neg = np.abs(vels + target_v) < 1e-4
        self.assertGreaterEqual(int(np.sum(const_neg)) * 0.01, 0.95)
        num_v = np.gradient(pos, 0.01)
        self.assertLess(float(np.max(np.abs(num_v[5:-5] - vels[5:-5]))), 0.05)

    def test_spin_geometry_plate_switch_and_vel_ff_ramp(self):
        cfg = BenchConfig(
            mode="spin", distance_m=3.5, radius_m=0.26, spin_omega=6.0,
            n_plates=4, ff_vel=True, duration_s=5.0,
        )
        gen = TrajectoryGenerator(cfg, fb_yaw0=0.2, fb_pitch0=0.0)
        # 首次换板前 sw_scale = 1.0
        pt_before_sw = gen.sample(0.10)
        self.assertAlmostEqual(pt_before_sw.yaw_vel, pt_before_sw.true_yaw_vel, places=6)

        plates = set()
        switched_ramp_seen = False
        prev_plate = None
        for i in range(1, 500):
            t = i * 0.01
            pt = gen.sample(t)
            plates.add(pt.aim_plate_index)
            if prev_plate is not None and pt.aim_plate_index != prev_plate:
                self.assertLess(abs(pt.yaw_vel), 0.25 * abs(pt.true_yaw_vel) + 1e-3)
                switched_ramp_seen = True
            prev_plate = pt.aim_plate_index
        self.assertEqual(plates, {0, 1, 2, 3})
        self.assertTrue(switched_ramp_seen)

    def test_spin_with_lateral_translation_3m_1mps_0p4rps(self):
        cfg = BenchConfig(
            mode="spin",
            distance_m=3.0,
            radius_m=0.26,
            spin_omega=2.0 * math.pi * 0.4,
            n_plates=4,
            trans_speed_mps=1.0,
            trans_span_m=1.2,
            ff_vel=True,
            duration_s=18.0,
        )
        gen = TrajectoryGenerator(cfg, fb_yaw0=0.0, fb_pitch0=0.0)
        # 首次换板前 sw_scale = 1.0
        pt_early = gen.sample(0.10)
        self.assertAlmostEqual(pt_early.yaw_vel, pt_early.true_yaw_vel, places=6)

        yaws = []
        plates = set()
        dt = 1e-4
        checked_deriv = 0
        for i in range(100, 1700, 2):
            t = i * 0.01
            p_m = gen.sample(t - dt)
            p_0 = gen.sample(t)
            p_p = gen.sample(t + dt)
            yaws.append(math.degrees(p_0.yaw))
            plates.add(p_0.aim_plate_index)
            if p_m.aim_plate_index == p_0.aim_plate_index == p_p.aim_plate_index:
                num_v = wrap_pi(p_p.yaw - p_m.yaw) / (2.0 * dt)
                self.assertAlmostEqual(p_0.true_yaw_vel, num_v, delta=0.015)
                checked_deriv += 1
        self.assertEqual(plates, {0, 1, 2, 3})
        self.assertGreater(checked_deriv, 200)
        self.assertGreater(max(yaws), 20.0)
        self.assertLess(min(yaws), -20.0)

    def test_all_modes_pure_function_idempotency(self):
        """所有 9 种模式乱序采样与顺序采样必须逐位一致（彻底无状态）。"""
        mode_cfgs = [
            (BenchConfig(mode="static_hold", duration_s=14.0), 0.2, 0.0),
            (BenchConfig(mode="step", axis="yaw", amp_deg=15.0, duration_s=10.0), 0.2, 0.0),
            (BenchConfig(mode="micro_step", axis="yaw", duration_s=14.0), 0.2, 0.0),
            (BenchConfig(mode="sine", axis="yaw", amp_deg=10.0, freq_hz=0.5, ff_vel=True, duration_s=10.0), 0.2, 0.0),
            (BenchConfig(mode="cruise", axis="yaw", amp_deg=20.0, speed_deg_s=30.0, ff_vel=True, duration_s=10.0), 0.2, 0.0),
            (BenchConfig(mode="spin", spin_omega=6.0, ff_vel=True, duration_s=6.0), 0.2, 0.0),
            (BenchConfig(mode="spin", distance_m=3.0, spin_omega=2.5, trans_speed_mps=1.0, trans_span_m=1.2, ff_vel=True, duration_s=10.0), 0.2, 0.0),
            (BenchConfig(mode="dualsine", ff_vel=True, duration_s=8.0), 0.2, 0.0),
            (BenchConfig(mode="wrap", amp_deg=18.0, freq_hz=0.25, ff_vel=True, duration_s=14.0), math.radians(172.0), 0.0),
            (BenchConfig(mode="imu_quat", duration_s=13.0), math.radians(40.0), math.radians(2.0)),
        ]
        rng = random.Random(20261222)
        for cfg, y0, p0 in mode_cfgs:
            gen = TrajectoryGenerator(cfg, y0, p0)
            ts = [round(i * 0.037, 6) for i in range(1, int(cfg.duration_s / 0.037))]
            seq = [gen.sample(t) for t in ts]
            order = list(range(len(ts)))
            rng.shuffle(order)
            shuffled = [None] * len(ts)
            for idx in order:
                shuffled[idx] = gen.sample(ts[idx])
            self.assertEqual(seq, shuffled, f"mode={cfg.mode} 乱序采样与顺序采样不一致！")

    def test_imu_quat_multi_anchors_separation_and_anti_wrap(self):
        for y0_deg in (0.0, 82.0, 155.0, -135.0):
            cfg = BenchConfig(mode="imu_quat", duration_s=13.0, hold_sec=1.6, transition_sec=1.0)
            gen = TrajectoryGenerator(cfg, math.radians(y0_deg), math.radians(3.0))
            self.assertGreaterEqual(gen.summary_imu_quat_max_sep_deg, 6.0)
            max_sep = 0.0
            for i in range(1301):
                pt = gen.sample(i * 0.01)
                self.assertLessEqual(abs(math.degrees(pt.yaw)), 170.0 + 1e-6)
                max_sep = max(max_sep, quat_order_separation_deg(pt.yaw, pt.pitch))
            self.assertGreaterEqual(max_sep, 6.0)
            # 末尾平滑归锚
            p_end = gen.sample(13.0)
            self.assertAlmostEqual(wrap_pi(p_end.yaw - math.radians(y0_deg)), 0.0, places=5)
            self.assertAlmostEqual(p_end.pitch, math.radians(3.0), places=5)

        # 贴近 ±180° 且未授权应抛 SafetyPrecheckError
        with self.assertRaises(SafetyPrecheckError):
            TrajectoryGenerator(BenchConfig(mode="imu_quat", duration_s=13.0), math.radians(176.0), 0.0)

    def test_micro_step_levels_and_pitch_soft_limits(self):
        gen = TrajectoryGenerator(BenchConfig(mode="micro_step", axis="yaw", duration_s=16.0), 0.1, 0.0)
        # 初始 1s 停锚点，随后每 1.5s 切换默认微阶梯，前馈恒 0
        self.assertAlmostEqual(gen.sample(0.5).yaw, 0.1, places=6)
        for idx, lv_deg in enumerate(DEFAULT_MICRO_LEVELS_DEG):
            t_mid = 1.0 + idx * 1.5 + 0.75
            pt = gen.sample(t_mid)
            self.assertAlmostEqual(math.degrees(wrap_pi(pt.yaw - 0.1)), lv_deg, places=4)
            self.assertEqual(pt.yaw_vel, 0.0)
            self.assertEqual(pt.pitch_vel, 0.0)

        # Pitch 靠近 +25° 软限位做 ±2.0° 微阶跃应被安全预检拦截
        with self.assertRaises(SafetyPrecheckError):
            TrajectoryGenerator(
                BenchConfig(mode="micro_step", axis="pitch", duration_s=15.0),
                0.0,
                math.radians(24.0),
            )

    def test_cross_mode_disallowed_args_rejected_rc2(self):
        # Python 构造非默认跨模式字段抛 ConfigArgError
        with self.assertRaises(ConfigArgError):
            TrajectoryGenerator(BenchConfig(mode="sine", spin_omega=8.0), 0.0, 0.0)
        # CLI 显式传与默认相等的跨模式字段也返回 rc=2
        rc = sgb.main(["--mode", "sine", "--spin-omega", "6.0"])
        self.assertEqual(rc, sgb.RC_CONFIG_ERR)
        rc2 = sgb.main(["--mode", "static_hold", "--freq-hz", "0.5"])
        self.assertEqual(rc2, sgb.RC_CONFIG_ERR)

    def test_presets_dedup_and_aliases(self):
        full = PRESETS["full"]
        self.assertEqual(len(full), len(set(full)), "PRESETS['full'] 存在重复工况！")
        for k in PRESETS["gate"]:
            self.assertIn(k, full)
        for k in PRESETS["ab"]:
            self.assertIn(k, full)
        self.assertEqual([c.name for c in expand_suite_cases(["micro_step", "wrap"])], ["micro_step_yaw", "wrap_pi"])

    def test_wrap_pi_safety_and_smooth_boundary_crossing(self):
        with self.assertRaises(SafetyPrecheckError):
            TrajectoryGenerator(BenchConfig(mode="wrap", duration_s=18.0), fb_yaw0=0.0, fb_pitch0=0.0)

        gen = TrajectoryGenerator(
            BenchConfig(mode="wrap", amp_deg=18.0, freq_hz=0.25, duration_s=14.0, ff_vel=True),
            fb_yaw0=math.radians(172.0),
            fb_pitch0=0.0,
        )
        prev_yaw = gen.sample(0.0).yaw
        crossings = 0
        for i in range(1, 1400):
            pt = gen.sample(i * 0.01)
            self.assertGreater(pt.yaw, -math.pi)
            self.assertLessEqual(pt.yaw, math.pi)
            self.assertLess(abs(wrap_pi(pt.yaw - prev_yaw)), 0.02)
            if (prev_yaw > 2.5 and pt.yaw < -2.5) or (prev_yaw < -2.5 and pt.yaw > 2.5):
                crossings += 1
            prev_yaw = pt.yaw
        self.assertGreaterEqual(crossings, 4)

    def test_static_hold_and_dualsine_profiles(self):
        g_hold = TrajectoryGenerator(
            BenchConfig(mode="static_hold", duration_s=16.0, hold_sec=2.0, transition_sec=1.0),
            fb_yaw0=0.4,
            fb_pitch0=0.0,
        )
        self.assertAlmostEqual(g_hold.sample(0.5).yaw, 0.4, places=6)
        self.assertAlmostEqual(g_hold.sample(0.5).pitch, 0.0, places=6)
        self.assertAlmostEqual(math.degrees(g_hold.sample(3.5).pitch), -10.0, delta=0.1)

        g_dual = TrajectoryGenerator(
            BenchConfig(mode="dualsine", duration_s=10.0, ff_vel=True),
            fb_yaw0=-0.2,
            fb_pitch0=-0.05,
        )
        p = g_dual.sample(2.0)
        self.assertNotEqual(p.yaw_vel, 0.0)
        self.assertNotEqual(p.pitch_vel, 0.0)

    def test_sine_csv_roundtrip_with_analyze_sine_ab(self):
        with tempfile.TemporaryDirectory() as td:
            p_off = Path(td) / "yaw_off.csv"
            p_on = Path(td) / "yaw_on.csv"
            for path, ff_vel, lag_s, gain in (
                (p_off, False, 0.045, 0.96),
                (p_on, True, 0.010, 1.00),
            ):
                cfg = BenchConfig(
                    mode="sine", axis="yaw", amp_deg=10.0, freq_hz=0.5,
                    ff_vel=ff_vel, duration_s=12.0,
                )
                gen = TrajectoryGenerator(cfg, fb_yaw0=0.5, fb_pitch0=-0.03)
                with open(path, "w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f)
                    sgb.write_csv_header(w)
                    for i in range(1140):  # 裁去末尾 0.6s 淡出段模拟稳态正弦
                        t = i * 0.01
                        pt = gen.sample(t)
                        fb_pt = gen.sample(max(0.0, t - lag_s))
                        fb_yaw = wrap_pi(0.5 + gain * wrap_pi(fb_pt.yaw - 0.5))
                        w.writerow([
                            f"{t:.6f}",
                            f"{pt.yaw:.6f}", f"{pt.yaw_vel:.6f}",
                            f"{fb_yaw:.6f}", f"{gain * fb_pt.true_yaw_vel:.6f}",
                            f"{pt.pitch:.6f}", f"{pt.pitch_vel:.6f}",
                            f"{fb_pt.pitch:.6f}", f"{fb_pt.true_pitch_vel:.6f}",
                        ])
            ra = analyze_sine_run(load_sine_csv(p_off), axis="yaw")
            rb = analyze_sine_run(load_sine_csv(p_on), axis="yaw")
            self.assertAlmostEqual(ra["lag_ms"], 45.0, delta=1.0)
            self.assertAlmostEqual(rb["lag_ms"], 10.0, delta=1.0)
            self.assertEqual(compare_ab(ra, rb)["verdict"], "PASS")

    def test_wrap_pi_preset_centered_anchor_with_allow_slew(self):
        """wrap_pi 预设在居中锚点 (fb_yaw0=0°) + allow_slew_to_pi=True 必须成功通过；时长不足抛 SafetyPrecheckError。"""
        spec = CASE_SPECS["wrap_pi"]
        self.assertGreaterEqual(spec.params["duration_s"], 24.0)
        cfg = BenchConfig(**{**spec.params, "allow_slew_to_pi": True})
        gen = TrajectoryGenerator(cfg, fb_yaw0=0.0, fb_pitch0=0.0)
        # 验证完成跨 ±π 往返
        prev = gen.sample(0.0).yaw
        crossings = 0
        for i in range(1, int(cfg.duration_s * 100)):
            cur = gen.sample(i * 0.01).yaw
            if (prev > 2.5 and cur < -2.5) or (prev < -2.5 and cur > 2.5):
                crossings += 1
            prev = cur
        self.assertGreaterEqual(crossings, 2)

        # 时长不足依赖运行期 fb_yaw0，必须抛 SafetyPrecheckError (rc=10) 而非 ConfigArgError (rc=2)
        with self.assertRaises(SafetyPrecheckError):
            TrajectoryGenerator(
                BenchConfig(mode="wrap", amp_deg=18.0, freq_hz=0.25, duration_s=15.0, allow_slew_to_pi=True),
                fb_yaw0=0.0,
                fb_pitch0=0.0,
            )

    def test_spin_accel_pause_and_imu_quat_duration_static_validation(self):
        """spin 校验 accel_sec/pause_sec；imu_quat 校验 duration_s 覆盖航点总时长。"""
        for bad_acc in (-10.0, 0.0, 0.05, 5.0, float("nan")):
            with self.assertRaises(ConfigArgError):
                TrajectoryGenerator(BenchConfig(mode="spin", accel_sec=bad_acc), 0.0, 0.0)
        for bad_pause in (-0.5, 6.0, float("inf")):
            with self.assertRaises(ConfigArgError):
                TrajectoryGenerator(BenchConfig(mode="spin", pause_sec=bad_pause), 0.0, 0.0)
        # CLI 路径同样返回 RC_CONFIG_ERR
        self.assertEqual(sgb.main(["--mode", "spin", "--accel-sec", "-10"]), sgb.RC_CONFIG_ERR)
        self.assertEqual(sgb.main(["--mode", "spin", "--accel-sec", "0"]), sgb.RC_CONFIG_ERR)

        # imu_quat 默认 4*(1.0+1.6)+1.0 = 11.4s，给 8.0s 必抛 ConfigArgError
        with self.assertRaises(ConfigArgError):
            TrajectoryGenerator(
                BenchConfig(mode="imu_quat", duration_s=8.0, hold_sec=1.6, transition_sec=1.0),
                fb_yaw0=0.0,
                fb_pitch0=0.0,
            )

    def test_return_home_duration_peak_velocity_strictly_bounded(self):
        """compute_return_home_duration 确保 raised_cosine_env 峰值速度严格 <= 30°/s 且不超用户限速。"""
        for dy_deg, dp_deg, max_yv, max_pv in (
            (120.0, 10.0, 6.0, 3.0),
            (45.0, -15.0, math.radians(15.0), math.radians(10.0)),
            (5.0, 2.0, 6.0, 3.0),
            (-160.0, 18.0, 6.0, 3.0),
        ):
            dy = math.radians(dy_deg)
            dp = math.radians(dp_deg)
            dur = compute_return_home_duration(dy, dp, max_yv, max_pv)
            self.assertGreaterEqual(dur, 0.5)
            # 在 t = dur / 2 处 raised_cosine_env 导数取解析峰值
            _, env_dot_pk = raised_cosine_env(0.5 * dur, dur)
            peak_yv = abs(dy) * env_dot_pk
            peak_pv = abs(dp) * env_dot_pk
            self.assertLessEqual(peak_yv, min(math.radians(30.0), max_yv) + 1e-9)
            self.assertLessEqual(peak_pv, min(math.radians(30.0), max_pv) + 1e-9)


class TestAnalyzeSentryBagSyntheticFixtures(unittest.TestCase):
    """纯 NumPy 零 ROS 合成故障夹具单测：覆盖 7 类核心门禁与防假阳性/防假阴性红线。"""

    def test_imu_quat_normal_zyx_pass(self):
        n = 200
        y = np.radians(np.linspace(30.0, 60.0, n))
        p = np.radians(np.full(n, 10.0))
        R = rotmat_zyx(y, p)
        qw, qx, qy, qz = _rotmat_to_quat_wxyz(R)
        res = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": qw, "qx": qx, "qy": qy, "qz": qz})
        self.assertEqual(res["status"], "PASS")
        self.assertFalse(res["metrics"]["reversed_order"])

    def test_imu_quat_reversed_ry_rz_fail(self):
        n = 200
        y = np.radians(np.linspace(30.0, 60.0, n))
        p = np.radians(np.full(n, 10.0))
        R = rotmat_rev_yz(y, p)
        qw, qx, qy, qz = _rotmat_to_quat_wxyz(R)
        res = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": qw, "qx": qx, "qy": qy, "qz": qz})
        self.assertEqual(res["status"], "FAIL")
        self.assertTrue(res["metrics"]["reversed_order"])
        self.assertIn("反序", res["summary"])

    def test_imu_quat_reversed_low_separation_inconclusive(self):
        """防假阴性红线：即使固件反序，低分离度/单轴包必须报 INCONCLUSIVE，严禁报 PASS。"""
        n = 200
        y = np.radians(np.full(n, 15.0))
        p = np.radians(np.full(n, 5.0))
        R = rotmat_rev_yz(y, p)
        qw, qx, qy, qz = _rotmat_to_quat_wxyz(R)
        res = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": qw, "qx": qx, "qy": qy, "qz": qz})
        self.assertEqual(res["status"], "INCONCLUSIVE")

    def test_imu_quat_static_base_tilt_warn_not_reversed_fail(self):
        """健康 ZYX + 1.8° 静态底座倾角 -> WARN（不得误报反序 FAIL）。"""
        n = 200
        y = np.radians(np.linspace(30.0, 60.0, n))
        p = np.radians(np.full(n, 10.0))
        R = rotmat_zyx(y, p, np.radians(np.full(n, 1.8)))
        qw, qx, qy, qz = _rotmat_to_quat_wxyz(R)
        res = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": qw, "qx": qx, "qy": qy, "qz": qz})
        self.assertEqual(res["status"], "WARN")
        self.assertFalse(res["metrics"]["reversed_order"])

    def test_imu_quat_mismatch_fingerprints(self):
        """覆盖 6 类常见电控 0xB1 四元数打包错误指纹：xyzw 错序 / 共轭 / 单轴与双轴反号 / 零偏 / 全零与未归一化。"""
        # 4 个对称双轴斜角（贴合 imu_quat 预设，确保 conjugate 与 both_axes_sign_flipped 物理可分）
        y = np.radians(np.concatenate([np.full(50, 35.0), np.full(50, 35.0), np.full(50, -35.0), np.full(50, -35.0)]))
        p = np.radians(np.concatenate([np.full(50, 10.0), np.full(50, -10.0), np.full(50, -10.0), np.full(50, 10.0)]))
        qw, qx, qy, qz = _rotmat_to_quat_wxyz(rotmat_zyx(y, p))

        # 1) xyzw 错当成 wxyz 发
        r_xyzw = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": qx, "qx": qy, "qy": qz, "qz": qw})
        self.assertEqual(r_xyzw["status"], "FAIL")
        self.assertEqual(r_xyzw["metrics"]["diagnosis"], "xyzw_field_order")
        self.assertIn("[w, x, y, z]", r_xyzw["metrics"]["fix_hint"])

        # 2) 共轭 q*（world<->gimbal 方向写反）
        r_conj = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": qw, "qx": -qx, "qy": -qy, "qz": -qz})
        self.assertEqual(r_conj["status"], "FAIL")
        self.assertEqual(r_conj["metrics"]["diagnosis"], "conjugate")
        self.assertIn("共轭", r_conj["summary"])

        # 3) Pitch 单轴反号
        qw_p, qx_p, qy_p, qz_p = _rotmat_to_quat_wxyz(rotmat_zyx(y, -p))
        r_pflip = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": qw_p, "qx": qx_p, "qy": qy_p, "qz": qz_p})
        self.assertEqual(r_pflip["status"], "FAIL")
        self.assertEqual(r_pflip["metrics"]["diagnosis"], "pitch_sign_flipped")

        # 4) Yaw 单轴反号
        qw_y, qx_y, qy_y, qz_y = _rotmat_to_quat_wxyz(rotmat_zyx(-y, p))
        r_yflip = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": qw_y, "qx": qx_y, "qy": qy_y, "qz": qz_y})
        self.assertEqual(r_yflip["status"], "FAIL")
        self.assertEqual(r_yflip["metrics"]["diagnosis"], "yaw_sign_flipped")

        # 5) 双轴同时反号（非共轭，大斜角下必须与 conjugate 准确区分）
        qw_b, qx_b, qy_b, qz_b = _rotmat_to_quat_wxyz(rotmat_zyx(-y, -p))
        r_bflip = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": qw_b, "qx": qx_b, "qy": qy_b, "qz": qz_b})
        self.assertEqual(r_bflip["status"], "FAIL")
        self.assertEqual(r_bflip["metrics"]["diagnosis"], "both_axes_sign_flipped")

        # 6) 固定常值零点偏移（如标量取电机编码器、四元数取 IMU）
        qw_o, qx_o, qy_o, qz_o = _rotmat_to_quat_wxyz(rotmat_zyx(y + math.radians(14.0), p - math.radians(4.0)))
        r_off = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": qw_o, "qx": qx_o, "qy": qy_o, "qz": qz_o})
        self.assertEqual(r_off["status"], "FAIL")
        self.assertEqual(r_off["metrics"]["diagnosis"], "const_euler_offset")
        self.assertIn("零点偏移", r_off["summary"])

        # 7) 全零四元数：标量有效时必须直接判 FAIL，不得模糊判 INCONCLUSIVE
        zeros = np.zeros_like(y)
        r_zero = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": zeros, "qx": zeros, "qy": zeros, "qz": zeros})
        self.assertEqual(r_zero["status"], "FAIL")
        self.assertEqual(r_zero["metrics"]["diagnosis"], "zero_or_bad_norm")

        # 8) 未归一化四元数（模长 1.5）：判 FAIL 并提示归一化
        r_norm = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": 1.5 * qw, "qx": 1.5 * qx, "qy": 1.5 * qy, "qz": 1.5 * qz})
        self.assertEqual(r_norm["status"], "FAIL")
        self.assertEqual(r_norm["metrics"]["diagnosis"], "unnormalized_quat")

    def test_yaw_healthy_underdamped_step_no_false_positive(self):
        """正常快响应欠阻尼 Yaw 阶跃（无中途反刹）必须判 PASS（零假阳性回归）。"""
        dt = 0.004
        st_t = np.arange(0.0, 6.0, dt)
        ct = np.arange(0.0, 6.0, 0.01)
        step_r = math.radians(15.0)
        cmd_y = np.where(ct < 1.0, 0.0, np.where(ct < 3.5, step_r, 0.0))
        fb_y = np.zeros_like(st_t)
        wn, zeta = 35.0, 0.55
        wd = wn * math.sqrt(1.0 - zeta * zeta)
        phi = math.atan2(math.sqrt(1.0 - zeta * zeta), zeta)
        for t_sw, amp in ((1.0, step_r), (3.5, -step_r)):
            m = st_t >= t_sw
            tau = st_t[m] - t_sw
            resp = amp * (1.0 - (np.exp(-zeta * wn * tau) / math.sqrt(1.0 - zeta * zeta)) * np.sin(wd * tau + phi))
            fb_y[m] += resp
        fb_yv = np.gradient(fb_y, dt)
        state = {"t": st_t, "yaw": fb_y, "yaw_vel": fb_yv, "pitch": np.zeros_like(st_t), "pitch_vel": np.zeros_like(st_t)}
        cmd = {"t": ct, "control": np.ones(len(ct), dtype=bool), "yaw": cmd_y, "yaw_vel": np.zeros_like(ct), "pitch": np.zeros_like(ct), "pitch_vel": np.zeros_like(ct)}
        res = asb.analyze_yaw(state, cmd)
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["metrics"]["m_peak"]["hits"], 0)

    def test_yaw_midtravel_reverse_brake_m_peak_both_signs_fail(self):
        """正/负向 Yaw 阶跃含 250 Hz 中途反刹 M 形双峰必须均被判 FAIL。"""
        dt = 0.004
        st_t = np.arange(0.0, 6.0, dt)
        ct = np.arange(0.0, 6.0, 0.01)
        step_r = math.radians(15.0)
        cmd_y = np.where(ct < 1.0, 0.0, np.where(ct < 3.5, step_r, 0.0))
        fb_yv = np.zeros_like(st_t)

        # 构造典型 M 形速度双峰（首峰 4.8 rad/s -> 中途反刹 12ms 跌至 2.4 rad/s -> 二次加速至 4.1 rad/s -> 停稳）
        def _m_vel_profile(tau: np.ndarray) -> np.ndarray:
            v = np.zeros_like(tau)
            # 0..28ms: 加速到 4.8
            m1 = (tau >= 0.012) & (tau < 0.032)
            v[m1] = 4.8 * (tau[m1] - 0.012) / 0.020
            # 32..48ms: 强反刹 -160 rad/s^2 跌至 2.2
            m2 = (tau >= 0.032) & (tau < 0.048)
            v[m2] = 4.8 - 162.5 * (tau[m2] - 0.032)
            # 48..66ms: 二次正向加速 +110 rad/s^2 回升至 4.2
            m3 = (tau >= 0.048) & (tau < 0.066)
            v[m3] = 2.2 + 111.0 * (tau[m3] - 0.048)
            # 66..106ms: 收尾减速至 0
            m4 = (tau >= 0.066) & (tau < 0.106)
            v[m4] = 4.2 * (1.0 - (tau[m4] - 0.066) / 0.040)
            return v

        for t_sw, sgn in ((1.0, 1.0), (3.5, -1.0)):
            m = (st_t >= t_sw) & (st_t < t_sw + 0.15)
            fb_yv[m] = sgn * _m_vel_profile(st_t[m] - t_sw)
        fb_y = np.cumsum(fb_yv) * dt
        # 缩放到精确覆盖 ±15°
        scale = step_r / max(float(np.max(fb_y)), 1e-6)
        fb_y *= scale
        fb_yv *= scale
        state = {"t": st_t, "yaw": fb_y, "yaw_vel": fb_yv, "pitch": np.zeros_like(st_t), "pitch_vel": np.zeros_like(st_t)}
        cmd = {"t": ct, "control": np.ones(len(ct), dtype=bool), "yaw": cmd_y, "yaw_vel": np.zeros_like(ct), "pitch": np.zeros_like(ct), "pitch_vel": np.zeros_like(ct)}
        res = asb.analyze_yaw(state, cmd)
        self.assertEqual(res["status"], "FAIL")
        self.assertEqual(res["metrics"]["m_peak"]["hits"], 2)
        self.assertEqual(res["metrics"]["m_peak"]["total"], 2)

    def test_pitch_symmetric_cancelling_static_error_fail(self):
        """正负平台对称静差 (+1.2° / -1.2°) 全局中位为 0，分平台最坏静差必须判 FAIL。"""
        dt = 0.004
        st_t = np.arange(0.0, 8.0, dt)
        ct = np.arange(0.0, 8.0, 0.01)
        cmd_p = np.where(ct < 4.0, math.radians(-8.0), math.radians(8.0))
        fb_p = np.where(st_t < 4.0, math.radians(-8.0 + 1.2), math.radians(8.0 - 1.2))
        state = {"t": st_t, "yaw": np.zeros_like(st_t), "yaw_vel": np.zeros_like(st_t), "pitch": fb_p, "pitch_vel": np.zeros_like(st_t)}
        cmd = {"t": ct, "control": np.ones(len(ct), dtype=bool), "yaw": np.zeros_like(ct), "yaw_vel": np.zeros_like(ct), "pitch": cmd_p, "pitch_vel": np.zeros_like(ct)}
        res = asb.analyze_pitch(state, cmd)
        self.assertEqual(res["status"], "FAIL")
        self.assertGreaterEqual(abs(res["metrics"]["worst_static_err_deg"]), 1.15)

    def test_pitch_stick_slip_stall_and_third_harmonic_sine_fail(self):
        # 1) 含 120 ms 中途黏滑卡停的 Pitch 阶跃
        dt = 0.004
        st_t = np.arange(0.0, 4.0, dt)
        ct = np.arange(0.0, 4.0, 0.01)
        cmd_p = np.where(ct < 1.0, 0.0, math.radians(6.0))
        fb_p = np.zeros_like(st_t)
        for i, ti in enumerate(st_t):
            if ti < 1.05:
                fb_p[i] = 0.0
            elif ti < 1.20:
                fb_p[i] = math.radians(2.5) * (ti - 1.05) / 0.15
            elif ti < 1.36:
                # 160 ms 黏滑卡停在 2.5° (~42% 行程)
                fb_p[i] = math.radians(2.5)
            elif ti < 1.60:
                fb_p[i] = math.radians(2.5 + 3.5 * (ti - 1.36) / 0.24)
            else:
                fb_p[i] = math.radians(6.0)
        fb_pv = np.gradient(fb_p, dt)
        state = {"t": st_t, "yaw": np.zeros_like(st_t), "yaw_vel": np.zeros_like(st_t), "pitch": fb_p, "pitch_vel": fb_pv}
        cmd = {"t": ct, "control": np.ones(len(ct), dtype=bool), "yaw": np.zeros_like(ct), "yaw_vel": np.zeros_like(ct), "pitch": cmd_p, "pitch_vel": np.zeros_like(ct)}
        res_step = asb.analyze_pitch(state, cmd)
        self.assertEqual(res_step["status"], "FAIL")
        self.assertGreaterEqual(res_step["metrics"]["worst_stall_ms"], 100.0)

        # 2) 含 8% 三次谐波的 Pitch 正弦 -> THD >= 5% -> FAIL
        st_t2 = np.arange(0.0, 12.0, dt)
        ct2 = np.arange(0.0, 12.0, 0.01)
        w = 2.0 * math.pi * 0.5
        amp = math.radians(6.0)
        cmd_p2 = amp * np.sin(w * ct2)
        fb_p2 = amp * (np.sin(w * (st_t2 - 0.04)) + 0.08 * np.sin(3.0 * w * (st_t2 - 0.04)))
        fb_pv2 = np.gradient(fb_p2, dt)
        state2 = {"t": st_t2, "yaw": np.zeros_like(st_t2), "yaw_vel": np.zeros_like(st_t2), "pitch": fb_p2, "pitch_vel": fb_pv2}
        cmd2 = {"t": ct2, "control": np.ones(len(ct2), dtype=bool), "yaw": np.zeros_like(ct2), "yaw_vel": np.zeros_like(ct2), "pitch": cmd_p2, "pitch_vel": np.zeros_like(ct2)}
        res_sine = asb.analyze_pitch(state2, cmd2)
        self.assertEqual(res_sine["status"], "FAIL")
        self.assertGreater(res_sine["metrics"]["sine"]["thd_pct"], 7.0)

    def test_5pose_anti_cheat_and_diameter_thresholds(self):
        t = np.arange(0.0, 10.0, 0.02)
        n = len(t)
        # 1) 仅晃 Yaw (40°) 不晃 Pitch (0.5°) -> INCONCLUSIVE
        pose_cheat = {
            "t": t,
            "yaw": np.radians(np.where(t < 5.0, -20.0, 20.0)),
            "pitch": np.radians(np.where(t < 5.0, 0.0, 0.5)),
            "yaw_vel": np.zeros(n),
            "pitch_vel": np.zeros(n),
            "source": "/gimbal/state",
        }
        tgt_good = {"t": t, "x": np.full(n, 3.0), "y": np.full(n, 0.0), "z": np.full(n, 0.2)}
        r_cheat = asb.analyze_5pose(tgt_good, pose_cheat)
        self.assertEqual(r_cheat["status"], "INCONCLUSIVE")

        # 2) 双轴达标 (Yaw 30° & Pitch 12°) + 3D 直径 2 cm -> PASS
        pose_ok = {
            "t": t,
            "yaw": np.radians(np.where(t < 5.0, -15.0, 15.0)),
            "pitch": np.radians(np.where(t < 5.0, -6.0, 6.0)),
            "yaw_vel": np.zeros(n),
            "pitch_vel": np.zeros(n),
            "source": "/gimbal/state",
        }
        tgt_pass = {"t": t, "x": np.where(t < 5.0, 3.00, 3.02), "y": np.zeros(n), "z": np.full(n, 0.2)}
        self.assertEqual(asb.analyze_5pose(tgt_pass, pose_ok)["status"], "PASS")

        # 3) 双轴达标 + 3D 直径 14 cm -> FAIL
        tgt_fail = {"t": t, "x": np.where(t < 5.0, 3.00, 3.14), "y": np.zeros(n), "z": np.full(n, 0.2)}
        self.assertEqual(asb.analyze_5pose(tgt_fail, pose_ok)["status"], "FAIL")

    def test_bridge_status_cdr_decode_and_link_card(self):
        diag = (
            "ok | rx b1=45216 b4=11304 | slides=1 crc_fail=2 invalid_payload=0 "
            "len_mismatch=0 unknown=0 overflow=0 | tx_drop=3 tx_stall=1(16B) "
            "peer_lost=0/1/0 peer_reset=0 sessions=1 | current_timeout_flags=0x04"
        )
        raw = _encode_bridge_status_cdr(1797927796, 500000000, "big_yaw_link", 1, True, False, diag)
        dec = asb.decode_bridge_status_cdr(raw)
        self.assertEqual(dec["mode"], 1)
        self.assertTrue(dec["online"])
        self.assertFalse(dec["degraded"])
        self.assertEqual(dec["crc_fail"], 2)
        self.assertEqual(dec["tx_drop"], 3)
        self.assertEqual(dec["tx_stall"], 1)
        self.assertEqual(dec["slides"], 1)
        self.assertEqual(dec["peer_lost"], 1)
        self.assertEqual(dec["sessions"], 1)
        self.assertEqual(dec["current_timeout_flags"], 0x04)

        # crc_fail=2 必须导致 [LINK] FAIL
        t = np.arange(0.0, 2.0, 0.004)
        st = {"t": t, "yaw": np.zeros_like(t), "pitch": np.zeros_like(t), "yaw_vel": np.zeros_like(t), "pitch_vel": np.full_like(t, 0.0024)}
        res_bad = asb.analyze_link(st, [dec])
        self.assertEqual(res_bad["status"], "FAIL")

        # 健康 BridgeStatus + pitch_vel +0.0024 rad/s -> [LINK] PASS 且显式列出 INFO 零偏
        diag_ok = "ok | slides=0 crc_fail=0 invalid_payload=0 len_mismatch=0 overflow=0 | tx_drop=0 tx_stall=0(0B) peer_lost=0/0/0 peer_reset=0 sessions=1 | current_timeout_flags=0x00"
        dec_ok = asb.decode_bridge_status_cdr(_encode_bridge_status_cdr(1797927796, 0, "big_yaw_link", 1, True, False, diag_ok))
        res_ok = asb.analyze_link(st, [dec_ok])
        self.assertEqual(res_ok["status"], "PASS")
        self.assertTrue(any("+0.0024 rad/s" in d for d in res_ok["details"]))

    def test_imu_quat_reversed_plus_static_tilt_same_sign_must_fail(self):
        """反序 Ry·Rz + 1.8° 静态底座倾角同号区间 -> 必判 FAIL 且指认反序（绝不误降级 WARN）。"""
        n = 200
        y = np.radians(np.linspace(30.0, 60.0, n))
        p = np.radians(np.full(n, 10.0))
        R = rotmat_rev_yz(y, p, np.radians(np.full(n, 1.8)))
        qw, qx, qy, qz = _rotmat_to_quat_wxyz(R)
        res = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": qw, "qx": qx, "qy": qy, "qz": qz})
        self.assertEqual(res["status"], "FAIL")
        self.assertTrue(res["metrics"]["reversed_order"])

        # 健康 ZYX 但静态 roll 达 6.5° (>5.0°) -> 严禁降级为 WARN，必须 FAIL
        R_big_roll = rotmat_zyx(y, p, np.radians(np.full(n, 6.5)))
        qw2, qx2, qy2, qz2 = _rotmat_to_quat_wxyz(R_big_roll)
        res_big = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": qw2, "qx": qx2, "qy": qy2, "qz": qz2})
        self.assertEqual(res_big["status"], "FAIL")
        self.assertFalse(res_big["metrics"]["reversed_order"])

    def test_ff_ab_non_sine_isolation_and_linear_interp_lag_accuracy(self):
        """FF-AB 拒绝非正弦指令 + 正弦滞后线性插值精度 <= ±1.0 ms + suite 不误配对 cruise/spin。"""
        # 1) 精确正弦：100 Hz cmd -> 250 Hz state，真滞后 45ms / 10ms，验证线性插值消除 ZOH 4-5ms 偏置
        ct = np.arange(0.0, 12.0, 0.01)
        st_t = np.arange(0.0, 12.0, 0.004)
        w = 2.0 * math.pi * 0.5
        amp = math.radians(12.0)

        def _make_sine_bag(lag_s: float, gain: float) -> dict:
            cy = amp * np.sin(w * ct)
            cyv = amp * w * np.cos(w * ct)
            fy = gain * amp * np.sin(w * (st_t - lag_s))
            fyv = gain * amp * w * np.cos(w * (st_t - lag_s))
            return {
                "state": {"t": st_t, "yaw": fy, "yaw_vel": fyv, "pitch": np.zeros_like(st_t), "pitch_vel": np.zeros_like(st_t)},
                "cmd": {"t": ct, "control": np.ones(len(ct), dtype=bool), "yaw": cy, "yaw_vel": cyv, "pitch": np.zeros_like(ct), "pitch_vel": np.zeros_like(ct)},
            }

        res_ab = asb.analyze_ff_ab_pair(_make_sine_bag(0.045, 0.98), _make_sine_bag(0.010, 1.00), "a_ff0", "b_ff1")
        self.assertEqual(res_ab["status"], "PASS")
        self.assertAlmostEqual(res_ab["metrics"]["a"]["lag_ms"], 45.0, delta=1.0)
        self.assertAlmostEqual(res_ab["metrics"]["b"]["lag_ms"], 10.0, delta=1.0)

        # 2) 非正弦（小陀螺锯齿波 cmd_r2 < 0.990）传入 analyze_ff_ab_pair 必返 INCONCLUSIVE
        cfg_sp = BenchConfig(mode="spin", distance_m=3.0, radius_m=0.26, spin_omega=6.0, duration_s=12.0)
        gen_sp = TrajectoryGenerator(cfg_sp, 0.0, 0.0)
        cy_sp = np.array([gen_sp.sample(float(t)).yaw for t in ct])
        fy_sp = np.array([gen_sp.sample(max(0.0, float(t) - 0.03)).yaw for t in st_t])
        bag_sp = {
            "state": {"t": st_t, "yaw": fy_sp, "yaw_vel": np.gradient(fy_sp, 0.004), "pitch": np.zeros_like(st_t), "pitch_vel": np.zeros_like(st_t)},
            "cmd": {"t": ct, "control": np.ones(len(ct), dtype=bool), "yaw": cy_sp, "yaw_vel": np.zeros_like(ct), "pitch": np.zeros_like(ct), "pitch_vel": np.zeros_like(ct)},
        }
        res_sp = asb.analyze_ff_ab_pair(bag_sp, bag_sp, "spin_ff0", "spin_ff1")
        self.assertEqual(res_sp["status"], "INCONCLUSIVE")

        # 3) analyze_suite_dir 仅配对 sine_*_ff0/ff1，忽略 cruise_yaw_ff0/ff1 与 spin_6rads_ff0/ff1
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("01_cruise_yaw_ff0", "02_cruise_yaw_ff1", "03_spin_6rads_ff0", "04_spin_6rads_ff1"):
                d = root / name / "bag"
                d.mkdir(parents=True)
                (d / "dummy.db3").write_bytes(b"")
            with mock.patch.object(asb, "analyze_single_bag", side_effect=lambda p, **kw: {
                "name": p.name, "path": str(p), "error": None, "cards": {}, "raw": {},
            }):
                suite = asb.analyze_suite_dir(root)
            self.assertEqual(suite["ff_pairs"], [])

    def test_yaw_wrap_no_false_cruise_and_real_cruise_surge_fail(self):
        """wrap_pi 0.25Hz 纯正弦不误报匀速突冲；真匀速突冲判 FAIL。"""
        dt = 0.004
        st_t = np.arange(0.0, 14.0, dt)
        ct = np.arange(0.0, 14.0, 0.01)
        # 1) wrap_pi 0.25 Hz ±18° 正弦（在 ±π 附近往返）
        w = 2.0 * math.pi * 0.25
        amp = math.radians(18.0)
        cy = np.array([wrap_pi(math.pi + amp * math.sin(w * float(t))) for t in ct])
        fy = np.array([wrap_pi(math.pi + amp * math.sin(w * (float(t) - 0.03))) for t in st_t])
        fyv = amp * w * np.cos(w * (st_t - 0.03))
        res_wrap_ok = asb.analyze_yaw(
            {"t": st_t, "yaw": fy, "yaw_vel": fyv, "pitch": np.zeros_like(st_t), "pitch_vel": np.zeros_like(st_t)},
            {"t": ct, "control": np.ones(len(ct), dtype=bool), "yaw": cy, "yaw_vel": np.zeros_like(ct), "pitch": np.zeros_like(ct), "pitch_vel": np.zeros_like(ct)},
        )
        self.assertNotIn("cruise", res_wrap_ok["metrics"])
        self.assertEqual(res_wrap_ok["metrics"]["wrap"]["status"], "PASS")
        self.assertEqual(res_wrap_ok["status"], "PASS")

        # 2) 跨 ±π 绕大圈（反馈停留在 0° 附近未随最短弧穿越）-> FAIL
        fy_bad = np.full_like(st_t, 0.0)
        res_wrap_bad = asb.analyze_yaw(
            {"t": st_t, "yaw": fy_bad, "yaw_vel": np.zeros_like(st_t), "pitch": np.zeros_like(st_t), "pitch_vel": np.zeros_like(st_t)},
            {"t": ct, "control": np.ones(len(ct), dtype=bool), "yaw": cy, "yaw_vel": np.zeros_like(ct), "pitch": np.zeros_like(ct), "pitch_vel": np.zeros_like(ct)},
        )
        self.assertEqual(res_wrap_bad["metrics"]["wrap"]["status"], "FAIL")
        self.assertEqual(res_wrap_bad["status"], "FAIL")

        # 3) 真梯形匀速 + 强烈速度突冲 -> FAIL
        cfg_cr = BenchConfig(mode="cruise", axis="yaw", amp_deg=30.0, speed_deg_s=45.0, duration_s=14.0)
        gen_cr = TrajectoryGenerator(cfg_cr, 0.0, 0.0)
        cy_cr = np.array([gen_cr.sample(float(t)).yaw for t in ct])
        v_base = np.array([gen_cr.sample(float(t)).true_yaw_vel for t in st_t])
        # 在匀速段叠加 5 Hz ±0.45 rad/s 剧烈突冲纹波
        fyv_cr = v_base + np.where(np.abs(v_base) > 0.5, 0.45 * np.sin(2.0 * math.pi * 5.0 * st_t), 0.0)
        fy_cr = np.cumsum(fyv_cr) * dt
        res_cr = asb.analyze_yaw(
            {"t": st_t, "yaw": fy_cr, "yaw_vel": fyv_cr, "pitch": np.zeros_like(st_t), "pitch_vel": np.zeros_like(st_t)},
            {"t": ct, "control": np.ones(len(ct), dtype=bool), "yaw": cy_cr, "yaw_vel": np.zeros_like(ct), "pitch": np.zeros_like(ct), "pitch_vel": np.zeros_like(ct)},
        )
        self.assertIn("cruise", res_cr["metrics"])
        self.assertEqual(res_cr["metrics"]["cruise"]["status"], "FAIL")
        self.assertEqual(res_cr["status"], "FAIL")

    def test_yaw_hysteresis_pushout_and_kickback_detection(self):
        """Yaw 稳态滞回半宽 + 二次外推 + 固定误差边界回踢均应被准确检出。"""
        dt = 0.004
        st_t = np.arange(0.0, 10.0, dt)
        ct = np.arange(0.0, 10.0, 0.01)
        step_r = math.radians(15.0)
        # 4 次阶跃: 0 -> +15° (t=1) -> 0 (t=3.5) -> -15° (t=6) -> 0 (t=8)
        cmd_y = np.zeros_like(ct)
        cmd_y[(ct >= 1.0) & (ct < 3.5)] = step_r
        cmd_y[(ct >= 6.0) & (ct < 8.0)] = -step_r

        fb_y = np.zeros_like(st_t)
        for i, ti in enumerate(st_t):
            if ti < 1.0:
                fb_y[i] = 0.0
            elif ti < 3.5:
                tau = ti - 1.0
                if tau < 0.15:
                    fb_y[i] = step_r * (tau / 0.15)
                elif tau < 0.35:
                    # 先精准稳停在目标附近（触发二次外推前提）
                    fb_y[i] = step_r
                else:
                    # 二次外推至 -0.50° 误差（滞回正向差 +0.50°）并叠加 10 Hz 固定边界回踢脉冲
                    base = step_r - math.radians(0.50)
                    phase = (tau - 0.35) % 0.10
                    kick = math.radians(0.18) * math.exp(-((phase - 0.012) / 0.005) ** 2)
                    fb_y[i] = base + kick
            elif ti < 6.0:
                tau = ti - 3.5
                if tau < 0.15:
                    fb_y[i] = step_r * (1.0 - tau / 0.15)
                elif tau < 0.35:
                    fb_y[i] = 0.0
                else:
                    # 负向阶跃后稳态停在 +0.50°（err = cmd - fb = -0.50°，滞回半宽 = 0.50°）
                    fb_y[i] = math.radians(0.50)
            elif ti < 8.0:
                tau = ti - 6.0
                fb_y[i] = -step_r * min(1.0, tau / 0.15) + (math.radians(0.50) if tau >= 0.35 else 0.0)
            else:
                tau = ti - 8.0
                fb_y[i] = -step_r * max(0.0, 1.0 - tau / 0.15) - (math.radians(0.50) if tau >= 0.35 else 0.0)
        fb_yv = np.gradient(fb_y, dt)
        res = asb.analyze_yaw(
            {"t": st_t, "yaw": fb_y, "yaw_vel": fb_yv, "pitch": np.zeros_like(st_t), "pitch_vel": np.zeros_like(st_t)},
            {"t": ct, "control": np.ones(len(ct), dtype=bool), "yaw": cmd_y, "yaw_vel": np.zeros_like(ct), "pitch": np.zeros_like(ct), "pitch_vel": np.zeros_like(ct)},
        )
        self.assertEqual(res["status"], "FAIL")
        self.assertGreaterEqual(res["metrics"].get("hysteresis_deg", 0.0), 0.35)
        self.assertGreaterEqual(res["metrics"].get("pushout", {}).get("hits", 0), 2)
        self.assertIn("kickback", res["metrics"])
        self.assertGreaterEqual(res["metrics"]["kickback"]["boundary_deg"], 0.35)

    def test_pitch_t90_static_error_sine_accuracy_and_coupling_separation(self):
        """Pitch t90 起始静差修正、正弦精确滞后/增益、窄/宽行程耦合与静倾角分离。"""
        dt = 0.004
        st_t = np.arange(0.0, 4.0, dt)
        ct = np.arange(0.0, 4.0, 0.01)
        cmd_p = np.where(ct < 1.0, 0.0, math.radians(6.0))

        # 1) 起始静差 +0.7° 但精准到达 6.0° -> t90 有限且 PASS（不误报 t90=inf）
        fb_ok = np.where(
            st_t < 1.0,
            math.radians(0.7),
            np.radians(0.7 + 5.3 * np.minimum(1.0, np.maximum(0.0, st_t - 1.0) / 0.20)),
        )
        res_ok = asb.analyze_pitch(
            {"t": st_t, "yaw": np.zeros_like(st_t), "yaw_vel": np.zeros_like(st_t), "pitch": fb_ok, "pitch_vel": np.gradient(fb_ok, dt)},
            {"t": ct, "control": np.ones(len(ct), dtype=bool), "yaw": np.zeros_like(ct), "yaw_vel": np.zeros_like(ct), "pitch": cmd_p, "pitch_vel": np.zeros_like(ct)},
        )
        self.assertTrue(math.isfinite(res_ok["metrics"]["worst_t90_s"]))
        self.assertLess(res_ok["metrics"]["worst_t90_s"], 0.30)

        # 2) 起始静差 -1.0° 且停在 4.8° (距 6.0° 差 1.2°，未达 90% actual_travel=6.3°) -> 不漏报，t90=inf -> FAIL
        fb_short = np.where(
            st_t < 1.0,
            math.radians(-1.0),
            np.radians(-1.0 + 5.8 * np.minimum(1.0, np.maximum(0.0, st_t - 1.0) / 0.20)),
        )
        res_short = asb.analyze_pitch(
            {"t": st_t, "yaw": np.zeros_like(st_t), "yaw_vel": np.zeros_like(st_t), "pitch": fb_short, "pitch_vel": np.gradient(fb_short, dt)},
            {"t": ct, "control": np.ones(len(ct), dtype=bool), "yaw": np.zeros_like(ct), "yaw_vel": np.zeros_like(ct), "pitch": cmd_p, "pitch_vel": np.zeros_like(ct)},
        )
        self.assertEqual(res_short["status"], "FAIL")
        self.assertFalse(math.isfinite(res_short["metrics"]["worst_t90_s"]))

        # 3) Pitch 正弦精确滞后 (42ms) 与增益 (0.94x)（线性插值消除 ZOH 5ms 偏置）
        st_s = np.arange(0.0, 12.0, dt)
        ct_s = np.arange(0.0, 12.0, 0.01)
        w = 2.0 * math.pi * 0.5
        amp = math.radians(6.0)
        cp_s = amp * np.sin(w * ct_s)
        fp_s = 0.94 * amp * np.sin(w * (st_s - 0.042))
        res_sn = asb.analyze_pitch(
            {"t": st_s, "yaw": np.zeros_like(st_s), "yaw_vel": np.zeros_like(st_s), "pitch": fp_s, "pitch_vel": np.gradient(fp_s, dt)},
            {"t": ct_s, "control": np.ones(len(ct_s), dtype=bool), "yaw": np.zeros_like(ct_s), "yaw_vel": np.zeros_like(ct_s), "pitch": cp_s, "pitch_vel": np.zeros_like(ct_s)},
        )
        self.assertAlmostEqual(res_sn["metrics"]["sine"]["lag_ms"], 42.0, delta=1.0)
        self.assertAlmostEqual(res_sn["metrics"]["sine"]["gain"], 0.94, delta=0.01)

        # 4) Yaw→Pitch 窄行程 (30° < 50°) 不得将动态耦合误扣成底座静倾角
        st_c = np.arange(0.0, 6.0, dt)
        ct_c = np.arange(0.0, 6.0, 0.01)
        fy_narrow = np.radians(15.0 * np.sin(2.0 * math.pi * 0.5 * st_c))  # span = 30°
        fp_narrow = np.radians(0.75 * np.sin(2.0 * math.pi * 0.5 * st_c))  # 峰峰值 1.5°
        res_narrow = asb.analyze_pitch(
            {"t": st_c, "yaw": fy_narrow, "yaw_vel": np.gradient(fy_narrow, dt), "pitch": fp_narrow, "pitch_vel": np.gradient(fp_narrow, dt)},
            {"t": ct_c, "control": np.ones(len(ct_c), dtype=bool), "yaw": np.zeros_like(ct_c), "yaw_vel": np.zeros_like(ct_c), "pitch": np.zeros_like(ct_c), "pitch_vel": np.zeros_like(ct_c)},
        )
        self.assertIsNone(res_narrow["metrics"]["coupling"]["static_tilt_deg"])
        self.assertEqual(res_narrow["metrics"]["coupling"]["status"], "FAIL")

        # 5) 宽行程 (80° >= 50°) 纯 2° 底座静倾角应被正确分离，动态残差 -> PASS
        fy_wide = np.radians(40.0 * np.sin(2.0 * math.pi * 0.25 * st_c))  # span = 80°
        fp_tilt = np.radians(2.0) * np.sin(fy_wide)
        res_wide = asb.analyze_pitch(
            {"t": st_c, "yaw": fy_wide, "yaw_vel": np.gradient(fy_wide, dt), "pitch": fp_tilt, "pitch_vel": np.gradient(fp_tilt, dt)},
            {"t": ct_c, "control": np.ones(len(ct_c), dtype=bool), "yaw": np.zeros_like(ct_c), "yaw_vel": np.zeros_like(ct_c), "pitch": np.zeros_like(ct_c), "pitch_vel": np.zeros_like(ct_c)},
        )
        self.assertIsNotNone(res_wide["metrics"]["coupling"]["static_tilt_deg"])
        self.assertAlmostEqual(res_wide["metrics"]["coupling"]["static_tilt_deg"], 2.0, delta=0.1)
        self.assertEqual(res_wide["metrics"]["coupling"]["status"], "PASS")

    def test_5pose_large_cloud_warn_and_target_valid_filter(self):
        """5-POSE 大点云 N=2500 分支 + WARN (5-10cm) + target_valid 离群点过滤。"""
        t = np.linspace(0.0, 25.0, 2500)
        n = len(t)
        pose = {
            "t": t,
            "yaw": np.radians(np.where(t < 12.5, -18.0, 18.0)),
            "pitch": np.radians(np.where(t < 12.5, -5.0, 5.0)),
            "yaw_vel": np.zeros(n),
            "pitch_vel": np.zeros(n),
            "source": "/gimbal/state",
        }
        # 构造 7.5 cm 直径 (5~10cm -> WARN)，并在 t < 2.0 注入 1.5 m 离群飞点（由 target_valid=False 过滤）
        x = np.where(t < 12.5, 3.00, 3.075)
        x[t < 2.0] = 4.50
        tgt = {"t": t, "x": x, "y": np.zeros(n), "z": np.full(n, 0.2)}
        dbg = {"t": t, "target_valid": t >= 2.0}
        res = asb.analyze_5pose(tgt, pose, debug=dbg)
        self.assertEqual(res["status"], "WARN")
        self.assertGreater(res["metrics"]["n_kept"], 1200)
        self.assertAlmostEqual(res["metrics"]["diam_cm"], 7.5, delta=0.2)

    def test_boundary_zoh_cdr_empty_corrupt_sqlite_and_readonly_cli(self):
        """边界与错误路径：_align_cmd_zoh、CDR 大端/空 frame_id/截断/08、空/损坏 db3 与默认只读 CLI。"""
        # 1) _align_cmd_zoh 空 cmd / t_state < t_cmd / 过期
        st_t = np.array([0.0, 0.5, 1.0, 1.5])
        z_empty = asb._align_cmd_zoh(st_t, {"t": np.array([]), "control": np.array([]), "yaw": np.array([]), "pitch": np.array([]), "yaw_vel": np.array([]), "pitch_vel": np.array([])})
        self.assertIn("idx", z_empty)
        self.assertEqual(len(z_empty["idx"]), len(st_t))
        self.assertFalse(np.any(z_empty["valid"]))

        z_part = asb._align_cmd_zoh(
            st_t,
            {
                "t": np.array([0.95]),
                "control": np.array([True]),
                "yaw": np.array([0.2]),
                "pitch": np.array([0.1]),
                "yaw_vel": np.array([0.0]),
                "pitch_vel": np.array([0.0]),
            },
            max_age_s=0.15,
        )
        # 0.0/0.5 早于 cmd、1.0 有效、1.5 过期 (age=0.55 > 0.15)
        self.assertEqual(z_part["valid"].tolist(), [False, False, True, False])

        # 2) CDR 大端 + 空 frame_id + current_timeout_flags=08 + 截断抛 ValueError
        diag_08 = "ok | slides=0 crc_fail=0 sessions=1 | current_timeout_flags=08"
        raw_be = _encode_bridge_status_cdr(1700000000, 123, "", 2, True, False, diag_08, big_endian=True)
        dec_be = asb.decode_bridge_status_cdr(raw_be)
        self.assertEqual(dec_be["mode"], 2)
        self.assertEqual(dec_be["current_timeout_flags"], 8)
        with self.assertRaises(ValueError):
            asb.decode_bridge_status_cdr(raw_be[:-5])

        # 3) 空 SQLite .db3 与损坏 .db3：load_bag_data 返 error，CLI 返非零且不输出假绿灯，且默认不写 REPORT.txt
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_dir = root / "empty_bag"
            empty_dir.mkdir()
            con = sqlite3.connect(str(empty_dir / "empty_0.db3"))
            con.execute("CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT, type TEXT)")
            con.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB)")
            con.execute("INSERT INTO topics VALUES (1, '/gimbal/state', 'autoaim_msgs/msg/GimbalState')")
            con.commit()
            con.close()

            buf_out = io.StringIO()
            with redirect_stdout(buf_out):
                rc_empty = asb.main([str(empty_dir), "--no-color"])
            out_empty = buf_out.getvalue()
            self.assertNotEqual(rc_empty, 0)
            self.assertNotIn("当前阶段门禁已通过", out_empty)
            self.assertFalse((empty_dir / "REPORT.txt").exists())

            corrupt_dir = root / "corrupt_bag"
            corrupt_dir.mkdir()
            (corrupt_dir / "bad_0.db3").write_bytes(b"not a valid sqlite file!!!")
            buf_corrupt = io.StringIO()
            with redirect_stdout(buf_corrupt):
                rc_corrupt = asb.main([str(corrupt_dir), "--no-color"])
            self.assertNotEqual(rc_corrupt, 0)
            self.assertNotIn("当前阶段门禁已通过", buf_corrupt.getvalue())

    def test_analyze_autoaim_consumes_health_and_static_inconclusive(self):
        """analyze_autoaim 完整消费 health 故障 (FAIL/WARN)，静止无指标包判 INCONCLUSIVE 绝不判 PASS。"""
        dummy_buf = SimpleNamespace(t=list(range(100)))

        # 1) 静止包：tau_vis / yaw_lag / steady / health 异常全缺失 -> INCONCLUSIVE
        fake_static = SimpleNamespace(
            compute_metrics=lambda buf, decision_speed=7.0: {
                "ok": True,
                "health": {"tau_vis_ms": None, "fb_yaw_acc_p95": None},
                "yaw_lag": None,
                "ballistic_net_lag": None,
            }
        )
        with mock.patch.dict(sys.modules, {"measure_comm_latency": fake_static}):
            res_st = asb.analyze_autoaim(dummy_buf)
        self.assertEqual(res_st["status"], "INCONCLUSIVE")

        # 2) yaw_wrong_way 硬锁死 + pitch_drive_loss -> FAIL 并写入 details
        fake_fail = SimpleNamespace(
            compute_metrics=lambda buf, decision_speed=7.0: {
                "ok": True,
                "health": {
                    "tau_vis_ms": 12.0,
                    "fb_yaw_acc_p95": 40.0,
                    "yaw_wrong_way": {"n_hard_30ms": 2, "n_multi_frame": 3, "worst_err_deg": 11.5, "worst_t_s": 4.2},
                    "pitch_drive_loss": {"t_start_s": 5.0, "t_end_s": 6.5, "duration_s": 1.5, "p90_err_deg": 3.4},
                },
                "yaw_lag": {"lag_ms": 42.0, "rms0_deg": 3.0, "rms_best_deg": 1.0, "lag_share": 0.65},
                "ballistic_net_lag": {"steady": {"net_lead_ms": 2.0, "vel_ratio": 0.95, "n": 80}},
            }
        )
        with mock.patch.dict(sys.modules, {"measure_comm_latency": fake_fail}):
            res_fl = asb.analyze_autoaim(dummy_buf)
        self.assertEqual(res_fl["status"], "FAIL")
        self.assertTrue(any("越界" in d for d in res_fl["details"]))
        self.assertTrue(any("掉驱" in d for d in res_fl["details"]))

        # 3) pitch_osc + bullet_zero_on_fire -> WARN
        fake_warn = SimpleNamespace(
            compute_metrics=lambda buf, decision_speed=7.0: {
                "ok": True,
                "health": {
                    "tau_vis_ms": 12.0,
                    "pitch_osc": {"hz": 6.5, "max_pp_deg": 2.4, "cycles": 4.0},
                    "bullet_zero_on_fire": True,
                },
                "yaw_lag": {"lag_ms": 40.0, "rms0_deg": 2.0, "rms_best_deg": 0.8, "lag_share": 0.60},
                "ballistic_net_lag": {"steady": {"net_lead_ms": 1.0, "vel_ratio": 0.95, "n": 80}},
            }
        )
        with mock.patch.dict(sys.modules, {"measure_comm_latency": fake_warn}):
            res_wn = asb.analyze_autoaim(dummy_buf)
        self.assertEqual(res_wn["status"], "WARN")
        self.assertTrue(any("震荡" in d for d in res_wn["details"]))
        self.assertTrue(any("bullet_speed" in d for d in res_wn["details"]))

    def test_imu_quat_general_math_inversion_equiv_and_so3_guard(self):
        """通用数学反演：覆盖 90°/180° SO(3) 轴系旋转、欧拉乱序、异源 Δψ₀ 及非群同构翻号警告。"""
        y = np.radians(np.concatenate([np.full(50, 35.0), np.full(50, 35.0), np.full(50, -35.0), np.full(50, -35.0)]))
        p = np.radians(np.concatenate([np.full(50, 10.0), np.full(50, -10.0), np.full(50, -10.0), np.full(50, 10.0)]))
        R_true = rotmat_zyx(y, p)
        qw, qx, qy, qz = _rotmat_to_quat_wxyz(R_true)

        # 1) 复现 162719: R_meas = Rz(+y)·Rx(+p) (IMU 绕 Z 差 90°，Pitch 串到 Roll) -> SO(3) Rz(+90°) 相似变换 (+w, -y, +x, +z)
        R_162719 = np.einsum("nij,njk->nik", asb._axis_rotmat("z", y), asb._axis_rotmat("x", p))
        w1, x1, y1, z1 = _rotmat_to_quat_wxyz(R_162719)
        r1 = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": w1, "qx": x1, "qy": y1, "qz": z1})
        self.assertEqual(r1["status"], "FAIL")
        self.assertEqual(r1["metrics"]["diagnosis"], "so3_frame_rotation")
        self.assertIn("(+w, -y, +x, +z)", r1["metrics"]["fix_hint"])
        # 轴耦合斜率应一眼看出标量 pitch 串到四元数 roll
        self.assertAlmostEqual(r1["metrics"]["axis_coupling"]["d_dpitch"][2], 1.0, places=1)

        # 2) 复现 171405: 实测 q_meas = (+w, -x, -y, +z)（平地 roll=0 时与 Pitch 反号等价于 Rz(180°)）
        r2 = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": qw, "qx": -qx, "qy": -qy, "qz": qz})
        self.assertEqual(r2["status"], "FAIL")
        self.assertEqual(r2["metrics"]["diagnosis"], "pitch_sign_flipped")
        self.assertIn("(+w, -x, -y, +z)", r2["metrics"]["fix_hint"])

        # 2b) 90° 绕 X 轴安装差 Rx(+90°) 相似变换 -> 命中 so3_frame_rotation 并给精确 SO(3) 公式
        R_rx90 = asb._axis_rotmat("x", np.full(1, math.radians(-90.0)))[0]
        R_meas_rx = np.einsum("ij,njk,lk->nil", R_rx90, R_true, R_rx90)
        w2b, x2b, y2b, z2b = _rotmat_to_quat_wxyz(R_meas_rx)
        r2b = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": w2b, "qx": x2b, "qy": y2b, "qz": z2b})
        self.assertEqual(r2b["status"], "FAIL")
        self.assertEqual(r2b["metrics"]["diagnosis"], "so3_frame_rotation")
        self.assertIn("(+w, +x, -z, +y)", r2b["metrics"]["fix_hint"])

        # 3) 复现 165345: 欧拉传参顺序错乱 Rx(+pitch)·Rz(+yaw)（左右因子对调，非 SO(3) 相似变换）-> 命中 euler_order_or_axis_mismatch 且附 Roll 复核警示
        R_perm = np.einsum("nij,njk->nik", asb._axis_rotmat("x", p), asb._axis_rotmat("z", y))
        w3, x3, y3, z3 = _rotmat_to_quat_wxyz(R_perm)
        r3 = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": w3, "qx": x3, "qy": y3, "qz": z3})
        self.assertEqual(r3["status"], "FAIL")
        self.assertEqual(r3["metrics"]["diagnosis"], "euler_order_or_axis_mismatch")
        self.assertIn("Rx(+pitch)", r3["summary"])
        self.assertIn("垫轮", r3["metrics"]["fix_hint"])
        self.assertIn("Roll", r3["metrics"]["fix_hint"])

        # 4) 异源编码器 + IMU 绕 Z 差 90° + 任意上电航向零偏 Δψ₀=+27° -> 命中 so3_rot_plus_yaw_offset
        R_off90 = np.einsum("nij,njk->nik", asb._axis_rotmat("z", y + math.radians(27.0)), asb._axis_rotmat("x", p))
        w4, x4, y4, z4 = _rotmat_to_quat_wxyz(R_off90)
        r4 = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": w4, "qx": x4, "qy": y4, "qz": z4})
        self.assertEqual(r4["status"], "FAIL")
        self.assertEqual(r4["metrics"]["diagnosis"], "so3_rot_plus_yaw_offset")
        self.assertIn("(+w, -y, +x, +z)", r4["metrics"]["fix_hint"])

        # 5) 单分量镜像翻号 qy -> -qy（加 3° 真实 roll 防平地退化）-> 命中 so3_frame_rotation_conj 且必带垫轮 Roll 极性警示
        R_with_roll = rotmat_zyx(y, p, np.radians(np.full_like(y, 3.0)))
        wr, xr, yr, zr = _rotmat_to_quat_wxyz(R_with_roll)
        r5 = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": wr, "qx": xr, "qy": -yr, "qz": zr})
        self.assertEqual(r5["status"], "FAIL")
        self.assertEqual(r5["metrics"]["diagnosis"], "so3_frame_rotation_conj")
        self.assertIn("垫轮", r5["metrics"]["fix_hint"])
        self.assertIn("Roll", r5["metrics"]["fix_hint"])

        # 6) 原生重力对齐 AHRS 体轴竖装右乘偏置 R_meas = R_zyx @ Rz(+90°) -> 命中 so3_body_right_rotation
        R_z90 = asb._axis_rotmat("z", np.full(1, math.radians(90.0)))[0]
        R_body_right = np.einsum("nij,jk->nik", R_true, R_z90)
        w6, x6, y6, z6 = _rotmat_to_quat_wxyz(R_body_right)
        r6 = asb.analyze_imu_quat({"yaw": y, "pitch": p, "qw": w6, "qx": x6, "qy": y6, "qz": z6})
        self.assertEqual(r6["status"], "FAIL")
        self.assertEqual(r6["metrics"]["diagnosis"], "so3_body_right_rotation")
        self.assertIn("右乘", r6["metrics"]["fix_hint"])

    def test_link_bridge_status_delta_vs_instant_flags_and_restart(self):
        """[LINK] 严格区分单调计数器包内增量、历史基线 INFO、瞬时超时位与中途重启回零。"""
        t = np.arange(0.0, 2.0, 0.004)
        st = {"t": t, "yaw": np.zeros_like(t), "pitch": np.zeros_like(t), "yaw_vel": np.zeros_like(t), "pitch_vel": np.zeros_like(t)}

        def _mk(tx_drop=0, crc_fail=0, sessions=1, tf=0, online=True, degraded=False):
            return {
                "online": online,
                "degraded": degraded,
                "sessions": sessions,
                "crc_fail": crc_fail,
                "tx_drop": tx_drop,
                "tx_stall": 0,
                "overflow": 0,
                "slides": 0,
                "invalid_payload": 0,
                "len_mismatch": 0,
                "peer_lost": 0,
                "peer_reset": 0,
                "current_timeout_flags": tf,
            }

        # 1) 复现 162719: 历史 tx_drop=3369 恒定不变 + sessions=2 恒定 -> PASS 且提示历史累计非零
        res_hist = asb.analyze_link(st, [_mk(tx_drop=3369, sessions=2), _mk(tx_drop=3369, sessions=2), _mk(tx_drop=3369, sessions=2)])
        self.assertEqual(res_hist["status"], "PASS")
        self.assertEqual(res_hist["metrics"]["bridge"]["tx_drop"], 0)
        self.assertEqual(res_hist["metrics"]["bridge"]["tx_drop_baseline"], 3369)
        self.assertTrue(any("历史累计非零" in d for d in res_hist["details"]))

        # 2) 包内实际新增 Δtx_drop=+2 -> FAIL
        res_inc = asb.analyze_link(st, [_mk(tx_drop=3369), _mk(tx_drop=3371)])
        self.assertEqual(res_inc["status"], "FAIL")
        self.assertEqual(res_inc["metrics"]["bridge"]["tx_drop"], 2)

        # 3) 包内中途重启计数器回零 (10 -> 0) -> FAIL
        res_rst = asb.analyze_link(st, [_mk(tx_drop=10), _mk(tx_drop=0)])
        self.assertEqual(res_rst["status"], "FAIL")
        self.assertTrue(res_rst["metrics"]["bridge"]["counter_restarted"])

        # 4) 瞬时位 current_timeout_flags 全程 0x04 -> 必须报 WARN（不可因 last-first=0 漏报）
        res_tf = asb.analyze_link(st, [_mk(tf=0x04), _mk(tf=0x04)])
        self.assertEqual(res_tf["status"], "WARN")
        self.assertEqual(res_tf["metrics"]["bridge"]["current_timeout_flags"], 0x04)

    def test_yaw_first_principles_step_stuck_micro_deadzone_sine_lag_and_spin_collapse(self):
        """复现 173133 四大新病：单边过冲卡滞+限速、微步大死区、正弦 172ms 滞后、spin 0.22x 塌缩。"""
        dt = 0.004
        # 1) 03_step_yaw: 限速 vmax≈1.5 rad/s + 正向过冲 +2.3° 卡死不回拉
        st_t = np.arange(0.0, 8.0, dt)
        ct = np.arange(0.0, 8.0, 0.01)
        cmd_y = np.where((ct >= 1.5) & (ct < 4.5), math.radians(15.0), 0.0)
        fb_y = np.zeros_like(st_t)
        for i, ti in enumerate(st_t):
            if ti < 1.5:
                fb_y[i] = 0.0
            elif ti < 4.5:
                tau = ti - 1.5
                # 1.4 rad/s 慢爬到 +17.3° 后卡死在 +17.3°（残差 +2.3°）
                fb_y[i] = min(math.radians(17.3), 1.4 * tau)
            else:
                tau = ti - 4.5
                fb_y[i] = max(math.radians(0.45), math.radians(17.3) - 1.4 * tau)
        fb_yv = np.gradient(fb_y, dt)
        r_step = asb.analyze_yaw(
            {"t": st_t, "yaw": fb_y, "yaw_vel": fb_yv, "pitch": np.zeros_like(st_t), "pitch_vel": np.zeros_like(st_t)},
            {"t": ct, "control": np.ones(len(ct), dtype=bool), "yaw": cmd_y, "yaw_vel": np.zeros_like(ct), "pitch": np.zeros_like(ct), "pitch_vel": np.zeros_like(ct)},
        )
        self.assertEqual(r_step["status"], "FAIL")
        self.assertIn("step", r_step["metrics"])
        self.assertEqual(r_step["metrics"]["step"]["status"], "FAIL")
        self.assertGreaterEqual(r_step["metrics"]["step"]["stuck_overshoot_hits"], 1)
        self.assertLess(r_step["metrics"]["step"]["min_peak_vel_rads"], 2.0)
        self.assertTrue(any("过冲不回拉" in d for d in r_step["details"]))

        # 2) 04_micro_step_yaw: 4.0° 跨度指令仅动 0.67° (0.17x 死区) -> FAIL
        cfg_ms = BenchConfig(mode="micro_step", axis="yaw", duration_s=16.0, hold_sec=1.5)
        gen_ms = TrajectoryGenerator(cfg_ms, 0.0, 0.0)
        st_t2 = np.arange(0.0, 16.0, dt)
        ct2 = np.arange(0.0, 16.0, 0.01)
        cy_ms = np.array([gen_ms.sample(float(t)).yaw for t in ct2])
        fy_ms = np.array([0.17 * gen_ms.sample(float(t)).yaw for t in st_t2])
        r_ms = asb.analyze_yaw(
            {"t": st_t2, "yaw": fy_ms, "yaw_vel": np.gradient(fy_ms, dt), "pitch": np.zeros_like(st_t2), "pitch_vel": np.zeros_like(st_t2)},
            {"t": ct2, "control": np.ones(len(ct2), dtype=bool), "yaw": cy_ms, "yaw_vel": np.zeros_like(ct2), "pitch": np.zeros_like(ct2), "pitch_vel": np.zeros_like(ct2)},
        )
        self.assertEqual(r_ms["status"], "FAIL")
        self.assertIn("micro_step", r_ms["metrics"])
        self.assertEqual(r_ms["metrics"]["micro_step"]["status"], "FAIL")
        self.assertLess(r_ms["metrics"]["micro_step"]["span_ratio"], 0.25)

        # 3) 06_sine_yaw_0p5hz: +172 ms 滞后 -> FAIL
        st_t3 = np.arange(0.0, 12.0, dt)
        ct3 = np.arange(0.0, 12.0, 0.01)
        w = 2.0 * math.pi * 0.5
        amp = math.radians(15.0)
        cy_sn = amp * np.sin(w * ct3)
        fy_sn = amp * np.sin(w * (st_t3 - 0.172))
        r_sn = asb.analyze_yaw(
            {"t": st_t3, "yaw": fy_sn, "yaw_vel": np.gradient(fy_sn, dt), "pitch": np.zeros_like(st_t3), "pitch_vel": np.zeros_like(st_t3)},
            {"t": ct3, "control": np.ones(len(ct3), dtype=bool), "yaw": cy_sn, "yaw_vel": np.zeros_like(ct3), "pitch": np.zeros_like(ct3), "pitch_vel": np.zeros_like(ct3)},
        )
        self.assertEqual(r_sn["status"], "FAIL")
        self.assertIn("sine", r_sn["metrics"])
        self.assertAlmostEqual(r_sn["metrics"]["sine"]["lag_ms"], 172.0, delta=3.0)

        # 4) 09_spin_6rads: 幅值塌缩 0.22x（无反刹双峰 + 注入 1 帧单点毛刺），绝不能假 PASS！
        cfg_sp = BenchConfig(mode="spin", axis="yaw", spin_omega=6.0, duration_s=10.0)
        gen_sp = TrajectoryGenerator(cfg_sp, 0.0, 0.0)
        st_t4 = np.arange(0.0, 10.0, dt)
        ct4 = np.arange(0.0, 10.0, 0.01)
        cy_sp = np.array([gen_sp.sample(float(t)).yaw for t in ct4])
        fy_sp = np.array([0.22 * gen_sp.sample(max(0.0, float(t) - 0.08)).yaw for t in st_t4])
        fy_sp[len(fy_sp) // 2] += math.radians(8.0)  # 单点毛刺不得掩盖 P95-P5 塌缩
        r_sp = asb.analyze_yaw(
            {"t": st_t4, "yaw": fy_sp, "yaw_vel": np.gradient(fy_sp, dt), "pitch": np.zeros_like(st_t4), "pitch_vel": np.zeros_like(st_t4)},
            {"t": ct4, "control": np.ones(len(ct4), dtype=bool), "yaw": cy_sp, "yaw_vel": np.zeros_like(ct4), "pitch": np.zeros_like(ct4), "pitch_vel": np.zeros_like(ct4)},
        )
        self.assertEqual(r_sp["status"], "FAIL")
        self.assertIn("spin_track", r_sp["metrics"])
        self.assertEqual(r_sp["metrics"]["spin_track"]["status"], "FAIL")
        self.assertLess(r_sp["metrics"]["spin_track"]["p95_ratio"], 0.35)
        self.assertNotIn("step", r_sp["metrics"])  # spin 不得误触发大阶跃

    def test_pitch_micro_step_deadzone_detection(self):
        """公共微阶跃检测器同时覆盖 Pitch：健康 0.95x PASS vs 死区 0.30x FAIL。"""
        dt = 0.004
        cfg_pm = BenchConfig(mode="micro_step", axis="pitch", duration_s=16.0, hold_sec=1.5)
        gen_pm = TrajectoryGenerator(cfg_pm, 0.0, 0.0)
        st_t = np.arange(0.0, 16.0, dt)
        ct = np.arange(0.0, 16.0, 0.01)
        cp = np.array([gen_pm.sample(float(t)).pitch for t in ct])
        fp_bad = np.array([0.30 * gen_pm.sample(float(t)).pitch for t in st_t])
        r_bad = asb.analyze_pitch(
            {"t": st_t, "yaw": np.zeros_like(st_t), "yaw_vel": np.zeros_like(st_t), "pitch": fp_bad, "pitch_vel": np.gradient(fp_bad, dt)},
            {"t": ct, "control": np.ones(len(ct), dtype=bool), "yaw": np.zeros_like(ct), "yaw_vel": np.zeros_like(ct), "pitch": cp, "pitch_vel": np.zeros_like(ct)},
        )
        self.assertEqual(r_bad["status"], "FAIL")
        self.assertIn("micro_step", r_bad["metrics"])
        self.assertEqual(r_bad["metrics"]["micro_step"]["status"], "FAIL")

    def test_5pose_los_local_frame_sensitivity_attribution(self):
        """5-POSE 在目标视线局部系做无量纲角灵敏度归因（与世界系 +X 上电航向无关，且不混入时间偏移）。"""
        t = np.linspace(0.0, 10.0, 200)
        # 5 个双轴停稳姿态（每段 40 帧）
        y = np.radians(np.repeat([0.0, 15.0, -15.0, 0.0, 0.0], 40))
        p = np.radians(np.repeat([0.0, 0.0, 0.0, 6.0, -6.0], 40))
        pose = {"t": t, "yaw": y, "pitch": p, "yaw_vel": np.zeros_like(t), "pitch_vel": np.zeros_like(t), "source": "/gimbal/state"}

        # 故意把靶板摆在世界系 +Y 方向 (0, 3.0, 0)，验证局部系完全不受上电航向影响！
        D = 3.0
        p0 = np.array([0.0, D, 0.0])
        e_lat = np.array([-1.0, 0.0, 0.0])  # u_z x (0,1,0) = (-1,0,0)
        e_vert = np.array([0.0, 0.0, 1.0])

        # 1) Yaw 反号: δ_lat = -2 * D * Δψ -> J11 ≈ -2.0
        pts_yflip = p0 + np.outer(-2.0 * D * y, e_lat)
        r_yf = asb.analyze_5pose({"t": t, "x": pts_yflip[:, 0], "y": pts_yflip[:, 1], "z": pts_yflip[:, 2]}, pose)
        self.assertEqual(r_yf["status"], "FAIL")
        sens_yf = r_yf["metrics"]["sensitivity"]
        self.assertAlmostEqual(sens_yf["J"][0][0], -2.0, delta=0.1)
        self.assertTrue(any("Yaw 轴旋转极性疑似反号" in h for h in sens_yf["hints"]))
        self.assertFalse(any("时间偏移" in d for d in r_yf["details"]))

        # 2) 光轴 Roll 偏角 12° -> 反对称 J12 ≈ +sin(12°), J21 ≈ -sin(12°)
        s12 = math.sin(math.radians(12.0))
        pts_roll = p0 + np.outer(D * s12 * (-p), e_lat) + np.outer(-D * s12 * y, e_vert)
        r_rl = asb.analyze_5pose({"t": t, "x": pts_roll[:, 0], "y": pts_roll[:, 1], "z": pts_roll[:, 2]}, pose)
        self.assertEqual(r_rl["status"], "FAIL")
        sens_rl = r_rl["metrics"]["sensitivity"]
        self.assertTrue(any("光轴Roll偏角" in h for h in sens_rl["hints"]))

        # 3) 焦距/杆臂比例偏差 0.15 -> 对角比例灵敏度提示
        pts_sc = p0 + np.outer(0.15 * D * y, e_lat) + np.outer(0.15 * D * (-p), e_vert)
        r_sc = asb.analyze_5pose({"t": t, "x": pts_sc[:, 0], "y": pts_sc[:, 1], "z": pts_sc[:, 2]}, pose)
        self.assertEqual(r_sc["status"], "FAIL")
        sens_sc = r_sc["metrics"]["sensitivity"]
        self.assertTrue(any("焦距" in h for h in sens_sc["hints"]))

    def test_diff_compare_results_and_cli_compat(self):
        """跨版本 diff：准确标记 IMPROVED / REGRESSION，INCONCLUSIVE 不误判改善，CLI 首参分发兼容旧用法。"""
        base_suite = {
            "is_suite": True,
            "path": "/tmp/base_1222",
            "agg_cards": {"LINK": "PASS", "IMU-Q": "FAIL", "PITCH": "FAIL", "YAW": "FAIL"},
            "cases": [
                {
                    "name": "01_imu_quat",
                    "canon_name": "imu_quat",
                    "cards": {"IMU-Q": {"status": "FAIL", "metrics": {"e_zyx_mean_deg": 6.94, "e_zyx_max_deg": 9.73}}},
                },
                {
                    "name": "05_step_pitch",
                    "canon_name": "step_pitch",
                    "cards": {"PITCH": {"status": "FAIL", "metrics": {"worst_t90_s": 2.84, "worst_stall_ms": 824.0}}},
                },
                {
                    "name": "06_sine_yaw_0p5hz_ff0",
                    "canon_name": "sine_yaw_0p5hz_ff0",
                    "cards": {"YAW": {"status": "PASS", "metrics": {"sine": {"lag_ms": 58.0, "gain": 1.00, "thd_pct": 0.8}}}},
                },
                {
                    "name": "09_spin_6rads_ff0",
                    "canon_name": "spin_6rads_ff0",
                    "cards": {"YAW": {"status": "FAIL", "metrics": {"spin_track": {"eff_ratio": 0.85, "xcorr_lag_ms": 52.0}}}},
                },
            ],
        }
        curr_suite = {
            "is_suite": True,
            "path": "/tmp/curr_173133",
            "agg_cards": {"LINK": "PASS", "IMU-Q": "PASS", "PITCH": "FAIL", "YAW": "FAIL"},
            "cases": [
                {
                    "name": "01_imu_quat",
                    "canon_name": "imu_quat",
                    "cards": {"IMU-Q": {"status": "PASS", "metrics": {"e_zyx_mean_deg": 0.44, "e_zyx_max_deg": 0.84}}},
                },
                {
                    "name": "05_step_pitch",
                    "canon_name": "step_pitch",
                    "cards": {"PITCH": {"status": "FAIL", "metrics": {"worst_t90_s": 0.69, "worst_stall_ms": 156.0}}},
                },
                {
                    "name": "06_sine_yaw_0p5hz_ff0",
                    "canon_name": "sine_yaw_0p5hz_ff0",
                    "cards": {"YAW": {"status": "FAIL", "metrics": {"sine": {"lag_ms": 172.0, "gain": 1.04, "thd_pct": 1.2}}}},
                },
                {
                    "name": "09_spin_6rads_ff0",
                    "canon_name": "spin_6rads_ff0",
                    "cards": {"YAW": {"status": "FAIL", "metrics": {"spin_track": {"eff_ratio": 0.22, "xcorr_lag_ms": 160.0}}}},
                },
            ],
        }
        diff = asb.compare_results(base_suite, curr_suite)
        gate_map = {g["label"]: g for g in diff["gate_changes"]}
        self.assertEqual(gate_map["Stage 0A 链路与四元数"]["verdict"], "IMPROVED")
        reg_keys = {r["key"] for r in diff["regressions"]}
        imp_keys = {r["key"] for r in diff["improvements"]}
        self.assertIn("y_sine_lag", reg_keys)
        self.assertIn("y_spin_ratio", reg_keys)
        self.assertIn("imu_zyx_mean", imp_keys)
        self.assertIn("p_t90", imp_keys)
        self.assertIn("p_stall", imp_keys)
        # FAIL -> INCONCLUSIVE 不得误判 IMPROVED
        self.assertEqual(asb._judge_status_change("FAIL", "INCONCLUSIVE"), "CHANGED")

        txt = asb.render_diff_report(diff, color=False)
        self.assertIn("【退化项 REGRESSION", txt)
        self.assertIn("【改善项 IMPROVED】", txt)
        self.assertIn("172.0ms", txt)
        self.assertIn("0.22x", txt)
        # CLI 路径不存在时返回 2（不崩、不干扰默认模式）
        self.assertEqual(asb.main(["diff", "/nonexistent_base_xyz", "/nonexistent_curr_xyz"]), 2)

        # inf -> finite (IMPROVED) 与 finite -> inf (REGRESSION) 不被静默丢弃
        base_inf = {
            "is_suite": False,
            "name": "05_step_pitch",
            "path": "/tmp/base_inf",
            "cards": {
                "PITCH": {"status": "FAIL", "metrics": {"worst_t90_s": math.inf}},
                "YAW": {"status": "PASS", "metrics": {"step": {"worst_t90_s": 0.09, "min_peak_vel_rads": 4.5, "worst_tail_err_abs_deg": 0.2}}},
            },
        }
        curr_inf = {
            "is_suite": False,
            "name": "05_step_pitch",
            "path": "/tmp/curr_inf",
            "cards": {
                "PITCH": {"status": "FAIL", "metrics": {"worst_t90_s": 0.69}},
                "YAW": {"status": "FAIL", "metrics": {"step": {"worst_t90_s": math.inf, "min_peak_vel_rads": 1.2, "worst_tail_err_abs_deg": 2.1}}},
            },
        }
        d_inf = asb.compare_results(base_inf, curr_inf)
        self.assertIn("p_t90", {r["key"] for r in d_inf["improvements"]})
        self.assertIn("y_step_t90", {r["key"] for r in d_inf["regressions"]})
        txt_inf = asb.render_diff_report(d_inf, color=False)
        self.assertIn("inf -> 0.69s", txt_inf)
        self.assertIn("0.09s -> inf", txt_inf)

        # 套包 vs 单工况子目录混传：按 canonical 名精准匹配且顶部 gate_changes 同步按该子工况对比
        # 构造套包整体 Stage 0B=FAIL（因 step_pitch FAIL），但内部 06_sine_yaw_0p5hz_ff0 为 PASS，diff 同名健康子工况必报 SAME
        single_sine_ok = {
            "is_suite": False,
            "name": "06_sine_yaw_0p5hz_ff0",
            "path": "/tmp/06_sine_yaw_0p5hz_ff0",
            "cards": {"YAW": {"status": "PASS", "metrics": {"sine": {"lag_ms": 20.0, "gain": 1.00, "thd_pct": 1.0}}}},
        }
        d_mix_ok = asb.compare_results(base_suite, single_sine_ok)
        g_mix_ok = {g["label"]: g for g in d_mix_ok["gate_changes"]}
        self.assertEqual(g_mix_ok["Stage 0B 电控闭环"]["verdict"], "SAME")
        self.assertEqual(g_mix_ok["Stage 0B 电控闭环"]["old"], "PASS")
        self.assertEqual(g_mix_ok["Stage 0B 电控闭环"]["new"], "PASS")

        single_pitch = {
            "is_suite": False,
            "name": "03_step_pitch",
            "path": "/tmp/03_step_pitch",
            "cards": {"PITCH": {"status": "FAIL", "metrics": {"worst_t90_s": 0.69, "worst_stall_ms": 156.0}}},
        }
        d_mix = asb.compare_results(base_suite, single_pitch)
        mix_keys = {r["key"] for r in d_mix["metric_rows"]}
        self.assertIn("p_t90", mix_keys)
        self.assertNotIn("imu_zyx_mean", mix_keys)
        self.assertEqual(d_mix["regressions"], [])

    def test_online_imu_quat_classifier_thresholds_and_latch_reset(self):
        """P1-2: 在线 [IMU-Q] 静倾阈值 5° 对齐离线、Ry·Rz+静倾不误降级、跨工况锁存完整清零。"""
        import sentry_gimbal_bench as sgb

        y_r = math.radians(35.0)
        p_r = math.radians(10.0)
        # 1) Ry·Rz + 同号 +3.5° 静倾 -> 必须判 rev（FAIL），绝不降级 tilt（WARN）
        R_rev_tilt = rotmat_rev_yz(y_r, p_r) @ asb._axis_rotmat("x", np.array([math.radians(3.5)]))[0]
        w, x, y, z = [float(a[0]) for a in _rotmat_to_quat_wxyz(R_rev_tilt[None, :, :])]
        kind, *_ = sgb._classify_online_imu_quat(y_r, p_r, w, x, y, z)
        self.assertEqual(kind, "rev")

        # 2) 纯 6.0° 歪装 -> 必须判 mismatch（FAIL），绝不降级 tilt（WARN）
        R_roll6 = rotmat_zyx(y_r, p_r, math.radians(6.0))
        w2, x2, y2, z2 = [float(a[0]) for a in _rotmat_to_quat_wxyz(R_roll6[None, :, :])]
        kind2, *_ = sgb._classify_online_imu_quat(y_r, p_r, w2, x2, y2, z2)
        self.assertEqual(kind2, "mismatch")

        # 3) 3.8° 合法底座静倾 -> tilt (WARN)；0° -> ok
        R_roll38 = rotmat_zyx(y_r, p_r, math.radians(3.8))
        w3, x3, y3, z3 = [float(a[0]) for a in _rotmat_to_quat_wxyz(R_roll38[None, :, :])]
        self.assertEqual(sgb._classify_online_imu_quat(y_r, p_r, w3, x3, y3, z3)[0], "tilt")
        R_ok = rotmat_zyx(y_r, p_r, 0.0)
        w4, x4, y4, z4 = [float(a[0]) for a in _rotmat_to_quat_wxyz(R_ok[None, :, :])]
        self.assertEqual(sgb._classify_online_imu_quat(y_r, p_r, w4, x4, y4, z4)[0], "ok")

        # 4) BenchNode.reset_case_stats() 必须清空全部锁存与 worst 状态，防止跨工况串扰
        class _DummyBase:
            def __init__(self, _name):
                pass
            def create_subscription(self, *args, **kwargs):
                return None

        BenchCls = sgb._make_bench_node_class(None, _DummyBase, None, None, None, (object, object, object))
        node = BenchCls("/gimbal/state", "/gimbal/cmd", "/gimbal/debug")
        node.imu_quat_alert_latched = True
        node.imu_quat_mismatch_latched = True
        node.imu_quat_tilt_latched = True
        node.imu_quat_worst_zyx_deg = 9.5
        node.imu_quat_last_rev_deg = 0.2
        node.imu_quat_worst_deroll_deg = 8.1
        node.reset_case_stats()
        self.assertFalse(node.imu_quat_alert_latched)
        self.assertFalse(node.imu_quat_mismatch_latched)
        self.assertFalse(node.imu_quat_tilt_latched)
        self.assertEqual(node.imu_quat_worst_zyx_deg, 0.0)
        self.assertEqual(node.imu_quat_worst_deroll_deg, 0.0)

    def test_yaw_step_pi_boundary_and_micro_step_dropout_resilience(self):
        """P2-3 & P2-4: Yaw 大阶跃在 ±π 交界抖动不吞事件；微阶跃中间缺帧跳过档位不失步假 FAIL。"""
        dt = 0.004
        # 1) P2-3: 起始在 ±179.95° 对半抖动，跳到 -165°（正向 +15° 跨 ±π 最短弧）
        st_t = np.arange(0.0, 5.0, dt)
        ct = np.arange(0.0, 5.0, 0.01)
        cmd_y = np.where(ct < 1.5, math.radians(179.95), math.radians(-165.0))
        fb_y = np.zeros_like(st_t)
        for idx, ti in enumerate(st_t):
            if ti < 1.5:
                fb_y[idx] = math.radians(179.95) if (idx % 2 == 0) else math.radians(-179.95)
            else:
                tau = ti - 1.5
                prog = 1.0 - math.exp(-tau / 0.04)
                fb_y[idx] = wrap_pi(math.radians(179.95) + math.radians(15.0) * prog)
        r_pi = asb.analyze_yaw(
            {"t": st_t, "yaw": fb_y, "yaw_vel": np.gradient(np.unwrap(fb_y), dt), "pitch": np.zeros_like(st_t), "pitch_vel": np.zeros_like(st_t)},
            {"t": ct, "control": np.ones(len(ct), dtype=bool), "yaw": cmd_y, "yaw_vel": np.zeros_like(ct), "pitch": np.zeros_like(ct), "pitch_vel": np.zeros_like(ct)},
        )
        self.assertIn("step", r_pi["metrics"])
        self.assertEqual(r_pi["metrics"]["step"]["status"], "PASS")
        self.assertLess(r_pi["metrics"]["step"]["worst_t90_s"], 0.15)

        # 2) P2-4: 微阶跃 1.00x 完美跟踪 + 中间某档缺 0.35s 状态帧 -> 仍必须 PASS 且跨度比 ≈ 1.00x
        cfg_ms = BenchConfig(mode="micro_step", axis="yaw", duration_s=16.0, hold_sec=1.5)
        gen_ms = TrajectoryGenerator(cfg_ms, 0.0, 0.0)
        st_t2 = np.arange(0.0, 16.0, dt)
        ct2 = np.arange(0.0, 16.0, 0.01)
        cy_ms = np.array([gen_ms.sample(float(t)).yaw for t in ct2])
        # 在 t ∈ [6.65, 7.05] 丢掉状态帧（触发第 4 档被 continue 跳过）
        keep_st = ~((st_t2 >= 6.65) & (st_t2 <= 7.05))
        st_t2_drop = st_t2[keep_st]
        fy_ms = np.array([gen_ms.sample(float(t)).yaw for t in st_t2_drop])
        r_drop = asb.analyze_yaw(
            {"t": st_t2_drop, "yaw": fy_ms, "yaw_vel": np.zeros_like(fy_ms), "pitch": np.zeros_like(fy_ms), "pitch_vel": np.zeros_like(fy_ms)},
            {"t": ct2, "control": np.ones(len(ct2), dtype=bool), "yaw": cy_ms, "yaw_vel": np.zeros_like(ct2), "pitch": np.zeros_like(ct2), "pitch_vel": np.zeros_like(ct2)},
        )
        self.assertIn("micro_step", r_drop["metrics"])
        self.assertEqual(r_drop["metrics"]["micro_step"]["status"], "PASS")
        self.assertAlmostEqual(r_drop["metrics"]["micro_step"]["span_ratio"], 1.0, delta=0.05)

        # 3) P2-A: 前导单帧 NaN 不得触发 RuntimeWarning 或通过 np.unwrap cumsum 毒化整段微阶跃
        fy_nan = fy_ms.copy()
        fy_nan[5] = float("nan")
        r_nan = asb.analyze_yaw(
            {"t": st_t2_drop, "yaw": fy_nan, "yaw_vel": np.zeros_like(fy_nan), "pitch": np.zeros_like(fy_nan), "pitch_vel": np.zeros_like(fy_nan)},
            {"t": ct2, "control": np.ones(len(ct2), dtype=bool), "yaw": cy_ms, "yaw_vel": np.zeros_like(ct2), "pitch": np.zeros_like(ct2), "pitch_vel": np.zeros_like(ct2)},
        )
        self.assertIn("micro_step", r_nan["metrics"])
        self.assertEqual(r_nan["metrics"]["micro_step"]["status"], "PASS")
        self.assertAlmostEqual(r_nan["metrics"]["micro_step"]["span_ratio"], 1.0, delta=0.05)

        # 4) P2-B: 单向大平移 move_spin（>15° 触发 detrended=True）下，云台冻结必现 0.00x、0.22x 塌缩必现 ~0.22x
        t_ms = np.arange(0.0, 5.0, dt)
        ct_ms = np.arange(0.0, 5.0, 0.01)
        # 5s 单向平移 40° + 2.0 Hz (0.5s 周期) 锯齿换板 ±4.5°
        def _ms_wave(ta: np.ndarray) -> np.ndarray:
            ramp = math.radians(8.0) * ta
            saw = math.radians(9.0) * ((ta % 0.5) / 0.5 - 0.5)
            return np.array([wrap_pi(float(v)) for v in (ramp + saw)])

        c_ms_w = _ms_wave(ct_ms)
        f_ms_0 = np.zeros_like(t_ms)
        r_freeze = asb.analyze_yaw(
            {"t": t_ms, "yaw": f_ms_0, "yaw_vel": np.zeros_like(t_ms), "pitch": np.zeros_like(t_ms), "pitch_vel": np.zeros_like(t_ms)},
            {"t": ct_ms, "control": np.ones(len(ct_ms), dtype=bool), "yaw": c_ms_w, "yaw_vel": np.zeros_like(ct_ms), "pitch": np.zeros_like(ct_ms), "pitch_vel": np.zeros_like(ct_ms)},
        )
        self.assertIn("spin_track", r_freeze["metrics"])
        self.assertEqual(r_freeze["metrics"]["spin_track"]["status"], "FAIL")
        self.assertLess(r_freeze["metrics"]["spin_track"]["eff_ratio"], 0.05)

        f_ms_022 = np.array([wrap_pi(float(0.22 * (math.radians(8.0) * ti + math.radians(9.0) * ((ti % 0.5) / 0.5 - 0.5)))) for ti in t_ms])
        r_022 = asb.analyze_yaw(
            {"t": t_ms, "yaw": f_ms_022, "yaw_vel": np.gradient(np.unwrap(f_ms_022), dt), "pitch": np.zeros_like(t_ms), "pitch_vel": np.zeros_like(t_ms)},
            {"t": ct_ms, "control": np.ones(len(ct_ms), dtype=bool), "yaw": c_ms_w, "yaw_vel": np.zeros_like(ct_ms), "pitch": np.zeros_like(ct_ms), "pitch_vel": np.zeros_like(ct_ms)},
        )
        self.assertIn("spin_track", r_022["metrics"])
        self.assertEqual(r_022["metrics"]["spin_track"]["status"], "FAIL")
        self.assertAlmostEqual(r_022["metrics"]["spin_track"]["eff_ratio"], 0.22, delta=0.05)


class TestMeasureCommLatencyNanRegression(unittest.TestCase):
    def test_wrap_nan_zero_runtime_warning(self):
        try:
            import measure_comm_latency as mcl
        except ImportError:
            self.skipTest("ROS 2 未加载，跳过 measure_comm_latency 导入测试")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            arr = np.array([0.0, math.pi + 0.1, float("nan"), -math.pi - 0.2, float("inf")])
            out = mcl._wrap(arr)
            s_nan = mcl._wrap(float("nan"))
            s_ok = mcl._wrap(math.pi + 0.1)

        rt_warns = [x for x in w if issubclass(x.category, RuntimeWarning)]
        self.assertEqual(rt_warns, [], f"_wrap 遇 NaN 不应产生 RuntimeWarning: {rt_warns}")
        self.assertTrue(math.isnan(float(out[2])))
        self.assertTrue(math.isnan(float(out[4])))
        self.assertTrue(math.isnan(float(s_nan)))
        self.assertAlmostEqual(float(out[1]), -math.pi + 0.1, places=6)
        self.assertAlmostEqual(float(s_ok), -math.pi + 0.1, places=6)


if __name__ == "__main__":
    unittest.main()
