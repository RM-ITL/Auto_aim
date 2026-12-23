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
