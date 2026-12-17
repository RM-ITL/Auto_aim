#!/usr/bin/env python3
"""measure_comm_latency.py 健康诊断（Yaw 阶跃超调、Pitch 自激震荡、打包复用）合成回归单测。"""

import math
import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_comm_latency as mcl


def _make_buf(t, cmd_y, fb_y, cmd_p, fb_p, ctrl=None, yv_fb=None, pv_fb=None, fire=None, bs=None):
    n = len(t)
    buf = mcl.SampleBuffer()
    buf.t = list(t)
    buf.cmd_yaw = list(cmd_y)
    buf.fb_yaw = list(fb_y)
    buf.cmd_pitch = list(cmd_p)
    buf.fb_pitch = list(fb_p)
    buf.fire = list(fire) if fire is not None else [0.0] * n
    buf.bullet_speed = list(bs) if bs is not None else [0.0] * n
    buf.tgt_yaw = list(cmd_y)
    buf.omega = [0.0] * n
    buf.radius = [0.24] * n
    buf.enable_control = list(ctrl) if ctrl is not None else [True] * n
    buf.target_valid = list(buf.enable_control)
    buf.raw_armor_yaw = list(cmd_y)
    buf.raw_armor_valid = list(buf.enable_control)
    buf.cmd_yaw_vel = [0.0] * n
    buf.cmd_yaw_acc = [0.0] * n
    buf.fb_yaw_vel = list(yv_fb) if yv_fb is not None else [0.0] * n
    buf.fb_pitch_vel = list(pv_fb) if pv_fb is not None else [0.0] * n
    buf.raw_gimbal_yaw = list(fb_y)
    buf.single_plate = [True] * n
    return buf


def _second_order_step(t_rel, step_rad, wn, zeta, delay_s=0.04):
    """标准二阶系统单位阶跃响应（含纯滞后 delay_s）。"""
    out = np.zeros_like(t_rel)
    for i, tr in enumerate(t_rel):
        ts = tr - delay_s
        if ts <= 0.0:
            continue
        if zeta < 1.0:
            wd = wn * math.sqrt(1.0 - zeta * zeta)
            phi = math.atan2(math.sqrt(1.0 - zeta * zeta), zeta)
            out[i] = step_rad * (1.0 - (math.exp(-zeta * wn * ts) / math.sqrt(1.0 - zeta * zeta)) * math.sin(wd * ts + phi))
        else:
            out[i] = step_rad * (1.0 - math.exp(-wn * ts) * (1.0 + wn * ts))
    return out


class TestHealthDiagnostics(unittest.TestCase):
    def test_healthy_critically_damped_step_no_false_positive(self):
        dt = 0.01
        t = np.arange(0.0, 4.0, dt)
        ctrl = t >= 0.5
        step_rad = math.radians(15.0)
        cmd_y = np.where(ctrl, step_rad, 0.0)
        fb_y = np.where(ctrl, _second_order_step(t - 0.5, step_rad, wn=20.0, zeta=0.85, delay_s=0.04), 0.0)
        cmd_p = np.where(ctrl, math.radians(-5.0), 0.0)
        fb_p = np.where(ctrl, _second_order_step(t - 0.5, math.radians(-5.0), wn=20.0, zeta=0.85, delay_s=0.04), 0.0)
        buf = _make_buf(t, cmd_y, fb_y, cmd_p, fb_p, ctrl=ctrl)
        h = mcl._health_diagnostics(buf, t, dt)
        self.assertIsNotNone(h["yaw_step"])
        self.assertEqual(h["yaw_step"]["n_flagged"], 0)
        self.assertIsNone(h["pitch_osc"])
        self.assertFalse(h["pitch_runaway"])

    def test_yaw_underdamped_overshoot_detected(self):
        dt = 0.01
        t = np.arange(0.0, 4.0, dt)
        ctrl = t >= 0.5
        step_rad = math.radians(12.0)
        cmd_y = np.where(ctrl, step_rad, 0.0)
        # zeta=0.22 -> ~50% overshoot + rebound
        fb_y = np.where(ctrl, _second_order_step(t - 0.5, step_rad, wn=22.0, zeta=0.22, delay_s=0.04), 0.0)
        cmd_p = np.zeros_like(t)
        fb_p = np.zeros_like(t)
        buf = _make_buf(t, cmd_y, fb_y, cmd_p, fb_p, ctrl=ctrl)
        h = mcl._health_diagnostics(buf, t, dt)
        self.assertIsNotNone(h["yaw_step"])
        self.assertEqual(h["yaw_step"]["n_flagged"], 1)
        self.assertGreater(h["yaw_step"]["max_os_pct"], 35.0)
        self.assertLess(h["yaw_step"]["worst_rebound_deg"], -1.5)

    def test_pitch_self_oscillation_detected_without_lockup(self):
        dt = 0.01
        t = np.arange(0.0, 4.0, dt)
        ctrl = t >= 0.3
        cmd_y = np.zeros_like(t)
        fb_y = np.zeros_like(t)
        cmd_p = np.full_like(t, math.radians(-1.0))
        # 5.8 Hz ±6° self-oscillation for 1.5s under flat command
        osc_mask = (t >= 0.5) & (t <= 2.0)
        fb_p = cmd_p.copy()
        fb_p[osc_mask] += math.radians(6.0) * np.sin(2.0 * math.pi * 5.8 * (t[osc_mask] - 0.5))
        buf = _make_buf(t, cmd_y, fb_y, cmd_p, fb_p, ctrl=ctrl)
        h = mcl._health_diagnostics(buf, t, dt)
        self.assertIsNotNone(h["pitch_osc"])
        self.assertAlmostEqual(h["pitch_osc"]["hz"], 5.8, delta=0.8)
        self.assertGreater(h["pitch_osc"]["max_pp_deg"], 10.0)
        self.assertGreaterEqual(h["pitch_osc"]["cycles"], 4.0)

    def test_smooth_1hz_vertical_wave_not_flagged_as_pitch_oscillation(self):
        dt = 0.01
        t = np.arange(0.0, 6.0, dt)
        ctrl = np.ones_like(t, dtype=bool)
        cmd_y = np.zeros_like(t)
        fb_y = np.zeros_like(t)
        # Normal 1.1 Hz hand-waving with 40ms servo lag (no ringing)
        cmd_p = math.radians(8.0) * np.sin(2.0 * math.pi * 1.1 * t)
        fb_p = math.radians(8.0) * np.sin(2.0 * math.pi * 1.1 * np.maximum(0.0, t - 0.04))
        buf = _make_buf(t, cmd_y, fb_y, cmd_p, fb_p, ctrl=ctrl)
        h = mcl._health_diagnostics(buf, t, dt)
        self.assertIsNone(h["pitch_osc"])

    def test_bullet_zero_warns_only_when_firing(self):
        dt = 0.01
        t = np.arange(0.0, 2.0, dt)
        zeros = np.zeros_like(t)
        buf_dry = _make_buf(t, zeros, zeros, zeros, zeros, fire=zeros, bs=zeros)
        self.assertFalse(mcl._health_diagnostics(buf_dry, t, dt)["bullet_zero_on_fire"])
        buf_live = _make_buf(t, zeros, zeros, zeros, zeros, fire=np.ones_like(t), bs=zeros)
        self.assertTrue(mcl._health_diagnostics(buf_live, t, dt)["bullet_zero_on_fire"])

    def test_algorithm_transient_pulse_not_flagged_as_yaw_overshoot(self):
        """复现 1643 录包 t=101.45s 场景：算法发 70ms 假板方波脉冲时，不得误报为电控 Yaw 阶跃超调。"""
        dt = 0.01
        t = np.arange(0.0, 4.0, dt)
        ctrl = t >= 0.5
        step_rad = math.radians(-15.0)
        cmd_y = np.where(ctrl, step_rad, 0.0)
        # 在 t=0.60~0.67s 叠加 +12° 假想邻板瞬态脉冲（然后 10ms 内砸回原位）
        glitch = (t >= 0.60) & (t < 0.67)
        cmd_y[glitch] = math.radians(-3.0)
        # 健康临界阻尼云台（zeta=0.85, delay=50ms），根本没超调
        fb_y = np.where(ctrl, _second_order_step(t - 0.5, step_rad, wn=20.0, zeta=0.85, delay_s=0.05), 0.0)
        cmd_p = np.zeros_like(t)
        fb_p = np.zeros_like(t)
        buf = _make_buf(t, cmd_y, fb_y, cmd_p, fb_p, ctrl=ctrl)
        h = mcl._health_diagnostics(buf, t, dt)
        self.assertTrue(h["yaw_step"] is None or h["yaw_step"]["n_flagged"] == 0)


if __name__ == "__main__":
    unittest.main()
