#!/usr/bin/env python3
"""measure_comm_latency.py 健康诊断（Yaw 阶跃超调、Pitch 自激震荡、打包复用）合成回归单测。"""

import math
import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_comm_latency as mcl


def _make_buf(
    t, cmd_y, fb_y, cmd_p, fb_p, ctrl=None, yv_fb=None, ya_fb=None, pv_fb=None, fire=None, bs=None
):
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
    buf.fb_yaw_acc = list(ya_fb) if ya_fb is not None else [float("nan")] * n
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

    def test_yaw_wrong_way_full_torque_runaway_detected_and_normal_not_flagged(self):
        """复现 17:28 bag2 t=48.89s：已越过 cmd >3° 仍持续 60 ms -50 rad/s² 错向满力矩加速必被检出；正常刹车不误报。"""
        dt = 0.01
        t = np.arange(0.0, 2.0, dt)
        ctrl = np.ones_like(t, dtype=bool)
        cmd_y = np.zeros_like(t)
        fb_y = np.zeros_like(t)
        yv = np.zeros_like(t)
        ya = np.zeros_like(t)
        # 在 t=1.00..1.06s (7 帧 = 70ms) 构造已越界至 -5°..-22° 仍 -50 rad/s² 负向加速
        for k, i in enumerate(range(100, 107)):
            fb_y[i] = math.radians(-5.0 - 2.8 * k)
            yv[i] = -3.8 - 0.5 * k
            ya[i] = -50.0
        buf = _make_buf(t, cmd_y, fb_y, np.zeros_like(t), np.zeros_like(t), ctrl=ctrl, yv_fb=yv, ya_fb=ya)
        h = mcl._health_diagnostics(buf, t, dt)
        self.assertIsNotNone(h["yaw_wrong_way"])
        self.assertEqual(h["yaw_wrong_way"]["n_hard_30ms"], 1)
        self.assertGreaterEqual(h["yaw_wrong_way"]["max_dur_ms"], 60.0)
        self.assertGreater(h["yaw_wrong_way"]["worst_err_deg"], 20.0)

        # 反例 1：已越界但电机正在正向急刹（ya=+120 > 0，朝目标拉回）绝不得误报
        ya_brake = np.where(ya < 0.0, +120.0, 0.0)
        buf_ok = _make_buf(t, cmd_y, fb_y, np.zeros_like(t), np.zeros_like(t), ctrl=ctrl, yv_fb=yv, ya_fb=ya_brake)
        self.assertIsNone(mcl._health_diagnostics(buf_ok, t, dt)["yaw_wrong_way"])

        # 反例 2：指令刚在 20ms 前跳变（纯串口/CAN 传输滞后），cmd(t-30ms) 仍与当前加速同向，不得误报
        cmd_recent_flip = np.where(t < 1.00, math.radians(-25.0), 0.0)
        buf_lag = _make_buf(
            t, cmd_recent_flip, fb_y, np.zeros_like(t), np.zeros_like(t), ctrl=ctrl, yv_fb=yv, ya_fb=ya
        )
        # t=1.00..1.02 (前 3 帧) 被 30ms 滞后护栏过滤，仅剩 t=1.03..1.06 (4 帧 = 40ms) 属于真超期锁死；
        # 若仅持续 20ms (t=1.00..1.01) 则全部被护栏豁免。
        yv_short = np.zeros_like(t)
        ya_short = np.zeros_like(t)
        for i in (100, 101):
            yv_short[i] = -4.0
            ya_short[i] = -50.0
        buf_lag_short = _make_buf(
            t, cmd_recent_flip, fb_y, np.zeros_like(t), np.zeros_like(t),
            ctrl=ctrl, yv_fb=yv_short, ya_fb=ya_short,
        )
        self.assertIsNone(mcl._health_diagnostics(buf_lag_short, t, dt)["yaw_wrong_way"])
        self.assertIsNotNone(mcl._health_diagnostics(buf_lag, t, dt)["yaw_wrong_way"])

        # 边界 3：fb_yaw_acc 缺失（全 NaN）时自动回退至原始 diff(fb_yaw_vel)/diff(t) 仍能检出
        buf_fallback = _make_buf(
            t, cmd_y, fb_y, np.zeros_like(t), np.zeros_like(t),
            ctrl=ctrl, yv_fb=yv, ya_fb=np.full_like(t, float("nan")),
        )
        h_fb = mcl._health_diagnostics(buf_fallback, t, dt)
        self.assertIsNotNone(h_fb["yaw_wrong_way"])
        self.assertEqual(h_fb["yaw_wrong_way"]["n_hard_30ms"], 1)

        # 边界 4：相隔 40 ms 的两帧孤立毛刺不得拼合成伪 >=30 ms 硬锁死
        fb_g = np.zeros_like(t)
        yv_g = np.zeros_like(t)
        ya_g = np.zeros_like(t)
        for i in (100, 104):
            fb_g[i] = math.radians(-8.0)
            yv_g[i] = -4.0
            ya_g[i] = -50.0
        buf_glitch = _make_buf(t, cmd_y, fb_g, np.zeros_like(t), np.zeros_like(t), ctrl=ctrl, yv_fb=yv_g, ya_fb=ya_g)
        h_gl = mcl._health_diagnostics(buf_glitch, t, dt)
        self.assertIsNotNone(h_gl["yaw_wrong_way"])
        self.assertEqual(h_gl["yaw_wrong_way"]["n_hard_30ms"], 0)
        self.assertEqual(h_gl["yaw_wrong_way"]["n_episodes"], 2)
        self.assertEqual(h_gl["yaw_wrong_way"]["n_multi_frame"], 0)

        # 长录包 3 次孤立单帧毛刺不应触发 [WARN]，且健康报告正文不得泄漏字面 [WARN]
        import io
        from contextlib import redirect_stdout
        fb_g3 = np.zeros_like(t)
        yv_g3 = np.zeros_like(t)
        ya_g3 = np.zeros_like(t)
        for i in (80, 120, 160):
            fb_g3[i] = math.radians(-8.0)
            yv_g3[i] = -4.0
            ya_g3[i] = -50.0
        buf_g3 = _make_buf(t, cmd_y, fb_g3, np.zeros_like(t), np.zeros_like(t), ctrl=ctrl, yv_fb=yv_g3, ya_fb=ya_g3)
        h_g3 = mcl._health_diagnostics(buf_g3, t, dt)
        self.assertEqual(h_g3["yaw_wrong_way"]["n_episodes"], 3)
        self.assertEqual(h_g3["yaw_wrong_way"]["n_multi_frame"], 0)
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            mcl._report_health(h_g3)
        self.assertNotIn("[WARN]", out_buf.getvalue())

    def test_pitch_midrun_drive_loss_detected_and_healthy_lag_not_flagged(self):
        """复现 17:28 bag2 t=78.5s：前半段正常、后半段指令 ±1° 周期变化但反馈死锁在 -2.5° 必被检出；正常 60ms 滞后不误报。"""
        dt = 0.01
        t = np.arange(0.0, 20.0, dt)
        ctrl = np.ones_like(t, dtype=bool)
        cmd_p = math.radians(-1.8) + math.radians(1.0) * np.sin(2.0 * math.pi * 0.8 * t)
        # 0..10s 正常 50ms 滞后跟踪；10..20s 掉驱死锁于 -2.55°
        fb_p = np.where(
            t < 10.0,
            math.radians(-1.8) + math.radians(0.9) * np.sin(2.0 * math.pi * 0.8 * np.maximum(0.0, t - 0.05)),
            math.radians(-2.55) + math.radians(0.02) * np.sin(2.0 * math.pi * 0.2 * t),
        )
        buf = _make_buf(t, np.zeros_like(t), np.zeros_like(t), cmd_p, fb_p, ctrl=ctrl)
        h = mcl._health_diagnostics(buf, t, dt)
        self.assertIsNotNone(h["pitch_drive_loss"])
        self.assertGreaterEqual(h["pitch_drive_loss"]["duration_s"], 8.0)
        self.assertLessEqual(h["pitch_drive_loss"]["max_corr"], 0.25)

        # 反例：全程 60ms 大滞后正常跟手云台，滞后对齐后相关性 > 0.9，不得误报掉驱
        fb_p_ok = math.radians(-1.8) + math.radians(0.95) * np.sin(2.0 * math.pi * 0.8 * np.maximum(0.0, t - 0.06))
        buf_ok = _make_buf(t, np.zeros_like(t), np.zeros_like(t), cmd_p, fb_p_ok, ctrl=ctrl)
        self.assertIsNone(mcl._health_diagnostics(buf_ok, t, dt)["pitch_drive_loss"])

        # 边界：短样本 (<5s)、静止平指令、以及全 NaN 不崩溃且不误报
        t_short = np.arange(0.0, 2.0, dt)
        buf_short = _make_buf(t_short, np.zeros_like(t_short), np.zeros_like(t_short), np.zeros_like(t_short), np.zeros_like(t_short))
        self.assertIsNone(mcl._health_diagnostics(buf_short, t_short, dt)["pitch_drive_loss"])
        buf_nan = _make_buf(t, np.zeros_like(t), np.zeros_like(t), np.full_like(t, float("nan")), np.full_like(t, float("nan")))
        self.assertIsNone(mcl._health_diagnostics(buf_nan, t, dt)["pitch_drive_loss"])


if __name__ == "__main__":
    unittest.main()
