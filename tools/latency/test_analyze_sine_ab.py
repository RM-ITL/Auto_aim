#!/usr/bin/env python3
"""analyze_sine_ab.py 单元测试（合成标准 A/B 与反相故障场景）。"""

import csv
import io
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_sine_ab import analyze_sine_run, compare_ab, load_sine_csv, main


def _write_synth_sine_csv(
    path: Path,
    axis: str = "yaw",
    freq_hz: float = 0.5,
    amp_deg: float = 10.0,
    lag_ms: float = 45.0,
    gain: float = 0.98,
    bias_deg: float = 0.0,
    ff_vel: bool = False,
    sign: float = 1.0,
    duration: float = 10.0,
    rate_hz: float = 100.0,
):
    omega = 2.0 * math.pi * freq_hz
    amp = math.radians(amp_deg)
    tau = lag_ms * 1e-3
    bias = math.radians(bias_deg)
    n = int(round(duration * rate_hz))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "t", "cmd_yaw", "cmd_yaw_vel", "fb_yaw", "fb_yaw_vel",
            "cmd_pitch", "cmd_pitch_vel", "fb_pitch", "fb_pitch_vel",
        ])
        for i in range(n):
            t = i / rate_hz
            env = 0.5 * (1.0 - math.cos(math.pi * min(t / 0.5, 1.0))) if t < 0.5 else 1.0
            cmd = amp * env * math.sin(omega * t)
            vel = amp * omega * math.cos(omega * t) if (ff_vel and t >= 0.5) else 0.0
            fb_t = max(0.0, t - tau)
            fb_env = 0.5 * (1.0 - math.cos(math.pi * min(fb_t / 0.5, 1.0))) if fb_t < 0.5 else 1.0
            fb = bias + sign * gain * amp * fb_env * math.sin(omega * fb_t)
            fb_v = sign * gain * amp * omega * math.cos(omega * fb_t) if fb_t >= 0.5 else 0.0
            if axis == "yaw":
                w.writerow([t, cmd, vel, fb, fb_v, 0.0, 0.0, 0.0, 0.0])
            else:
                w.writerow([t, 0.0, 0.0, 0.0, 0.0, cmd, vel, fb, fb_v])


class TestAnalyzeSineAB(unittest.TestCase):
    def test_exact_lag_gain_and_ab_pass(self):
        with tempfile.TemporaryDirectory() as td:
            p_a = Path(td) / "a_off.csv"
            p_b = Path(td) / "b_on.csv"
            _write_synth_sine_csv(p_a, axis="yaw", freq_hz=0.5, amp_deg=10.0, lag_ms=48.0, gain=0.96, ff_vel=False)
            _write_synth_sine_csv(p_b, axis="yaw", freq_hz=0.5, amp_deg=10.0, lag_ms=10.0, gain=1.00, ff_vel=True)

            ra = analyze_sine_run(load_sine_csv(p_a))
            rb = analyze_sine_run(load_sine_csv(p_b))
            self.assertEqual(ra["axis"], "yaw")
            self.assertAlmostEqual(ra["freq_hz"], 0.5, places=3)
            self.assertAlmostEqual(ra["lag_ms"], 48.0, delta=0.5)
            self.assertAlmostEqual(ra["gain"], 0.96, delta=0.005)
            self.assertAlmostEqual(rb["lag_ms"], 10.0, delta=0.5)
            self.assertTrue(rb["ff_active"])
            self.assertFalse(ra["ff_active"])

            ab = compare_ab(ra, rb)
            self.assertEqual(ab["verdict"], "PASS")
            self.assertAlmostEqual(ab["d_lag_ms"], -38.0, delta=0.8)
            self.assertEqual(main([str(p_a), str(p_b)]), 0)

    def test_reversed_sign_detected_as_fail(self):
        with tempfile.TemporaryDirectory() as td:
            p_a = Path(td) / "a.csv"
            p_b = Path(td) / "b_bad.csv"
            _write_synth_sine_csv(p_a, axis="pitch", freq_hz=0.5, amp_deg=5.0, lag_ms=40.0, gain=0.95, ff_vel=False)
            _write_synth_sine_csv(p_b, axis="pitch", freq_hz=0.5, amp_deg=5.0, lag_ms=40.0, gain=1.0, ff_vel=True, sign=-1.0)

            rb = analyze_sine_run(load_sine_csv(p_b), axis="pitch")
            self.assertEqual(rb["axis"], "pitch")
            self.assertTrue(any("方向相反" in fl for fl in rb["flags"]))
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([str(p_a), str(p_b)])
            self.assertEqual(rc, 2)
            # 图例绝不可泄漏字面 [VERDICT: PASS] 造成 FAIL 下的 grep 假阳性
            self.assertNotIn("[VERDICT: PASS]", buf.getvalue())
            self.assertIn("[VERDICT: FAIL]", buf.getvalue())

    def test_over_lead_and_gain_amplification_and_mismatch_fail(self):
        with tempfile.TemporaryDirectory() as td:
            p_a = Path(td) / "a.csv"
            p_lead = Path(td) / "b_overlead.csv"
            p_gain = Path(td) / "b_overgain.csv"
            p_freq = Path(td) / "b_freq.csv"
            _write_synth_sine_csv(p_a, axis="yaw", freq_hz=0.5, amp_deg=10.0, lag_ms=48.0, gain=0.98, ff_vel=False)
            _write_synth_sine_csv(p_lead, axis="yaw", freq_hz=0.5, amp_deg=10.0, lag_ms=-25.0, gain=1.02, ff_vel=True)
            _write_synth_sine_csv(p_gain, axis="yaw", freq_hz=0.5, amp_deg=10.0, lag_ms=10.0, gain=1.28, ff_vel=True)
            _write_synth_sine_csv(p_freq, axis="yaw", freq_hz=0.8, amp_deg=10.0, lag_ms=10.0, gain=1.00, ff_vel=True)

            ra = analyze_sine_run(load_sine_csv(p_a))
            self.assertEqual(compare_ab(ra, analyze_sine_run(load_sine_csv(p_lead)))["verdict"], "FAIL")
            self.assertEqual(compare_ab(ra, analyze_sine_run(load_sine_csv(p_gain)))["verdict"], "FAIL")
            self.assertEqual(compare_ab(ra, analyze_sine_run(load_sine_csv(p_freq)))["verdict"], "FAIL")

    def test_non_monotonic_timestamps_rejected_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "concat.csv"
            _write_synth_sine_csv(p, axis="yaw", freq_hz=0.5, amp_deg=10.0, duration=3.0)
            lines = p.read_text(encoding="utf-8").splitlines()
            # 拼接第二段从 t=0 开始的数据
            p.write_text("\n".join(lines + lines[1:]) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                analyze_sine_run(load_sine_csv(p))


if __name__ == "__main__":
    unittest.main()
