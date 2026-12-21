#!/usr/bin/env python3
"""calibrate_camera_pitch.py 单元测试（验证三维旋转正负号、抗离群鲁棒性与可辨识性护栏）。"""
import csv
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate_camera_pitch as ccp


class TestCalibrateCameraPitch(unittest.TestCase):
    def test_exact_3d_roundtrip_both_signs(self):
        """标准相机外参 R_c2g_nom + 注入真实安装倾角 ±2.5°，必须精确反演出相反符号修正角。"""
        r_nom = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=float)
        rng = np.random.default_rng(42)

        for true_delta_deg in (-2.5, +3.2):
            # 真实 R_c2g_true = Ry(true_delta) @ r_nom
            # 因此当程序误用 r_nom 时，测得的云台系点为 p_meas = Ry(-true_delta) @ p_true
            r_true = ccp.rotation_y(math.radians(true_delta_deg)) @ r_nom
            n = 300
            d_true = np.linspace(1.5, 5.5, n)
            p_true = np.vstack([d_true, np.zeros(n), np.full(n, -0.12)])
            # p_cam = R_true^T @ p_true; p_meas = r_nom @ p_cam
            p_cam = r_true.T @ p_true
            p_meas = r_nom @ p_cam
            # 加入 3 mm 高斯噪声 + 5 个极端 0.4 m 离群毛刺检验 IRLS 抗野点能力
            p_meas[2, :] += rng.normal(0.0, 0.003, size=n)
            p_meas[2, [10, 50, 100, 150, 200]] += 0.40

            d_meas = np.hypot(p_meas[0, :], p_meas[1, :])
            z_meas = p_meas[2, :]
            res = ccp.estimate_pitch_residual(d_meas, z_meas)
            self.assertTrue(res["ok"])
            self.assertTrue(res["identifiable"])
            self.assertAlmostEqual(res["delta_ry_deg"], true_delta_deg, delta=0.05)
            # 复原矩阵须与 r_true 高度重合
            r_rec = ccp.rotation_y(res["delta_ry_rad"]) @ r_nom
            self.assertLess(float(np.max(np.abs(r_rec - r_true))), 1e-3)

    def test_identifiability_guards(self):
        # 1) 距离跨度不足 (< 0.8 m) 必须告警且标记 identifiable=False
        d_narrow = np.linspace(2.4, 2.7, 200)
        z_narrow = np.full(200, -0.10) + 0.01 * (d_narrow - 2.5)
        res_n = ccp.estimate_pitch_residual(d_narrow, z_narrow)
        self.assertTrue(res_n["ok"])
        self.assertFalse(res_n["identifiable"])
        self.assertTrue(any("距离跨度" in w for w in res_n["warnings"]))

        # 2) 非平地（手持上下挥板 ±0.25 m）修正后残差仍 > 60 mm，必须告警
        d_hand = np.linspace(1.5, 4.0, 200)
        z_hand = 0.25 * np.sin(np.linspace(0, 12, 200))
        res_h = ccp.estimate_pitch_residual(d_hand, z_hand)
        self.assertTrue(res_h["ok"])
        self.assertFalse(res_h["identifiable"])
        self.assertTrue(any("60 mm" in w for w in res_h["warnings"]))

    def test_save_report_yaml_roundtrip(self):
        """验证 --save-report 自动建目录并写出可被 yaml.safe_load 解析的规范报告。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "samples.csv"
            report_path = Path(tmpdir) / "nested" / "pitch_report.yaml"
            delta_rad = math.radians(2.0)
            ds = np.linspace(1.5, 4.5, 120)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["has_target", "active_model", "out_x", "out_y", "out_z"]
                )
                writer.writeheader()
                for d_val in ds:
                    z_val = d_val * math.tan(delta_rad) - 0.10
                    writer.writerow(
                        {
                            "has_target": "1",
                            "active_model": "Vehicle11D",
                            "out_x": f"{d_val:.6f}",
                            "out_y": "0.0",
                            "out_z": f"{z_val:.6f}",
                        }
                    )

            rc = ccp.main(["--csv", str(csv_path), "--save-report", str(report_path)])
            self.assertEqual(rc, 0)
            self.assertTrue(report_path.is_file())

            with open(report_path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f)

            self.assertIsInstance(loaded, dict)
            self.assertEqual(loaded["tool"], "calibrate_camera_pitch")
            self.assertEqual(loaded["input_source"], str(csv_path))
            self.assertEqual(loaded["samples_used"], 120)
            self.assertEqual(loaded["samples_rejected"], 0)
            self.assertTrue(isinstance(loaded["timestamp_utc"], str) and loaded["timestamp_utc"].endswith("Z"))
            self.assertTrue(isinstance(loaded["git_rev"], str) and len(loaded["git_rev"]) > 0)
            self.assertAlmostEqual(loaded["result"]["delta_ry_deg"], 2.0, delta=0.05)
            self.assertTrue(loaded["result"]["identifiable"])
            self.assertLess(loaded["metrics"]["std_after_mm"], 1.0)

    def test_save_report_empty_path_rejected(self):
        """验证 --save-report 传入空字符串或纯空白路径时返回 1。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "samples.csv"
            ds = np.linspace(1.5, 4.5, 80)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["has_target", "active_model", "out_x", "out_y", "out_z"]
                )
                writer.writeheader()
                for d_val in ds:
                    writer.writerow(
                        {
                            "has_target": "1",
                            "active_model": "Vehicle11D",
                            "out_x": f"{d_val:.6f}",
                            "out_y": "0.0",
                            "out_z": "-0.10",
                        }
                    )

            for bad_path in ("", "   "):
                rc = ccp.main(["--csv", str(csv_path), "--save-report", bad_path])
                self.assertEqual(rc, 1)

    def test_save_report_non_finite_rejected(self):
        """验证 save_report_yaml 对嵌套 NaN/Inf 抛出 ValueError 且不落盘文件。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                out_path = Path(tmpdir) / "bad_report.yaml"
                payload = {
                    "tool": "calibrate_camera_pitch",
                    "metrics": {"se_deg": bad_val},
                    "result": {"vals": [1.0, bad_val]},
                }
                with self.assertRaises(ValueError):
                    ccp.save_report_yaml(str(out_path), payload)
                self.assertFalse(out_path.exists())

    def test_detect_git_rev_from_outside_cwd(self):
        """验证在仓库外工作目录调用 detect_git_rev() 仍能解析脚本所在仓库提交哈希。"""
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                os.chdir(tmpdir)
                rev = ccp.detect_git_rev()
            finally:
                os.chdir(orig_cwd)
        self.assertTrue(isinstance(rev, str) and len(rev) >= 4 and rev != "unknown")


if __name__ == "__main__":
    unittest.main()
