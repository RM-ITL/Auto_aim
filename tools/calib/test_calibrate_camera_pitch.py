#!/usr/bin/env python3
"""calibrate_camera_pitch.py 单元测试（验证三维旋转正负号、抗离群鲁棒性与可辨识性护栏）。"""
import math
import os
import sys
import unittest
import numpy as np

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


if __name__ == "__main__":
    unittest.main()
