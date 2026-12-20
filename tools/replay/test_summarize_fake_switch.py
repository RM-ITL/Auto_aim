#!/usr/bin/env python3
"""summarize_fake_switch.py 单元测试（重点锁死边沿计数与 Outpost/缺失文件边界）。"""
import csv
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_fake_switch as sfs


HEADER = [
    "t", "state", "has_target", "active_model", "last_id", "switch_count", "switch_reason",
    "vehicle_nis_rate", "omega_out", "plan_fire", "shooter_fire", "aim_plate_index",
]


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        for r in rows:
            w.writerow(r)


class TestSummarizeFakeSwitch(unittest.TestCase):
    def test_geom_near_bound_edge_not_overcounted_and_outpost_tracked(self):
        rows = [
            # 1 帧无目标
            {"t": "0.00", "state": "lost", "has_target": "0"},
            # Vehicle11D 稳态 2 帧
            {"t": "0.01", "state": "tracking", "has_target": "1", "active_model": "Vehicle11D",
             "last_id": "0", "switch_count": "0", "switch_reason": "", "vehicle_nis_rate": "0.10",
             "omega_out": "-5.2", "plan_fire": "1", "shooter_fire": "1", "aim_plate_index": "0"},
            {"t": "0.02", "state": "tracking", "has_target": "1", "active_model": "Vehicle11D",
             "last_id": "0", "switch_count": "0", "switch_reason": "", "vehicle_nis_rate": "0.20",
             "omega_out": "-6.4", "plan_fire": "1", "shooter_fire": "0", "aim_plate_index": "1"},
            # 降级 geom_near_bound：连续 3 帧都粘滞打印 geom_near_bound，但 switch_count 仅从 0->1 增一次
            {"t": "0.03", "state": "tracking", "has_target": "1", "active_model": "SingleArmor",
             "last_id": "0", "switch_count": "1", "switch_reason": "geom_near_bound", "vehicle_nis_rate": "0.0",
             "omega_out": "0.0", "plan_fire": "0", "shooter_fire": "0", "aim_plate_index": "0"},
            {"t": "0.04", "state": "tracking", "has_target": "1", "active_model": "SingleArmor",
             "last_id": "0", "switch_count": "1", "switch_reason": "geom_near_bound", "vehicle_nis_rate": "0.0",
             "omega_out": "0.0", "plan_fire": "0", "shooter_fire": "0", "aim_plate_index": "0"},
            {"t": "0.05", "state": "tracking", "has_target": "1", "active_model": "SingleArmor",
             "last_id": "0", "switch_count": "1", "switch_reason": "geom_near_bound", "vehicle_nis_rate": "0.0",
             "omega_out": "0.0", "plan_fire": "0", "shooter_fire": "0", "aim_plate_index": "0"},
            # 恢复 Vehicle11D（rec_veh 边沿 +1）
            {"t": "0.06", "state": "tracking", "has_target": "1", "active_model": "Vehicle11D",
             "last_id": "1", "switch_count": "2", "switch_reason": "both_seen", "vehicle_nis_rate": "0.30",
             "omega_out": "-4.0", "plan_fire": "1", "shooter_fire": "1", "aim_plate_index": "1"},
            # Outpost 帧（含新标记 "Outpost" 与旧空串 ""）
            {"t": "0.07", "state": "tracking", "has_target": "1", "active_model": "Outpost",
             "last_id": "", "switch_count": "", "switch_reason": "", "vehicle_nis_rate": "",
             "omega_out": "", "plan_fire": "0", "shooter_fire": "0", "aim_plate_index": "0"},
            {"t": "0.08", "state": "tracking", "has_target": "1", "active_model": "",
             "last_id": "", "switch_count": "", "switch_reason": "", "vehicle_nis_rate": "",
             "omega_out": "", "plan_fire": "0", "shooter_fire": "0", "aim_plate_index": "0"},
        ]
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "sample.csv")
            _write_csv(p, rows)
            m = sfs.summarize_metrics(p)
            self.assertEqual(m["total_rows"], 9)
            self.assertEqual(m["frames"], 8)
            self.assertEqual(m["geom_nb"], 1)       # 粘滞 3 帧只能计 1 次！
            self.assertEqual(m["rec_veh"], 1)
            self.assertEqual(m["outpost_frames"], 2)
            self.assertAlmostEqual(m["max_w"], 6.4, places=3)
            self.assertAlmostEqual(m["veh_nis_mean"], 0.20, places=3)
            self.assertEqual(m["veh_nis_cnt"], 3)
            self.assertEqual(m["lid_sw"], 1)        # Outpost 空 last_id 不得虚增车辆 lid_sw
            self.assertEqual(m["aim_ne"], 1)        # Outpost 帧 aim_plate_index=0 != "" 不计为车辆 aim!=lid
            self.assertEqual(sfs.main(["--full", p]), 0)

    def test_nan_inf_filtered_and_slice_start_no_false_edge(self):
        # 切片 CSV 首帧已带粘滞 switch_count=3 + 含 NaN/Inf，不得虚增边沿或毒化均值
        rows_a = [
            {"t": "1.00", "state": "tracking", "has_target": "1", "active_model": "SingleArmor",
             "last_id": "0", "switch_count": "3", "switch_reason": "geom_near_bound", "vehicle_nis_rate": "",
             "omega_out": "0.0", "plan_fire": "0", "shooter_fire": "0", "aim_plate_index": "0"},
            {"t": "1.01", "state": "tracking", "has_target": "1", "active_model": "Vehicle11D",
             "last_id": "0", "switch_count": "4", "switch_reason": "both_seen", "vehicle_nis_rate": "nan",
             "omega_out": "inf", "plan_fire": "1", "shooter_fire": "1", "aim_plate_index": "0"},
            {"t": "1.02", "state": "tracking", "has_target": "1", "active_model": "Vehicle11D",
             "last_id": "0", "switch_count": "4", "switch_reason": "both_seen", "vehicle_nis_rate": "0.40",
             "omega_out": "-3.5", "plan_fire": "1", "shooter_fire": "1", "aim_plate_index": "0"},
        ]
        # 另一份缺 NIS 列的旧格式 CSV：多包汇总按实际 veh_nis_cnt 加权，不被 0.0 稀释
        rows_b = [
            {"t": "2.00", "state": "tracking", "has_target": "1", "active_model": "Vehicle11D",
             "last_id": "0", "switch_count": "0", "switch_reason": "", "vehicle_nis_rate": "",
             "omega_out": "2.0", "plan_fire": "0", "shooter_fire": "0", "aim_plate_index": "0"},
        ]
        with tempfile.TemporaryDirectory() as td:
            pa = os.path.join(td, "a.csv")
            pb = os.path.join(td, "b.csv")
            _write_csv(pa, rows_a)
            _write_csv(pb, rows_b)
            ma = sfs.summarize_metrics(pa)
            self.assertEqual(ma["geom_nb"], 0)
            self.assertEqual(ma["rec_veh"], 1)
            self.assertAlmostEqual(ma["max_w"], 3.5, places=3)
            self.assertEqual(ma["veh_nis_cnt"], 1)
            self.assertAlmostEqual(ma["veh_nis_mean"], 0.40, places=3)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = sfs.main(["--full", "--no-legend", pa, pb])
            self.assertEqual(rc, 0)
            self.assertIn(" 0.40 ", buf.getvalue())

    def test_missing_file_returns_nonzero(self):
        self.assertEqual(sfs.main(["/tmp/definitely_nonexistent_replay_xyz.csv"]), 1)


if __name__ == "__main__":
    unittest.main()
