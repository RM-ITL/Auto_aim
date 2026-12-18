#!/usr/bin/env python3
"""汇总 replay_node diag_csv 的单板假切板指标。

适用于「只有一块装甲板」的录包（手持单板、单板遮挡复测）：理想情况下 Tracker
在 tracking 期间不应发生任何槽位切换，Planner 也不应把瞄准点切到假想邻板。

指标：
  frames       有目标输出的帧数
  lid_switch   tracking 期间 last_id 相邻帧变化次数（单板场景全部是误切）
  aim_switch   aim_plate_index 相邻帧变化次数（直接对应云台甩枪）
  aim!=lid     aim_plate_index != last_id 的帧数
  max|w|       Vehicle11D 输出角速度绝对值峰值 rad/s
  dup_t        重复时间戳行数（replay 旧图+新 IMU 错配的迹象）
"""
import csv
import sys


def summarize(path):
    rows = list(csv.DictReader(open(path)))
    frames = lid_sw = aim_sw = aim_ne = dup = 0
    max_w = 0.0
    prev_lid = prev_aim = prev_t = None
    for r in rows:
        t = r.get("t")
        if prev_t is not None and t == prev_t:
            dup += 1
        prev_t = t
        if r.get("has_target") != "1":
            prev_lid = prev_aim = None
            continue
        frames += 1
        lid = r.get("last_id")
        aim = r.get("aim_plate_index")
        state = r.get("state")
        if prev_lid is not None and lid != prev_lid and state == "tracking":
            lid_sw += 1
        if prev_aim is not None and aim != prev_aim and aim not in ("", "-1") and prev_aim not in ("", "-1"):
            aim_sw += 1
        if aim not in ("", "-1") and aim != lid:
            aim_ne += 1
        try:
            if r.get("active_model") in ("Vehicle11D", "0", "vehicle"):
                max_w = max(max_w, abs(float(r.get("omega_out") or 0.0)))
        except ValueError:
            pass
        prev_lid, prev_aim = lid, aim
    return frames, lid_sw, aim_sw, aim_ne, max_w, dup


def main():
    print(f"{'bag':40s} {'frames':>7s} {'lid_sw':>7s} {'aim_sw':>7s} {'aim!=lid':>8s} {'max|w|':>7s} {'dup_t':>6s}")
    for p in sys.argv[1:]:
        try:
            f, l, a, n, w, d = summarize(p)
        except Exception as e:  # noqa: BLE001
            print(f"{p}: {e}")
            continue
        name = p.rsplit("/", 1)[-1].removesuffix(".csv")
        print(f"{name:40s} {f:7d} {l:7d} {a:7d} {n:8d} {w:7.2f} {d:6d}")


if __name__ == "__main__":
    main()
