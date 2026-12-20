#!/usr/bin/env python3
"""汇总 replay_node diag_csv 的假切板与全链路回归指标。

默认输出 7 列简洁表（兼容单板假切板回归脚本）：
  frames       有目标输出的帧数
  lid_sw       tracking 期间 last_id 相邻帧变化次数
  aim_sw       aim_plate_index 相邻帧变化次数
  aim!=lid     aim_plate_index != last_id 的帧数
  max|w|       Vehicle11D 输出角速度绝对值峰值 rad/s
  dup_t        重复时间戳行数（replay 旧图+新 IMU 错配迹象）

传入 --full 输出跨提交完整体检表（检出率、Vehicle11D/SingleArmor/Outpost 占比、
按 switch_count 边沿去重的 geom_near_bound 与 SingleArmor->Vehicle11D 恢复次数、
Vehicle11D NIS 失败率均值、plan/shooter 控火占空比）。
"""
import argparse
import csv
import math
import sys


def summarize_metrics(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    total_rows = len(rows)
    frames = lid_sw = aim_sw = aim_ne = dup = 0
    veh_frames = sa_frames = outpost_frames = 0
    geom_nb_edges = rec_veh_edges = 0
    plan_fire_frames = shooter_fire_frames = 0
    veh_nis_sum = 0.0
    veh_nis_cnt = 0
    max_w = 0.0

    prev_lid = prev_aim = prev_t = None
    prev_model = None
    prev_sw_cnt = None

    for r in rows:
        t = r.get("t")
        if prev_t is not None and t == prev_t:
            dup += 1
        prev_t = t

        if r.get("has_target") != "1":
            prev_lid = prev_aim = prev_model = None
            prev_sw_cnt = None
            continue

        frames += 1
        model = (r.get("active_model") or "").strip()
        is_veh = model in ("Vehicle11D", "0", "vehicle")
        is_sa = model in ("SingleArmor", "1", "armor")
        is_outpost = model in ("Outpost", "")

        if is_veh:
            veh_frames += 1
        elif is_sa:
            sa_frames += 1
        elif is_outpost:
            outpost_frames += 1

        if r.get("plan_fire") == "1":
            plan_fire_frames += 1
        if r.get("shooter_fire") == "1":
            shooter_fire_frames += 1

        # 精确边沿计数：仅当 switch_count 较上一帧递增时计 1 次，避免粘滞 last_switch_reason 重复放大
        sw_cnt = None
        try:
            raw_sw = r.get("switch_count")
            if raw_sw not in (None, ""):
                sw_cnt = int(raw_sw)
        except ValueError:
            sw_cnt = None
        reason = (r.get("switch_reason") or "").strip()
        if sw_cnt is not None and prev_sw_cnt is not None and sw_cnt > prev_sw_cnt:
            if reason == "geom_near_bound":
                geom_nb_edges += 1
            if prev_model == "SingleArmor" and is_veh:
                rec_veh_edges += 1
        elif prev_model == "SingleArmor" and is_veh and (sw_cnt is None or prev_sw_cnt is None):
            rec_veh_edges += 1

        lid = r.get("last_id")
        aim = r.get("aim_plate_index")
        state = r.get("state")
        if (
            not is_outpost
            and lid not in (None, "", "-1")
            and prev_lid not in (None, "", "-1")
            and lid != prev_lid
            and state == "tracking"
        ):
            lid_sw += 1
        if prev_aim is not None and aim != prev_aim and aim not in ("", "-1") and prev_aim not in ("", "-1"):
            aim_sw += 1
        if aim not in ("", "-1") and aim != lid and not is_outpost:
            aim_ne += 1

        if is_veh:
            try:
                w_val = abs(float(r.get("omega_out") or 0.0))
                if math.isfinite(w_val):
                    max_w = max(max_w, w_val)
            except ValueError:
                pass
            try:
                raw_nis = r.get("vehicle_nis_rate")
                if raw_nis in (None, ""):
                    raw_nis = r.get("veh_nis_fail")
                if raw_nis not in (None, ""):
                    nis_val = float(raw_nis)
                    if math.isfinite(nis_val):
                        veh_nis_sum += nis_val
                        veh_nis_cnt += 1
            except ValueError:
                pass

        prev_lid = None if is_outpost else lid
        prev_aim = aim
        prev_model = "Vehicle11D" if is_veh else ("SingleArmor" if is_sa else ("Outpost" if is_outpost else model))
        prev_sw_cnt = sw_cnt

    return {
        "total_rows": total_rows,
        "frames": frames,
        "det_pct": (100.0 * frames / total_rows) if total_rows > 0 else 0.0,
        "lid_sw": lid_sw,
        "aim_sw": aim_sw,
        "aim_ne": aim_ne,
        "max_w": max_w,
        "dup": dup,
        "veh_pct": (100.0 * veh_frames / frames) if frames > 0 else 0.0,
        "sa_pct": (100.0 * sa_frames / frames) if frames > 0 else 0.0,
        "outpost_frames": outpost_frames,
        "geom_nb": geom_nb_edges,
        "rec_veh": rec_veh_edges,
        "veh_nis_cnt": veh_nis_cnt,
        "veh_nis_mean": (veh_nis_sum / veh_nis_cnt) if veh_nis_cnt > 0 else 0.0,
        "plan_fire_pct": (100.0 * plan_fire_frames / frames) if frames > 0 else 0.0,
        "shooter_fire_pct": (100.0 * shooter_fire_frames / frames) if frames > 0 else 0.0,
    }


def summarize(path):
    m = summarize_metrics(path)
    return m["frames"], m["lid_sw"], m["aim_sw"], m["aim_ne"], m["max_w"], m["dup"]


def _print_legend(full: bool) -> None:
    print("【列含义与健康判据】")
    if full:
        print("  · rows / det%   : 回放总图像帧数 / 输出有效目标帧占比（检出率，受视野内是否有靶影响）。")
        print("  · veh% / outp   : Vehicle11D 整车模型占比(%) / Outpost 前哨站模型帧数（普通车辆包 outp 应为 0）。")
        print("  · g_nb / recV   : 按 switch_count 边沿去重的 geom_near_bound 降级次数 / SingleArmor->Vehicle11D 恢复次数。")
        print("  · nis           : Vehicle11D 期间 NIS 超限率均值（越低越贴合，通常 < 0.25 较健康）。")
        print("  · pF% / sF%     : Planner 建议开火占比 / Shooter 最终准火占比（均以有效目标帧为分母）。")
        print("  · lid_sw / aim!=l: 跟踪期 last_id 切板次数 / 选板索引 aim_plate_index != last_id 帧数（单板包应为 0）。")
        print("  · max|w| / dup  : Vehicle11D 输出角速度绝对值峰值 (rad/s) / 重复时间戳行数（直读回放应恒为 0）。")
    else:
        print("  · frames   : 输出有效目标的总帧数。")
        print("  · lid_sw   : tracking 期间 last_id 相邻帧切换次数（单板无陀螺目标应接近 0，防假切板）。")
        print("  · aim_sw   : 选板索引 aim_plate_index 相邻帧切换次数。")
        print("  · aim!=lid : aim_plate_index != last_id 的帧数（常规非选前板单板目标应为 0）。")
        print("  · max|w|   : Vehicle11D 输出角速度绝对值峰值 (rad/s)。")
        print("  · dup_t    : 重复时间戳行数（>0 说明 DDS 回放旧图+新 IMU 错配，请改用 bag_path 直读零丢帧模式）。")


def main(argv=None):
    ap = argparse.ArgumentParser(description="汇总 replay_node diag_csv 回归指标")
    ap.add_argument("--full", action="store_true", help="输出包含检出率/模型占比/geom_nb/NIS/控火的完整回归表")
    ap.add_argument("--no-legend", action="store_true", help="仅输出数据表，隐藏末尾列含义说明")
    ap.add_argument("csv_files", nargs="+", help="一个或多个 replay_node diag_csv 文件")
    args = ap.parse_args(argv)

    failed = 0
    width = 112 if args.full else 88
    sep = "=" * width
    sub_sep = "-" * width
    mode_title = "全链路完整回归汇总 (--full)" if args.full else "假切板与基础跟踪回归汇总"
    print(f"\n{sep}")
    print(f"  ITL_AutoAim 离线回放指标汇总 — {mode_title}")
    print(sep)
    if args.full:
        print(
            f"{'bag':32s} {'rows':>5s} {'det%':>5s} {'veh%':>5s} {'outp':>4s} "
            f"{'g_nb':>4s} {'recV':>4s} {'nis':>5s} {'pF%':>5s} {'sF%':>5s} "
            f"{'lid_sw':>6s} {'aim!=l':>6s} {'max|w|':>6s} {'dup':>3s}"
        )
    else:
        print(f"{'bag':40s} {'frames':>7s} {'lid_sw':>7s} {'aim_sw':>7s} {'aim!=lid':>8s} {'max|w|':>7s} {'dup_t':>6s}")
    print(sub_sep)

    ok_metrics = []
    for p in args.csv_files:
        try:
            m = summarize_metrics(p)
        except Exception as e:  # noqa: BLE001
            print(f"{p}: {e}", file=sys.stderr)
            failed += 1
            continue
        ok_metrics.append(m)
        name = p.rsplit("/", 1)[-1].removesuffix(".csv")
        if len(name) > (32 if args.full else 40):
            name = name[: (29 if args.full else 37)] + "..."
        if args.full:
            print(
                f"{name:32s} {m['total_rows']:5d} {m['det_pct']:5.1f} {m['veh_pct']:5.1f} "
                f"{m['outpost_frames']:4d} {m['geom_nb']:4d} {m['rec_veh']:4d} {m['veh_nis_mean']:5.2f} "
                f"{m['plan_fire_pct']:5.1f} {m['shooter_fire_pct']:5.1f} "
                f"{m['lid_sw']:6d} {m['aim_ne']:6d} {m['max_w']:6.2f} {m['dup']:3d}"
            )
        else:
            print(
                f"{name:40s} {m['frames']:7d} {m['lid_sw']:7d} {m['aim_sw']:7d} "
                f"{m['aim_ne']:8d} {m['max_w']:7.2f} {m['dup']:6d}"
            )

    if len(ok_metrics) >= 2:
        print(sub_sep)
        tot_rows = sum(x["total_rows"] for x in ok_metrics)
        tot_frames = sum(x["frames"] for x in ok_metrics)
        tot_lid = sum(x["lid_sw"] for x in ok_metrics)
        tot_aim_sw = sum(x["aim_sw"] for x in ok_metrics)
        tot_aim_ne = sum(x["aim_ne"] for x in ok_metrics)
        max_w_all = max(x["max_w"] for x in ok_metrics)
        tot_dup = sum(x["dup"] for x in ok_metrics)
        if args.full:
            det_all = (100.0 * tot_frames / tot_rows) if tot_rows > 0 else 0.0
            veh_avg = sum(x["veh_pct"] * x["frames"] for x in ok_metrics) / max(tot_frames, 1)
            tot_outp = sum(x["outpost_frames"] for x in ok_metrics)
            tot_gnb = sum(x["geom_nb"] for x in ok_metrics)
            tot_recv = sum(x["rec_veh"] for x in ok_metrics)
            nis_cnt_sum = sum(x["veh_nis_cnt"] for x in ok_metrics)
            nis_avg = (
                sum(x["veh_nis_mean"] * x["veh_nis_cnt"] for x in ok_metrics) / nis_cnt_sum
                if nis_cnt_sum > 0 else 0.0
            )
            pf_all = sum(x["plan_fire_pct"] * x["frames"] for x in ok_metrics) / max(tot_frames, 1)
            sf_all = sum(x["shooter_fire_pct"] * x["frames"] for x in ok_metrics) / max(tot_frames, 1)
            print(
                f"{'TOTAL / WEIGHTED AVG':32s} {tot_rows:5d} {det_all:5.1f} {veh_avg:5.1f} "
                f"{tot_outp:4d} {tot_gnb:4d} {tot_recv:4d} {nis_avg:5.2f} "
                f"{pf_all:5.1f} {sf_all:5.1f} "
                f"{tot_lid:6d} {tot_aim_ne:6d} {max_w_all:6.2f} {tot_dup:3d}"
            )
        else:
            print(
                f"{'TOTAL / MAX':40s} {tot_frames:7d} {tot_lid:7d} {tot_aim_sw:7d} "
                f"{tot_aim_ne:8d} {max_w_all:7.2f} {tot_dup:6d}"
            )

    if not args.no_legend:
        print(sub_sep)
        _print_legend(args.full)
    print(sep)
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
