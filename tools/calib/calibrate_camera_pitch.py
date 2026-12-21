#!/usr/bin/env python3
"""利用平地目标在不同水平距离下的世界系 z 方差最小化，反推相机安装 Pitch 外参残差（P2-9）。

坐标系约定（严格对齐 ITL_AutoAim CoordConverter）：
  云台/世界系为右手系 X 前、Y 左、Z 上。
  绕 +Y 轴右手旋转矩阵：
      Ry(delta) = [[ cos(d), 0, sin(d)],
                   [      0, 1,      0],
                   [-sin(d), 0, cos(d)]]
  - delta_ry > 0：光轴向下压（+X 转向 -Z）
  - delta_ry < 0：光轴向上抬（+X 转向 +Z）
  应用修正后：R_camera_to_gimbal_new = Ry(delta_ry) @ R_camera_to_gimbal_old

前置物理条件（缺一不可）：
  1. 目标必须真实位于同一水平面上（例如地面移动/小陀螺靶车，严禁拿人手上下挥板包）；
  2. 目标须覆盖足够的水平距离跨度（建议 P95-P5 >= 0.8 m），否则斜率不可观；
  3. 本脚本估计的是相机相对云台安装的 Pitch 外参残差（R_camera_to_gimbal），
     绝不可直接等同于 Planner.pitch_offset（后者还包含枪管下垂/机械零偏）。

用法示例：
  python3 tools/calib/calibrate_camera_pitch.py --bag bags/std3_exp/engage_xxx --yaml src/config/standard3.yaml
  python3 tools/calib/calibrate_camera_pitch.py --csv /tmp/replay/engage_xxx.csv
"""
import argparse
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import numpy as np


def rotation_y(delta_rad: float) -> np.ndarray:
    c = math.cos(delta_rad)
    s = math.sin(delta_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def estimate_pitch_residual(
    d: np.ndarray,
    z: np.ndarray,
    max_angle_deg: float = 15.0,
    huber_k: float = 1.5,
    n_irls: int = 8,
) -> dict:
    """对平地目标 (d_i, z_i) 执行加权稳健正交最小二乘（IRLS-TLS），求最小化 z_corr 方差的 delta_ry。

    数学模型：z_corr(delta) = -d * sin(delta) + z * cos(delta)
    对加权中心化坐标 (dc, zc)，精确极小值满足 2*delta = atan2(2*S_dz, S_dd - S_zz)。
    """
    d = np.asarray(d, dtype=float)
    z = np.asarray(z, dtype=float)
    ok = np.isfinite(d) & np.isfinite(z) & (d > 0.2) & (d < 30.0)
    d = d[ok]
    z = z[ok]
    n = int(len(d))
    if n < 10:
        return {"ok": False, "n": n, "warnings": [f"有效样本过少 (n={n} < 10)，无法估计"]}

    w = np.ones(n, dtype=float)
    delta = 0.0
    max_rad = math.radians(max_angle_deg)

    for _ in range(max(1, n_irls)):
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12:
            break
        d_mean = float(np.sum(w * d) / w_sum)
        z_mean = float(np.sum(w * z) / w_sum)
        dc = d - d_mean
        zc = z - z_mean
        s_dd = float(np.sum(w * dc * dc))
        s_zz = float(np.sum(w * zc * zc))
        s_dz = float(np.sum(w * dc * zc))
        if s_dd <= 1e-12:
            break
        delta = 0.5 * math.atan2(2.0 * s_dz, s_dd - s_zz)
        delta = max(-max_rad, min(max_rad, delta))

        z_corr = -d * math.sin(delta) + z * math.cos(delta)
        zc_mean = float(np.sum(w * z_corr) / w_sum)
        resid = z_corr - zc_mean
        mad = float(np.median(np.abs(resid - np.median(resid))))
        scale = max(1.4826 * mad, 1e-4)
        abs_u = np.abs(resid) / (huber_k * scale)
        w = np.where(abs_u <= 1.0, 1.0, 1.0 / np.maximum(abs_u, 1e-9))

    z_corr = -d * math.sin(delta) + z * math.cos(delta)
    std_before_m = float(np.std(z))
    std_after_m = float(np.std(z_corr))
    # 稳健尺度（MAD*1.4826）避免少量离群野点虚抬残差或误报非平面
    mad_after_m = 1.4826 * float(np.median(np.abs(z_corr - np.median(z_corr))))
    w_norm = w / max(float(np.sum(w)), 1e-12)
    z_corr_wmean = float(np.sum(w_norm * z_corr))
    var_after_w = float(np.sum(w_norm * (z_corr - z_corr_wmean) ** 2))
    var_before = std_before_m ** 2
    var_after = std_after_m ** 2
    r2 = float(1.0 - var_after / var_before) if var_before > 1e-12 else 0.0

    d_p5, d_p95 = float(np.percentile(d, 5)), float(np.percentile(d, 95))
    d_span = d_p95 - d_p5
    d_wmean = float(np.sum(w_norm * d))
    s_dd_w = float(np.sum(w * (d - d_wmean) ** 2))
    se_rad = math.sqrt(var_after_w / max(s_dd_w, 1e-12)) if n > 2 else float("inf")

    warnings = []
    if n < 50:
        warnings.append(f"有效样本偏少 (n={n} < 50)，统计置信度有限")
    if d_span < 0.8:
        warnings.append(
            f"水平距离跨度过小 (P95-P5={d_span:.2f} m < 0.80 m)，Pitch 外参斜率不可观，请勿直接采纳"
        )
    if mad_after_m * 1000.0 > 60.0:
        warnings.append(
            f"修正后 z 稳健离散度仍高达 {mad_after_m * 1000.0:.1f} mm (> 60 mm)，目标可能不在同一水平面（如手持上下挥板）"
        )
    if abs(math.degrees(delta)) >= max_angle_deg - 0.05:
        warnings.append(f"估计值已触及安全上限 ±{max_angle_deg:.1f}°，请检查数据是否包含非平地目标或坐标异常")

    return {
        "ok": True,
        "identifiable": len(warnings) == 0,
        "n": n,
        "d_min_m": float(np.min(d)),
        "d_max_m": float(np.max(d)),
        "d_span_p5_p95_m": d_span,
        "delta_ry_rad": delta,
        "delta_ry_deg": math.degrees(delta),
        "se_deg": math.degrees(se_rad),
        "z_mean_before_m": float(np.mean(z)),
        "z_mean_after_m": float(np.mean(z_corr)),
        "std_before_mm": std_before_m * 1000.0,
        "std_after_mm": std_after_m * 1000.0,
        "mad_after_mm": mad_after_m * 1000.0,
        "var_reduction_r2": r2,
        "warnings": warnings,
    }


def load_from_csv(csv_path: str):
    ds, zs = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("has_target") != "1":
                continue
            model = (r.get("active_model") or "").strip()
            if model in ("Outpost", ""):
                continue
            try:
                x = float(r["out_x"])
                y = float(r["out_y"])
                z = float(r["out_z"])
            except (KeyError, ValueError, TypeError):
                continue
            d = math.hypot(x, y)
            if math.isfinite(d) and math.isfinite(z):
                ds.append(d)
                zs.append(z)
    return np.asarray(ds, dtype=float), np.asarray(zs, dtype=float)


def load_from_bag(bag_path: str, topic: str = "/target", include_outpost: bool = False):
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    db_files = []
    if os.path.isdir(bag_path):
        db_files = sorted(
            os.path.join(bag_path, f) for f in os.listdir(bag_path) if f.endswith(".db3")
        )
    elif os.path.isfile(bag_path) and bag_path.endswith(".db3"):
        db_files = [bag_path]
    else:
        raise FileNotFoundError(f"找不到 rosbag2 目录或 .db3 文件: {bag_path}")
    if not db_files:
        raise FileNotFoundError(f"目录下未找到 .db3 文件: {bag_path}")

    ds, zs = [], []
    meta_notes = []
    warned_no_id = False
    norm_topic = "/" + topic.lstrip("/")
    topic_candidates = (norm_topic, norm_topic.lstrip("/"))
    for db in db_files:
        db_uri = f"{Path(db).resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(db_uri, uri=True)
        try:
            cur = conn.cursor()
            row = cur.execute(
                "SELECT id, type, serialization_format, name FROM topics WHERE name IN (?, ?)",
                topic_candidates,
            ).fetchone()
            if row is None:
                continue
            tid, ttype, sfmt, matched_name = row
            if sfmt not in ("cdr", ""):
                raise RuntimeError(f"不支持的序列化格式: {sfmt}")
            msg_cls = get_message(ttype)
            for (blob,) in cur.execute(
                "SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp", (tid,)
            ):
                msg = deserialize_message(blob, msg_cls)
                if hasattr(msg, "tracking") and not getattr(msg, "tracking", False):
                    continue
                if not hasattr(msg, "id"):
                    if not include_outpost and not warned_no_id:
                        meta_notes.append(
                            f"话题 {matched_name} ({ttype}) 不含目标 id 字段，无法自动排除前哨站；"
                            "请确认录包仅含平地车辆目标，或改用 replay_node --csv 输入"
                        )
                        warned_no_id = True
                elif not include_outpost and str(getattr(msg, "id", "")).lower() == "outpost":
                    continue
                if hasattr(msg, "position"):
                    x = float(msg.position.x)
                    y = float(msg.position.y)
                    z = float(msg.position.z)
                elif all(hasattr(msg, k) for k in ("x", "y", "z")):
                    # ITL_AutoAim autoaim_msgs/msg/Target 扁平字段: x, y, z, vx, vy, vz
                    x = float(msg.x)
                    y = float(msg.y)
                    z = float(msg.z)
                else:
                    raise ValueError(
                        f"话题 {matched_name} ({ttype}) 既不含 position 也不含 x/y/z 字段，无法用于平地 z 标定"
                    )
                d = math.hypot(x, y)
                if math.isfinite(d) and math.isfinite(z) and d > 0.2:
                    ds.append(d)
                    zs.append(z)
        finally:
            conn.close()
    return np.asarray(ds, dtype=float), np.asarray(zs, dtype=float), meta_notes


def detect_git_rev() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out if out else "unknown"
    except Exception:
        return "unknown"


def _validate_finite_floats(obj, path: str = "report") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _validate_finite_floats(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _validate_finite_floats(v, f"{path}[{idx}]")
    elif isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"标定报告包含非有限浮点数值: {path}={obj}")


def save_report_yaml(report_path: str, payload: dict) -> None:
    import yaml

    if not report_path or not report_path.strip():
        raise ValueError("标定报告输出路径不能为空")
    _validate_finite_floats(payload)

    path = Path(report_path)
    if path.parent and str(path.parent) != ".":
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)


def load_r_c2g_from_yaml(yaml_path: str) -> np.ndarray:
    import yaml

    with open(yaml_path, "r", encoding="utf-8") as f:
        root = yaml.safe_load(f)
    data = root["Solver"]["coord_converter"]["rotation_matrix_camera_to_gimbal"]["data"]
    if len(data) != 9:
        raise ValueError(f"rotation_matrix_camera_to_gimbal.data 长度必须为 9，实际 {len(data)}")
    return np.asarray(data, dtype=float).reshape(3, 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description="平地目标 z 方差最小化反推相机安装 Pitch 外参残差")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--bag", help="rosbag2 目录或单个 .db3 文件（读取 /target）")
    src.add_argument("--csv", help="replay_node 输出的 diag_csv 文件（读取 out_x/out_y/out_z）")
    ap.add_argument("--topic", default="/target", help="bag 模式下目标话题名，默认 /target")
    ap.add_argument("--include-outpost", action="store_true", help="是否包含 outpost 样本（默认排除）")
    ap.add_argument("--yaml", help="可选：传入当前车型配置文件，自动计算修正后的 R_camera_to_gimbal")
    ap.add_argument("--force", action="store_true", help="即使未通过可辨识性体检，也强制打印候选 R_camera_to_gimbal")
    ap.add_argument("--save-report", help="可选：将标定证据报告写入指定 YAML 文件")
    args = ap.parse_args(argv)

    meta_notes = []
    try:
        if args.bag:
            d, z, meta_notes = load_from_bag(
                args.bag, topic=args.topic, include_outpost=args.include_outpost
            )
            src_label = args.bag
        else:
            d, z = load_from_csv(args.csv)
            src_label = args.csv
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    res = estimate_pitch_residual(d, z)
    sep = "=" * 92
    sub_sep = "-" * 92
    print(f"\n{sep}")
    print("  ITL_AutoAim 相机 Pitch 外参残差反推报告（平地 z 最小方差 IRLS-TLS）")
    print(sep)
    print(f"[CALIB-PITCH] 数据源: {src_label}")
    for note in meta_notes:
        print(f"  [WARN] {note}")
    if not res.get("ok"):
        for w in res.get("warnings", []):
            print(f"  [ERROR] {w}")
        print(sep)
        return 1

    direction = (
        "光轴略向下压 (Ry > 0，+X 转向 -Z)" if res["delta_ry_deg"] > 0.0
        else "光轴略向上抬 (Ry < 0，+X 转向 +Z)"
    )
    print(sub_sep)
    print("【1. 样本与估计结果】")
    print(
        f"  有效样本量       : n = {res['n']} | 水平距离范围 [{res['d_min_m']:.2f}, {res['d_max_m']:.2f}] m "
        f"(P95 - P5 = {res['d_span_p5_p95_m']:.2f} m)"
    )
    print(f"  建议外参 Pitch 修正: delta_ry = {res['delta_ry_deg']:+.3f}° ± {res['se_deg']:.3f}°（物理方向：{direction}）")
    print(
        f"  平地 z 稳定性改善 : std {res['std_before_mm']:.1f} mm -> {res['std_after_mm']:.1f} mm "
        f"(稳健 MAD = {res['mad_after_mm']:.1f} mm | 方差解释率 R² = {res['var_reduction_r2']:.3f} | 修正后均值 z = {res['z_mean_after_m']:+.3f} m)"
    )

    print(sub_sep)
    print("【2. 可辨识性逐项体检】（全项 [PASS] 才建议采纳）")
    g_n = res["n"] >= 50
    g_span = res["d_span_p5_p95_m"] >= 0.80
    g_mad = res["mad_after_mm"] <= 60.0
    g_bound = abs(res["delta_ry_deg"]) < 14.95
    print(f"  [{'PASS' if g_n else 'FAIL'}] 样本数量       : n = {res['n']}（门槛 >= 50）")
    print(f"  [{'PASS' if g_span else 'FAIL'}] 水平距离跨度   : P95-P5 = {res['d_span_p5_p95_m']:.2f} m（门槛 >= 0.80 m；过窄斜率不可观）")
    print(f"  [{'PASS' if g_mad else 'FAIL'}] 平地残差 MAD   : {res['mad_after_mm']:.1f} mm（门槛 <= 60.0 mm；过大说明非平地或上下挥板）")
    print(f"  [{'PASS' if g_bound else 'FAIL'}] 修正角安全上限 : |delta_ry| = {abs(res['delta_ry_deg']):.2f}°（门槛 < 15.0°）")
    for w in res["warnings"]:
        print(f"  [WARN] {w}")
    if res["identifiable"]:
        print("  [OK] 全部可辨识性体检通过，估计值具备工程参考价值")

    print(sub_sep)
    print("【3. 候选外参矩阵与操作说明】")
    candidate_r_flat = None
    if args.yaml:
        if res["identifiable"] or args.force:
            try:
                r_old = load_r_c2g_from_yaml(args.yaml)
            except Exception as exc:
                print(f"[ERROR] 读取 YAML 失败 ({args.yaml}): {exc}", file=sys.stderr)
                return 1
            r_new = rotation_y(res["delta_ry_rad"]) @ r_old
            candidate_r_flat = [float(v) for v in r_new.reshape(-1)]
            flat = ", ".join(f"{v:.8f}" for v in candidate_r_flat)
            tag = "（注意：已通过 --force 强制输出，请务必复核上方 [WARN]！）" if not res["identifiable"] else ""
            print(f"  候选 Solver.coord_converter.rotation_matrix_camera_to_gimbal.data{tag}:")
            print(f"    [{flat}]")
        else:
            print("  [SKIP] 未通过可辨识性体检，已隐藏候选旋转矩阵防误贴（如需强制查看请加 --force）")
    else:
        print("  提示：追加 --yaml src/config/<车型>.yaml 可自动左乘输出候选 rotation_matrix_camera_to_gimbal.data")

    print("")
    print("  [NOTE] 使用前必读：")
    print("    1) 模型前提：目标须在同一水平面且小俯仰/小横滚（忽略 t_camera_to_gimbal 与大云台 Pitch 的二阶偏移）。")
    print("    2) 修正公式：R_c2g_new = Ry(delta_ry) @ R_c2g_old（改的是相机相对云台的外参，不是 Planner.pitch_offset）。")
    print("    3) 验收闭环：写入 YAML 前须先用远近静靶或 5 姿态法复核；改完外参后再实弹标定 Planner.pitch_offset。")
    print(sep)

    if args.save_report is not None:
        if not args.save_report.strip():
            print("[ERROR] --save-report 输出路径不能为空", file=sys.stderr)
            return 1
        total_raw = int(len(d))
        samples_used = int(res["n"])
        report_doc = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tool": "calibrate_camera_pitch",
            "git_rev": detect_git_rev(),
            "input_source": src_label,
            "samples_used": samples_used,
            "samples_rejected": max(0, total_raw - samples_used),
            "metrics": {
                "d_min_m": float(res["d_min_m"]),
                "d_max_m": float(res["d_max_m"]),
                "d_span_p5_p95_m": float(res["d_span_p5_p95_m"]),
                "std_before_mm": float(res["std_before_mm"]),
                "std_after_mm": float(res["std_after_mm"]),
                "mad_after_mm": float(res["mad_after_mm"]),
                "var_reduction_r2": float(res["var_reduction_r2"]),
                "se_deg": float(res["se_deg"]),
            },
            "result": {
                "identifiable": bool(res["identifiable"]),
                "delta_ry_deg": float(res["delta_ry_deg"]),
                "delta_ry_rad": float(res["delta_ry_rad"]),
                "z_mean_before_m": float(res["z_mean_before_m"]),
                "z_mean_after_m": float(res["z_mean_after_m"]),
                "warnings": list(res["warnings"]),
            },
        }
        if candidate_r_flat is not None:
            report_doc["result"]["candidate_r_camera_to_gimbal"] = candidate_r_flat
        try:
            save_report_yaml(args.save_report, report_doc)
            print(f"[CALIB-PITCH] 已落盘标定证据报告: {args.save_report}")
        except Exception as exc:
            print(f"[ERROR] 写入标定报告失败 ({args.save_report}): {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
