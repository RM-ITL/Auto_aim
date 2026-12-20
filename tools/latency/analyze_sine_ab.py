#!/usr/bin/env python3
"""gimbal_comm_test --mode sine 正弦波前馈 A/B CSV 分析工具（零 ROS 依赖）。

读取 `gimbal_comm_test --mode sine --csv ...` 生成的 9 列 CSV：
  t,cmd_yaw,cmd_yaw_vel,fb_yaw,fb_yaw_vel,cmd_pitch,cmd_pitch_vel,fb_pitch,fb_pitch_vel

核心功能：
1. 自动跳过 0.5 s 软启动过渡段（默认 skip_sec=1.0 s），自动识别活跃轴（yaw / pitch）；
2. 用精确基频正弦拟合计算相位滞后（deg 与 ms）、幅值增益（ratio / dB）、直流静差（deg）、
   直接跟踪 RMS / 最大误差（deg）及波形失真度（R²）；
3. 支持单文件体检（如 Pitch 轴单独测符号）或双文件 A/B 对比（--ff-vel 0 vs 1），
   直接给出 PASS / WARN / FAIL 判定与下调 Planner delay_time 的操作建议。

用法：
  # Yaw 轴 A/B 对比（A=关前馈，B=开前馈）
  python3 tools/latency/analyze_sine_ab.py /tmp/ff_yaw_off.csv /tmp/ff_yaw_on.csv

  # Pitch 轴单文件符号与滞后体检
  python3 tools/latency/analyze_sine_ab.py /tmp/ff_pitch_on.csv --axis pitch
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import unicodedata
from pathlib import Path

import numpy as np


def _disp_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad(text: str, width: int, align: str = "left") -> str:
    pad = max(0, width - _disp_width(text))
    return (text + " " * pad) if align == "left" else (" " * pad + text)


def _wrap_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def load_sine_csv(path: str | Path) -> dict[str, np.ndarray]:
    cols = (
        "t",
        "cmd_yaw",
        "cmd_yaw_vel",
        "fb_yaw",
        "fb_yaw_vel",
        "cmd_pitch",
        "cmd_pitch_vel",
        "fb_pitch",
        "fb_pitch_vel",
    )
    data: dict[str, list[float]] = {k: [] for k in cols}
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or any(c not in reader.fieldnames for c in cols):
            raise ValueError(f"{path} 缺少预期表头，要求包含: {', '.join(cols)}")
        for row in reader:
            try:
                vals = [float(row[c]) for c in cols]
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in vals):
                continue
            for k, v in zip(cols, vals):
                data[k].append(v)
    return {k: np.asarray(v, dtype=float) for k, v in data.items()}


def _fit_sine_at_omega(t: np.ndarray, y: np.ndarray, omega: float):
    design = np.column_stack([np.ones_like(t), np.sin(omega * t), np.cos(omega * t)])
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    pred = design @ coef
    resid = y - pred
    rss = float(np.sum(resid ** 2))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - rss / tss if tss > 1e-12 else 0.0
    dc, a_sin, b_cos = float(coef[0]), float(coef[1]), float(coef[2])
    amp = math.hypot(a_sin, b_cos)
    phase = math.atan2(b_cos, a_sin)  # y ≈ dc + amp * sin(omega * t + phase)
    return {"dc": dc, "amp": amp, "phase": phase, "rss": rss, "r2": r2}


def _estimate_cmd_omega(t: np.ndarray, cmd: np.ndarray) -> float:
    """从精确正弦指令 cmd(t) 估计基频角速度 omega (rad/s)。"""
    diffs = np.diff(t)
    if len(diffs) < 2 or not np.all(diffs > 0.0):
        raise ValueError("时间戳非严格递增（请检查是否误拼接了多段 CSV）")
    dt = float(np.median(diffs))
    if dt <= 0.0:
        raise ValueError("时间戳非严格递增")
    t0 = t - t[0]
    if float(t0[-1] - t0[0]) <= 0.0:
        raise ValueError("时间跨度无效")
    y0 = cmd - np.mean(cmd)
    # 均匀重采样做 FFT 粗定位（兼容轻度串口采样抖动）
    n_u = max(64, int(round((t0[-1] - t0[0]) / dt)) + 1)
    tu = np.linspace(t0[0], t0[-1], n_u)
    yu = np.interp(tu, t0, y0)
    win = np.hanning(n_u)
    spec = np.abs(np.fft.rfft(yu * win))
    freqs = np.fft.rfftfreq(n_u, d=(tu[1] - tu[0]))
    if len(freqs) < 3:
        raise ValueError("采样点数过少，无法辨识基频")
    spec[0] = 0.0
    k = int(np.argmax(spec))
    f_coarse = float(freqs[k])
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 0.05

    # 在 [f_coarse - 1.5*df, f_coarse + 1.5*df] 内黄金分割细化最小化 cmd 拟合残差
    lo = max(0.05, f_coarse - 1.5 * df)
    hi = max(lo + 0.05, f_coarse + 1.5 * df)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = hi - phi * (hi - lo)
    x2 = lo + phi * (hi - lo)
    f1 = _fit_sine_at_omega(t0, cmd, 2.0 * math.pi * x1)["rss"]
    f2 = _fit_sine_at_omega(t0, cmd, 2.0 * math.pi * x2)["rss"]
    for _ in range(32):
        if f1 < f2:
            hi = x2
            x2, f2 = x1, f1
            x1 = hi - phi * (hi - lo)
            f1 = _fit_sine_at_omega(t0, cmd, 2.0 * math.pi * x1)["rss"]
        else:
            lo = x1
            x1, f1 = x2, f2
            x2 = lo + phi * (hi - lo)
            f2 = _fit_sine_at_omega(t0, cmd, 2.0 * math.pi * x2)["rss"]
    f_best = 0.5 * (lo + hi)
    return 2.0 * math.pi * f_best


def analyze_sine_run(
    data: dict[str, np.ndarray],
    axis: str = "auto",
    skip_sec: float = 1.0,
) -> dict:
    t_all = data["t"]
    if len(t_all) < 20:
        raise ValueError(f"有效样本过少 (n={len(t_all)} < 20)")
    if not np.all(np.diff(t_all) > 0.0):
        raise ValueError("时间戳非严格递增（请检查是否误拼接了多段 CSV）")

    t_span = float(t_all[-1] - t_all[0])
    eff_skip = skip_sec if t_span > skip_sec + 0.8 else min(0.6, 0.2 * t_span)
    mask = t_all >= (t_all[0] + eff_skip)
    if int(np.sum(mask)) < 20:
        mask = np.ones_like(t_all, dtype=bool)
        eff_skip = 0.0

    t = t_all[mask]
    cmd_yaw_u = np.unwrap(data["cmd_yaw"][mask])
    cmd_pitch = data["cmd_pitch"][mask]
    if axis == "auto":
        axis = "yaw" if float(np.ptp(cmd_yaw_u)) >= float(np.ptp(cmd_pitch)) else "pitch"

    if axis == "yaw":
        cmd = cmd_yaw_u
        fb = np.unwrap(data["fb_yaw"][mask])
        # 对齐 2*pi 整圈偏移（保留真实小偏差）
        turns = round(float(np.median(fb - cmd)) / (2.0 * math.pi))
        fb = fb - turns * 2.0 * math.pi
        cmd_vel = data["cmd_yaw_vel"][mask]
        fb_vel = data["fb_yaw_vel"][mask]
    else:
        cmd = cmd_pitch
        fb = data["fb_pitch"][mask]
        cmd_vel = data["cmd_pitch_vel"][mask]
        fb_vel = data["fb_pitch_vel"][mask]

    t0 = t - t[0]
    omega = _estimate_cmd_omega(t0, cmd)
    freq_hz = omega / (2.0 * math.pi)
    fit_cmd = _fit_sine_at_omega(t0, cmd, omega)
    fit_fb = _fit_sine_at_omega(t0, fb, omega)

    if fit_cmd["amp"] < math.radians(0.5):
        raise ValueError(f"{axis} 轴指令幅值过小 ({math.degrees(fit_cmd['amp']):.2f}° < 0.5°)，请确认选对了轴")

    # cmd ≈ dc_c + A_c sin(w t + phi_c), fb ≈ dc_f + A_f sin(w t + phi_f)
    # 若 fb 滞后 cmd 时间 tau > 0，则 phi_f = phi_c - w*tau，因此 lag_rad = wrap(phi_c - phi_f) > 0
    phase_lag_rad = _wrap_pi(fit_cmd["phase"] - fit_fb["phase"])
    phase_lag_deg = math.degrees(phase_lag_rad)
    lag_ms = (phase_lag_rad / omega) * 1e3
    gain = fit_fb["amp"] / fit_cmd["amp"]
    gain_db = 20.0 * math.log10(max(gain, 1e-9))

    err_deg = np.degrees(fb - cmd)
    dc_bias_deg = float(np.mean(err_deg))
    rms_deg = float(np.sqrt(np.mean(err_deg ** 2)))
    ac_rms_deg = float(np.sqrt(np.mean((err_deg - dc_bias_deg) ** 2)))
    max_err_deg = float(np.max(np.abs(err_deg)))
    ff_vel_peak = float(np.max(np.abs(cmd_vel)))
    ff_active = ff_vel_peak > 0.05

    vel_corr = None
    if ff_active and float(np.std(cmd_vel)) > 1e-3 and float(np.std(fb_vel)) > 1e-3:
        vel_corr = float(np.corrcoef(cmd_vel, fb_vel)[0, 1])

    flags = []
    if abs(phase_lag_deg) > 120.0:
        flags.append(f"相位差达 {phase_lag_deg:+.1f}°，疑似反馈方向相反或前馈符号反接")
    elif lag_ms < -15.0:
        flags.append(f"相位明显超前 ({lag_ms:+.1f} ms)，疑似速度前馈增益 k_ff 过大")
    if gain > 1.25:
        flags.append(f"幅值增益偏高 ({gain:.2f}x > 1.25x)，存在欠阻尼放大/过冲风险")
    elif gain < 0.70:
        flags.append(f"幅值衰减严重 ({gain:.2f}x < 0.70x)，云台响应跟不上或限幅/掉驱")
    if fit_fb["r2"] < 0.85:
        flags.append(f"反馈正弦拟合度偏低 (R²={fit_fb['r2']:.3f} < 0.85)，存在严重非线性/抖动/卡顿")
    if abs(dc_bias_deg) > 0.8:
        flags.append(f"稳态直流静差偏大 ({dc_bias_deg:+.2f}°)，查重力前馈/积分静差")
    if vel_corr is not None and vel_corr < 0.0:
        flags.append(f"指令角速度与反馈角速度负相关 (corr={vel_corr:+.2f})，查速度前馈符号")

    return {
        "axis": axis,
        "n": int(len(t)),
        "skip_sec": eff_skip,
        "duration_s": float(t[-1] - t[0]),
        "freq_hz": freq_hz,
        "amp_cmd_deg": math.degrees(fit_cmd["amp"]),
        "amp_fb_deg": math.degrees(fit_fb["amp"]),
        "gain": gain,
        "gain_db": gain_db,
        "phase_lag_deg": phase_lag_deg,
        "lag_ms": lag_ms,
        "dc_bias_deg": dc_bias_deg,
        "rms_deg": rms_deg,
        "ac_rms_deg": ac_rms_deg,
        "max_err_deg": max_err_deg,
        "cmd_r2": fit_cmd["r2"],
        "fb_r2": fit_fb["r2"],
        "ff_active": ff_active,
        "ff_vel_peak": ff_vel_peak,
        "vel_corr": vel_corr,
        "flags": flags,
    }


def compare_ab(res_a: dict, res_b: dict) -> dict:
    """比较 A（基线，通常 ff_vel=0）与 B（候选，通常 ff_vel=1）。"""
    d_lag_ms = res_b["lag_ms"] - res_a["lag_ms"]
    d_rms_deg = res_b["rms_deg"] - res_a["rms_deg"]
    rms_ratio = res_b["rms_deg"] / max(res_a["rms_deg"], 1e-6)
    warnings = []
    if res_a["axis"] != res_b["axis"]:
        warnings.append(f"A/B 轴不一致 ({res_a['axis']} vs {res_b['axis']})")
    if abs(res_a["freq_hz"] - res_b["freq_hz"]) > 0.08:
        warnings.append(f"A/B 频率差异偏大 ({res_a['freq_hz']:.2f} vs {res_b['freq_hz']:.2f} Hz)")
    if res_a["ff_active"] and not res_b["ff_active"]:
        warnings.append("注意：A 文件含速度前馈而 B 文件速度前馈为 0，可能把 A/B 顺序传反了")
    elif not res_a["ff_active"] and not res_b["ff_active"]:
        warnings.append("注意：A 与 B 的 cmd_vel 均接近 0（两份都未开启 --ff-vel 1）")

    # 判定逻辑：轴/频不一致或 B 出现反相/过超前/增益放大/衰减/非线性/劣化一律 FAIL，严禁放行 PASS
    mismatch = (res_a["axis"] != res_b["axis"]) or (abs(res_a["freq_hz"] - res_b["freq_hz"]) > 0.08)
    severe_b = any(
        (
            "方向相反" in f
            or "负相关" in f
            or "衰减严重" in f
            or "非线性" in f
            or "相位明显超前" in f
            or "幅值增益偏高" in f
        )
        for f in res_b["flags"]
    )
    if (
        mismatch
        or severe_b
        or res_b["lag_ms"] < -15.0
        or res_b["gain"] > 1.25
        or res_b["rms_deg"] > res_a["rms_deg"] * 1.10
    ):
        verdict = "FAIL"
        if mismatch:
            summary = "A/B 测试轴或激励频率不一致，无法做有效对比（请用同轴同频重采）"
        else:
            summary = "B 组相对 A 组劣化或出现过超前/增益放大/反相/失真，请勿上线前馈（优先核查电控速度前馈符号与 k_ff）"
    elif (abs(res_b["lag_ms"]) < abs(res_a["lag_ms"]) - 3.0) and (res_b["rms_deg"] < res_a["rms_deg"] * 0.90):
        verdict = "PASS"
        summary = (
            f"速度前馈有效：滞后 {res_a['lag_ms']:+.1f} -> {res_b['lag_ms']:+.1f} ms "
            f"({d_lag_ms:+.1f} ms)，RMS {res_a['rms_deg']:.2f}° -> {res_b['rms_deg']:.2f}° "
            f"({(rms_ratio - 1.0) * 100:+.1f}%)；上线后务必重跑 measure_comm_latency.py --bag 下调 Planner delay_time"
        )
    else:
        verdict = "WARN"
        summary = (
            f"B 组改善幅度有限（滞后 {d_lag_ms:+.1f} ms，RMS {(rms_ratio - 1.0) * 100:+.1f}%），"
            "请确认电控是否已实际消费 yaw_vel/pitch_vel 及 k_ff 取值"
        )
    return {
        "verdict": verdict,
        "d_lag_ms": d_lag_ms,
        "d_rms_deg": d_rms_deg,
        "rms_ratio": rms_ratio,
        "warnings": warnings,
        "summary": summary,
    }


def _print_single(label: str, path: str, r: dict) -> None:
    ff_tag = f"ON (峰值 {r['ff_vel_peak']:.2f} rad/s)" if r["ff_active"] else "OFF (0)"
    print(f"  [{label}] {path}")
    print(f"    测试轴与采样 : 轴={r['axis']} | 有效样本 n={r['n']} ({r['duration_s']:.1f}s, 已跳过前 {r['skip_sec']:.1f}s 软启动)")
    print(f"    激励与前馈   : 基频 f={r['freq_hz']:.3f} Hz | 速度前馈 ff_vel={ff_tag}")
    print(
        f"    幅值与拟合   : cmd={r['amp_cmd_deg']:.2f}° -> fb={r['amp_fb_deg']:.2f}° | "
        f"增益={r['gain']:.3f}x ({r['gain_db']:+.2f} dB) | R²(fb)={r['fb_r2']:.4f}"
    )
    print(
        f"    相位与误差   : 滞后={r['lag_ms']:+6.1f} ms ({r['phase_lag_deg']:+6.2f}°) | "
        f"跟踪 RMS={r['rms_deg']:.2f}° (去直流 {r['ac_rms_deg']:.2f}°, 峰值 {r['max_err_deg']:.2f}°, 静差 {r['dc_bias_deg']:+.2f}°)"
    )
    if r["vel_corr"] is not None:
        print(f"    速度一致性   : corr(cmd_vel, fb_vel) = {r['vel_corr']:+.3f}")
    if r["flags"]:
        for fl in r["flags"]:
            print(f"    [WARN] {fl}")
    else:
        print("    [OK] 单组波形、幅值增益与相位均在健康区间内")


def _print_sine_legend() -> None:
    print("【附：指标含义与健康判据】")
    print("  · 相位滞后 (ms)      : >0 反馈滞后于指令，<0 反馈超前；开启速度前馈后应明显下降，且不宜 < -15 ms（过超前）。")
    print("  · 幅值增益 (ratio/dB): 理想 0.90~1.10x（±0.8 dB）；>1.25x 说明欠阻尼放大/过冲，<0.70x 说明跟不上/限幅/掉驱。")
    print("  · 拟合度 R²(fb)      : 反馈波形接近纯正弦的程度；健康 >=0.95，<0.85 说明存在严重非线性/死区/卡顿。")
    print("  · 跟踪 RMS / 静差    : 总跟踪均方根误差与稳态直流偏置；静差 |bias|>0.8° 优先查 Pitch 重力前馈/积分项。")
    print("  · corr(cmd_vel,fb_vel): 速度前馈开启时指令角速度与反馈角速度相关性；正常 >+0.80，负值说明符号反接。")
    print("  · A/B 验收门槛       : PASS 要求同轴同频、滞后绝对值下降 >3 ms 且 RMS 降低 >10%，且无过超前(<-15ms)/增益放大(>1.25x)/反相告警。")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="gimbal_comm_test --mode sine CSV 单组体检与 A/B 对比工具")
    parser.add_argument("csv_a", help="A 组 CSV（通常为 --ff-vel 0 基线，或单组体检文件）")
    parser.add_argument("csv_b", nargs="?", default=None, help="可选 B 组 CSV（通常为 --ff-vel 1 前馈开启）")
    parser.add_argument("--axis", choices=["auto", "yaw", "pitch"], default="auto", help="待分析轴（默认自动识别）")
    parser.add_argument("--skip-sec", type=float, default=1.0, help="跳过开头软启动秒数（默认 1.0 s）")
    parser.add_argument("--no-legend", action="store_true", help="隐藏末尾指标说明")
    args = parser.parse_args(argv)

    try:
        res_a = analyze_sine_run(load_sine_csv(args.csv_a), axis=args.axis, skip_sec=args.skip_sec)
        res_b = (
            analyze_sine_run(load_sine_csv(args.csv_b), axis=args.axis, skip_sec=args.skip_sec)
            if args.csv_b is not None
            else None
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    sep = "=" * 92
    sub_sep = "-" * 92
    print(f"\n{sep}")
    print("  ITL_AutoAim 云台正弦扫频与速度前馈 A/B 分析报告")
    print(sep)
    if res_b is None:
        print("【1. 单组正弦响应体检】")
        _print_single("SINE", args.csv_a, res_a)
        if not args.no_legend:
            print(sub_sep)
            _print_sine_legend()
        print(sep)
        return 0 if not res_a["flags"] else 2

    print("【1. 分组正弦响应详情】")
    _print_single("A (BASE)", args.csv_a, res_a)
    print("")
    _print_single("B (FF)  ", args.csv_b, res_b)
    print(sub_sep)
    cmp_res = compare_ab(res_a, res_b)
    print("【2. A -> B 关键指标对比】")
    print(
        f"  {_pad('指标', 18)} {_pad('A 组 (基线)', 16, 'right')} "
        f"{_pad('B 组 (候选)', 16, 'right')} {_pad('变化 (B - A)', 24, 'right')}"
    )
    print("  " + "-" * 77)
    d_gain = res_b["gain"] - res_a["gain"]
    d_bias = res_b["dc_bias_deg"] - res_a["dc_bias_deg"]
    d_r2 = res_b["fb_r2"] - res_a["fb_r2"]
    if abs(d_r2) < 5e-5:
        d_r2 = 0.0
    rms_pct = (cmp_res["rms_ratio"] - 1.0) * 100.0
    rows = [
        ("相位滞后", f"{res_a['lag_ms']:+.1f} ms", f"{res_b['lag_ms']:+.1f} ms", f"{cmp_res['d_lag_ms']:+.1f} ms"),
        ("幅值增益", f"{res_a['gain']:.3f} x", f"{res_b['gain']:.3f} x", f"{d_gain:+.3f} x"),
        ("跟踪 RMS 误差", f"{res_a['rms_deg']:.2f} °", f"{res_b['rms_deg']:.2f} °", f"{cmp_res['d_rms_deg']:+.2f} ° ({rms_pct:+.1f}%)"),
        ("直流静差", f"{res_a['dc_bias_deg']:+.2f} °", f"{res_b['dc_bias_deg']:+.2f} °", f"{d_bias:+.2f} °"),
        ("波形拟合度 R²", f"{res_a['fb_r2']:.4f}", f"{res_b['fb_r2']:.4f}", f"{d_r2:+.4f}"),
    ]
    for name, va, vb, vd in rows:
        print(f"  {_pad(name, 18)} {_pad(va, 16, 'right')} {_pad(vb, 16, 'right')} {_pad(vd, 24, 'right')}")
    print(sub_sep)
    print("【3. 综合结论】")
    for w in cmp_res["warnings"]:
        print(f"  [WARN] {w}")
    print(f"  [VERDICT: {cmp_res['verdict']}] {cmp_res['summary']}")
    if not args.no_legend:
        print(sub_sep)
        _print_sine_legend()
    print(sep)
    return 0 if cmp_res["verdict"] != "FAIL" else 2


if __name__ == "__main__":
    sys.exit(main())
