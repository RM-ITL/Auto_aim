#!/usr/bin/env bash
# 哨兵五阶段台架诊断极简统一入口（自动 source ROS 2 / cohost_env / install + 强制 python3 -s）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BENCH_PY="$SCRIPT_DIR/sentry_gimbal_bench.py"
ANALYZE_PY="$SCRIPT_DIR/analyze_sentry_bag.py"

print_help() {
  cat <<'EOF'
哨兵五阶段台架诊断统一入口 (run_sentry_bench_suite.sh)
用法:
  run_sentry_bench_suite.sh [预设或工况...] [选项]
  run_sentry_bench_suite.sh record [tag]              Stage 3 录 5 轻量话题，Ctrl-C 停录自动分锅
  run_sentry_bench_suite.sh record-5pose [tag]        Stage 2B 录 5 姿态外参包，Ctrl-C 停录自动 --check-5pose
  run_sentry_bench_suite.sh check [latest|<path>] ... 离线红绿灯诊断（默认只读，加 --brief / --save-report）
  run_sentry_bench_suite.sh diff <base> [curr|latest] 跨版本 Before->After 指标对比（标出退化/改善项）

内置 5 套预设（按联调阶段推荐顺序）:
  imu_quat  (~15s)    Stage 0A 双轴四元数专验（检验 0xB1 ZYX vs Ry·Rz，解锁 Stage 2）
  gate      (~2.5min) Stage 0A+0B 电控闭环核心门禁（9 工况：四元数/静差/阶跃/微阶跃/正弦/匀速/小陀螺）
  ab        (~1.5min) 速度前馈 A/B 对比（6 工况：Yaw 0.5/1.2Hz + Pitch 0.5Hz，ff0 vs ff1）
  full      (~4.5min) 全量电控体检（16 工况：gate + ab + 匀速/小陀螺前馈 + 移动小陀螺 + 双频联动）
  wrap      (~25s)    跨 ±π 边界最短弧专项（居中起步需加 --allow-slew-to-pi）

锁大 Yaw 隔离示例: run_sentry_bench_suite.sh step_yaw micro_step_yaw --yes
常用选项: --yes|-y  --return-home  --allow-slew-to-pi  --no-bag  --out-dir <d>
          --pitch-min-deg <d>  --pitch-max-deg <d>  --max-yaw-vel <v>  --max-pitch-vel <v>
          --rx-timeout <s>  --anchor-timeout <s>
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  print_help
  exit 0
fi

# 1. 自动加载 ROS 2 Humble、ITL_SentryNav* 共机环境与工作空间
if [[ -f /opt/ros/humble/setup.bash && -z "${ROS_DISTRO:-}" ]]; then
  set +u; source /opt/ros/humble/setup.bash; set -u
fi

NAV_WS=""
declare -a NAV_CANDS=()
[[ -n "${SENTRY_NAV_WS:-}" ]] && NAV_CANDS+=("$SENTRY_NAV_WS")
while IFS= read -r d; do
  [[ -n "$d" ]] && NAV_CANDS+=("${d%/}")
done < <(ls -dt "$HOME"/ros_ws/ITL_SentryNav_field_*/ 2>/dev/null || true)
NAV_CANDS+=("$HOME/ros_ws/ITL_SentryNav" "$REPO_ROOT/../ITL_SentryNav")

for cand in "${NAV_CANDS[@]}"; do
  if [[ -n "$cand" && -f "$cand/scripts/cohost_env.sh" ]]; then
    NAV_WS="$cand"; break
  fi
done

if [[ -n "$NAV_WS" ]]; then
  if [[ "${ITL_COHOST_ENV_LOADED:-0}" != "1" ]]; then
    set +u; source "$NAV_WS/scripts/cohost_env.sh"; set -u
  fi
  if [[ -f "$NAV_WS/install/setup.bash" ]] && ! python3 -s -c "import rclpy, autoaim_msgs.msg, sentry_interfaces.msg" >/dev/null 2>&1; then
    set +u; source "$NAV_WS/install/setup.bash"; set -u
  fi
fi
if [[ -f "$REPO_ROOT/install/setup.bash" ]] && ! python3 -s -c "import rclpy, autoaim_msgs.msg" >/dev/null 2>&1; then
  set +u; source "$REPO_ROOT/install/setup.bash"; set -u
fi

# 2. 信号安全停录闭环（适用于 record 与 record-5pose；setsid 隔离进程组，杜绝双 SIGINT 与死锁）
record_and_check() {
  local prefix="$1" tag="${2:-}" extra_flag="$3"; shift 3
  local ts bag_dir bag_pid="" sig_count=0 term_sent=0 kill_sent=0 elapsed_ticks=0 term_ticks=0
  tag="${tag//\//_}"
  ts="$(date +%Y%m%d_%H%M%S)"
  bag_dir="$REPO_ROOT/bags/${prefix}_${ts}${tag:+_${tag}}"
  mkdir -p "$REPO_ROOT/bags"
  echo "[record] 录制话题: $*"
  echo "[record] 输出目录: $bag_dir （按 Ctrl-C 优雅停录并自动出红绿灯分锅卡）"

  python3 -s -c 'import os,signal,sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
    ros2 bag record -o "$bag_dir" "$@" &
  bag_pid=$!

  _on_record_sig() {
    sig_count=$((sig_count + 1))
    if [[ -z "${bag_pid:-}" ]] || ! kill -0 "$bag_pid" 2>/dev/null; then
      return
    fi
    if [[ "$sig_count" -eq 1 ]]; then
      echo ""
      echo "[record] 收到中断信号，发送 SIGINT 优雅封包（最长等 8s；再按 Ctrl-C 立即升级 SIGTERM）..."
      kill -INT -- "-$bag_pid" 2>/dev/null || kill -INT "$bag_pid" 2>/dev/null || true
    elif [[ "$term_sent" -eq 0 ]]; then
      term_sent=1
      term_ticks=0
      echo ""
      echo "[record] 二次中断，升级 SIGTERM 强制收尾..."
      kill -TERM -- "-$bag_pid" 2>/dev/null || kill -TERM "$bag_pid" 2>/dev/null || true
    fi
  }

  trap '_on_record_sig' INT TERM
  set +e
  while kill -0 "$bag_pid" 2>/dev/null; do
    if [[ "$sig_count" -eq 0 ]]; then
      wait "$bag_pid" 2>/dev/null || true
    else
      sleep 0.2
      if ! kill -0 "$bag_pid" 2>/dev/null; then
        break
      fi
      if [[ "$term_sent" -eq 0 ]]; then
        elapsed_ticks=$((elapsed_ticks + 1))
        if [[ "$elapsed_ticks" -ge 40 ]]; then
          term_sent=1
          term_ticks=0
          echo "[record][WARN] 等待 8s 未退出，升级 SIGTERM..." >&2
          kill -TERM -- "-$bag_pid" 2>/dev/null || kill -TERM "$bag_pid" 2>/dev/null || true
        fi
      elif [[ "$kill_sent" -eq 0 ]]; then
        term_ticks=$((term_ticks + 1))
        if [[ "$term_ticks" -ge 15 ]]; then
          kill_sent=1
          kill_ticks=0
          echo "[record][WARN] 等待 3s 仍未退出，发送 SIGKILL..." >&2
          kill -KILL -- "-$bag_pid" 2>/dev/null || kill -KILL "$bag_pid" 2>/dev/null || true
        fi
      else
        kill_ticks=$((kill_ticks + 1))
        if [[ "$kill_ticks" -ge 10 ]]; then
          echo "[record][WARN] SIGKILL 后 2s 进程仍未回收，跳出等待。" >&2
          break
        fi
      fi
    fi
  done
  wait "$bag_pid" 2>/dev/null || true
  set -e
  trap - INT TERM

  if [[ ! -f "$bag_dir/metadata.yaml" ]] || ! compgen -G "$bag_dir/*.db3" >/dev/null; then
    echo "[record][WARN] 未检测到完整 metadata.yaml 或 .db3 文件: $bag_dir" >&2
    exit 1
  fi
  echo "[record] 录包完成，自动执行离线红绿灯体检..."
  if [[ -n "$extra_flag" ]]; then
    python3 -s "$ANALYZE_PY" "$bag_dir" "$extra_flag"
  else
    python3 -s "$ANALYZE_PY" "$bag_dir"
  fi
}

# 3. 统一子命令分发
SUB="${1:-gate}"
case "$SUB" in
  record)
    shift
    record_and_check "sentry_stage3" "${1:-}" "" \
      /gimbal/cmd /gimbal/state /sentry_bridge/status /debug /target
    ;;
  record-5pose)
    shift
    record_and_check "sentry_5pose" "${1:-}" "--check-5pose" \
      /target /debug /gimbal/state /orientation
    ;;
  check)
    shift
    if [[ $# -eq 0 ]]; then
      exec python3 -s "$ANALYZE_PY" latest
    else
      exec python3 -s "$ANALYZE_PY" "$@"
    fi
    ;;
  diff)
    shift
    exec python3 -s "$ANALYZE_PY" diff "$@"
    ;;
  *)
    declare -a SUITE_ITEMS=() EXTRA_OPTS=()
    while [[ $# -gt 0 ]]; do
      case "$1" in
        -h|--help)
          print_help
          exit 0
          ;;
        --yes|-y|--return-home|--allow-slew-to-pi|--no-bag)
          EXTRA_OPTS+=("$1"); shift ;;
        --out-dir|--pitch-min-deg|--pitch-max-deg|--max-yaw-vel|--max-pitch-vel|--rx-timeout|--anchor-timeout)
          if [[ $# -lt 2 ]]; then
            echo "[ERROR] $1 缺少参数值" >&2
            exit 2
          fi
          EXTRA_OPTS+=("$1" "$2"); shift 2 ;;
        -*)
          echo "[ERROR] 未知选项: $1（运行 --help 查看支持的参数）" >&2
          exit 2
          ;;
        *)
          SUITE_ITEMS+=("$1"); shift ;;
      esac
    done
    [[ ${#SUITE_ITEMS[@]} -eq 0 ]] && SUITE_ITEMS=("gate")
    exec python3 -s "$BENCH_PY" --suite "${SUITE_ITEMS[@]}" ${EXTRA_OPTS[@]+"${EXTRA_OPTS[@]}"}
    ;;
esac
