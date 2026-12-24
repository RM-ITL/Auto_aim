#!/usr/bin/env bash
# 单板/多板实车录包全链路回放回归：默认直读 rosbag2 零丢帧高速回放，输出 diag_csv 并汇总假切板指标。
# 用法：tools/replay/run_replay_regression.sh <out_dir> [direct|rate] [bag_dir ...]
#   第 2 参数默认 direct（replay_node 直读 rosbag2 零丢帧）；传入正数如 1.0 则走 ros2 bag play DDS 模式。
#   不传 bag_dir 时默认回放 bags/ 下 2026-12-17 的 5 个旧 RGB8 3 号步兵包（自动 legacy_rgb_bag:=true）；
#   用户自定义传入 bag_dir（或单 .db3 文件）时默认按现役 BGR8 新包处理（legacy_rgb_bag:=false）。
#   环境变量覆盖：LEGACY=true|false（回放 2026-12-17 旧 RGB8 驱动包请显式传 LEGACY=true）、FULL=true|false。
set -uo pipefail
ORIG_PWD="$(pwd)"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT_RAW="${1:?usage: $0 <out_dir> [direct|rate] [bag_dir ...]}"
RATE="${2:-direct}"
if [[ "$RATE" != "direct" ]]; then
  if [[ ! "$RATE" =~ ^[0-9]+(\.[0-9]+)?$ ]] || ! awk -v r="$RATE" 'BEGIN{exit !(r > 0)}'; then
    echo "usage: $0 <out_dir> [direct|rate] [bag_dir ...] (invalid mode/rate: '$RATE', must be 'direct' or > 0)" >&2
    exit 2
  fi
fi
shift 2 2>/dev/null || shift $#

resolve_from_orig() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *)  printf '%s\n' "$ORIG_PWD/$1" ;;
  esac
}

OUT="$(resolve_from_orig "$OUT_RAW")"
USER_BAGS=0
BAGS=()
if [ $# -gt 0 ]; then
  USER_BAGS=1
  for b in "$@"; do
    BAGS+=("$(resolve_from_orig "$b")")
  done
else
  BAGS=(
    "$REPO_ROOT/bags/std3_real_20261217"
    "$REPO_ROOT/bags/std3_real_20261217_closedloop"
    "$REPO_ROOT/bags/std3_20261217_1601"
    "$REPO_ROOT/bags/std3_20261217_1602"
    "$REPO_ROOT/bags/std3_20261217_1643"
  )
fi

cd "$REPO_ROOT" || exit 1
mkdir -p "$OUT"
set +u
source install/setup.bash || { echo "ERROR: failed to source install/setup.bash (build workspace first)" >&2; exit 1; }
set -u

failed=0
ran=0
CSVS=()
declare -A SEEN_NAMES=()

for BAG in "${BAGS[@]}"; do
  base_name=$(basename "$BAG")
  base_name="${base_name%.db3}"
  if [ -n "${SEEN_NAMES[$base_name]:-}" ]; then
    parent_tag=$(basename "$(dirname "$BAG")")
    name="${parent_tag}_${base_name}"
    idx=2
    while [ -n "${SEEN_NAMES[$name]:-}" ]; do
      name="${parent_tag}_${base_name}_${idx}"
      idx=$((idx + 1))
    done
  else
    name="$base_name"
  fi
  SEEN_NAMES["$name"]=1

  bag_input=""
  if [ -f "$BAG" ] && [[ "$BAG" == *.db3 ]]; then
    if [ "$RATE" != "direct" ]; then
      echo "FAIL $name (single .db3 only supported in direct mode)" >&2
      failed=$((failed + 1))
      ran=$((ran + 1))
      continue
    fi
    bag_input="$BAG"
  elif [ -f "$BAG/metadata.yaml" ]; then
    bag_input="$BAG"
  else
    meta=$(find -L "$BAG" -maxdepth 3 -name metadata.yaml 2>/dev/null | sort | head -1 || true)
    if [ -n "$meta" ]; then
      bag_input=$(dirname "$meta")
    fi
  fi
  [ -z "$bag_input" ] && { echo "skip $BAG (no metadata.yaml or .db3)"; continue; }

  default_legacy=true
  if [ "$USER_BAGS" -eq 1 ]; then
    default_legacy=false
  fi
  legacy="${LEGACY:-$default_legacy}"
  csv="$OUT/$name.csv"
  log="$OUT/$name.log"
  rm -f "$csv"
  ran=$((ran + 1))
  echo "run  $name (mode=$RATE, legacy_rgb_bag=$legacy)"

  if [ "$RATE" = "direct" ]; then
    rc=0
    DISPLAY= WAYLAND_DISPLAY= ros2 run test_pipeline replay_node src/config/standard3.yaml --ros-args \
      -p bag_path:="$bag_input" -p diag_csv:="$csv" -p bullet_speed:=22.0 \
      -p use_dynamic_roi:=true -p legacy_rgb_bag:=$legacy > "$log" 2>&1 || rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "FAIL $name (rc=$rc, see $log)" >&2
      failed=$((failed + 1))
      continue
    fi
  else
    DISPLAY= WAYLAND_DISPLAY= ros2 run test_pipeline replay_node src/config/standard3.yaml --ros-args \
      -p diag_csv:="$csv" -p bullet_speed:=22.0 -p use_dynamic_roi:=true \
      -p legacy_rgb_bag:=$legacy > "$log" 2>&1 &
    rpid=$!
    sleep 4
    play_rc=0
    ros2 bag play "$bag_input" --rate "$RATE" > "$OUT/$name.play.log" 2>&1 || play_rc=$?
    sleep 2
    pkill -INT -P "$rpid" 2>/dev/null || true
    kill -INT "$rpid" 2>/dev/null || true
    sleep 2
    pkill -KILL -P "$rpid" 2>/dev/null || true
    kill -KILL "$rpid" 2>/dev/null || true
    wait "$rpid" 2>/dev/null || true
    if [ "$play_rc" -ne 0 ]; then
      echo "FAIL $name (ros2 bag play rc=$play_rc, see $OUT/$name.play.log)" >&2
      failed=$((failed + 1))
      continue
    fi
  fi
  if [ ! -f "$csv" ]; then
    echo "FAIL $name (diag_csv not generated: $csv)" >&2
    failed=$((failed + 1))
    continue
  fi
  CSVS+=("$csv")
  echo "done $name"
done

if [ "$ran" -eq 0 ]; then
  echo "ERROR: no valid bags processed" >&2
  exit 1
fi
sum_rc=0
SUM_FLAGS=()
if [ "${FULL:-false}" = "true" ]; then
  SUM_FLAGS+=(--full)
fi
if [ ${#CSVS[@]} -gt 0 ]; then
  python3 tools/replay/summarize_fake_switch.py "${SUM_FLAGS[@]}" "${CSVS[@]}" || sum_rc=$?
fi
if [ "$failed" -gt 0 ]; then
  echo "ERROR: $failed/$ran bag replay(s) failed" >&2
  exit 1
fi
exit "$sum_rc"
