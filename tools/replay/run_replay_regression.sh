#!/usr/bin/env bash
# 单板/多板实车录包全链路回放回归：默认直读 rosbag2 零丢帧高速回放，输出 diag_csv 并汇总假切板指标。
# 用法：tools/replay/run_replay_regression.sh <out_dir> [direct|rate] [bag_dir ...]
#   第 2 参数默认 direct（replay_node 直读 rosbag2 零丢帧）；传入数值如 1.0 则走原有 ros2 bag play DDS 模式。
#   默认回放 bags/ 下 2026-12-17 的 5 个 3 号步兵实车包（均为单块手持装甲板）。
#   旧包（2026-12-17 16:43 之前、HikCamera BGR8 修复前录制）自动加 legacy_rgb_bag:=true。
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT="${1:?usage: $0 <out_dir> [direct|rate] [bag_dir ...]}"
RATE="${2:-direct}"
if [[ "$RATE" != "direct" && ! "$RATE" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
  echo "usage: $0 <out_dir> [direct|rate] [bag_dir ...] (invalid mode/rate: '$RATE')" >&2
  exit 2
fi
shift 2 2>/dev/null || shift $#
BAGS=("$@")
if [ ${#BAGS[@]} -eq 0 ]; then
  BAGS=(bags/std3_real_20261217 bags/std3_real_20261217_closedloop bags/std3_20261217_1601
        bags/std3_20261217_1602 bags/std3_20261217_1643)
fi
mkdir -p "$OUT"
set +u; source install/setup.bash; set -u
failed=0
ran=0
for BAG in "${BAGS[@]}"; do
  name=$(basename "$BAG")
  if [ -f "$BAG/metadata.yaml" ]; then
    meta="$BAG/metadata.yaml"
  else
    meta=$(find -L "$BAG" -maxdepth 3 -name metadata.yaml 2>/dev/null | sort | head -1 || true)
  fi
  [ -z "$meta" ] && { echo "skip $BAG (no metadata.yaml)"; continue; }
  bagdir=$(dirname "$meta")
  legacy=true
  # 1643 及之后录制的包仍为旧相机驱动（f670e18 之前的车载程序），一律按旧包处理；新车载程序录的包传 LEGACY=false。
  legacy="${LEGACY:-$legacy}"
  csv="$OUT/$name.csv"
  log="$OUT/$name.log"
  ran=$((ran + 1))
  if [ "$RATE" = "direct" ]; then
    rc=0
    DISPLAY= ros2 run test_pipeline replay_node src/config/standard3.yaml --ros-args \
      -p bag_path:="$bagdir" -p diag_csv:="$csv" -p bullet_speed:=22.0 \
      -p use_dynamic_roi:=true -p legacy_rgb_bag:=$legacy > "$log" 2>&1 || rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "FAIL $name (rc=$rc, see $log)" >&2
      failed=$((failed + 1))
      continue
    fi
  else
    DISPLAY= ros2 run test_pipeline replay_node src/config/standard3.yaml --ros-args \
      -p diag_csv:="$csv" -p bullet_speed:=22.0 -p use_dynamic_roi:=true \
      -p legacy_rgb_bag:=$legacy > "$log" 2>&1 &
    rpid=$!
    sleep 4
    ros2 bag play "$bagdir" --rate "$RATE" > "$OUT/$name.play.log" 2>&1
    sleep 2
    pkill -INT -f "replay_node src/config/standard3.yaml" ; sleep 2
    pkill -KILL -f "replay_node src/config/standard3.yaml" 2>/dev/null
    wait $rpid 2>/dev/null
  fi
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
python3 tools/replay/summarize_fake_switch.py "${SUM_FLAGS[@]}" "$OUT"/*.csv || sum_rc=$?
if [ "$failed" -gt 0 ]; then
  echo "ERROR: $failed/$ran bag replay(s) failed" >&2
  exit 1
fi
exit "$sum_rc"
