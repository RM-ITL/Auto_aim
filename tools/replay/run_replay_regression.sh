#!/usr/bin/env bash
# 单板/多板实车录包全链路回放回归：对每个包跑 replay_node + ros2 bag play，输出 diag_csv 并汇总假切板指标。
# 用法：tools/replay/run_replay_regression.sh <out_dir> [rate] [bag_dir ...]
#   默认回放 bags/ 下 2026-12-17 的 5 个 3 号步兵实车包（均为单块手持装甲板）。
#   旧包（2026-12-17 16:43 之前、HikCamera BGR8 修复前录制）自动加 legacy_rgb_bag:=true。
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT="${1:?usage: $0 <out_dir> [rate] [bag_dir ...]}"
RATE="${2:-1.0}"
shift 2 2>/dev/null || shift $#
BAGS=("$@")
if [ ${#BAGS[@]} -eq 0 ]; then
  BAGS=(bags/std3_real_20261217 bags/std3_real_20261217_closedloop bags/std3_20261217_1601
        bags/std3_20261217_1602 bags/std3_20261217_1643)
fi
mkdir -p "$OUT"
set +u; source install/setup.bash; set -u
for BAG in "${BAGS[@]}"; do
  name=$(basename "$BAG")
  meta=$(find "$BAG" -name metadata.yaml | head -1)
  [ -z "$meta" ] && { echo "skip $BAG (no metadata.yaml)"; continue; }
  bagdir=$(dirname "$meta")
  legacy=true
  # 1643 及之后录制的包仍为旧相机驱动（f670e18 之前的车载程序），一律按旧包处理；新车载程序录的包传 LEGACY=false。
  legacy="${LEGACY:-$legacy}"
  csv="$OUT/$name.csv"
  log="$OUT/$name.log"
  ros2 run test_pipeline replay_node src/config/standard3.yaml --ros-args \
    -p diag_csv:="$csv" -p bullet_speed:=22.0 -p use_dynamic_roi:=true \
    -p legacy_rgb_bag:=$legacy > "$log" 2>&1 &
  rpid=$!
  sleep 4
  ros2 bag play "$bagdir" --rate "$RATE" > "$OUT/$name.play.log" 2>&1
  sleep 2
  pkill -INT -f "replay_node src/config/standard3.yaml" ; sleep 2
  pkill -KILL -f "replay_node src/config/standard3.yaml" 2>/dev/null
  wait $rpid 2>/dev/null
  echo "done $name"
done
python3 tools/replay/summarize_fake_switch.py "$OUT"/*.csv
