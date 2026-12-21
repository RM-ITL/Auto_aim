#!/usr/bin/env bash
# ==============================================================================
# scripts/ci_local.sh — ITL_AutoAim 本机一键构建与回归门禁脚本
#
# 用法:
#   ./scripts/ci_local.sh [--quick | --full]
#
#   --quick (默认):
#     1. colcon build 10 个核心包 (Release + BUILD_TESTING=ON)
#     2. 5 个包的 CTest (app_config, auto_aim, deveice, pipeline, sim_bridge)
#     3. 自动发现并运行 tools/ 下全部 Python 工具单测 (test_*.py)
#     4. 如 docs/tools/check_docs.py 存在，运行文档自检
#
#   --full:
#     在 --quick 全部门禁基础上追加:
#     5. 仿真集成烟雾测试 (src/node_sim/tests/test_sim_integration.py，如 rm_aim_sim 可用)
#     6. 录包离线全链路回归 (FULL=true tools/replay/run_replay_regression.sh，如测试包存在)
#   -h, --help: 显示本帮助信息
# ==============================================================================
set -euo pipefail

MODE="quick"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick)
      MODE="quick"
      shift
      ;;
    --full)
      MODE="full"
      shift
      ;;
    -h|--help)
      sed -n '2,19p' "$0"
      exit 0
      ;;
    *)
      echo "[ci_local] 未知参数: $1（仅支持 --quick / --full）" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

TOTAL_START_NS="$(date +%s%N)"
declare -a STAGE_NAMES=()
declare -a STAGE_STATUS=()
declare -a STAGE_SECS=()
FAILED=0

run_stage() {
  local name="$1"
  shift
  echo ""
  echo "================================================================================"
  echo "[ci_local] >>> STAGE: ${name}"
  echo "================================================================================"
  local t0_ns t1_ns elapsed_s rc
  t0_ns="$(date +%s%N)"
  set +e
  "$@"
  rc=$?
  set -e
  t1_ns="$(date +%s%N)"
  elapsed_s="$(awk -v a="$t0_ns" -v b="$t1_ns" 'BEGIN { printf "%.2f", (b - a) / 1e9 }')"
  STAGE_NAMES+=("$name")
  STAGE_SECS+=("$elapsed_s")
  if [[ $rc -eq 0 ]]; then
    STAGE_STATUS+=("PASS")
    echo "[ci_local] <<< PASS: ${name} (${elapsed_s}s)"
  else
    STAGE_STATUS+=("FAIL(rc=${rc})")
    FAILED=1
    echo "[ci_local] <<< FAIL: ${name} (rc=${rc}, ${elapsed_s}s)" >&2
  fi
  return "$rc"
}

record_skip() {
  local name="$1"
  local reason="$2"
  echo ""
  echo "================================================================================"
  echo "[ci_local] >>> STAGE: ${name} [SKIP]"
  echo "[ci_local]     原因: ${reason}"
  echo "================================================================================"
  STAGE_NAMES+=("$name")
  STAGE_SECS+=("0.00")
  STAGE_STATUS+=("SKIP")
}

print_summary() {
  local total_end_ns total_s
  total_end_ns="$(date +%s%N)"
  total_s="$(awk -v a="$TOTAL_START_NS" -v b="$total_end_ns" 'BEGIN { printf "%.2f", (b - a) / 1e9 }')"
  echo ""
  echo "================================================================================"
  echo "[ci_local] 回归汇总 (mode=--${MODE}, 总耗时 ${total_s}s)"
  echo "--------------------------------------------------------------------------------"
  local i
  for ((i = 0; i < ${#STAGE_NAMES[@]}; ++i)); do
    printf "  %-42s  %-12s  %7ss\n" "${STAGE_NAMES[$i]}" "${STAGE_STATUS[$i]}" "${STAGE_SECS[$i]}"
  done
  echo "================================================================================"
}

trap print_summary EXIT

# 0. 加载 ROS 2 Humble 环境
if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo "[ci_local] 未找到 /opt/ros/humble/setup.bash" >&2
  exit 1
fi
set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
set -u

# 1. 构建 10 个核心包 (Release + BUILD_TESTING=ON)，构建失败立即中止
stage_build() {
  colcon build \
    --base-paths src \
    --packages-select autoaim_msgs serial utils app_config deveice auto_aim auto_base pipeline test_pipeline sim_bridge \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
}
if ! run_stage "colcon build (10 pkgs, Release+Tests)" stage_build; then
  exit 1
fi

# 加载当前工作区 overlay
set +u
# shellcheck disable=SC1091
source "$REPO_ROOT/install/setup.bash"
set -u

# 2. 运行全部 5 个包的 CTest（排除 ament_lint_auto 注入的风格 linter；汇总全部包结果后按 FAILED 返回）
CTEST_PKGS=(app_config auto_aim deveice pipeline sim_bridge)
for pkg in "${CTEST_PKGS[@]}"; do
  run_stage "ctest: ${pkg}" \
    ctest --test-dir "$REPO_ROOT/build/${pkg}" -LE linter --no-tests=error --output-on-failure || true
done

# 3. 自动发现并运行 tools/ 下全部 Python 工具单测
stage_python_tests() {
  local -a py_tests=()
  while IFS= read -r -d '' f; do
    py_tests+=("$f")
  done < <(find "$REPO_ROOT/tools" -type f -name 'test_*.py' -print0 | sort -z)

  if [[ ${#py_tests[@]} -eq 0 ]]; then
    echo "[ci_local] 未在 tools/ 下发现 test_*.py"
    return 0
  fi

  echo "[ci_local] 发现 ${#py_tests[@]} 个 Python 单测文件:"
  printf '  - %s\n' "${py_tests[@]}"

  if python3 -m pytest --version >/dev/null 2>&1; then
    python3 -m pytest -v "${py_tests[@]}"
  else
    local py_rc=0
    local t
    for t in "${py_tests[@]}"; do
      echo "[ci_local] unittest: ${t}"
      if ! python3 -m unittest -v "$t"; then
        py_rc=1
      fi
    done
    return "$py_rc"
  fi
}
run_stage "python tools unit tests" stage_python_tests || true

# 4. 文档自检（若存在）
if [[ -f "$REPO_ROOT/docs/tools/check_docs.py" ]]; then
  run_stage "docs check (check_docs.py)" python3 "$REPO_ROOT/docs/tools/check_docs.py" || true
else
  record_skip "docs check (check_docs.py)" "未找到 docs/tools/check_docs.py"
fi

# 5 & 6. --full 扩展门禁
if [[ "$MODE" == "full" ]]; then
  SIM_ROOT="${SIM_ROOT:-$(cd "$REPO_ROOT/.." && pwd)/rm_aim_sim}"
  if [[ -f "$REPO_ROOT/src/node_sim/tests/test_sim_integration.py" && -d "$SIM_ROOT" ]]; then
    run_stage "sim integration (test_sim_integration.py)" \
      python3 "$REPO_ROOT/src/node_sim/tests/test_sim_integration.py" --sim-root "$SIM_ROOT" || true
  else
    record_skip "sim integration (test_sim_integration.py)" \
      "rm_aim_sim 目录不存在 (${SIM_ROOT}) 或测试脚本缺失"
  fi

  REPLAY_SCRIPT="$REPO_ROOT/tools/replay/run_replay_regression.sh"
  DEFAULT_BAG="$REPO_ROOT/bags/std3_real_20261217"
  if [[ -x "$REPLAY_SCRIPT" && -d "$DEFAULT_BAG" ]]; then
    REPLAY_OUT="${REPLAY_OUT:-/tmp/itl_ci_replay_regression}"
    stage_replay() {
      FULL=true bash "$REPLAY_SCRIPT" "$REPLAY_OUT" direct
    }
    run_stage "replay regression (FULL=true)" stage_replay || true
  else
    record_skip "replay regression (FULL=true)" \
      "未找到默认测试录包 (${DEFAULT_BAG}) 或回放脚本不可执行"
  fi
fi

exit "$FAILED"
