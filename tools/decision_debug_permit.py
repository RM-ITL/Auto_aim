#!/usr/bin/env python3
"""导航 + 自瞄共机联调受控许可发布工具（临时调试工具，待 sentry_brain 上线后退役）。

背景
----
`ITL_SentryNav` 的 `./nav.sh first-trial` 默认设置 `decision_default_gimbal_permit=False`
与 `decision_default_fire_permit=False`，且 `sentry_bridge` 设有 500 ms `decision_timeout_s`。
本工具以独立单调时钟 20 Hz 持续向 `/decision/{gimbal_permit,fire_permit,gimbal_scan}`
发布许可信号，支持在**不修改 ITL_SentryNav**的前提下完成导航与自瞄共机联调。

安全护栏说明（Best-Effort 防误操作，非分布式原子互斥）
------------------------------------------------------
1. **硬默认禁火**：`/decision/fire_permit` 默认恒为 `False`，仅显式传 `--allow-fire` 才放行；
2. **启动期冲突检测（护栏）**：创建任何 Publisher 前先 `spin` 等待 DDS 发现窗口（默认 0.5 s），
   若检测到 `/decision/{gimbal_permit,fire_permit,gimbal_scan}` 任一话题已有其他发布者
   （如 `sentry_brain`），直接报错退出且**不发送任何 False 尾包**；
   注意：DDS 图发现为异步最终一致，不能提供分布式原子互斥，**严禁与 `sentry_brain` 同机混跑**；
   彻底的多发布者隔离/所有权约束需在 `ITL_SentryNav/sentry_bridge` 侧落实；
3. **运行期礼让**：运行期间每拍检查上述三个话题的 `count_publishers(...) > 1`，一旦检测到其他
   发布者上线，立即停止发布并退让退出（不发 False 尾包，降低打断外部决策节点的概率）；
4. **正常退出 Fail-Closed**：仅当自身为唯一发布者并收到 `SIGINT`/`SIGTERM` 时，立刻发布一拍
   全 `False` 并 `spin_once + sleep(0.05)` 确保 DDS 刷出尾包后再销毁退出。
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import time
from typing import Callable

import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool

TOPIC_GIMBAL = "/decision/gimbal_permit"
TOPIC_FIRE = "/decision/fire_permit"
TOPIC_SCAN = "/decision/gimbal_scan"
PERMIT_TOPICS = (TOPIC_GIMBAL, TOPIC_FIRE, TOPIC_SCAN)


def validate_cli_args(rate_hz: float, discovery_wait_s: float) -> tuple[bool, str]:
    """校验 CLI 浮点参数，拒绝 NaN / Inf / 非法范围与倒数溢出。"""
    if not math.isfinite(rate_hz) or rate_hz <= 0.0:
        return False, "[错误] --rate 必须为有限正数"
    try:
        period_s = 1.0 / rate_hz
    except (OverflowError, ZeroDivisionError):
        return False, "[错误] --rate 过小导致周期溢出"
    if not math.isfinite(period_s) or period_s <= 0.0:
        return False, "[错误] --rate 过小导致周期非有限"
    if not math.isfinite(discovery_wait_s) or discovery_wait_s < 0.0:
        return False, "[错误] --discovery-wait 必须为有限非负数"
    return True, ""


class DecisionDebugPermitNode(Node):
    def __init__(self, gimbal_permit: bool, fire_permit: bool, gimbal_scan: bool, rate_hz: float):
        super().__init__("decision_debug_permit")
        self.gimbal_permit = gimbal_permit
        self.fire_permit = fire_permit
        self.gimbal_scan = gimbal_scan
        self.period_s = 1.0 / rate_hz
        self.pub_gimbal = None
        self.pub_fire = None
        self.pub_scan = None

    def _has_any_publisher(self, threshold: int) -> bool:
        return any(self.count_publishers(topic) > threshold for topic in PERMIT_TOPICS)

    def wait_and_check_conflicts(
        self,
        discovery_wait_s: float,
        should_stop: Callable[[], bool] | None = None,
    ) -> bool:
        """在创建 Publisher 前等待 DDS 发现并检查是否已有外部发布者。返回 True 表示冲突。"""
        deadline = time.monotonic() + max(0.0, discovery_wait_s)
        while time.monotonic() < deadline and rclpy.ok():
            if should_stop is not None and should_stop():
                return False
            remaining = max(0.0, deadline - time.monotonic())
            rclpy.spin_once(self, timeout_sec=min(0.05, remaining))
            if self._has_any_publisher(0):
                return True
        if should_stop is not None and should_stop():
            return False
        return self._has_any_publisher(0)

    def create_publishers(self) -> None:
        self.pub_gimbal = self.create_publisher(Bool, TOPIC_GIMBAL, 10)
        self.pub_fire = self.create_publisher(Bool, TOPIC_FIRE, 10)
        self.pub_scan = self.create_publisher(Bool, TOPIC_SCAN, 10)

    def has_external_publisher_while_running(self) -> bool:
        return self._has_any_publisher(1)

    def publish_state(self, gimbal: bool, fire: bool, scan: bool) -> None:
        if self.pub_gimbal is None or self.pub_fire is None or self.pub_scan is None:
            return
        self.pub_gimbal.publish(Bool(data=gimbal))
        self.pub_fire.publish(Bool(data=fire))
        self.pub_scan.publish(Bool(data=scan))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="导航 + 自瞄共机联调受控 /decision/*_permit 20 Hz 发布器（默认禁火）"
    )
    parser.add_argument(
        "--no-gimbal",
        action="store_true",
        help="将 /decision/gimbal_permit 置为 False（默认 True）",
    )
    parser.add_argument(
        "--allow-fire",
        action="store_true",
        help="显式放行 /decision/fire_permit=True（默认硬 False；实车未确认安全前切勿开启）",
    )
    parser.add_argument(
        "--scan",
        action="store_true",
        help="将 /decision/gimbal_scan 置为 True（默认 False）",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=20.0,
        help="发布频率 Hz（默认 20.0，适配 sentry_bridge 500 ms 超时）",
    )
    parser.add_argument(
        "--discovery-wait",
        type=float,
        default=0.5,
        help="建 Publisher 前 DDS 发现等待时长秒（默认 0.5）",
    )
    args, ros_args = parser.parse_known_args()

    ok, err = validate_cli_args(args.rate, args.discovery_wait)
    if not ok:
        sys.stderr.write(f"{err}\n")
        return 2

    gimbal_permit = not args.no_gimbal
    fire_permit = bool(args.allow_fire)
    gimbal_scan = bool(args.scan)

    stop_requested = False

    def _on_signal(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    # 禁用 rclpy 默认信号处理器：防止 SIGINT 提前销毁 context 导致退出前无法刷出全 False fail-closed 尾包
    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    node = DecisionDebugPermitNode(gimbal_permit, fire_permit, gimbal_scan, args.rate)

    exit_code = 0
    yielded_to_peer = False
    publishers_created = False

    try:
        if node.wait_and_check_conflicts(args.discovery_wait, should_stop=lambda: stop_requested):
            node.get_logger().error(
                f"检测到 {PERMIT_TOPICS} 任一话题已有其他发布者（如 sentry_brain），"
                "为防止许可冲突已拒绝启动（未发送任何报文；请勿与 sentry_brain 同机混跑）！"
            )
            exit_code = 3
            return exit_code

        if stop_requested or not rclpy.ok():
            node.get_logger().info("发现等待期间收到退出信号，直接安全退出（未创建 Publisher）。")
            return 0

        node.create_publishers()
        publishers_created = True

        if fire_permit:
            node.get_logger().warn(
                "⚠ 已显式启用 --allow-fire：/decision/fire_permit=True！请确认弹道与场区安全！"
            )
        node.get_logger().info(
            f"开始以 {args.rate:.1f} Hz 发布许可: "
            f"gimbal_permit={gimbal_permit}, fire_permit={fire_permit}, gimbal_scan={gimbal_scan} "
            "(Ctrl-C 安全退出并下发全 False)"
        )

        next_tick = time.monotonic()
        while rclpy.ok() and not stop_requested:
            if node.has_external_publisher_while_running():
                node.get_logger().error(
                    f"运行期检测到其他 {PERMIT_TOPICS} 发布者上线，立即礼让退出（不发送 False 尾包；请勿与外部决策节点混跑）！"
                )
                yielded_to_peer = True
                exit_code = 4
                break

            node.publish_state(gimbal_permit, fire_permit, gimbal_scan)
            rclpy.spin_once(node, timeout_sec=0.0)

            next_tick += node.period_s
            now = time.monotonic()
            if next_tick <= now:
                next_tick = now + node.period_s
            else:
                sleep_s = next_tick - now
                # 分片休眠以快速响应 SIGINT/SIGTERM
                while sleep_s > 0.0 and not stop_requested and rclpy.ok():
                    chunk = min(sleep_s, 0.02)
                    rclpy.spin_once(node, timeout_sec=chunk)
                    sleep_s = next_tick - time.monotonic()
    finally:
        if (
            publishers_created
            and not yielded_to_peer
            and rclpy.ok()
            and not node.has_external_publisher_while_running()
        ):
            node.get_logger().info("退出前刷出 fail-closed 尾包: gimbal=False, fire=False, scan=False")
            node.publish_state(False, False, False)
            rclpy.spin_once(node, timeout_sec=0.02)
            time.sleep(0.05)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
