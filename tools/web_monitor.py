#!/usr/bin/env python3
"""轻量无头远程自瞄 Web 监控面板（零第三方 Web 框架依赖，仅用标准库 + rclpy + cv2）。

运行于车机或同网段调试机，未启动时对自瞄主节点零 CPU/内存开销；
启动后订阅 /debug、/target 与可选图像话题（默认 /image_raw），提供：
  - http://<host>:<port>/           实时暗黑仪表盘（MJPEG 画面 + 10 Hz JSON 遥测）
  - http://<host>:<port>/video.mjpg MJPEG 视频流（支持降采样缩放与 JPEG 质量限流）
  - http://<host>:<port>/api/state  最新控制/火控/目标 JSON 状态快照
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import signal
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np

HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ITL_AutoAim 远程无头监控</title>
<style>
  body { margin:0; font-family: system-ui, -apple-system, sans-serif; background:#0f172a; color:#e2e8f0; }
  header { padding:12px 18px; background:#1e293b; border-bottom:1px solid #334155; display:flex; justify-content:space-between; align-items:center; }
  .grid { display:grid; grid-template-columns: 2fr 1fr; gap:14px; padding:14px; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .card { background:#1e293b; border:1px solid #334155; border-radius:10px; padding:12px; }
  img.feed { width:100%; border-radius:8px; background:#020617; min-height:240px; object-fit:contain; }
  .kv { display:grid; grid-template-columns: 1fr 1fr; gap:8px; font-family: ui-monospace, monospace; font-size:13px; }
  .k { color:#94a3b8; }
  .v { text-align:right; font-weight:600; }
  .badge { padding:3px 8px; border-radius:999px; font-size:12px; font-weight:700; }
  .ok { background:#065f46; color:#a7f3d0; }
  .warn { background:#7c2d12; color:#fed7aa; }
  .fire { background:#991b1b; color:#fecaca; }
</style>
</head>
<body>
<header>
  <div><strong>ITL_AutoAim</strong> 无头远程监控</div>
  <div id="status"><span class="badge warn">等待话题...</span></div>
</header>
<div class="grid">
  <div class="card">
    <div style="margin-bottom:8px;color:#94a3b8;font-size:13px;">实时图像流 (MJPEG)</div>
    <img class="feed" src="/video.mjpg" alt="video stream" />
  </div>
  <div class="card">
    <div style="margin-bottom:10px;color:#94a3b8;font-size:13px;">火控与目标遥测 (10 Hz)</div>
    <div id="metrics" class="kv"></div>
  </div>
</div>
<script>
const elM = document.getElementById('metrics');
const elS = document.getElementById('status');
function fmt(v, n=3) { return (typeof v === 'number' && isFinite(v)) ? v.toFixed(n) : String(v); }
async function poll() {
  try {
    const r = await fetch('/api/state', {cache:'no-store'});
    const d = await r.json();
    const badges = [];
    badges.push(d.debug_age_s < 1.0 ? '<span class="badge ok">DEBUG OK</span>' : '<span class="badge warn">NO DEBUG</span>');
    if (d.enable_control) badges.push('<span class="badge ok">CTRL</span>');
    if (d.fire) badges.push('<span class="badge fire">FIRE</span>');
    elS.innerHTML = badges.join(' ');
    const rows = [
      ['目标有效', d.target_valid ? 'YES' : 'NO'],
      ['模型模式', d.single_plate ? 'SingleArmor' : 'Vehicle11D'],
      ['选板索引', d.aim_plate_index],
      ['弹速 (m/s)', fmt(d.bullet_speed, 2)],
      ['规划 Yaw (deg)', fmt(d.yaw * 57.2958, 2)],
      ['云台 Yaw (deg)', fmt(d.yaw_gimbal * 57.2958, 2)],
      ['Yaw 误差 (deg)', fmt(d.yaw_offset * 57.2958, 2)],
      ['规划 Pitch (deg)', fmt(d.pitch * 57.2958, 2)],
      ['云台 Pitch (deg)', fmt(d.pitch_gimbal * 57.2958, 2)],
      ['转速 ω (rad/s)', fmt(d.omega, 2)],
      ['半径 r (m)', fmt(d.radius, 3)],
      ['开火占比', fmt(d.fire_rate * 100, 1) + '%'],
      ['目标 XYZ (m)', `${fmt(d.target_x,2)}, ${fmt(d.target_y,2)}, ${fmt(d.target_z,2)}`],
      ['图像帧率 (Hz)', fmt(d.image_fps, 1)],
    ];
    elM.innerHTML = rows.map(([k,v]) => `<div class="k">${k}</div><div class="v">${v}</div>`).join('');
  } catch (e) {
    elS.innerHTML = '<span class="badge warn">连接中断</span>';
  }
}
setInterval(poll, 100);
poll();
</script>
</body>
</html>
"""


class MonitorState:
  """线程安全遥测与最新 JPEG 帧共享容器。"""

  def __init__(self, max_width: int, jpeg_quality: int) -> None:
    self._lock = threading.Lock()
    self._cond = threading.Condition(self._lock)
    self._max_width = max_width
    self._jpeg_quality = jpeg_quality
    self._jpeg_bytes: bytes | None = None
    self._frame_seq = 0
    self._img_ts: list[float] = []
    self._debug_stamp = 0.0
    self._data: dict[str, Any] = {
      "enable_control": False,
      "fire": False,
      "fire_rate": 0.0,
      "yaw": 0.0,
      "pitch": 0.0,
      "yaw_gimbal": 0.0,
      "pitch_gimbal": 0.0,
      "yaw_offset": 0.0,
      "pitch_offset": 0.0,
      "bullet_speed": 0.0,
      "target_valid": False,
      "aim_plate_index": -1,
      "omega": 0.0,
      "radius": 0.0,
      "single_plate": False,
      "target_x": 0.0,
      "target_y": 0.0,
      "target_z": 0.0,
    }

  def update_debug(self, msg: Any) -> None:
    def _safe(v: float) -> float:
      return float(v) if math.isfinite(float(v)) else 0.0

    with self._lock:
      self._debug_stamp = time.monotonic()
      self._data.update({
        "enable_control": bool(msg.enable_control),
        "fire": bool(msg.fire),
        "fire_rate": _safe(msg.fire_rate),
        "yaw": _safe(msg.yaw),
        "pitch": _safe(msg.pitch),
        "yaw_gimbal": _safe(msg.yaw_gimbal),
        "pitch_gimbal": _safe(msg.pitch_gimbal),
        "yaw_offset": _safe(msg.yaw_offest),
        "pitch_offset": _safe(msg.pitch_offset),
        "bullet_speed": _safe(msg.bullet_speed),
        "target_valid": bool(msg.target_valid),
        "aim_plate_index": int(msg.aim_plate_index),
        "omega": _safe(msg.omega),
        "radius": _safe(msg.radius),
        "single_plate": bool(msg.single_plate),
      })

  def update_target(self, msg: Any) -> None:
    with self._lock:
      self._data["target_x"] = float(msg.x) if math.isfinite(float(msg.x)) else 0.0
      self._data["target_y"] = float(msg.y) if math.isfinite(float(msg.y)) else 0.0
      self._data["target_z"] = float(msg.z) if math.isfinite(float(msg.z)) else 0.0

  def update_image_bgr(self, bgr: np.ndarray) -> None:
    if bgr is None or bgr.size == 0:
      return
    h, w = bgr.shape[:2]
    if self._max_width > 0 and w > self._max_width:
      scale = self._max_width / float(w)
      bgr = cv2.resize(bgr, (self._max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality])
    if not ok:
      return
    now = time.monotonic()
    with self._cond:
      self._jpeg_bytes = buf.tobytes()
      self._frame_seq += 1
      self._img_ts.append(now)
      cutoff = now - 2.0
      while self._img_ts and self._img_ts[0] < cutoff:
        self._img_ts.pop(0)
      self._cond.notify_all()

  def snapshot(self) -> dict[str, Any]:
    now = time.monotonic()
    with self._lock:
      out = dict(self._data)
      out["debug_age_s"] = (now - self._debug_stamp) if self._debug_stamp > 0.0 else 999.0
      cutoff = now - 2.0
      while self._img_ts and self._img_ts[0] < cutoff:
        self._img_ts.pop(0)
      out["image_fps"] = len(self._img_ts) / 2.0
      return out

  def wait_frame(self, last_seq: int, timeout_s: float = 0.5) -> tuple[int, bytes | None]:
    with self._cond:
      if self._frame_seq == last_seq:
        self._cond.wait(timeout=timeout_s)
      return self._frame_seq, self._jpeg_bytes


def decode_ros_image(msg: Any) -> np.ndarray | None:
  """纯 numpy 解码常见 sensor_msgs/Image（不依赖 cv_bridge 二进制版本）。"""
  h, w = int(msg.height), int(msg.width)
  if h <= 0 or w <= 0:
    return None
  enc = str(msg.encoding).lower()
  raw = np.frombuffer(msg.data, dtype=np.uint8)
  if enc in ("bgr8", "rgb8"):
    stride = int(msg.step)
    if stride < w * 3 or raw.size < stride * h:
      return None
    img = raw[: stride * h].reshape((h, stride))[:, : w * 3].reshape((h, w, 3))
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if enc == "rgb8" else img
  if enc == "mono8":
    stride = int(msg.step)
    if stride < w or raw.size < stride * h:
      return None
    gray = raw[: stride * h].reshape((h, stride))[:, :w]
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
  return None


def make_handler(state: MonitorState, stop_event: threading.Event, max_fps: float):
  min_period = (1.0 / max_fps) if max_fps > 0.0 else 0.0

  class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
      return

    def do_GET(self) -> None:
      if self.path in ("/", "/index.html"):
        body = HTML_PAGE.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return

      if self.path == "/api/state":
        body = json.dumps(state.snapshot()).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return

      if self.path == "/video.mjpg":
        self.send_response(HTTPStatus.OK)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
        self.end_headers()
        seq = 0
        last_sent = 0.0
        try:
          while not stop_event.is_set():
            seq, frame = state.wait_frame(seq, timeout_s=0.5)
            if frame is None:
              continue
            now = time.monotonic()
            if min_period > 0.0 and (now - last_sent) < min_period:
              continue
            last_sent = now
            self.wfile.write(
              b"--FRAME\r\nContent-Type: image/jpeg\r\nContent-Length: "
              + str(len(frame)).encode("ascii")
              + b"\r\n\r\n"
              + frame
              + b"\r\n"
            )
        except (BrokenPipeError, ConnectionResetError, OSError):
          return
        return

      self.send_error(HTTPStatus.NOT_FOUND)

  return Handler


def main() -> int:
  parser = argparse.ArgumentParser(description="ITL_AutoAim 轻量无头远程 Web 监控面板")
  parser.add_argument("--host", default="0.0.0.0", help="监听地址 (默认 0.0.0.0)")
  parser.add_argument("--port", type=int, default=8088, help="HTTP 端口 (默认 8088)")
  parser.add_argument("--image-topic", default="/image_raw", help="图像话题 (默认 /image_raw)")
  parser.add_argument("--debug-topic", default="/debug", help="Debug 话题 (默认 /debug)")
  parser.add_argument("--target-topic", default="/target", help="Target 话题 (默认 /target)")
  parser.add_argument("--max-width", type=int, default=720, help="推送图像最大宽度 px (0=原尺寸)")
  parser.add_argument("--jpeg-quality", type=int, default=70, help="JPEG 压缩质量 1-100 (默认 70)")
  parser.add_argument("--max-fps", type=float, default=15.0, help="MJPEG 最大推送帧率 Hz (默认 15)")
  args = parser.parse_args()

  import rclpy
  from rclpy.node import Node
  from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
  from autoaim_msgs.msg import Debug, Target
  from sensor_msgs.msg import Image

  state = MonitorState(max_width=args.max_width, jpeg_quality=max(10, min(95, args.jpeg_quality)))
  stop_event = threading.Event()

  def _on_sig(_signum: int, _frame: Any) -> None:
    stop_event.set()

  rclpy.init()
  # 在 rclpy.init() 之后注册信号处理器，防止被 rclpy 默认 SIGINT 覆盖导致非零退出码
  signal.signal(signal.SIGINT, _on_sig)
  signal.signal(signal.SIGTERM, _on_sig)
  node = Node("autoaim_web_monitor")
  qos_best_effort = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
  )
  node.create_subscription(Debug, args.debug_topic, state.update_debug, 10)
  node.create_subscription(Target, args.target_topic, state.update_target, 10)
  node.create_subscription(
    Image,
    args.image_topic,
    lambda m: state.update_image_bgr(decode_ros_image(m)),
    qos_best_effort,
  )

  server = ThreadingHTTPServer(
    (args.host, args.port), make_handler(state, stop_event, args.max_fps)
  )
  server.daemon_threads = True
  http_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
  http_thread.start()

  print(
    f"[web_monitor] 运行中: http://{args.host}:{args.port}/ "
    f"(image={args.image_topic}, debug={args.debug_topic}, target={args.target_topic})",
    flush=True,
  )
  try:
    while rclpy.ok() and not stop_event.is_set():
      rclpy.spin_once(node, timeout_sec=0.1)
  except KeyboardInterrupt:
    pass
  finally:
    stop_event.set()
    server.shutdown()
    server.server_close()
    node.destroy_node()
    if rclpy.ok():
      rclpy.shutdown()
  return 0


if __name__ == "__main__":
  sys.exit(main())
