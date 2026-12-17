#!/usr/bin/env python3
"""轻量无头远程自瞄 Web 监控面板（零第三方 Web 框架依赖，仅用标准库 + rclpy + cv2）。

运行于车机或同网段调试机，未启动时对自瞄主节点零 CPU/内存开销；
启动后订阅 /debug、/target、/autoaim/health 与按需压缩调试图像话题（默认 /debug/image/compressed，
亦可通过 --image-topic /image_raw --image-type raw 兼容原始图像流），提供：
  - http://<host>:<port>/           实时暗黑仪表盘（MJPEG 画面 + 10 Hz JSON 遥测 + 节点健康）
  - http://<host>:<port>/video.mjpg MJPEG 视频流（CompressedImage 零重编码透传；无浏览器零编码）
  - http://<host>:<port>/api/state  最新控制/火控/目标/节点健康 JSON 状态快照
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
      ['检测/规划 FPS', d.health ? `${fmt(d.health.detect_fps,1)} / ${fmt(d.health.plan_fps,1)}` : '-'],
      ['主节点内存 (MB)', d.health ? fmt(d.health.rss_mb, 1) : '-'],
      ['串口/链路', d.health && d.health.serial ? (d.health.serial.present ? `${d.health.serial.connected ? 'OK' : 'DOWN'} (err:${d.health.serial.rx_err}/${d.health.serial.tx_err} rc:${d.health.serial.reconnects})` : (d.health.serial.connected ? 'BRIDGE OK' : 'BRIDGE WAIT')) : '-'],
      ['RingBag 录包', d.health && d.health.ring_bag ? (d.health.ring_bag.enabled ? `${d.health.ring_bag.recording ? 'REC' : 'IDLE'} (bags:${d.health.ring_bag.total_bags} free:${fmt(d.health.ring_bag.free_gb,1)}G)` : 'OFF') : '-'],
    ];
    elM.replaceChildren();
    for (const [k, v] of rows) {
      const dk = document.createElement('div');
      dk.className = 'k';
      dk.textContent = String(k);
      const dv = document.createElement('div');
      dv.className = 'v';
      dv.textContent = String(v);
      elM.appendChild(dk);
      elM.appendChild(dv);
    }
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


MAX_MJPEG_CLIENTS = 6


def _finite_float(v: Any, default: float = 0.0) -> float:
  try:
    f = float(v)
    return f if math.isfinite(f) else default
  except (TypeError, ValueError):
    return default


def _safe_int(v: Any, default: int = 0) -> int:
  try:
    return int(v)
  except (TypeError, ValueError):
    return default


def sanitize_health_payload(raw_json: str) -> dict[str, Any] | None:
  """严格解析并按白名单清洗 /autoaim/health JSON，拒绝 NaN/Infinity 与非法字段类型。"""
  def _reject_const(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {token}")

  try:
    parsed = json.loads(raw_json, parse_constant=_reject_const)
  except Exception:
    return None
  if not isinstance(parsed, dict):
    return None

  rb = parsed.get("ring_bag") if isinstance(parsed.get("ring_bag"), dict) else {}
  ser = parsed.get("serial") if isinstance(parsed.get("serial"), dict) else {}
  return {
    "node": str(parsed.get("node", ""))[:64],
    "detect_fps": _finite_float(parsed.get("detect_fps", 0.0)),
    "plan_fps": _finite_float(parsed.get("plan_fps", 0.0)),
    "rss_mb": _finite_float(parsed.get("rss_mb", 0.0)),
    "vis_dropped": _safe_int(parsed.get("vis_dropped", 0)),
    "ring_bag": {
      "enabled": bool(rb.get("enabled", False)),
      "recording": bool(rb.get("recording", False)),
      "total_bags": _safe_int(rb.get("total_bags", 0)),
      "free_gb": _finite_float(rb.get("free_gb", -1.0), -1.0),
    },
    "serial": {
      "present": bool(ser.get("present", False)),
      "connected": bool(ser.get("connected", False)),
      "rx_ok": _safe_int(ser.get("rx_ok", 0)),
      "rx_err": _safe_int(ser.get("rx_err", 0)),
      "tx_ok": _safe_int(ser.get("tx_ok", 0)),
      "tx_err": _safe_int(ser.get("tx_err", 0)),
      "reconnects": _safe_int(ser.get("reconnects", 0)),
    },
  }


class MonitorState:
  """线程安全遥测与最新 JPEG 帧共享容器。"""

  def __init__(self, max_width: int, jpeg_quality: int, max_clients: int = MAX_MJPEG_CLIENTS) -> None:
    self._lock = threading.Lock()
    self._cond = threading.Condition(self._lock)
    self._max_width = max_width
    self._jpeg_quality = jpeg_quality
    self._max_clients = max(1, int(max_clients))
    self._jpeg_bytes: bytes | None = None
    self._frame_seq = 0
    self._img_ts: list[float] = []
    self._debug_stamp = 0.0
    self._active_mjpeg_clients = 0
    self._last_client_disconnect = 0.0
    self._health: dict[str, Any] | None = None
    self._health_stamp = 0.0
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

  def try_connect_client(self) -> bool:
    with self._lock:
      if self._active_mjpeg_clients >= self._max_clients:
        return False
      self._active_mjpeg_clients += 1
      return True

  def client_connected(self) -> None:
    with self._lock:
      self._active_mjpeg_clients += 1

  def client_disconnected(self) -> None:
    with self._lock:
      self._active_mjpeg_clients = max(0, self._active_mjpeg_clients - 1)
      if self._active_mjpeg_clients == 0:
        self._last_client_disconnect = time.monotonic()

  def active_clients(self) -> int:
    with self._lock:
      return self._active_mjpeg_clients

  def want_image_subscription(self, grace_s: float = 2.0) -> bool:
    with self._lock:
      if self._active_mjpeg_clients > 0:
        return True
      if self._last_client_disconnect > 0.0 and (time.monotonic() - self._last_client_disconnect) < grace_s:
        return True
      return False

  def notify_shutdown(self) -> None:
    with self._cond:
      self._cond.notify_all()

  def update_health_json(self, raw_json: str) -> bool:
    cleaned = sanitize_health_payload(raw_json)
    if cleaned is None:
      return False
    with self._lock:
      self._health = cleaned
      self._health_stamp = time.monotonic()
    return True

  def update_compressed_jpeg(self, fmt: str, data: bytes) -> bool:
    if not data:
      return False
    fmt_low = str(fmt).lower()
    if "jpeg" not in fmt_low and "jpg" not in fmt_low:
      # 非 JPEG（如 png）仅在有活跃客户端时解码重编码
      if self.active_clients() == 0:
        return False
      arr = np.frombuffer(data, dtype=np.uint8)
      bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
      self.update_image_bgr(bgr)
      return bgr is not None
    # JPEG 零重编码透传
    now = time.monotonic()
    with self._cond:
      self._jpeg_bytes = bytes(data)
      self._frame_seq += 1
      self._img_ts.append(now)
      cutoff = now - 2.0
      while self._img_ts and self._img_ts[0] < cutoff:
        self._img_ts.pop(0)
      self._cond.notify_all()
    return True

  def update_image_bgr(self, bgr: np.ndarray | None) -> bool:
    if bgr is None or bgr.size == 0:
      return False
    # 原始 Image 模式：无浏览器客户端观看 /video.mjpg 时跳过缩放与 JPEG 编码（零 CPU 浪费）
    if self.active_clients() == 0:
      now = time.monotonic()
      with self._lock:
        self._img_ts.append(now)
        cutoff = now - 2.0
        while self._img_ts and self._img_ts[0] < cutoff:
          self._img_ts.pop(0)
      return False
    h, w = bgr.shape[:2]
    if self._max_width > 0 and w > self._max_width:
      scale = self._max_width / float(w)
      bgr = cv2.resize(bgr, (self._max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality])
    if not ok:
      return False
    now = time.monotonic()
    with self._cond:
      self._jpeg_bytes = buf.tobytes()
      self._frame_seq += 1
      self._img_ts.append(now)
      cutoff = now - 2.0
      while self._img_ts and self._img_ts[0] < cutoff:
        self._img_ts.pop(0)
      self._cond.notify_all()
    return True

  def snapshot(self) -> dict[str, Any]:
    now = time.monotonic()
    with self._lock:
      out = dict(self._data)
      out["debug_age_s"] = (now - self._debug_stamp) if self._debug_stamp > 0.0 else 999.0
      out["health_age_s"] = (now - self._health_stamp) if self._health_stamp > 0.0 else 999.0
      out["health"] = self._health
      out["active_clients"] = self._active_mjpeg_clients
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
        try:
          self.send_response(HTTPStatus.OK)
          self.send_header("Content-Type", "text/html; charset=utf-8")
          self.send_header("Content-Length", str(len(body)))
          self.end_headers()
          self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
          return
        return

      if self.path == "/api/state":
        body = json.dumps(state.snapshot(), allow_nan=False).encode("utf-8")
        try:
          self.send_response(HTTPStatus.OK)
          self.send_header("Content-Type", "application/json")
          self.send_header("Cache-Control", "no-store")
          self.send_header("Content-Length", str(len(body)))
          self.end_headers()
          self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
          return
        return

      if self.path == "/video.mjpg":
        if not state.try_connect_client():
          self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "Too many active MJPEG clients")
          return
        try:
          self.connection.settimeout(3.0)
          self.send_response(HTTPStatus.OK)
          self.send_header("Age", "0")
          self.send_header("Cache-Control", "no-cache, private")
          self.send_header("Pragma", "no-cache")
          self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
          self.end_headers()
          seq = 0
          last_sent = 0.0
          while not stop_event.is_set():
            new_seq, frame = state.wait_frame(seq, timeout_s=0.5)
            if new_seq == seq or frame is None:
              continue
            seq = new_seq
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
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
          return
        finally:
          state.client_disconnected()
        return

      self.send_error(HTTPStatus.NOT_FOUND)

  return Handler


def resolve_image_mode(image_topic: str, image_type: str) -> str:
  if image_type in ("compressed", "raw"):
    return image_type
  return "compressed" if image_topic.rstrip("/").endswith("/compressed") else "raw"


def main() -> int:
  parser = argparse.ArgumentParser(description="ITL_AutoAim 轻量无头远程 Web 监控面板")
  parser.add_argument("--host", default="0.0.0.0", help="监听地址 (默认 0.0.0.0)")
  parser.add_argument("--port", type=int, default=8088, help="HTTP 端口 (默认 8088)")
  parser.add_argument(
    "--image-topic",
    default="/debug/image/compressed",
    help="图像话题 (默认 /debug/image/compressed，亦可指定 /image_raw)",
  )
  parser.add_argument(
    "--image-type",
    choices=["auto", "compressed", "raw"],
    default="auto",
    help="图像消息类型 (auto 按后缀 /compressed 自动判断)",
  )
  parser.add_argument("--debug-topic", default="/debug", help="Debug 话题 (默认 /debug)")
  parser.add_argument("--target-topic", default="/target", help="Target 话题 (默认 /target)")
  parser.add_argument("--health-topic", default="/autoaim/health", help="健康 JSON 话题 (默认 /autoaim/health)")
  parser.add_argument("--max-width", type=int, default=720, help="raw 模式推送图像最大宽度 px (0=原尺寸)")
  parser.add_argument("--jpeg-quality", type=int, default=70, help="raw 模式 JPEG 压缩质量 1-100 (默认 70)")
  parser.add_argument("--max-fps", type=float, default=15.0, help="MJPEG 最大推送帧率 Hz (默认 15)")
  args = parser.parse_args()

  import rclpy
  from rclpy.node import Node
  from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
  from autoaim_msgs.msg import Debug, Target
  from sensor_msgs.msg import CompressedImage, Image
  from std_msgs.msg import String

  state = MonitorState(max_width=args.max_width, jpeg_quality=max(10, min(95, args.jpeg_quality)))
  stop_event = threading.Event()

  def _on_sig(_signum: int, _frame: Any) -> None:
    stop_event.set()
    state.notify_shutdown()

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

  def _safe_cb(fn: Any) -> Any:
    def _wrapped(msg: Any) -> None:
      try:
        fn(msg)
      except Exception:
        return
    return _wrapped

  node.create_subscription(Debug, args.debug_topic, _safe_cb(state.update_debug), 10)
  node.create_subscription(Target, args.target_topic, _safe_cb(state.update_target), 10)
  node.create_subscription(
    String, args.health_topic, _safe_cb(lambda m: state.update_health_json(m.data)), 5
  )

  img_mode = resolve_image_mode(args.image_topic, args.image_type)
  # 按需动态订阅图像话题：无浏览器连接 /video.mjpg 时彻底销毁订阅，令主节点 has_image_subscribers()==0，
  # 实现全链路“无浏览器零重投影、零 HUD 绘制、零 JPEG 编码”。
  image_sub: Any = None

  def _sync_image_subscription() -> None:
    nonlocal image_sub
    want = state.want_image_subscription(grace_s=2.0)
    if want and image_sub is None:
      if img_mode == "compressed":
        image_sub = node.create_subscription(
          CompressedImage,
          args.image_topic,
          _safe_cb(lambda m: state.update_compressed_jpeg(m.format, bytes(m.data))),
          qos_best_effort,
        )
      else:
        def _on_raw(m: Any) -> None:
          if state.active_clients() == 0:
            return
          state.update_image_bgr(decode_ros_image(m))

        image_sub = node.create_subscription(
          Image, args.image_topic, _safe_cb(_on_raw), qos_best_effort
        )
    elif not want and image_sub is not None:
      try:
        node.destroy_subscription(image_sub)
      except Exception:
        pass
      image_sub = None

  server = ThreadingHTTPServer(
    (args.host, args.port), make_handler(state, stop_event, args.max_fps)
  )
  server.daemon_threads = True
  http_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
  http_thread.start()

  print(
    f"[web_monitor] 运行中: http://{args.host}:{args.port}/ "
    f"(image={args.image_topic}[{img_mode}, on-demand], debug={args.debug_topic}, "
    f"target={args.target_topic}, health={args.health_topic})",
    flush=True,
  )
  try:
    while rclpy.ok() and not stop_event.is_set():
      _sync_image_subscription()
      rclpy.spin_once(node, timeout_sec=0.1)
  except KeyboardInterrupt:
    pass
  finally:
    stop_event.set()
    state.notify_shutdown()
    if image_sub is not None:
      try:
        node.destroy_subscription(image_sub)
      except Exception:
        pass
    server.shutdown()
    server.server_close()
    node.destroy_node()
    if rclpy.ok():
      rclpy.shutdown()
  return 0


if __name__ == "__main__":
  sys.exit(main())
