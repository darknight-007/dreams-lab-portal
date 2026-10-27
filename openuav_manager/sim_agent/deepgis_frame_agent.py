#!/usr/bin/env python3
"""Share a vehicle's camera with DeepGIS: about one JPEG a second, with the pose at capture.

Reads DEEPGIS_FRAME_TOPIC (sensor_msgs/Image, default /drone_camera), its CameraInfo for
the field of view, and PX4's /fmu/out position as deepgis_pose_agent does, and POSTs each
JPEG to DEEPGIS_FRAME_URL as DEEPGIS_VEHICLE with the bearer token DEEPGIS_FRAME_TOKEN
(or DEEPGIS_POSE_TOKEN). It publishes nothing and never writes /fmu/in.

Raw frames are large (the twin's 1280x720 rgb8 is 2.7 MB at ~26 Hz), so the image
subscription exists only until it has caught one frame per period: between frames the
camera's publisher sends nothing to this process.
"""

import io
import json
import math
import os
import threading
import time
import urllib.request

import rclpy
from PIL import Image as PILImage
from px4_msgs.msg import VehicleGlobalPosition, VehicleLocalPosition
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from deepgis_pose_agent import pose_payload

FRAME_HZ = float(os.environ.get("DEEPGIS_FRAME_HZ", "1"))
FRAME_WIDTH = int(os.environ.get("DEEPGIS_FRAME_WIDTH", "960"))
JPEG_QUALITY = 70
FRESH_SEC = 2.0
# ROS encoding -> (PIL mode, PIL raw mode)
ENCODINGS = {"rgb8": ("RGB", "RGB"), "bgr8": ("RGB", "BGR"), "rgba8": ("RGBA", "RGBA"),
             "bgra8": ("RGBA", "BGRA"), "mono8": ("L", "L")}
BILINEAR = getattr(PILImage, "Resampling", PILImage).BILINEAR


def to_jpeg(msg, width=FRAME_WIDTH, quality=JPEG_QUALITY):
    """JPEG bytes no wider than width, or None for an encoding this does not handle."""
    if msg.encoding not in ENCODINGS or not (msg.width and msg.height):
        return None
    mode, raw = ENCODINGS[msg.encoding]
    img = PILImage.frombuffer(mode, (msg.width, msg.height), bytes(msg.data), "raw", raw, msg.step, 1)
    if mode == "RGBA":
        img = img.convert("RGB")
    if img.width > width:
        img = img.resize((width, max(1, round(img.height * width / img.width))), BILINEAR)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def hfov_deg(info):
    fx = float(info.k[0]) if len(info.k) else 0.0
    if info.width and fx > 0 and math.isfinite(fx):
        return round(math.degrees(2 * math.atan(info.width / (2 * fx))), 1)
    return None


class DeepgisFrameAgent(Node):
    def __init__(self):
        super().__init__("deepgis_frame_share")
        self._url = os.environ.get("DEEPGIS_FRAME_URL", "")
        self._token = os.environ.get("DEEPGIS_FRAME_TOKEN") or os.environ.get("DEEPGIS_POSE_TOKEN", "")
        self._vehicle = os.environ.get("DEEPGIS_VEHICLE", "")
        self._name = os.environ.get("DEEPGIS_VEHICLE_NAME", self._vehicle)
        self._topic = os.environ.get("DEEPGIS_FRAME_TOPIC", "/drone_camera")
        self._period = 1.0 / max(0.1, min(FRAME_HZ, 5.0))
        self._gp = self._lp = None
        self._gp_t = 0.0
        self._hfov = None
        self._lock = threading.Lock()
        self._sub = None
        self._caught = None  # (msg, wall time) for the frame this period
        self._next = 0.0
        self._sending = False
        self._warned = 0.0
        for topic, msg, cb in (("vehicle_global_position", VehicleGlobalPosition, self._on_gp),
                               ("vehicle_local_position", VehicleLocalPosition, self._on_lp)):
            for suffix in ("", "_v1"):
                self.create_subscription(msg, f"/fmu/out/{topic}{suffix}", cb, qos_profile_sensor_data)
        info_topic = os.environ.get("DEEPGIS_CAMERA_INFO_TOPIC", f"{self._topic}_info")
        self.create_subscription(CameraInfo, info_topic, self._on_info, qos_profile_sensor_data)
        if not (self._url and self._token and self._vehicle):
            self.get_logger().error("DEEPGIS_FRAME_URL, DEEPGIS_FRAME_TOKEN and DEEPGIS_VEHICLE must be set")
            return
        self.create_timer(0.05, self._tick)
        self.get_logger().info(f"sharing {self._topic} as {self._vehicle} every {self._period:.1f} s")

    def _on_gp(self, m):
        with self._lock:
            self._gp, self._gp_t = m, time.monotonic()

    def _on_lp(self, m):
        with self._lock:
            self._lp = m

    def _on_info(self, m):
        self._hfov = hfov_deg(m)

    def _on_frame(self, m):
        if self._caught is None:
            self._caught = (m, time.time())

    def _tick(self):
        now = time.monotonic()
        if self._sub is None:
            if now >= self._next and not self._sending:
                self._caught = None
                self._sub = self.create_subscription(
                    Image, self._topic, self._on_frame,
                    QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
            return
        if self._caught is None:
            return
        msg, captured = self._caught
        self.destroy_subscription(self._sub)
        self._sub = None
        self._next = now + self._period
        with self._lock:
            fresh = now - self._gp_t < FRESH_SEC
            pose = fresh and pose_payload(self._vehicle, self._name, self._gp, self._lp)
        meta = dict(pose) if pose else {}
        meta.update(vehicle=self._vehicle, captured=round(captured, 3))
        if self._hfov:
            meta["hfov_deg"] = self._hfov
        self._sending = True
        threading.Thread(target=self._send, args=(msg, meta), daemon=True).start()

    def _send(self, msg, meta):
        try:
            jpeg = to_jpeg(msg)
            if jpeg is None:
                raise ValueError(f"unsupported image encoding {msg.encoding!r}")
            req = urllib.request.Request(self._url, data=jpeg, method="POST", headers={
                "Content-Type": "image/jpeg", "Authorization": f"Bearer {self._token}",
                "X-Frame-Meta": json.dumps(meta)})
            urllib.request.urlopen(req, timeout=5).read()
        except Exception as e:  # network, HTTP or encoding error: try again next period
            now = time.monotonic()
            if now - self._warned > 60:
                self._warned = now
                self.get_logger().warning(f"DeepGIS did not take the frame: {e}")
        finally:
            self._sending = False


def main():
    rclpy.init()
    node = DeepgisFrameAgent()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
