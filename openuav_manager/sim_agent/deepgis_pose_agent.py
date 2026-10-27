#!/usr/bin/env python3
"""Share this OpenUAV sim's position with DeepGIS, so the globe can follow it.

Started by the OpenUAV launcher (openuav_manager/deepgis_pose.py) inside each sim
container. It waits until the student starts PX4 and the Micro XRCE-DDS agent, then
reads /fmu/out/vehicle_global_position, vehicle_local_position, vehicle_status and
vehicle_land_detected, and POSTs the latest pose to DEEPGIS_POSE_URL as DEEPGIS_VEHICLE
with the bearer token DEEPGIS_POSE_TOKEN. It publishes nothing and never writes /fmu/in.
"""

import json
import math
import os
import threading
import time
import urllib.request

import rclpy
from px4_msgs.msg import VehicleGlobalPosition, VehicleLandDetected, VehicleLocalPosition, VehicleStatus
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

POST_HZ = float(os.environ.get("DEEPGIS_POST_HZ", "4"))
FRESH_SEC = 2.0  # stop posting when PX4 goes quiet; DeepGIS drops the vehicle after 60 s
ARMING_STATE_ARMED = 2


def finite(*values):
    return all(isinstance(v, float) and math.isfinite(v) for v in values)


def pose_payload(vehicle, name, gp, lp, armed=None, landed=None):
    """The JSON body for deepgis-xr, or None without a valid global position."""
    if gp is None or not gp.lat_lon_valid or not finite(float(gp.lat), float(gp.lon)):
        return None
    pose = {"vehicle": vehicle, "name": name, "kind": "sim", "lat": float(gp.lat), "lon": float(gp.lon)}
    if gp.alt_valid and finite(float(gp.alt)):
        pose["alt_amsl"] = round(float(gp.alt), 2)
    if lp is not None:
        if lp.z_valid and finite(float(lp.z)):
            pose["up_m"] = round(-float(lp.z), 2)
        if lp.xy_global and finite(float(lp.ref_lat), float(lp.ref_lon)):
            pose["ref"] = {"lat": float(lp.ref_lat), "lon": float(lp.ref_lon)}
            if lp.z_global and finite(float(lp.ref_alt)):
                pose["ref"]["alt_amsl"] = round(float(lp.ref_alt), 2)
        if finite(float(lp.heading)):
            pose["heading_deg"] = round(math.degrees(float(lp.heading)), 1) % 360.0
        if lp.v_xy_valid and finite(float(lp.vx), float(lp.vy)):
            pose["speed_mps"] = round(math.hypot(float(lp.vx), float(lp.vy)), 2)
    if armed is not None:
        pose["armed"] = armed
    if landed is not None:
        pose["landed"] = landed
    return pose


class DeepgisPoseAgent(Node):
    def __init__(self):
        super().__init__("deepgis_pose_share")
        self._url = os.environ.get("DEEPGIS_POSE_URL", "")
        self._token = os.environ.get("DEEPGIS_POSE_TOKEN", "")
        self._vehicle = os.environ.get("DEEPGIS_VEHICLE", "")
        self._name = os.environ.get("DEEPGIS_VEHICLE_NAME", self._vehicle)
        self._gp = self._lp = None
        self._gp_t = 0.0
        self._armed = self._landed = None
        self._lock = threading.Lock()
        self._warned = 0.0
        # PX4 1.16 may suffix versioned messages (vehicle_status_v1); listen on both names
        for topic, msg, cb in (("vehicle_global_position", VehicleGlobalPosition, self._on_gp),
                               ("vehicle_local_position", VehicleLocalPosition, self._on_lp),
                               ("vehicle_status", VehicleStatus, self._on_status),
                               ("vehicle_land_detected", VehicleLandDetected, self._on_land)):
            for suffix in ("", "_v1"):
                self.create_subscription(msg, f"/fmu/out/{topic}{suffix}", cb, qos_profile_sensor_data)
        if not (self._url and self._token and self._vehicle):
            self.get_logger().error("DEEPGIS_POSE_URL, DEEPGIS_POSE_TOKEN and DEEPGIS_VEHICLE must be set")
            return
        threading.Thread(target=self._post_loop, daemon=True).start()
        self.get_logger().info(f"sharing {self._vehicle} with DeepGIS once PX4 reports a position")

    def _on_gp(self, m):
        with self._lock:
            self._gp, self._gp_t = m, time.monotonic()

    def _on_lp(self, m):
        with self._lock:
            self._lp = m

    def _on_status(self, m):
        self._armed = int(m.arming_state) == ARMING_STATE_ARMED

    def _on_land(self, m):
        self._landed = bool(m.landed)

    def _post_loop(self):
        period = 1.0 / max(0.2, min(POST_HZ, 10.0))
        while rclpy.ok():
            time.sleep(period)
            with self._lock:
                fresh = time.monotonic() - self._gp_t < FRESH_SEC
                body = fresh and pose_payload(self._vehicle, self._name, self._gp, self._lp,
                                              self._armed, self._landed)
            if not body:
                continue
            req = urllib.request.Request(self._url, data=json.dumps(body).encode(), method="POST", headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {self._token}"})
            try:
                urllib.request.urlopen(req, timeout=3).read()
            except Exception as e:  # network or HTTP error: retry on the next tick
                now = time.monotonic()
                if now - self._warned > 60:
                    self._warned = now
                    self.get_logger().warning(f"DeepGIS did not take the pose: {e}")


def main():
    rclpy.init()
    node = DeepgisPoseAgent()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
