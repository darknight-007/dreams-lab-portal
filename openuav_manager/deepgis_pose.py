"""Put launched OpenUAV sims on the DeepGIS globe (deepgis-xr's follow_vehicle).

After a sim container starts, enroll() copies sim_agent/deepgis_pose_agent.py into it
and starts it with the sim's own token, HMAC-SHA256(DEEPGIS_FLEET_SECRET, vehicle id).
deepgis-xr holds the same secret, so it accepts the sim's poses for that id only and
needs no per-sim configuration. The agent is read-only: it reads PX4's /fmu/out/* once
the student starts PX4, and publishes nothing.

Commands here run as argument lists (no shell) and the token travels in the docker
CLI's environment, never on a command line.
"""

import hashlib
import hmac
import logging
import os
import re
import subprocess
from pathlib import Path

from django.conf import settings

logger = logging.getLogger(__name__)

AGENT_SRC = Path(__file__).resolve().parent / "sim_agent" / "deepgis_pose_agent.py"
AGENT_DST = "/usr/local/bin/deepgis_pose_agent.py"
CONTAINER_PREFIX = "digital-twin-"
PID_FILE = "/tmp/deepgis_pose_agent.pid"
# exec keeps the shell's pid, so the pid file names the agent; a re-enroll replaces it
RUN_AGENT = (
    f"[ -f {PID_FILE} ] && kill $(cat {PID_FILE}) 2>/dev/null; echo $$ > {PID_FILE}; "
    "source /opt/ros/humble/setup.bash && source /root/ros2_ws/install/setup.bash && "
    f"exec python3 {AGENT_DST} >> /tmp/deepgis_pose_agent.log 2>&1"
)


def protected_containers():
    """Containers the launcher must never enroll, remove or restart (the live twin)."""
    names = getattr(settings, "OPENUAV_PROTECTED_CONTAINERS", "digital-twin-locutus")
    return {n.strip() for n in names.split(",") if n.strip()}


def container_name(container):
    """The name of a container given its name or id ('' if docker does not know it)."""
    out = subprocess.run(["docker", "inspect", "-f", "{{.Name}}", container],
                         capture_output=True, text=True, timeout=15)
    return out.stdout.strip().lstrip("/") if out.returncode == 0 else ""


def is_protected(container):
    return container_name(container) in protected_containers()


def vehicle_id(container_name):
    user = container_name[len(CONTAINER_PREFIX):] if container_name.startswith(CONTAINER_PREFIX) else container_name
    slug = re.sub(r"[^a-z0-9_-]+", "-", user.lower()).strip("-_")
    return (settings.DEEPGIS_FLEET_PREFIX + slug)[:40]


def vehicle_token(vid):
    return hmac.new(settings.DEEPGIS_FLEET_SECRET.encode(), vid.encode(), hashlib.sha256).hexdigest()


def enroll(container):
    """Start the pose agent in a running sim container (name or id). Returns True if started;
    never raises."""
    if not (settings.DEEPGIS_FLEET_SECRET and settings.DEEPGIS_POSE_URL):
        return False
    try:
        name = container_name(container)
        if not name.startswith(CONTAINER_PREFIX) or name in protected_containers():
            return False
        vid = vehicle_id(name)
        user = name[len(CONTAINER_PREFIX):]
        subprocess.run(["docker", "cp", str(AGENT_SRC), f"{name}:{AGENT_DST}"],
                       check=True, capture_output=True, text=True, timeout=30)
        env = {**os.environ, "DEEPGIS_POSE_URL": settings.DEEPGIS_POSE_URL,
               "DEEPGIS_POSE_TOKEN": vehicle_token(vid), "DEEPGIS_VEHICLE": vid,
               "DEEPGIS_VEHICLE_NAME": f"OpenUAV sim ({user})"}
        subprocess.run(["docker", "exec", "-d", "-e", "DEEPGIS_POSE_URL", "-e", "DEEPGIS_POSE_TOKEN",
                        "-e", "DEEPGIS_VEHICLE", "-e", "DEEPGIS_VEHICLE_NAME",
                        name, "bash", "-c", RUN_AGENT],
                       check=True, capture_output=True, text=True, timeout=30, env=env)
        logger.info("DeepGIS pose agent started in %s as %s", name, vid)
        return True
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", "") or exc
        logger.warning("Could not start the DeepGIS pose agent in %s: %s", container, detail)
        return False
