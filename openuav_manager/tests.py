import hashlib
import hmac
import json
import subprocess
from unittest import mock

from django.test import Client, TestCase, override_settings

from openuav_manager import deepgis_pose

FLEET = dict(DEEPGIS_FLEET_SECRET="fleet-secret", DEEPGIS_POSE_URL="http://xr:8060/label/api/vehicles/pose/",
             DEEPGIS_FLEET_PREFIX="openuav-", OPENUAV_PROTECTED_CONTAINERS="digital-twin-locutus")


def done(stdout="", returncode=0):
    return subprocess.CompletedProcess([], returncode, stdout=stdout, stderr="")


@override_settings(**FLEET)
class DeepgisPoseEnrollTests(TestCase):
    def test_vehicle_id_and_token_match_deepgis_xr(self):
        self.assertEqual(deepgis_pose.vehicle_id("digital-twin-Jane.Doe"), "openuav-jane-doe")
        self.assertEqual(len(deepgis_pose.vehicle_id("digital-twin-" + "x" * 80)), 40)
        expected = hmac.new(b"fleet-secret", b"openuav-alice", hashlib.sha256).hexdigest()
        self.assertEqual(deepgis_pose.vehicle_token("openuav-alice"), expected)

    def test_enroll_starts_the_agent_without_putting_the_token_on_a_command_line(self):
        with mock.patch.object(deepgis_pose.subprocess, "run", return_value=done("/digital-twin-alice\n")) as run:
            self.assertTrue(deepgis_pose.enroll("abc123"))
        inspect, cp, execd = (c.args[0] for c in run.call_args_list)
        self.assertEqual(inspect[:2], ["docker", "inspect"])
        self.assertEqual(cp[:2], ["docker", "cp"])
        self.assertEqual(execd[:3], ["docker", "exec", "-d"])
        self.assertIn("digital-twin-alice", execd)
        token = deepgis_pose.vehicle_token("openuav-alice")
        self.assertFalse(any(token in arg for c in run.call_args_list for arg in c.args[0]))
        env = run.call_args_list[2].kwargs["env"]
        self.assertEqual((env["DEEPGIS_VEHICLE"], env["DEEPGIS_POSE_TOKEN"]), ("openuav-alice", token))

    def test_never_enrolls_the_twin_or_other_containers(self):
        for name in ("/digital-twin-locutus\n", "/zenoh-locutus\n", ""):
            with mock.patch.object(deepgis_pose.subprocess, "run", return_value=done(name)) as run:
                self.assertFalse(deepgis_pose.enroll("x"))
            self.assertEqual(len(run.call_args_list), 1)  # only the inspect

    @override_settings(DEEPGIS_FLEET_SECRET="")
    def test_off_without_a_secret(self):
        with mock.patch.object(deepgis_pose.subprocess, "run") as run:
            self.assertFalse(deepgis_pose.enroll("digital-twin-alice"))
        run.assert_not_called()

    def test_docker_failure_is_logged_not_raised(self):
        err = subprocess.CalledProcessError(1, ["docker", "cp"], stderr="no such container")
        with mock.patch.object(deepgis_pose.subprocess, "run", side_effect=[done("/digital-twin-alice"), err]):
            self.assertFalse(deepgis_pose.enroll("digital-twin-alice"))


@override_settings(**FLEET)
class TwinProtectionTests(TestCase):
    def test_cleanup_keeps_the_twin(self):
        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            return done("digital-twin-alice\ndigital-twin-locutus\ndigital-twin-bob\n" if cmd[:2] == ["docker", "ps"] else "")

        with mock.patch("openuav_manager.views.subprocess.run", side_effect=fake_run):
            resp = Client().post("/openuav/manage/batch-action/", json.dumps({"action": "cleanup"}),
                                 content_type="application/json")
        self.assertEqual(resp.json()["status"], "success")
        self.assertEqual(calls[-1], ["docker", "rm", "-f", "digital-twin-alice", "digital-twin-bob"])

    def test_reset_refuses_the_twin(self):
        with mock.patch("openuav_manager.views.run_command") as run:
            resp = Client().post("/openuav/reset/", {"username": "locutus", "reset_confirm": "reset"})
        self.assertEqual(resp.status_code, 400)
        run.assert_not_called()

    def test_batch_actions_skip_the_twin_by_id(self):
        with mock.patch.object(deepgis_pose.subprocess, "run", return_value=done("/digital-twin-locutus")), \
             mock.patch("openuav_manager.views.run_command") as run:
            resp = Client().post("/openuav/manage/batch-action/",
                                 json.dumps({"action": "delete", "containers": ["0123abcd"]}),
                                 content_type="application/json")
        self.assertFalse(resp.json()["results"]["0123abcd"]["success"])
        run.assert_not_called()
