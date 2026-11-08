import gzip
import hashlib
import json
from datetime import datetime

from django.test import Client, TestCase, override_settings
from django.utils import timezone

from dreams_laboratory.models import DroneTelemetrySession

TOKEN = "field-publisher-token"
WRITE_URLS = ("/api/telemetry/session/create/", "/api/telemetry/local-position-odom/",
              "/api/telemetry/gps-fix-raw/", "/api/telemetry/gps-fix-estimated/", "/api/telemetry/batch/")


@override_settings(TELEMETRY_INGEST_TOKENS=f"mavros:{hashlib.sha256(TOKEN.encode()).hexdigest()}, junk")
class TelemetryIngestAuthTests(TestCase):
    def post(self, url, payload, token=None):
        headers = {"HTTP_AUTHORIZATION": f"Bearer {token}"} if token else {}
        return Client().post(url, json.dumps(payload), content_type="application/json", **headers)

    def test_writes_need_a_configured_token(self):
        for url in WRITE_URLS:
            self.assertEqual(self.post(url, {"session_id": "s1"}).status_code, 401, url)
            self.assertEqual(self.post(url, {"session_id": "s1"}, token="guess").status_code, 401, url)
        with override_settings(TELEMETRY_INGEST_TOKENS=""):
            self.assertEqual(self.post(WRITE_URLS[0], {"session_id": "s1"}, token=TOKEN).status_code, 503)
        self.assertFalse(DroneTelemetrySession.objects.exists())

    def test_token_creates_a_session_and_reads_stay_open(self):
        resp = self.post(WRITE_URLS[0], {"session_id": "s1", "asset_name": "Test boat"}, token=TOKEN)
        self.assertEqual(resp.status_code, 201)
        self.assertTrue(DroneTelemetrySession.objects.filter(session_id="s1").exists())
        self.assertEqual(Client().get("/api/telemetry/sessions/").status_code, 200)
        self.assertIn("authentication", Client().get("/api/telemetry/").json())

    def test_gzip_batches_are_idempotent_and_advance_the_session(self):
        self.post(WRITE_URLS[0], {"session_id": "s1", "asset_name": "Test rover"}, token=TOKEN)
        fix = {"session_id": "s1", "latitude": 33.37, "longitude": -111.93, "altitude": 340.0,
               "fix_type": 3, "satellites_visible": 9}
        batch = {
            "gps_fix_raw": [{**fix, "timestamp": f"2026-11-08T20:00:0{i}+00:00", "timestamp_usec": 1794168000000000 + i}
                            for i in range(3)],
            "local_position_odom": [{"session_id": "s1", "x": 1.0, "y": 2.0, "z": 0.0,  # naive, as rovers send it
                                     "timestamp": "2026-11-08T20:00:05", "timestamp_usec": 1794168000000005},
                                    {"session_id": "nope", "x": 0, "y": 0, "z": 0, "timestamp": "2026-11-08T20:00:05+00:00"}],
        }

        def send(payload):
            return Client().post(WRITE_URLS[4], gzip.compress(json.dumps(payload).encode()),
                                 content_type="application/json", HTTP_CONTENT_ENCODING="gzip",
                                 HTTP_AUTHORIZATION=f"Bearer {TOKEN}")

        first = send(batch)
        self.assertEqual(first.status_code, 207)  # the record for an unknown session is reported
        r = first.json()["results"]
        self.assertEqual((r["gps_fix_raw"]["created"], r["local_position_odom"]["created"]), (3, 1))
        self.assertEqual(len(r["local_position_odom"]["errors"]), 1)

        batch["local_position_odom"].pop()
        again = send(batch).json()["results"]  # a resend stores nothing twice
        self.assertEqual((again["gps_fix_raw"]["created"], again["gps_fix_raw"]["duplicates"]), (0, 3))
        s = DroneTelemetrySession.objects.get(session_id="s1")
        self.assertEqual(s.total_telemetry_points, 4)
        self.assertEqual(s.end_time, timezone.make_aware(datetime(2026, 11, 8, 20, 0, 5)))
        self.assertEqual(send("not json").status_code, 400)
        bad = Client().post(WRITE_URLS[4], b"\x1f\x8bnot gzip", content_type="application/json",
                            HTTP_CONTENT_ENCODING="gzip", HTTP_AUTHORIZATION=f"Bearer {TOKEN}")
        self.assertEqual(bad.status_code, 400)
