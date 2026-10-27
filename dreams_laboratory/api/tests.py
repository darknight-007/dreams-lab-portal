import hashlib
import json

from django.test import Client, TestCase, override_settings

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
