import json
import threading
import unittest
from http.client import HTTPConnection
from urllib.parse import urlparse

from rta_defender.dashboard import DashboardServer, DashboardState


def request_json(base_url, method, path, body=None):
    parsed = urlparse(base_url)
    conn = HTTPConnection(parsed.hostname, parsed.port, timeout=10)
    payload = json.dumps(body or {}).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    try:
        conn.request(method, path, body=payload, headers=headers)
        response = conn.getresponse()
        raw = response.read()
        return response.status, json.loads(raw.decode("utf-8"))
    finally:
        conn.close()


class DashboardStateTests(unittest.TestCase):
    def test_state_start_probe_stop(self):
        state = DashboardState()
        try:
            started = state.start_chain(
                protocol="anthropic",
                provider_mode="mock",
                relay_mode="tool_input",
                stream=False,
                shim_port=0,
                upstream_url="https://api.anthropic.com",
                upstream_api_key="",
                anthropic_version="2023-06-01",
                model_override=None,
            )
            self.assertTrue(started["running"])
            result = state.run_probe()
            self.assertTrue(result["ok"])
            self.assertEqual(result["event"]["severity"], "alert")
            self.assertTrue(result["event"]["blocked"])
            stopped = state.stop_chain()
            self.assertFalse(stopped["running"])
        finally:
            state.stop_chain()


class DashboardServerTests(unittest.TestCase):
    def test_dashboard_api_lifecycle(self):
        dashboard = DashboardServer(port=0)
        thread = threading.Thread(target=dashboard.serve_forever, daemon=True)
        thread.start()
        try:
            status_code, status = request_json(dashboard.url, "GET", "/api/status")
            self.assertEqual(status_code, 200)
            self.assertFalse(status["running"])

            status_code, started = request_json(
                dashboard.url,
                "POST",
                "/api/start",
                {
                    "protocol": "anthropic",
                    "providerMode": "mock",
                    "relayMode": "prose",
                    "stream": False,
                    "shimPort": 0,
                },
            )
            self.assertEqual(status_code, 200)
            self.assertTrue(started["running"])

            status_code, probe = request_json(dashboard.url, "POST", "/api/probe", {})
            self.assertEqual(status_code, 200)
            self.assertTrue(probe["ok"])
            self.assertEqual(probe["event"]["severity"], "warn")

            status_code, stopped = request_json(dashboard.url, "POST", "/api/stop", {})
            self.assertEqual(status_code, 200)
            self.assertFalse(stopped["running"])
        finally:
            dashboard.shutdown()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
