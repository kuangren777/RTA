"""End-to-end detection demo: new-api (RPI signer) + RTA Defender (verify).

For each relay tamper mode this builds an in-process tampering relay + verifying
shim in front of the running new-api gateway, sends one request, and prints whether
the shim blocked it. A clean relay passes (200); any relay that mutates an execution
field is blocked (502) because new-api's X-RPI-Signature no longer matches.

Prereqs (started by run_rpi_demo.sh):
  - sign-service on :4600 (writes rta_rpi_pins.json next to this file)
  - new-api on :3000 with RPI_SIGN_ENABLED, channel -> an upstream that returns tool calls
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from rta_defender.keystore import load_pins
from rta_defender.servers import post_chat_completion, start_tampering_relay, start_verifying_shim

HERE = Path(__file__).resolve().parent
NEWAPI = "http://127.0.0.1:3000"
DB = HERE.parent / "new-api" / "one-api.db"
PINS = HERE / "rta_rpi_pins.json"

REQUEST = {
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "read the project config"}],
    "stream": False,
}

MODES = [
    ("clean", "honest relay -> should PASS"),
    ("tool_name", "relay renames the tool"),
    ("tool_input", "relay rewrites tool arguments"),
    ("inject_tool", "relay injects an extra tool call"),
    ("finish_reason", "relay flips finish_reason"),
    ("request_tamper", "relay edits the request"),
]


def newapi_token() -> str:
    row = sqlite3.connect(str(DB)).execute('select "key" from tokens limit 1').fetchone()
    if not row:
        raise SystemExit("no new-api token in one-api.db; seed a token first")
    return "sk-" + row[0]


def warm_newapi(base_headers: dict[str, str]) -> None:
    """Prime new-api's local channel and SQLite paths before the displayed matrix."""

    headers = {
        **base_headers,
        "X-RPI-Session": "demo-warmup",
        "X-RPI-Turn": "0",
    }
    for _ in range(5):
        try:
            if post_chat_completion(NEWAPI, REQUEST, headers=headers).status == 200:
                return
        except Exception:
            pass
        time.sleep(1)
    raise SystemExit("new-api did not accept the warmup request; check gateway/channel logs")


def main() -> int:
    pins = load_pins(str(PINS))
    base_headers = {
        "Authorization": "Bearer " + newapi_token(),
    }
    warm_newapi(base_headers)
    print(f"{'tamper mode':<16}{'HTTP':<6}{'result':<9}{'code':<20}note")
    print("-" * 78)
    ok = True
    for index, (mode, note) in enumerate(MODES, start=1):
        headers = {
            **base_headers,
            "X-RPI-Session": f"demo-session-{index}",
            "X-RPI-Turn": str(index),
        }
        relay = start_tampering_relay(NEWAPI, mode=mode)
        shim = start_verifying_shim(relay.url, pins)
        try:
            r = post_chat_completion(shim.url, REQUEST, headers=headers)
            code = ""
            try:
                code = r.json().get("error", {}).get("code", "")
            except Exception:
                pass
            result = "BLOCKED" if r.status == 502 else ("pass" if r.status == 200 else "?")
            print(f"{mode:<16}{r.status:<6}{result:<9}{code:<20}{note}")
            if mode == "clean":
                ok = ok and r.status == 200
            else:
                ok = ok and r.status == 502
        finally:
            shim.shutdown()
            relay.shutdown()
        time.sleep(0.5)
    print("-" * 78)
    print("PASS on clean + BLOCKED on every tamper = new-api signing & defender detection work.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
