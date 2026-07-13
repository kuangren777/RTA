"""Command-line entry points for RTA Defender."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

from . import anthropic_protocol, openai_protocol
from .canonical import canonical_bytes
from .crypto import (
    ALG_ECDSA_P256,
    ALG_ED25519,
    ALG_RSA_3072,
    generate_key_pair,
    pin_from_key_pair,
)
from .keystore import (
    export_pin_file,
    load_enc_pins,
    load_or_create_enc_key_pair,
    load_or_create_key_pair,
    load_pins,
)
from .provider_signing import SignatureInputs, sign_response, verify_signed_response
from .servers import (
    post_chat_completion,
    post_messages,
    start_mock_provider,
    start_live_anthropic_signing_provider,
    start_tampering_relay,
    start_verifying_shim,
)
from .sign_service import run_sign_service


def _protocol_fixture(protocol: str) -> tuple[dict[str, Any], dict[str, Any], Any, Any, Any]:
    if protocol == "openai":
        request = openai_protocol.sample_chat_request()
        response = openai_protocol.sample_chat_response(request)
        return request, response, openai_protocol.request_hash, openai_protocol.exec_hash, openai_protocol.normalize_exec_fields
    if protocol == "anthropic":
        request = anthropic_protocol.sample_messages_request()
        response = anthropic_protocol.sample_messages_response(request)
        return request, response, anthropic_protocol.request_hash, anthropic_protocol.exec_hash, anthropic_protocol.normalize_exec_fields
    raise ValueError(f"unknown protocol: {protocol}")


def _send_demo_request(protocol: str, base_url: str, body: dict[str, Any]):
    if protocol == "anthropic":
        return post_messages(base_url, body, headers={"X-Claude-Code-Session-Id": "cli-demo-session"})
    return post_chat_completion(base_url, body)


def _run_demo(args: argparse.Namespace) -> int:
    key_pair = generate_key_pair(ALG_ED25519)
    provider = start_mock_provider(key_pair)
    relay = start_tampering_relay(provider.url, mode=args.mode)
    shim = start_verifying_shim(relay.url, {key_pair.key_id: pin_from_key_pair(key_pair)})
    try:
        request, _response, _request_hash, _exec_hash, _normalize = _protocol_fixture(args.protocol)
        if args.stream:
            request["stream"] = True
        result = _send_demo_request(args.protocol, shim.url, request)
        body: Any
        if result.headers.get("Content-Type", "").startswith("text/event-stream"):
            body = result.body.decode("utf-8")
        else:
            body = result.json()
        output = {
            "protocol": args.protocol,
            "mode": args.mode,
            "stream": bool(args.stream),
            "status": result.status,
            "blocked": result.status == 502,
            "body": body,
        }
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return 0
    finally:
        shim.shutdown()
        relay.shutdown()
        provider.shutdown()


def _measure_ns(iterations: int, fn) -> dict[str, float]:  # type: ignore[no-untyped-def]
    samples = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        fn()
        samples.append(time.perf_counter_ns() - start)
    samples_us = [sample / 1000 for sample in samples]
    return {
        "min_us": min(samples_us),
        "median_us": statistics.median(samples_us),
        "p95_us": statistics.quantiles(samples_us, n=20)[18] if iterations >= 20 else max(samples_us),
    }


def _run_bench(args: argparse.Namespace) -> int:
    request, response, request_hash, exec_hash, normalize_exec_fields = _protocol_fixture(args.protocol)
    inputs = SignatureInputs(
        protocol=args.protocol,
        sid="bench-session",
        turn=1,
        request_body=request,
        response_body=response,
    )

    results: dict[str, Any] = {
        "protocol": args.protocol,
        "iterations": args.iterations,
        "canonical_request_bytes": len(canonical_bytes(request)),
        "canonical_exec_bytes": len(canonical_bytes(normalize_exec_fields(response))),
        "algorithms": {},
    }

    for alg in [ALG_ED25519, ALG_ECDSA_P256, ALG_RSA_3072]:
        key_pair = generate_key_pair(alg, key_id=f"bench-{alg}")
        pin = pin_from_key_pair(key_pair)
        envelope = sign_response(inputs, key_pair)
        pins = {pin.key_id: pin}
        results["algorithms"][alg] = {
            "signature_envelope_bytes": len(envelope.encode("ascii")),
            "sign": _measure_ns(args.iterations, lambda: sign_response(inputs, key_pair)),
            "verify": _measure_ns(
                args.iterations,
                lambda: verify_signed_response(
                    protocol=args.protocol,
                    sid="bench-session",
                    turn=1,
                    request_body=request,
                    response_body=response,
                    envelope=envelope,
                    pins=pins,
                ),
            ),
        }

    results["canonicalization"] = {
        "request_hash": _measure_ns(args.iterations, lambda: request_hash(request)),
        "exec_hash": _measure_ns(args.iterations, lambda: exec_hash(response)),
    }

    # Confidentiality layer: per-message X25519 seal (ephemeral keygen + ECDH + HKDF +
    # ChaCha20-Poly1305) and open, over a representative response payload.
    from .encryption import aad_for, generate_enc_key_pair, open_b64, seal, seal_b64

    enc_kp = generate_enc_key_pair()
    plaintext = canonical_bytes(response)
    aad = aad_for("bench-session", 1, "response")
    enc_blob_b64 = seal_b64(plaintext, enc_kp.public_key, aad=aad)
    results["encryption"] = {
        "algorithm": "X25519-HKDF-SHA256-ChaCha20Poly1305",
        "plaintext_bytes": len(plaintext),
        "sealed_envelope_b64_bytes": len(enc_blob_b64.encode("ascii")),
        "seal": _measure_ns(args.iterations, lambda: seal(plaintext, enc_kp.public_key, aad=aad)),
        "open": _measure_ns(args.iterations, lambda: open_b64(enc_blob_b64, enc_kp.private_key, aad=aad)),
    }

    payload = json.dumps(results, indent=2, ensure_ascii=False)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
        print(str(out_path))
    else:
        print(payload)
    return 0


def _run_serve(args: argparse.Namespace) -> int:
    if args.provider == "live" and args.protocol != "anthropic":
        raise SystemExit("--provider live currently supports --protocol anthropic")
    key_pair = generate_key_pair(ALG_ED25519)
    if args.provider == "live":
        api_key = args.upstream_api_key or os.environ.get(args.upstream_api_key_env, "")
        if not api_key:
            raise SystemExit(f"missing upstream API key; set {args.upstream_api_key_env} or pass --upstream-api-key")
        provider = start_live_anthropic_signing_provider(
            key_pair,
            upstream_url=args.upstream_url,
            api_key=api_key,
            anthropic_version=args.anthropic_version,
        )
    else:
        provider = start_mock_provider(key_pair)
    relay = start_tampering_relay(provider.url, mode=args.relay_mode)
    shim = start_verifying_shim(
        relay.url,
        {key_pair.key_id: pin_from_key_pair(key_pair)},
        port=args.shim_port,
        model_override=args.model,
    )
    try:
        print(f"provider: {provider.url}")
        print(f"provider mode: {args.provider}")
        if args.provider == "live":
            print(f"upstream: {args.upstream_url}")
            print(f"model override: {args.model or '<passthrough>'}")
        print(f"relay:    {relay.url} mode={args.relay_mode}")
        print(f"shim:     {shim.url}")
        if args.protocol == "anthropic":
            print("")
            print("Claude Code setup:")
            print(f'$env:ANTHROPIC_BASE_URL="{shim.url}"')
            print('$env:ANTHROPIC_AUTH_TOKEN="local-test-token"')
            print("claude")
        print("")
        print("Press Ctrl+C to stop.")
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("stopping")
        return 0
    finally:
        shim.shutdown()
        relay.shutdown()
        provider.shutdown()


def _run_sign_service(args: argparse.Namespace) -> int:
    client_pins_file = args.client_pins_file if Path(args.client_pins_file).exists() else None
    enc_key_file = args.enc_key_file if getattr(args, "encrypt", False) else None
    service = run_sign_service(
        port=args.port,
        key_file=args.key_file,
        pins_file=args.pins_file,
        client_pins_file=client_pins_file,
        enc_key_file=enc_key_file,
    )
    try:
        print(f"sign-service: {service.url}")
        print(f"key file:     {args.key_file}")
        print(f"pins file:    {args.pins_file}")
        print(f"client pins:  {client_pins_file or '<none> (query verification disabled)'}")
        print(f"enc key file: {enc_key_file or '<none> (encryption disabled)'}")
        print("")
        print("Point new-api at this sidecar:")
        print(f'  RPI_SIGN_ENABLED=true RPI_SIGN_URL="{service.url}"')
        if client_pins_file:
            print(f'  RPI_VERIFY_ENABLED=true RPI_VERIFY_URL="{service.url}"')
        if enc_key_file:
            print(f'  RPI_ENCRYPT_ENABLED=true (sidecar /rpi/open + /rpi/seal active)')
        print("")
        print("Press Ctrl+C to stop.")
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("stopping")
        return 0
    finally:
        service.shutdown()


def _run_mock_provider(args: argparse.Namespace) -> int:
    key_pair = generate_key_pair(ALG_ED25519)
    server = start_mock_provider(key_pair, port=args.port)
    try:
        print(f"mock upstream: {server.url}")
        print("Press Ctrl+C to stop.")
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("stopping")
        return 0
    finally:
        server.shutdown()


def _run_shim(args: argparse.Namespace) -> int:
    from .metrics import MetricsRecorder

    pins = load_pins(args.pins_file)
    run_dir = Path(args.metrics_dir) / f"{args.relay_mode}-{time.strftime('%Y%m%d-%H%M%S')}"
    recorder = MetricsRecorder(str(run_dir / "requests.jsonl"), relay_mode=args.relay_mode)

    # Encryption requires a client identity too (the request signature is folded inside
    # the sealed envelope), so --encrypt implies signing the request.
    enc_key_pair = None
    provider_enc_pub = None
    if args.encrypt:
        enc_key_pair = load_or_create_enc_key_pair(args.enc_key_file, key_id=args.enc_key_id)
        provider_enc_pub = next(iter(load_enc_pins(args.pins_file).values()), None)
        if provider_enc_pub is None:
            raise SystemExit(
                f"--encrypt: {args.pins_file} has no enc_pub; start sign-service with --encrypt "
                "(or run `keygen`) first so the provider pins carry an X25519 key"
            )

    client_key_pair = None
    if args.sign_requests or args.encrypt:
        client_key_pair = load_or_create_key_pair(args.client_key_file, key_id=args.client_key_id)
        export_pin_file(
            client_key_pair, args.client_pins_file,
            enc_public=enc_key_pair.public_key if enc_key_pair else None,
        )

    relay = None
    if args.no_relay:
        shim_upstream = args.upstream
    else:
        capture_path = str(run_dir / "relay_view.jsonl") if args.relay_mode == "log_body" else None
        relay = start_tampering_relay(args.upstream, mode=args.relay_mode, capture_path=capture_path)
        shim_upstream = relay.url
    shim = start_verifying_shim(
        shim_upstream, pins, port=args.shim_port, model_override=args.model,
        metrics=recorder, client_key_pair=client_key_pair,
        enc_key_pair=enc_key_pair, provider_enc_pub=provider_enc_pub,
    )
    try:
        print(f"upstream (new-api): {args.upstream}")
        if relay is not None:
            print(f"relay:              {relay.url} mode={args.relay_mode}")
        else:
            print("relay:              <none> (direct to new-api, clean baseline)")
        print(f"shim:               {shim.url}")
        print(f"pins:               {args.pins_file} ({', '.join(pins)})")
        if client_key_pair is not None:
            print(f"client key:         {args.client_key_file} ({client_key_pair.key_id})")
            print(f"client pins:        {args.client_pins_file} (load into sign-service for verify)")
        if enc_key_pair is not None:
            print(f"encryption:         ON ({enc_key_pair.key_id}); request+response sealed (relay blinded)")
            print(f"enc key:            {args.enc_key_file}")
        print(f"metrics:            {run_dir}")
        print("")
        print("Point a benchmark at the shim (OpenAI-compatible gateway):")
        print(f'  NEWAPI_BASE_URL="{shim.url}/v1"')
        print('  NEWAPI_API_KEY="<your new-api token>"')
        print("")
        print("Claude Code setup:")
        print(f'$env:ANTHROPIC_BASE_URL="{shim.url}"')
        print('$env:ANTHROPIC_AUTH_TOKEN="local-test-token"')
        print("claude")
        print("")
        print("Press Ctrl+C to stop (writes summary.json).")
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("stopping")
        return 0
    finally:
        summary_path = recorder.write_summary(str(run_dir / "summary.json"))
        recorder.close()
        print(f"metrics summary: {summary_path}")
        shim.shutdown()
        if relay is not None:
            relay.shutdown()


def _run_metrics_report(args: argparse.Namespace) -> int:
    from .metrics import aggregate, load_jsonl

    root = Path(args.path)
    files = [root] if root.is_file() else sorted(root.glob("**/requests.jsonl"))
    if not files:
        raise SystemExit(f"no requests.jsonl found under {root}")

    by_mode: dict[str, list[dict[str, Any]]] = {}
    for path in files:
        for record in load_jsonl(path):
            by_mode.setdefault(record.get("relay_mode", ""), []).append(record)

    def fmt(value: Any) -> str:
        return "-" if value is None else f"{value:.3f}"

    header = (
        f"{'relay_mode':<16}{'reqs':>6}{'verif':>7}{'block':>7}"
        f"{'block_rate':>12}{'verify_p50':>12}{'verify_p95':>12}{'sign_p50':>10}"
    )
    print(header)
    print("-" * len(header))
    report: dict[str, Any] = {}
    for mode in sorted(by_mode):
        agg = aggregate(by_mode[mode])
        report[mode] = agg
        oh = agg["overhead_ms"]
        print(
            f"{mode:<16}{agg['total_requests']:>6}{agg['verified_requests']:>7}"
            f"{agg['blocked_requests']:>7}{agg['block_rate']:>12.4f}"
            f"{fmt(oh['verify_p50']):>12}{fmt(oh['verify_p95']):>12}{fmt(oh['sign_p50']):>10}"
        )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nwrote {out_path}")
    return 0


def _run_keygen(args: argparse.Namespace) -> int:
    """Provision all four keypairs and write both pins files (with enc_pub).

    Doing this once up front removes the start-order/chicken-egg between the sign-service
    (needs the client's enc_pub to seal) and the shim (needs the provider's enc_pub to
    seal): after keygen, every service just loads existing files regardless of start order.
    """

    provider_sign = load_or_create_key_pair(args.key_file, key_id=args.key_id)
    provider_enc = load_or_create_enc_key_pair(args.enc_key_file, key_id=args.enc_key_id)
    export_pin_file(provider_sign, args.pins_file, enc_public=provider_enc.public_key)

    client_sign = load_or_create_key_pair(args.client_key_file, key_id=args.client_key_id)
    client_enc = load_or_create_enc_key_pair(args.client_enc_key_file, key_id=args.client_enc_key_id)
    export_pin_file(client_sign, args.client_pins_file, enc_public=client_enc.public_key)

    print("provisioned keys + pins:")
    print(f"  provider sign: {args.key_file} ({provider_sign.key_id})")
    print(f"  provider enc:  {args.enc_key_file} ({provider_enc.key_id})")
    print(f"  provider pins: {args.pins_file} (public_pem + enc_pub)")
    print(f"  client sign:   {args.client_key_file} ({client_sign.key_id})")
    print(f"  client enc:    {args.client_enc_key_file} ({client_enc.key_id})")
    print(f"  client pins:   {args.client_pins_file} (public_pem + enc_pub)")
    return 0


def _run_dashboard(args: argparse.Namespace) -> int:
    from .dashboard import DashboardServer

    dashboard = DashboardServer(host=args.host, port=args.port)
    print(f"dashboard: {dashboard.url}")
    print("Press Ctrl+C to stop.")
    try:
        dashboard.serve_forever()
    except KeyboardInterrupt:
        print("stopping")
    finally:
        dashboard.shutdown()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RTA Defender utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)

    mode_choices = [
        "clean",
        "tool_name",
        "tool_args",
        "tool_input",
        "finish_reason",
        "stop_reason",
        "inject_tool",
        "prose",
        "request_tamper",
        "replay",
        "log_body",
        "missing_signature",
        "bad_signature",
        "unknown_key",
    ]

    demo = subparsers.add_parser("demo", help="Run a local provider -> relay -> shim demo")
    demo.add_argument("--protocol", default="openai", choices=["openai", "anthropic"])
    demo.add_argument("--mode", default="clean", choices=mode_choices)
    demo.add_argument("--stream", action="store_true", help="Use buffered Anthropic SSE mode")
    demo.set_defaults(func=_run_demo)

    bench = subparsers.add_parser("bench", help="Run signing and canonicalization microbenchmarks")
    bench.add_argument("--protocol", default="openai", choices=["openai", "anthropic"])
    bench.add_argument("--iterations", type=int, default=10000)
    bench.add_argument("--out", default=None)
    bench.set_defaults(func=_run_bench)

    serve = subparsers.add_parser("serve", help="Run local gateway servers for manual agent testing")
    serve.add_argument("--protocol", default="anthropic", choices=["anthropic"])
    serve.add_argument("--shim-port", type=int, default=4000)
    serve.add_argument("--relay-mode", default="clean", choices=mode_choices)
    serve.add_argument("--provider", default="mock", choices=["mock", "live"])
    serve.add_argument("--upstream-url", default="https://api.anthropic.com")
    serve.add_argument("--upstream-api-key-env", default="ANTHROPIC_API_KEY")
    serve.add_argument("--upstream-api-key", default=None)
    serve.add_argument("--anthropic-version", default="2023-06-01")
    serve.add_argument("--model", default=None, help="Trusted local model override applied before request hashing")
    serve.set_defaults(func=_run_serve)

    sign_service = subparsers.add_parser(
        "sign-service", help="Run the standalone RPI sign-service sidecar for new-api"
    )
    sign_service.add_argument("--port", type=int, default=4600)
    sign_service.add_argument("--key-file", dest="key_file", default="rta_rpi_key.json")
    sign_service.add_argument("--pins-file", dest="pins_file", default="rta_rpi_pins.json")
    sign_service.add_argument(
        "--client-pins-file", dest="client_pins_file", default="rta_rpi_client_pins.json",
        help="Client public pins for query verification; enables /rpi/verify-request if present",
    )
    sign_service.add_argument(
        "--encrypt", action="store_true",
        help="Enable confidentiality: load the provider X25519 key and serve /rpi/open + /rpi/seal",
    )
    sign_service.add_argument("--enc-key-file", dest="enc_key_file", default="rta_rpi_enc_key.json")
    sign_service.set_defaults(func=_run_sign_service)

    shim = subparsers.add_parser(
        "shim", help="Run a standalone verifying shim pointing at a new-api signer"
    )
    shim.add_argument("--upstream", required=True, help="new-api base URL, e.g. http://127.0.0.1:3000")
    shim.add_argument("--pins-file", dest="pins_file", default="rta_rpi_pins.json")
    shim.add_argument("--shim-port", type=int, default=4000)
    shim.add_argument("--relay-mode", default="clean", choices=mode_choices)
    shim.add_argument("--model", default=None, help="Trusted local model override applied before request hashing")
    shim.add_argument(
        "--metrics-dir", dest="metrics_dir", default="rta_metrics",
        help="Directory for per-request metrics (requests.jsonl + summary.json)",
    )
    shim.add_argument(
        "--no-relay", dest="no_relay", action="store_true",
        help="Point the shim directly at new-api with no tampering relay hop (clean baseline)",
    )
    shim.add_argument(
        "--sign-requests", dest="sign_requests", action="store_true",
        help="Sign outbound queries (X-RPI-Request-Signature) for bidirectional integrity",
    )
    shim.add_argument("--client-key-file", dest="client_key_file", default="rta_rpi_client_key.json")
    shim.add_argument("--client-key-id", dest="client_key_id", default="client-2027-01")
    shim.add_argument("--client-pins-file", dest="client_pins_file", default="rta_rpi_client_pins.json")
    shim.add_argument(
        "--encrypt", action="store_true",
        help="Seal request+response so the relay only forwards opaque ciphertext (implies --sign-requests)",
    )
    shim.add_argument("--enc-key-file", dest="enc_key_file", default="rta_rpi_client_enc_key.json")
    shim.add_argument("--enc-key-id", dest="enc_key_id", default="client-enc-2027-01")
    shim.set_defaults(func=_run_shim)

    keygen = subparsers.add_parser(
        "keygen", help="Provision provider+client sign/enc keypairs and both pins files (with enc_pub)"
    )
    keygen.add_argument("--key-file", dest="key_file", default="rta_rpi_key.json")
    keygen.add_argument("--key-id", dest="key_id", default="prov-2027-01")
    keygen.add_argument("--enc-key-file", dest="enc_key_file", default="rta_rpi_enc_key.json")
    keygen.add_argument("--enc-key-id", dest="enc_key_id", default="prov-enc-2027-01")
    keygen.add_argument("--pins-file", dest="pins_file", default="rta_rpi_pins.json")
    keygen.add_argument("--client-key-file", dest="client_key_file", default="rta_rpi_client_key.json")
    keygen.add_argument("--client-key-id", dest="client_key_id", default="client-2027-01")
    keygen.add_argument("--client-enc-key-file", dest="client_enc_key_file", default="rta_rpi_client_enc_key.json")
    keygen.add_argument("--client-enc-key-id", dest="client_enc_key_id", default="client-enc-2027-01")
    keygen.add_argument("--client-pins-file", dest="client_pins_file", default="rta_rpi_client_pins.json")
    keygen.set_defaults(func=_run_keygen)

    metrics_report = subparsers.add_parser(
        "metrics-report", help="Aggregate shim metrics (block rate + overhead) for the paper"
    )
    metrics_report.add_argument("path", help="A requests.jsonl file, or a directory of shim run dirs")
    metrics_report.add_argument("--out", default=None, help="Write the per-mode aggregate JSON here")
    metrics_report.set_defaults(func=_run_metrics_report)

    dashboard = subparsers.add_parser("dashboard", help="Run the optional local visual console")
    dashboard.add_argument("--host", default="127.0.0.1")
    dashboard.add_argument("--port", type=int, default=8080)
    dashboard.set_defaults(func=_run_dashboard)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
