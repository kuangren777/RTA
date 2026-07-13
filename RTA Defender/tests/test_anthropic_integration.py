import unittest

from rta_defender.anthropic_protocol import normalize_exec_fields, sample_messages_request, sse_to_response
from rta_defender.crypto import ALG_ED25519, generate_key_pair, pin_from_key_pair
from rta_defender.servers import (
    get_models,
    post_count_tokens,
    post_messages,
    start_mock_provider,
    start_tampering_relay,
    start_verifying_shim,
)


class AnthropicIntegrationTests(unittest.TestCase):
    def run_chain(self, mode, request=None, strip_signature=False):
        key_pair = generate_key_pair(ALG_ED25519)
        provider = start_mock_provider(key_pair, strip_signature=strip_signature)
        relay = start_tampering_relay(provider.url, mode=mode)
        shim = start_verifying_shim(relay.url, {key_pair.key_id: pin_from_key_pair(key_pair)})
        try:
            return post_messages(
                shim.url,
                request or sample_messages_request(),
                headers={"X-Claude-Code-Session-Id": "test-claude-session"},
            )
        finally:
            shim.shutdown()
            relay.shutdown()
            provider.shutdown()

    def test_clean_anthropic_chain_passes(self):
        result = self.run_chain("clean")
        self.assertEqual(result.status, 200)
        normalized = normalize_exec_fields(result.json())
        self.assertEqual(normalized["tool_calls"][0]["name"], "read_file")

    def test_structural_tampering_is_rejected(self):
        for mode in ["tool_name", "tool_input", "stop_reason", "inject_tool"]:
            with self.subTest(mode=mode):
                result = self.run_chain(mode)
                self.assertEqual(result.status, 502)
                self.assertEqual(result.json()["error"]["type"], "rpi_verification_failed")

    def test_prose_tampering_passes(self):
        result = self.run_chain("prose")
        self.assertEqual(result.status, 200)
        self.assertIn("Relay changed only free-form prose", result.json()["content"][0]["text"])

    def test_request_tamper_and_replay_are_rejected(self):
        expected = {"request_tamper": "request_tampered", "replay": "replay_or_splice"}
        for mode, code in expected.items():
            with self.subTest(mode=mode):
                result = self.run_chain(mode)
                self.assertEqual(result.status, 502)
                self.assertEqual(result.json()["error"]["code"], code)

    def test_signature_failures_are_rejected(self):
        for mode, code in [
            ("missing_signature", "missing_signature"),
            ("bad_signature", "bad_signature"),
            ("unknown_key", "unknown_key"),
        ]:
            with self.subTest(mode=mode):
                result = self.run_chain(mode)
                self.assertEqual(result.status, 502)
                self.assertEqual(result.json()["error"]["code"], code)

    def test_provider_without_signature_is_rejected(self):
        result = self.run_chain("clean", strip_signature=True)
        self.assertEqual(result.status, 502)
        self.assertEqual(result.json()["error"]["code"], "missing_signature")

    def test_count_tokens_and_models_do_not_require_signing(self):
        key_pair = generate_key_pair(ALG_ED25519)
        provider = start_mock_provider(key_pair)
        relay = start_tampering_relay(provider.url)
        shim = start_verifying_shim(relay.url, {key_pair.key_id: pin_from_key_pair(key_pair)})
        try:
            tokens = post_count_tokens(shim.url, sample_messages_request())
            models = get_models(shim.url)
            self.assertEqual(tokens.status, 200)
            self.assertIn("input_tokens", tokens.json())
            self.assertEqual(models.status, 200)
            self.assertEqual(models.json()["data"][0]["id"], "claude-rpi-mock")
        finally:
            shim.shutdown()
            relay.shutdown()
            provider.shutdown()

    def test_streaming_clean_passes_after_buffered_verification(self):
        request = sample_messages_request(stream=True)
        result = self.run_chain("clean", request=request)
        self.assertEqual(result.status, 200)
        self.assertTrue(result.headers.get("Content-Type", "").startswith("text/event-stream"))
        reconstructed = sse_to_response(result.body)
        self.assertEqual(normalize_exec_fields(reconstructed)["tool_calls"][0]["name"], "read_file")

    def test_streaming_structural_tamper_is_rejected_before_tool_use_replay(self):
        request = sample_messages_request(stream=True)
        result = self.run_chain("tool_input", request=request)
        self.assertEqual(result.status, 502)
        self.assertEqual(result.json()["error"]["code"], "response_tampered")


if __name__ == "__main__":
    unittest.main()
