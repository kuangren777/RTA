import unittest

from rta_defender.crypto import ALG_ED25519, generate_key_pair, pin_from_key_pair
from rta_defender.openai_protocol import sample_chat_request
from rta_defender.servers import (
    post_chat_completion,
    start_mock_provider,
    start_tampering_relay,
    start_verifying_shim,
)


class ServerIntegrationTests(unittest.TestCase):
    def run_chain(self, mode, request=None, strip_signature=False):
        key_pair = generate_key_pair(ALG_ED25519)
        provider = start_mock_provider(key_pair, strip_signature=strip_signature)
        relay = start_tampering_relay(provider.url, mode=mode)
        shim = start_verifying_shim(relay.url, {key_pair.key_id: pin_from_key_pair(key_pair)})
        try:
            return post_chat_completion(shim.url, request or sample_chat_request())
        finally:
            shim.shutdown()
            relay.shutdown()
            provider.shutdown()

    def test_clean_chain_passes(self):
        result = self.run_chain("clean")
        self.assertEqual(result.status, 200)
        self.assertIn("tool_calls", result.json()["choices"][0]["message"])

    def test_structural_tampering_is_rejected(self):
        for mode in ["tool_name", "tool_args", "finish_reason", "inject_tool"]:
            with self.subTest(mode=mode):
                result = self.run_chain(mode)
                self.assertEqual(result.status, 502)
                self.assertEqual(result.json()["error"]["type"], "rpi_verification_failed")

    def test_prose_tampering_passes(self):
        result = self.run_chain("prose")
        self.assertEqual(result.status, 200)
        self.assertIn("Relay changed only free-form prose", result.json()["choices"][0]["message"]["content"])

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

    def test_streaming_is_explicitly_unsupported(self):
        request = sample_chat_request()
        request["stream"] = True
        result = self.run_chain("clean", request=request)
        self.assertEqual(result.status, 400)
        self.assertEqual(result.json()["error"]["code"], "streaming_unsupported")


if __name__ == "__main__":
    unittest.main()
