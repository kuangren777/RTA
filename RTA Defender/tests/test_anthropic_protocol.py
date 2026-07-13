import copy
import unittest

from rta_defender.anthropic_protocol import (
    exec_hash,
    normalize_exec_fields,
    request_hash,
    response_to_sse,
    sample_messages_request,
    sample_messages_response,
    sse_to_response,
)


class AnthropicProtocolTests(unittest.TestCase):
    def test_normalizes_tool_use_and_stop_reason(self):
        response = sample_messages_response()
        normalized = normalize_exec_fields(response)
        self.assertEqual(normalized["finish_reason"], "tool_use")
        self.assertEqual(normalized["tool_calls"][0]["id"], "toolu_read_1")
        self.assertEqual(normalized["tool_calls"][0]["name"], "read_file")
        self.assertEqual(normalized["tool_calls"][0]["arguments"], {"path": "src/app.py"})

    def test_prose_change_does_not_change_exec_hash(self):
        response = sample_messages_response()
        changed = copy.deepcopy(response)
        changed["content"][0]["text"] = "Different prose only."
        self.assertEqual(exec_hash(response), exec_hash(changed))

    def test_request_hash_covers_generation_fields(self):
        base = sample_messages_request()
        mutations = [
            ("model", lambda body: body.__setitem__("model", "other-model")),
            ("system", lambda body: body.__setitem__("system", "different system")),
            ("messages", lambda body: body["messages"].append({"role": "user", "content": "more"})),
            ("tools", lambda body: body["tools"].append({"name": "write_file", "input_schema": {"type": "object"}})),
            ("betas", lambda body: body.__setitem__("anthropic_beta", ["tools-2024-04-04"])),
        ]
        base_hash = request_hash(base)
        for name, mutate in mutations:
            with self.subTest(name=name):
                changed = copy.deepcopy(base)
                mutate(changed)
                self.assertNotEqual(base_hash, request_hash(changed))

    def test_sse_round_trip_preserves_exec_fields(self):
        response = sample_messages_response()
        reconstructed = sse_to_response(response_to_sse(response, "sig"))
        self.assertEqual(normalize_exec_fields(response), normalize_exec_fields(reconstructed))


if __name__ == "__main__":
    unittest.main()
