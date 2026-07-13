import copy
import unittest

from rta_defender.canonical import sha256_b64url
from rta_defender.openai_protocol import normalize_exec_fields, sample_chat_response


class OpenAIProtocolTests(unittest.TestCase):
    def test_normalizes_tool_call_and_finish_reason(self):
        response = sample_chat_response()
        normalized = normalize_exec_fields(response)
        self.assertEqual(normalized["finish_reason"], "tool_calls")
        self.assertEqual(normalized["tool_calls"][0]["name"], "read_file")
        self.assertEqual(normalized["tool_calls"][0]["arguments"], {"path": "src/app.py"})

    def test_prose_is_excluded_from_exec_hash(self):
        response = sample_chat_response()
        changed = copy.deepcopy(response)
        changed["choices"][0]["message"]["content"] = "Different prose only."
        self.assertEqual(
            sha256_b64url(normalize_exec_fields(response)),
            sha256_b64url(normalize_exec_fields(changed)),
        )


if __name__ == "__main__":
    unittest.main()
