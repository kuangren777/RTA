import unittest

from rta_defender.canonical import canonical_dumps, parse_json_if_possible, sha256_b64url


class CanonicalTests(unittest.TestCase):
    def test_key_order_and_whitespace_are_stable(self):
        left = {"b": 2, "a": {"z": True, "m": [3, 1]}}
        right = {"a": {"m": [3, 1], "z": True}, "b": 2}
        self.assertEqual(canonical_dumps(left), canonical_dumps(right))
        self.assertEqual(sha256_b64url(left), sha256_b64url(right))

    def test_openai_arguments_json_string_is_parsed(self):
        one = {"arguments": parse_json_if_possible('{"b":2,"a":1}')}
        two = {"arguments": parse_json_if_possible('{\n  "a": 1,\n  "b": 2\n}')}
        self.assertEqual(sha256_b64url(one), sha256_b64url(two))


if __name__ == "__main__":
    unittest.main()
