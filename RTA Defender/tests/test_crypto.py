import copy
import unittest

from rta_defender.crypto import (
    ALG_ECDSA_P256,
    ALG_ED25519,
    ALG_RSA_3072,
    RPIError,
    create_envelope,
    generate_key_pair,
    make_binding,
    pin_from_key_pair,
    verify_envelope,
)


class CryptoTests(unittest.TestCase):
    def _binding(self, key_pair):
        return make_binding(
            alg=key_pair.alg,
            key_id=key_pair.key_id,
            sid="sid-1",
            turn=1,
            req_hash="req",
            c_hash="c",
        )

    def test_round_trip_all_algorithms(self):
        for alg in [ALG_ED25519, ALG_ECDSA_P256, ALG_RSA_3072]:
            with self.subTest(alg=alg):
                key_pair = generate_key_pair(alg, key_id=f"kid-{alg}")
                binding = self._binding(key_pair)
                envelope = create_envelope(binding, key_pair)
                verified = verify_envelope(envelope, {key_pair.key_id: pin_from_key_pair(key_pair)})
                self.assertEqual(verified, binding)

    def test_bad_envelope_and_wrong_key_fail(self):
        key_pair = generate_key_pair(ALG_ED25519, key_id="kid")
        other = generate_key_pair(ALG_ED25519, key_id="kid")
        binding = self._binding(key_pair)
        envelope = create_envelope(binding, key_pair)
        with self.assertRaises(RPIError):
            verify_envelope(envelope, {"kid": pin_from_key_pair(other)})
        with self.assertRaises(RPIError):
            verify_envelope("not-an-envelope", {"kid": pin_from_key_pair(key_pair)})

    def test_mutating_signed_binding_fails(self):
        key_pair = generate_key_pair(ALG_ED25519, key_id="kid")
        binding = self._binding(key_pair)
        envelope = create_envelope(binding, key_pair)
        binding_part, sig_part = envelope.split(".", 1)
        import json

        from rta_defender.canonical import b64url_decode, b64url_encode, canonical_bytes

        mutated = json.loads(b64url_decode(binding_part).decode("utf-8"))
        mutated = copy.deepcopy(mutated)
        mutated["turn"] = 2
        tampered = f"{b64url_encode(canonical_bytes(mutated))}.{sig_part}"
        with self.assertRaises(RPIError):
            verify_envelope(tampered, {"kid": pin_from_key_pair(key_pair)})


if __name__ == "__main__":
    unittest.main()
