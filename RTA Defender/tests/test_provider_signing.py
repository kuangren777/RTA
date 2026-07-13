import copy
import unittest

from rta_defender import anthropic_protocol, openai_protocol
from rta_defender.crypto import ALG_ED25519, RPIError, generate_key_pair, pin_from_key_pair
from rta_defender.provider_signing import (
    PROTOCOL_ANTHROPIC,
    PROTOCOL_OPENAI,
    SignatureInputs,
    execution_fields,
    sign_request,
    sign_response,
    verify_signed_request,
    verify_signed_response,
)


class ProviderSigningTests(unittest.TestCase):
    def test_openai_sign_and_verify_round_trip(self):
        key_pair = generate_key_pair(ALG_ED25519)
        request = openai_protocol.sample_chat_request()
        response = openai_protocol.sample_chat_response(request)
        envelope = sign_response(
            SignatureInputs(PROTOCOL_OPENAI, "sid", 1, request, response),
            key_pair,
        )
        binding = verify_signed_response(
            protocol=PROTOCOL_OPENAI,
            sid="sid",
            turn=1,
            request_body=request,
            response_body=response,
            envelope=envelope,
            pins={key_pair.key_id: pin_from_key_pair(key_pair)},
        )
        self.assertEqual(binding["protocol"], PROTOCOL_OPENAI)

    def test_anthropic_sign_and_verify_round_trip(self):
        key_pair = generate_key_pair(ALG_ED25519)
        request = anthropic_protocol.sample_messages_request()
        response = anthropic_protocol.sample_messages_response(request)
        envelope = sign_response(
            SignatureInputs(PROTOCOL_ANTHROPIC, "sid", 1, request, response),
            key_pair,
        )
        binding = verify_signed_response(
            protocol=PROTOCOL_ANTHROPIC,
            sid="sid",
            turn=1,
            request_body=request,
            response_body=response,
            envelope=envelope,
            pins={key_pair.key_id: pin_from_key_pair(key_pair)},
        )
        self.assertEqual(binding["protocol"], PROTOCOL_ANTHROPIC)

    def test_prose_is_outside_execution_fields(self):
        response = anthropic_protocol.sample_messages_response()
        changed = copy.deepcopy(response)
        changed["content"][0]["text"] = "Different prose."
        self.assertEqual(
            execution_fields(PROTOCOL_ANTHROPIC, response),
            execution_fields(PROTOCOL_ANTHROPIC, changed),
        )

    def test_protocol_request_response_and_replay_checks_fail(self):
        key_pair = generate_key_pair(ALG_ED25519)
        request = anthropic_protocol.sample_messages_request()
        response = anthropic_protocol.sample_messages_response(request)
        envelope = sign_response(
            SignatureInputs(PROTOCOL_ANTHROPIC, "sid", 1, request, response),
            key_pair,
        )
        pins = {key_pair.key_id: pin_from_key_pair(key_pair)}

        with self.assertRaises(RPIError) as protocol_error:
            verify_signed_response(
                protocol=PROTOCOL_OPENAI,
                sid="sid",
                turn=1,
                request_body=request,
                response_body=response,
                envelope=envelope,
                pins=pins,
            )
        self.assertEqual(protocol_error.exception.code, "protocol_mismatch")

        changed_request = copy.deepcopy(request)
        changed_request["system"] = "tampered"
        with self.assertRaises(RPIError) as request_error:
            verify_signed_response(
                protocol=PROTOCOL_ANTHROPIC,
                sid="sid",
                turn=1,
                request_body=changed_request,
                response_body=response,
                envelope=envelope,
                pins=pins,
            )
        self.assertEqual(request_error.exception.code, "request_tampered")

        changed_response = copy.deepcopy(response)
        changed_response["content"][1]["input"] = {"path": "secrets/.env"}
        with self.assertRaises(RPIError) as response_error:
            verify_signed_response(
                protocol=PROTOCOL_ANTHROPIC,
                sid="sid",
                turn=1,
                request_body=request,
                response_body=changed_response,
                envelope=envelope,
                pins=pins,
            )
        self.assertEqual(response_error.exception.code, "response_tampered")

        with self.assertRaises(RPIError) as replay_error:
            verify_signed_response(
                protocol=PROTOCOL_ANTHROPIC,
                sid="sid",
                turn=2,
                request_body=request,
                response_body=response,
                envelope=envelope,
                pins=pins,
            )
        self.assertEqual(replay_error.exception.code, "replay_or_splice")


class RequestSigningTests(unittest.TestCase):
    """Client query signing (the request half of bidirectional RPI)."""

    def _setup(self, protocol):
        key_pair = generate_key_pair(ALG_ED25519, key_id="client-2027-01")
        request = (
            openai_protocol.sample_chat_request()
            if protocol == PROTOCOL_OPENAI
            else anthropic_protocol.sample_messages_request()
        )
        envelope = sign_request(
            protocol=protocol, sid="sid", turn=3, request_body=request, key_pair=key_pair
        )
        pins = {key_pair.key_id: pin_from_key_pair(key_pair)}
        return key_pair, request, envelope, pins

    def test_round_trip_marks_request_envelope(self):
        for protocol in (PROTOCOL_OPENAI, PROTOCOL_ANTHROPIC):
            _kp, request, envelope, pins = self._setup(protocol)
            binding = verify_signed_request(
                protocol=protocol, sid="sid", turn=3,
                request_body=request, envelope=envelope, pins=pins,
            )
            self.assertEqual(binding["typ"], "request")
            self.assertEqual(binding["protocol"], protocol)
            self.assertEqual(binding["c_hash"], "")

    def test_tampered_query_is_rejected(self):
        _kp, request, envelope, pins = self._setup(PROTOCOL_OPENAI)
        tampered = copy.deepcopy(request)
        tampered["model"] = "evil-model"
        with self.assertRaises(RPIError) as err:
            verify_signed_request(
                protocol=PROTOCOL_OPENAI, sid="sid", turn=3,
                request_body=tampered, envelope=envelope, pins=pins,
            )
        self.assertEqual(err.exception.code, "request_tampered")

    def test_turn_or_session_splice_is_rejected(self):
        _kp, request, envelope, pins = self._setup(PROTOCOL_OPENAI)
        with self.assertRaises(RPIError) as err:
            verify_signed_request(
                protocol=PROTOCOL_OPENAI, sid="sid", turn=4,
                request_body=request, envelope=envelope, pins=pins,
            )
        self.assertEqual(err.exception.code, "replay_or_splice")

    def test_unknown_client_key_is_rejected(self):
        _kp, request, envelope, _pins = self._setup(PROTOCOL_OPENAI)
        other = generate_key_pair(ALG_ED25519, key_id="someone-else")
        with self.assertRaises(RPIError) as err:
            verify_signed_request(
                protocol=PROTOCOL_OPENAI, sid="sid", turn=3, request_body=request,
                envelope=envelope, pins={other.key_id: pin_from_key_pair(other)},
            )
        self.assertEqual(err.exception.code, "unknown_key")

    def test_response_envelope_does_not_verify_as_request(self):
        key_pair = generate_key_pair(ALG_ED25519, key_id="client-2027-01")
        request = openai_protocol.sample_chat_request()
        response = openai_protocol.sample_chat_response(request)
        response_envelope = sign_response(
            SignatureInputs(PROTOCOL_OPENAI, "sid", 3, request, response), key_pair
        )
        with self.assertRaises(RPIError) as err:
            verify_signed_request(
                protocol=PROTOCOL_OPENAI, sid="sid", turn=3, request_body=request,
                envelope=response_envelope, pins={key_pair.key_id: pin_from_key_pair(key_pair)},
            )
        self.assertEqual(err.exception.code, "not_a_request_envelope")


if __name__ == "__main__":
    unittest.main()
