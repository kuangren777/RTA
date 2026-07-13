package rpi

// Confidentiality client for the shim <-> new-api hop. Like the signer, new-api holds no
// private key: it delegates sealing/opening to the Python sign-service sidecar
// (rta_defender.sign_service /rpi/open + /rpi/seal), which owns the X25519 keys. This keeps
// the single source of truth for the crypto (X25519 + HKDF-SHA256 + ChaCha20-Poly1305) in
// the canonical Python implementation, mirroring how Sign/VerifyRequest delegate.

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"net/http"
	"strings"

	"github.com/QuantumNous/new-api/common"
)

// EncryptedHeader marks a request/response body whose JSON is a sealed envelope
// {"rpi_enc": "<base64url>"} rather than the plaintext protocol body.
const EncryptedHeader = "X-RPI-Encrypted"

type openRequest struct {
	Sid           string `json:"sid"`
	Turn          int    `json:"turn"`
	CiphertextB64 string `json:"ciphertext_b64"`
}

type openResponse struct {
	Ok          bool   `json:"ok"`
	PlaintextB64 string `json:"plaintext_b64"`
	Code        string `json:"code"`
}

type sealRequest struct {
	Sid          string `json:"sid"`
	Turn         int    `json:"turn"`
	PlaintextB64 string `json:"plaintext_b64"`
}

type sealResponse struct {
	Ok            bool   `json:"ok"`
	CiphertextB64 string `json:"ciphertext_b64"`
}

// Open asks the sidecar to decrypt a request blob sealed to the provider, returning the
// recovered plaintext bytes. A cryptographic failure (tampered/garbled ciphertext, wrong
// turn/direction) returns a non-empty code with a nil error; transport/decode problems
// return an error so the caller can distinguish "rejected" from "verifier unavailable".
func Open(ctx context.Context, encURL, sid string, turn int, ciphertextB64 string) ([]byte, string, error) {
	body, err := common.Marshal(openRequest{Sid: sid, Turn: turn, CiphertextB64: ciphertextB64})
	if err != nil {
		return nil, "", fmt.Errorf("rpi: marshal open request: %w", err)
	}
	endpoint := strings.TrimRight(encURL, "/") + "/rpi/open"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, "", fmt.Errorf("rpi: new open request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := sidecarClient.Do(req)
	if err != nil {
		return nil, "", fmt.Errorf("rpi: call open-service: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, "", fmt.Errorf("rpi: open-service status %d", resp.StatusCode)
	}
	var out openResponse
	if err := common.DecodeJson(resp.Body, &out); err != nil {
		return nil, "", fmt.Errorf("rpi: decode open-service response: %w", err)
	}
	if !out.Ok {
		if out.Code == "" {
			out.Code = "decrypt_failed"
		}
		return nil, out.Code, nil
	}
	plaintext, err := base64.RawURLEncoding.DecodeString(out.PlaintextB64)
	if err != nil {
		return nil, "", fmt.Errorf("rpi: decode plaintext: %w", err)
	}
	return plaintext, "", nil
}

// Seal asks the sidecar to encrypt a response plaintext to the shim, returning the
// base64url envelope to place in {"rpi_enc": ...}.
func Seal(ctx context.Context, encURL, sid string, turn int, plaintext []byte) (string, error) {
	payload := sealRequest{Sid: sid, Turn: turn, PlaintextB64: base64.RawURLEncoding.EncodeToString(plaintext)}
	body, err := common.Marshal(payload)
	if err != nil {
		return "", fmt.Errorf("rpi: marshal seal request: %w", err)
	}
	endpoint := strings.TrimRight(encURL, "/") + "/rpi/seal"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("rpi: new seal request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := sidecarClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("rpi: call seal-service: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("rpi: seal-service status %d", resp.StatusCode)
	}
	var out sealResponse
	if err := common.DecodeJson(resp.Body, &out); err != nil {
		return "", fmt.Errorf("rpi: decode seal-service response: %w", err)
	}
	if !out.Ok || out.CiphertextB64 == "" {
		return "", fmt.Errorf("rpi: seal-service returned no ciphertext")
	}
	return out.CiphertextB64, nil
}
