package rpi

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"

	"github.com/QuantumNous/new-api/common"
)

// RequestSignatureHeader carries the client query envelope (the request
// direction), distinct from the response-side X-RPI-Signature.
const RequestSignatureHeader = "X-RPI-Request-Signature"

type verifyRequest struct {
	Protocol    string          `json:"protocol"`
	Sid         string          `json:"sid"`
	Turn        int             `json:"turn"`
	RequestBody json.RawMessage `json:"request_body"`
	Signature   string          `json:"signature"`
}

type verifyResponse struct {
	Ok    bool   `json:"ok"`
	Code  string `json:"code"`
	KeyID string `json:"key_id"`
}

// VerifyRequest asks the sidecar to verify a client query signature against the
// pinned client public key. It returns ok=false with a stable code when the
// signature is invalid/tampered, and a non-nil error only on transport/decode
// failures (sidecar unreachable, bad response) so the caller can distinguish a
// rejected query from an unavailable verifier.
func VerifyRequest(ctx context.Context, verifyURL, protocol, sid string, turn int, requestJSON []byte, signature string) (bool, string, error) {
	payload := verifyRequest{
		Protocol:    protocol,
		Sid:         sid,
		Turn:        turn,
		RequestBody: json.RawMessage(requestJSON),
		Signature:   signature,
	}
	body, err := common.Marshal(payload)
	if err != nil {
		return false, "", fmt.Errorf("rpi: marshal verify request: %w", err)
	}

	endpoint := strings.TrimRight(verifyURL, "/") + "/rpi/verify-request"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return false, "", fmt.Errorf("rpi: new verify request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := sidecarClient.Do(req)
	if err != nil {
		return false, "", fmt.Errorf("rpi: call verify-service: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return false, "", fmt.Errorf("rpi: verify-service status %d", resp.StatusCode)
	}
	var out verifyResponse
	if err := common.DecodeJson(resp.Body, &out); err != nil {
		return false, "", fmt.Errorf("rpi: decode verify-service response: %w", err)
	}
	return out.Ok, out.Code, nil
}
