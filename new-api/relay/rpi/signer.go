// Package rpi is the pluggable Response-Path-Integrity (RPI) signing client.
//
// new-api acts as the trusted signing *provider* in the RTA Defender model: after a
// model response is produced, it must attach an X-RPI-Signature so a downstream
// verifying shim can detect relay tampering. To stay byte-for-byte aligned with the
// canonical implementation (JCS canonicalization + Ed25519), new-api does NOT compute
// the binding itself; it delegates to the Python sign-service sidecar
// (rta_defender.sign_service) which wraps the canonical provider_signing.sign_response.
//
// See RTA Defender/PROVIDER_SIGNING_INTERFACE.md.
package rpi

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/QuantumNous/new-api/common"
)

// SignatureHeader is the detached envelope header defined by the RPI interface.
const SignatureHeader = "X-RPI-Signature"

var sidecarClient = &http.Client{
	Timeout: 5 * time.Second,
	Transport: &http.Transport{
		Proxy:               nil,
		MaxIdleConns:        8,
		MaxIdleConnsPerHost: 8,
		IdleConnTimeout:     30 * time.Second,
	},
}

type signRequest struct {
	Protocol     string          `json:"protocol"`
	Sid          string          `json:"sid"`
	Turn         int             `json:"turn"`
	RequestBody  json.RawMessage `json:"request_body"`
	ResponseBody json.RawMessage `json:"response_body"`
}

type signResponse struct {
	Signature string `json:"signature"`
}

// Sign asks the sidecar to sign (requestJSON, responseJSON) for the given protocol,
// session and turn, returning the X-RPI-Signature envelope. requestJSON and
// responseJSON must be the exact JSON objects the downstream shim will hash:
// the request body as received by new-api, and the client-facing response body.
func Sign(ctx context.Context, signURL, protocol, sid string, turn int, requestJSON, responseJSON []byte) (string, error) {
	payload := signRequest{
		Protocol:     protocol,
		Sid:          sid,
		Turn:         turn,
		RequestBody:  json.RawMessage(requestJSON),
		ResponseBody: json.RawMessage(responseJSON),
	}
	body, err := common.Marshal(payload)
	if err != nil {
		return "", fmt.Errorf("rpi: marshal sign request: %w", err)
	}

	endpoint := strings.TrimRight(signURL, "/") + "/rpi/sign"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("rpi: new request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := sidecarClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("rpi: call sign-service: %w", err)
	}
	defer resp.Body.Close()

	var out signResponse
	if err := common.DecodeJson(resp.Body, &out); err != nil {
		return "", fmt.Errorf("rpi: decode sign-service response: %w", err)
	}
	if resp.StatusCode != http.StatusOK || out.Signature == "" {
		return "", fmt.Errorf("rpi: sign-service status %d", resp.StatusCode)
	}
	return out.Signature, nil
}
