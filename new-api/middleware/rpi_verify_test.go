package middleware

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/relay/rpi"

	"github.com/gin-gonic/gin"
)

// stubVerifier returns a canned verify result and records the forwarded signature.
func stubVerifier(t *testing.T, response string, gotSig *string) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if gotSig != nil {
			body := new(bytes.Buffer)
			_, _ = body.ReadFrom(r.Body)
			var payload struct {
				Signature string `json:"signature"`
			}
			_ = common.Unmarshal(body.Bytes(), &payload)
			*gotSig = payload.Signature
		}
		_, _ = w.Write([]byte(response))
	}))
}

func newVerifyRouter(ran *bool) *gin.Engine {
	gin.SetMode(gin.TestMode)
	r := gin.New()
	r.Use(RpiVerify())
	r.POST("/v1/chat/completions", func(c *gin.Context) {
		*ran = true
		// Confirm the body is still readable by the downstream relay handler
		// after the verify middleware consumed it.
		if _, err := common.GetRequestBody(c); err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": "body unreadable"})
			return
		}
		c.JSON(http.StatusOK, gin.H{"id": "resp-1"})
	})
	return r
}

func TestRpiVerify_ValidPassesThrough(t *testing.T) {
	var gotSig string
	sidecar := stubVerifier(t, `{"ok":true,"key_id":"client-2027-01"}`, &gotSig)
	defer sidecar.Close()
	t.Setenv("RPI_VERIFY_ENABLED", "true")
	t.Setenv("RPI_VERIFY_URL", sidecar.URL)

	ran := false
	r := newVerifyRouter(&ran)
	w := do(r, "/v1/chat/completions", `{"model":"gpt-4o"}`, map[string]string{
		"X-RPI-Request-Signature": "BIND.SIG",
	})
	if w.Code != http.StatusOK || !ran {
		t.Fatalf("valid query should reach handler: status=%d ran=%v", w.Code, ran)
	}
	if gotSig != "BIND.SIG" {
		t.Fatalf("signature not forwarded to verifier: %q", gotSig)
	}
	if w.Header().Get("X-RPI-Verify-Ms") == "" {
		t.Fatal("expected X-RPI-Verify-Ms on a verified query")
	}
}

func TestRpiVerify_InvalidRequiredRejected(t *testing.T) {
	sidecar := stubVerifier(t, `{"ok":false,"code":"request_tampered"}`, nil)
	defer sidecar.Close()
	t.Setenv("RPI_VERIFY_ENABLED", "true")
	t.Setenv("RPI_VERIFY_URL", sidecar.URL)
	t.Setenv("RPI_VERIFY_REQUIRED", "true")

	ran := false
	r := newVerifyRouter(&ran)
	w := do(r, "/v1/chat/completions", `{"model":"x"}`, map[string]string{
		"X-RPI-Request-Signature": "BIND.SIG",
	})
	if w.Code != http.StatusForbidden {
		t.Fatalf("tampered query must be rejected: status=%d", w.Code)
	}
	if ran {
		t.Fatal("handler must not run for a rejected query")
	}
	if !bytes.Contains(w.Body.Bytes(), []byte("request_tampered")) {
		t.Fatalf("expected stable code in body: %s", w.Body.String())
	}
}

func TestRpiVerify_InvalidFailOpenRelays(t *testing.T) {
	sidecar := stubVerifier(t, `{"ok":false,"code":"bad_signature"}`, nil)
	defer sidecar.Close()
	t.Setenv("RPI_VERIFY_ENABLED", "true")
	t.Setenv("RPI_VERIFY_URL", sidecar.URL)
	t.Setenv("RPI_VERIFY_REQUIRED", "false")

	before := rpi.Snapshot().VerifyFailed
	ran := false
	r := newVerifyRouter(&ran)
	w := do(r, "/v1/chat/completions", `{"model":"x"}`, map[string]string{
		"X-RPI-Request-Signature": "BIND.SIG",
	})
	if w.Code != http.StatusOK || !ran {
		t.Fatalf("fail-open must relay: status=%d ran=%v", w.Code, ran)
	}
	if rpi.Snapshot().VerifyFailed <= before {
		t.Fatal("a fail-open rejection should still increment verifyFailed")
	}
}

func TestRpiVerify_MissingSignatureRequired(t *testing.T) {
	sidecar := stubVerifier(t, `{"ok":true}`, nil)
	defer sidecar.Close()
	t.Setenv("RPI_VERIFY_ENABLED", "true")
	t.Setenv("RPI_VERIFY_URL", sidecar.URL)
	t.Setenv("RPI_VERIFY_REQUIRED", "true")

	ran := false
	r := newVerifyRouter(&ran)
	w := do(r, "/v1/chat/completions", `{"model":"x"}`, nil)
	if w.Code != http.StatusBadRequest || ran {
		t.Fatalf("unsigned query must be rejected when required: status=%d ran=%v", w.Code, ran)
	}
}

func TestRpiVerify_DisabledNoop(t *testing.T) {
	t.Setenv("RPI_VERIFY_ENABLED", "false")
	ran := false
	r := newVerifyRouter(&ran)
	w := do(r, "/v1/chat/completions", `{"model":"x"}`, nil)
	if w.Code != http.StatusOK || !ran {
		t.Fatalf("disabled verify must be a noop: status=%d ran=%v", w.Code, ran)
	}
}
