package middleware

import (
	"encoding/base64"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/relay/rpi"

	"github.com/gin-gonic/gin"
)

// stubCrypto serves /rpi/open and /rpi/seal. open returns the given inner JSON (as
// plaintext_b64); seal returns a fixed ciphertext.
func stubCrypto(t *testing.T, innerJSON string) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/rpi/open"):
			pt := base64.RawURLEncoding.EncodeToString([]byte(innerJSON))
			_, _ = w.Write([]byte(`{"ok":true,"plaintext_b64":"` + pt + `"}`))
		case strings.HasSuffix(r.URL.Path, "/rpi/seal"):
			_, _ = w.Write([]byte(`{"ok":true,"ciphertext_b64":"SEALED-CIPHERTEXT"}`))
		case strings.HasSuffix(r.URL.Path, "/rpi/sign"):
			_, _ = w.Write([]byte(`{"signature":"ENV.SIG"}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
}

func TestRpiDecrypt_OpensRequestAndReinjectsSignature(t *testing.T) {
	// Selective-field: only the content (messages) is sealed; model rides in cleartext.
	inner := `{"rpi_fields":{"messages":[{"role":"user","content":"hi"}]},"rpi_sig":"REQ.BIND.SIG"}`
	sidecar := stubCrypto(t, inner)
	defer sidecar.Close()
	t.Setenv("RPI_ENCRYPT_ENABLED", "true")
	t.Setenv("RPI_ENCRYPT_URL", sidecar.URL)

	gin.SetMode(gin.TestMode)
	r := gin.New()
	r.Use(RpiDecrypt())
	var sawBody string
	var sawSig string
	var sawFlag bool
	var sawEncHeader string
	r.POST("/v1/chat/completions", func(c *gin.Context) {
		seeker, err := common.GetRequestBody(c)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": "body"})
			return
		}
		buf := make([]byte, 4096)
		n, _ := seeker.(interface{ Read([]byte) (int, error) }).Read(buf)
		sawBody = string(buf[:n])
		sawSig = c.Request.Header.Get(rpi.RequestSignatureHeader)
		sawFlag = c.GetBool(rpiEncryptResponseKey)
		sawEncHeader = c.Request.Header.Get(rpi.EncryptedHeader)
		c.JSON(http.StatusOK, gin.H{"id": "r"})
	})

	w := do(r, "/v1/chat/completions", `{"model":"gpt-4o","rpi_enc":"OPAQUE"}`, map[string]string{
		rpi.EncryptedHeader: "1",
	})
	if w.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", w.Code, w.Body.String())
	}
	if !strings.Contains(sawBody, `"model":"gpt-4o"`) || !strings.Contains(sawBody, `"messages"`) || strings.Contains(sawBody, "rpi_enc") {
		t.Fatalf("handler did not see reconstructed plaintext body (cleartext model + sealed messages): %q", sawBody)
	}
	if sawSig != "REQ.BIND.SIG" {
		t.Fatalf("request signature not re-injected: %q", sawSig)
	}
	if !sawFlag {
		t.Fatal("rpiEncryptResponseKey flag not set")
	}
	if sawEncHeader != "" {
		t.Fatalf("encrypted marker should be consumed, got %q", sawEncHeader)
	}
}

func TestRpiDecrypt_DisabledNoop(t *testing.T) {
	t.Setenv("RPI_ENCRYPT_ENABLED", "false")
	gin.SetMode(gin.TestMode)
	r := gin.New()
	r.Use(RpiDecrypt())
	ran := false
	r.POST("/v1/chat/completions", func(c *gin.Context) {
		ran = true
		c.JSON(http.StatusOK, gin.H{"id": "r"})
	})
	w := do(r, "/v1/chat/completions", `{"rpi_enc":"x"}`, map[string]string{rpi.EncryptedHeader: "1"})
	if w.Code != http.StatusOK || !ran {
		t.Fatalf("disabled decrypt must be a noop: status=%d ran=%v", w.Code, ran)
	}
}

func TestRpiSign_ResealsResponseWhenFlagged(t *testing.T) {
	sidecar := stubCrypto(t, "")
	defer sidecar.Close()
	t.Setenv("RPI_SIGN_ENABLED", "true")
	t.Setenv("RPI_SIGN_URL", sidecar.URL)
	t.Setenv("RPI_ENCRYPT_ENABLED", "true")
	t.Setenv("RPI_ENCRYPT_URL", sidecar.URL)

	gin.SetMode(gin.TestMode)
	r := gin.New()
	r.Use(func(c *gin.Context) { c.Set(rpiEncryptResponseKey, true); c.Next() })
	r.Use(RpiSign())
	r.POST("/v1/chat/completions", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{"id": "resp-1", "choices": []gin.H{{"index": 0}}})
	})

	w := do(r, "/v1/chat/completions", `{"model":"gpt-4o"}`, nil)
	if w.Code != http.StatusOK {
		t.Fatalf("status=%d", w.Code)
	}
	if !strings.Contains(w.Body.String(), `"rpi_enc":"SEALED-CIPHERTEXT"`) {
		t.Fatalf("response not resealed: %s", w.Body.String())
	}
	if w.Header().Get(rpi.EncryptedHeader) != "1" {
		t.Fatal("expected X-RPI-Encrypted on resealed response")
	}
	if w.Header().Get(rpi.SignatureHeader) != "" {
		t.Fatal("cleartext signature header must be suppressed when sealed")
	}
}
