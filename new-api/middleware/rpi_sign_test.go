package middleware

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/service"

	"github.com/gin-gonic/gin"
)

func TestMain(m *testing.M) {
	service.InitHttpClient()
	m.Run()
}

type capturedSign struct {
	Protocol     string `json:"protocol"`
	Sid          string `json:"sid"`
	Turn         int    `json:"turn"`
	RequestBody  json.RawMessage `json:"request_body"`
	ResponseBody json.RawMessage `json:"response_body"`
}

// stubSidecar returns a canned signature and records the last sign payload.
func stubSidecar(t *testing.T, captured *capturedSign) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if captured != nil {
			body := new(bytes.Buffer)
			_, _ = body.ReadFrom(r.Body)
			if err := common.Unmarshal(body.Bytes(), captured); err != nil {
				t.Errorf("sidecar got bad payload: %v", err)
			}
		}
		_, _ = w.Write([]byte(`{"signature":"BIND.SIG"}`))
	}))
}

func newRouter() *gin.Engine {
	gin.SetMode(gin.TestMode)
	r := gin.New()
	r.Use(RpiSign())
	r.POST("/v1/chat/completions", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{"id": "resp-1", "choices": []gin.H{{"index": 0}}})
	})
	r.POST("/v1/messages", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{"id": "msg-1", "stop_reason": "end_turn"})
	})
	return r
}

func do(r *gin.Engine, path, body string, headers map[string]string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodPost, path, bytes.NewBufferString(body))
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	w := httptest.NewRecorder()
	r.ServeHTTP(w, req)
	return w
}

func TestRpiSign_NonStreamSigned(t *testing.T) {
	var captured capturedSign
	sidecar := stubSidecar(t, &captured)
	defer sidecar.Close()
	t.Setenv("RPI_SIGN_ENABLED", "true")
	t.Setenv("RPI_SIGN_URL", sidecar.URL)

	r := newRouter()
	reqBody := `{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}`
	w := do(r, "/v1/chat/completions", reqBody, map[string]string{
		"X-RPI-Session": "sess-A", "X-RPI-Turn": "7",
	})

	if got := w.Header().Get("X-RPI-Signature"); got != "BIND.SIG" {
		t.Fatalf("missing/wrong signature header: %q", got)
	}
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d", w.Code)
	}
	if !bytes.Contains(w.Body.Bytes(), []byte(`"resp-1"`)) {
		t.Fatalf("response body altered: %s", w.Body.String())
	}
	if captured.Protocol != "openai" || captured.Sid != "sess-A" || captured.Turn != 7 {
		t.Fatalf("bad sign inputs: %+v", captured)
	}
	if !bytes.Contains(captured.RequestBody, []byte(`"gpt-4o"`)) {
		t.Fatalf("request_body not the inbound body: %s", captured.RequestBody)
	}
	if !bytes.Contains(captured.ResponseBody, []byte(`"resp-1"`)) {
		t.Fatalf("response_body not the client-facing body: %s", captured.ResponseBody)
	}
}

func TestRpiSign_AnthropicProtocol(t *testing.T) {
	var captured capturedSign
	sidecar := stubSidecar(t, &captured)
	defer sidecar.Close()
	t.Setenv("RPI_SIGN_ENABLED", "true")
	t.Setenv("RPI_SIGN_URL", sidecar.URL)

	r := newRouter()
	w := do(r, "/v1/messages", `{"model":"claude","messages":[]}`, map[string]string{
		"X-Claude-Code-Session-Id": "cc-sess",
	})
	if w.Header().Get("X-RPI-Signature") == "" {
		t.Fatal("expected signature for anthropic")
	}
	if captured.Protocol != "anthropic" || captured.Sid != "cc-sess" || captured.Turn != 0 {
		t.Fatalf("bad anthropic inputs: %+v", captured)
	}
}

func TestRpiSign_StreamBypassed(t *testing.T) {
	called := false
	sidecar := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		called = true
		_, _ = w.Write([]byte(`{"signature":"x"}`))
	}))
	defer sidecar.Close()
	t.Setenv("RPI_SIGN_ENABLED", "true")
	t.Setenv("RPI_SIGN_URL", sidecar.URL)

	r := newRouter()
	w := do(r, "/v1/chat/completions", `{"stream":true,"model":"x"}`, nil)
	if w.Header().Get("X-RPI-Signature") != "" {
		t.Fatal("stream must not be signed")
	}
	if called {
		t.Fatal("sidecar must not be called for stream")
	}
}

func TestRpiSign_DisabledNoop(t *testing.T) {
	t.Setenv("RPI_SIGN_ENABLED", "false")
	r := newRouter()
	w := do(r, "/v1/chat/completions", `{"model":"x"}`, nil)
	if w.Header().Get("X-RPI-Signature") != "" {
		t.Fatal("disabled must not sign")
	}
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d", w.Code)
	}
}
