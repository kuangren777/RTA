package middleware

import (
	"bytes"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/relay/rpi"
	"github.com/QuantumNous/new-api/setting/system_setting"

	"github.com/gin-gonic/gin"
)

// RPI session/turn headers, mirroring rta_defender/servers.py.
const (
	rpiClaudeSessionHeader = "X-Claude-Code-Session-Id"
	rpiSessionHeader       = "X-RPI-Session"
	rpiTurnHeader          = "X-RPI-Turn"
)

// rpiBufferWriter buffers the whole response so the middleware can compute and set
// the X-RPI-Signature header BEFORE any bytes (and thus headers) are flushed.
// It is only installed for non-streaming requests, so withholding the flush until
// the handler returns does not stall a stream.
type rpiBufferWriter struct {
	gin.ResponseWriter
	status int
	body   bytes.Buffer
}

func (w *rpiBufferWriter) WriteHeader(code int) { w.status = code }
func (w *rpiBufferWriter) WriteHeaderNow()      {} // suppress gin's early header flush
func (w *rpiBufferWriter) Write(b []byte) (int, error) {
	return w.body.Write(b)
}
func (w *rpiBufferWriter) WriteString(s string) (int, error) {
	return w.body.WriteString(s)
}
func (w *rpiBufferWriter) Status() int   { return w.status }
func (w *rpiBufferWriter) Size() int     { return w.body.Len() }
func (w *rpiBufferWriter) Written() bool { return false }

// ReadFrom keeps io.Copy(c.Writer, body) inside our buffer. Without this override
// io.Copy dispatches to the embedded gin.ResponseWriter.ReadFrom, which calls
// WriteHeaderNow and commits the upstream headers (incl. a passthrough
// X-RPI-Signature) to the wire before we can replace them.
func (w *rpiBufferWriter) ReadFrom(r io.Reader) (int64, error) { return w.body.ReadFrom(r) }

// Flush is a no-op while buffering so a mid-handler flush cannot commit headers early.
func (w *rpiBufferWriter) Flush() {}

// flush writes the buffered status + body through to the real ResponseWriter.
func (w *rpiBufferWriter) flush() {
	w.ResponseWriter.WriteHeader(w.status)
	if w.body.Len() > 0 {
		_, _ = w.ResponseWriter.Write(w.body.Bytes())
	}
}

func rpiProtocolForPath(path string) string {
	switch {
	case strings.HasSuffix(path, "/v1/messages"):
		return "anthropic"
	case strings.HasSuffix(path, "/v1/chat/completions"):
		return "openai"
	default:
		return ""
	}
}

func rpiSession(c *gin.Context) string {
	if v := c.GetHeader(rpiClaudeSessionHeader); v != "" {
		return v
	}
	if v := c.GetHeader(rpiSessionHeader); v != "" {
		return v
	}
	return "local-session"
}

func rpiTurn(c *gin.Context) int {
	if v := c.GetHeader(rpiTurnHeader); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return 0
}

// readInboundBody returns the raw request body as received, leaving the cached
// BodyStorage rewound so downstream relay handlers can read it again.
func readInboundBody(c *gin.Context) ([]byte, bool) {
	seeker, err := common.GetRequestBody(c)
	if err != nil {
		return nil, false
	}
	reader, ok := seeker.(io.Reader)
	if !ok {
		return nil, false
	}
	data, err := io.ReadAll(reader)
	if _, seekErr := seeker.Seek(0, io.SeekStart); seekErr != nil {
		return nil, false
	}
	if err != nil {
		return nil, false
	}
	return data, true
}

// RpiSign signs non-streaming /v1/messages and /v1/chat/completions responses with an
// X-RPI-Signature so a downstream RTA Defender shim can detect relay tampering.
// It is inert unless RPI_SIGN_ENABLED=true and RPI_SIGN_URL is set; streaming requests
// pass through unsigned (Phase-1 scope).
func RpiSign() gin.HandlerFunc {
	return func(c *gin.Context) {
		signURL := system_setting.RpiSignURL()
		if !system_setting.RpiSignEnabled() || signURL == "" {
			c.Next()
			return
		}
		protocol := rpiProtocolForPath(c.Request.URL.Path)
		if protocol == "" {
			c.Next()
			return
		}
		trace := common.GetEnvOrDefaultBool("RPI_SIGN_TRACE", false)
		if trace {
			common.SysLog("rpi trace: enter " + c.Request.URL.Path)
		}

		reqBody, ok := readInboundBody(c)
		if !ok {
			c.Next()
			return
		}
		// Streaming is out of Phase-1 scope: buffering an SSE stream would stall it.
		var peek struct {
			Stream *bool `json:"stream"`
		}
		if err := common.Unmarshal(reqBody, &peek); err == nil && peek.Stream != nil && *peek.Stream {
			c.Next()
			return
		}

		buf := &rpiBufferWriter{ResponseWriter: c.Writer, status: http.StatusOK}
		c.Writer = buf
		if trace {
			common.SysLog("rpi trace: before next " + c.Request.URL.Path)
		}
		c.Next()
		if trace {
			common.SysLog("rpi trace: after next status=" + strconv.Itoa(buf.status) + " bytes=" + strconv.Itoa(buf.body.Len()))
		}
		c.Writer = buf.ResponseWriter

		required := system_setting.RpiSignRequired()
		contentType := buf.Header().Get("Content-Type")
		signable := buf.status == http.StatusOK && strings.Contains(contentType, "application/json")
		if !signable {
			buf.flush()
			return
		}

		if trace {
			common.SysLog("rpi trace: before sign bytes=" + strconv.Itoa(buf.body.Len()))
		}
		signStart := time.Now()
		signature, err := rpi.Sign(c.Request.Context(), signURL, protocol, rpiSession(c), rpiTurn(c), reqBody, buf.body.Bytes())
		signMs := float64(time.Since(signStart).Microseconds()) / 1000.0
		if err != nil {
			rpi.RecordFailure()
			common.SysError("rpi sign failed: " + err.Error())
			if required {
				c.Writer.WriteHeader(http.StatusBadGateway)
				_, _ = c.Writer.Write([]byte(`{"error":{"type":"rpi_sign_failed"}}`))
				return
			}
			buf.flush() // fail-open: emit the response unsigned
			return
		}
		if trace {
			common.SysLog("rpi trace: after sign signature_bytes=" + strconv.Itoa(len(signature)))
		}
		rpi.RecordSign(signMs)
		c.Writer.Header().Set("X-RPI-Sign-Ms", strconv.FormatFloat(signMs, 'f', 3, 64))

		// If the request arrived sealed (RpiDecrypt flagged it) and confidentiality is on,
		// fold the signature inside the response and re-seal so the relay only sees
		// ciphertext (full opaque body: no cleartext X-RPI-Signature header).
		if c.GetBool(rpiEncryptResponseKey) && system_setting.RpiEncryptEnabled() {
			if rpiSealResponse(c, buf, signature) {
				return
			}
			// fail-open path falls through to emit the signed-but-unencrypted response.
		}

		c.Writer.Header().Set(rpi.SignatureHeader, signature)
		if trace {
			common.SysLog("rpi trace: before flush")
		}
		buf.flush()
		if trace {
			common.SysLog("rpi trace: after flush")
		}
	}
}
