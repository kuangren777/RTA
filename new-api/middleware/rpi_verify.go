package middleware

import (
	"net/http"
	"strconv"
	"time"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/relay/rpi"
	"github.com/QuantumNous/new-api/setting/system_setting"

	"github.com/gin-gonic/gin"
)

// RpiVerify verifies the X-RPI-Request-Signature on inbound non-streaming
// /v1/messages and /v1/chat/completions queries before the relay does any work,
// giving client->provider integrity (the request half of bidirectional RPI). It
// is inert unless RPI_VERIFY_ENABLED=true and a verify URL is set. By default it
// fails open (logs, relays anyway); RPI_VERIFY_REQUIRED=true makes it reject a
// missing/invalid signature with a 4xx before the upstream call.
func RpiVerify() gin.HandlerFunc {
	return func(c *gin.Context) {
		verifyURL := system_setting.RpiVerifyURL()
		if !system_setting.RpiVerifyEnabled() || verifyURL == "" {
			c.Next()
			return
		}
		protocol := rpiProtocolForPath(c.Request.URL.Path)
		if protocol == "" {
			c.Next()
			return
		}

		reqBody, ok := readInboundBody(c)
		if !ok {
			c.Next()
			return
		}

		required := system_setting.RpiVerifyRequired()
		signature := c.GetHeader(rpi.RequestSignatureHeader)
		if signature == "" {
			rpi.RecordVerifyFailure()
			if required {
				c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": gin.H{"type": "rpi_request_unsigned"}})
				return
			}
			c.Next()
			return
		}

		verifyStart := time.Now()
		valid, code, err := rpi.VerifyRequest(c.Request.Context(), verifyURL, protocol, rpiSession(c), rpiTurn(c), reqBody, signature)
		verifyMs := float64(time.Since(verifyStart).Microseconds()) / 1000.0
		if err != nil {
			rpi.RecordVerifyFailure()
			common.SysError("rpi verify failed: " + err.Error())
			if required {
				c.AbortWithStatusJSON(http.StatusBadGateway, gin.H{"error": gin.H{"type": "rpi_verify_unavailable"}})
				return
			}
			c.Next() // fail-open: relay unverified
			return
		}
		if !valid {
			rpi.RecordVerifyFailure()
			common.SysError("rpi verify rejected query: " + code)
			if required {
				c.AbortWithStatusJSON(http.StatusForbidden, gin.H{"error": gin.H{"type": "rpi_request_invalid", "code": code}})
				return
			}
			c.Next() // fail-open: relay anyway, shim still catches it post-hoc via req_hash
			return
		}

		rpi.RecordVerify(verifyMs)
		c.Writer.Header().Set("X-RPI-Verify-Ms", strconv.FormatFloat(verifyMs, 'f', 3, 64))
		c.Next()
	}
}
