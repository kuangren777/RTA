package middleware

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strconv"
	"time"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/relay/rpi"
	"github.com/QuantumNous/new-api/setting/system_setting"

	"github.com/gin-gonic/gin"
)

// rpiEncryptResponseKey marks (in the gin context) that the inbound request arrived sealed,
// so RpiSign must re-seal the response on the way back out.
const rpiEncryptResponseKey = "rpi_encrypt_response"

// rpiSealedBody is the wire shape of a sealed request/response body.
type rpiSealedBody struct {
	RpiEnc string `json:"rpi_enc"`
}

// rpiSealedInner is what a sealed envelope carries once opened, plus the (request- or
// response-) signature so the relay sees neither on the wire. A request seals only the
// sensitive content fields (RpiFields), which are merged back over the cleartext routing
// fields; a response seals the whole body (RpiBody).
type rpiSealedInner struct {
	RpiBody   json.RawMessage            `json:"rpi_body,omitempty"`
	RpiFields map[string]json.RawMessage `json:"rpi_fields,omitempty"`
	RpiSig    string                     `json:"rpi_sig"`
}

// RpiDecrypt opens a sealed inbound request (X-RPI-Encrypted) before RpiVerify/RpiSign and
// the relay run, restoring the plaintext request body and re-injecting the request
// signature header so the rest of the pipeline is unchanged. It also flags the context so
// RpiSign re-seals the response. Inert unless RPI_ENCRYPT_ENABLED=true; by default it fails
// open (relays as-is on a decrypt failure), RPI_ENCRYPT_REQUIRED=true makes it fail closed.
func RpiDecrypt() gin.HandlerFunc {
	return func(c *gin.Context) {
		encURL := system_setting.RpiEncryptURL()
		if !system_setting.RpiEncryptEnabled() || encURL == "" {
			c.Next()
			return
		}
		if rpiProtocolForPath(c.Request.URL.Path) == "" {
			c.Next()
			return
		}
		if c.GetHeader(rpi.EncryptedHeader) != "1" {
			c.Next() // not a sealed request (encryption off on the client side)
			return
		}

		reqBody, ok := readInboundBody(c)
		if !ok {
			c.Next()
			return
		}
		var sealed rpiSealedBody
		if err := common.Unmarshal(reqBody, &sealed); err != nil || sealed.RpiEnc == "" {
			c.Next()
			return
		}

		required := system_setting.RpiEncryptRequired()
		openStart := time.Now()
		plaintext, code, err := rpi.Open(c.Request.Context(), encURL, rpiSession(c), rpiTurn(c), sealed.RpiEnc)
		openMs := float64(time.Since(openStart).Microseconds()) / 1000.0
		if err != nil {
			rpi.RecordOpenFailure()
			common.SysError("rpi open failed: " + err.Error())
			if required {
				c.AbortWithStatusJSON(http.StatusBadGateway, gin.H{"error": gin.H{"type": "rpi_decrypt_unavailable"}})
				return
			}
			c.Next()
			return
		}
		if code != "" {
			rpi.RecordOpenFailure()
			common.SysError("rpi open rejected request: " + code)
			if required {
				c.AbortWithStatusJSON(http.StatusForbidden, gin.H{"error": gin.H{"type": "rpi_request_undecryptable", "code": code}})
				return
			}
			c.Next()
			return
		}

		var inner rpiSealedInner
		if err := common.Unmarshal(plaintext, &inner); err != nil || (len(inner.RpiBody) == 0 && len(inner.RpiFields) == 0) {
			rpi.RecordOpenFailure()
			if required {
				c.AbortWithStatusJSON(http.StatusBadGateway, gin.H{"error": gin.H{"type": "rpi_decrypt_malformed"}})
				return
			}
			c.Next()
			return
		}

		// Reconstruct the full plaintext request body. Selective-field requests merge the
		// sealed content fields back over the cleartext routing fields (model, stream, ...);
		// a whole-body seal (RpiBody) is used as-is.
		var plainBody []byte
		if len(inner.RpiFields) > 0 {
			var outer map[string]json.RawMessage
			if err := common.Unmarshal(reqBody, &outer); err != nil {
				outer = map[string]json.RawMessage{}
			}
			delete(outer, "rpi_enc")
			for k, v := range inner.RpiFields {
				outer[k] = v
			}
			merged, mErr := common.Marshal(outer)
			if mErr != nil {
				rpi.RecordOpenFailure()
				if required {
					c.AbortWithStatusJSON(http.StatusBadGateway, gin.H{"error": gin.H{"type": "rpi_decrypt_malformed"}})
					return
				}
				c.Next()
				return
			}
			plainBody = merged
		} else {
			plainBody = []byte(inner.RpiBody)
		}
		// Swap the cached body storage so RpiVerify, RpiSign and the relay all see plaintext.
		if old, exists := c.Get(common.KeyBodyStorage); exists && old != nil {
			if bs, isBS := old.(common.BodyStorage); isBS {
				bs.Close()
			}
		}
		if newbs, bsErr := common.CreateBodyStorage(plainBody); bsErr == nil {
			c.Set(common.KeyBodyStorage, newbs)
		}
		c.Request.Body = io.NopCloser(bytes.NewReader(plainBody))
		c.Request.ContentLength = int64(len(plainBody))
		c.Request.Header.Set("Content-Length", strconv.Itoa(len(plainBody)))
		// The request signature was folded inside the envelope; re-expose it for RpiVerify
		// and drop the now-consumed encrypted marker.
		if inner.RpiSig != "" {
			c.Request.Header.Set(rpi.RequestSignatureHeader, inner.RpiSig)
		}
		c.Request.Header.Del(rpi.EncryptedHeader)

		rpi.RecordOpen(openMs)
		c.Set(rpiEncryptResponseKey, true)
		c.Next()
	}
}

// rpiSealResponse re-seals the buffered response for the shim, folding the signature inside
// the envelope (full opaque body). Returns true if it produced the final response (sealed,
// or a fail-closed error); false if the caller should fall back to emitting the
// signed-but-unencrypted response (fail-open).
func rpiSealResponse(c *gin.Context, buf *rpiBufferWriter, signature string) bool {
	encURL := system_setting.RpiEncryptURL()
	inner, err := common.Marshal(rpiSealedInner{RpiBody: json.RawMessage(buf.body.Bytes()), RpiSig: signature})
	var ciphertext string
	if err == nil {
		sealStart := time.Now()
		ciphertext, err = rpi.Seal(c.Request.Context(), encURL, rpiSession(c), rpiTurn(c), inner)
		if err == nil {
			rpi.RecordSeal(float64(time.Since(sealStart).Microseconds()) / 1000.0)
		}
	}
	if err != nil {
		rpi.RecordSealFailure()
		common.SysError("rpi seal failed: " + err.Error())
		if system_setting.RpiEncryptRequired() {
			c.Writer.Header().Del(rpi.SignatureHeader)
			c.Writer.WriteHeader(http.StatusBadGateway)
			_, _ = c.Writer.Write([]byte(`{"error":{"type":"rpi_seal_failed"}}`))
			return true
		}
		return false
	}
	wire, err := common.Marshal(rpiSealedBody{RpiEnc: ciphertext})
	if err != nil {
		rpi.RecordSealFailure()
		if system_setting.RpiEncryptRequired() {
			c.Writer.Header().Del(rpi.SignatureHeader)
			c.Writer.WriteHeader(http.StatusBadGateway)
			_, _ = c.Writer.Write([]byte(`{"error":{"type":"rpi_seal_failed"}}`))
			return true
		}
		return false
	}
	c.Writer.Header().Set(rpi.EncryptedHeader, "1")
	c.Writer.Header().Set("Content-Type", "application/json")
	// The sealed envelope differs in length from the plaintext the handler rendered;
	// correct Content-Length so the relay/shim read the full body.
	c.Writer.Header().Set("Content-Length", strconv.Itoa(len(wire)))
	buf.body.Reset()
	buf.body.Write(wire)
	buf.flush()
	return true
}
