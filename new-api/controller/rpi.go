package controller

import (
	"net/http"
	"strconv"
	"strings"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/model"
	"github.com/QuantumNous/new-api/relay/rpi"
	"github.com/QuantumNous/new-api/setting/system_setting"

	"github.com/gin-gonic/gin"
)

// rpiStatusData is the control + observability payload for the signing console.
func rpiStatusData() gin.H {
	return gin.H{
		"config": gin.H{
			"enabled":         system_setting.RpiSignEnabled(),
			"url":             system_setting.RpiSignURL(),
			"required":        system_setting.RpiSignRequired(),
			"verify_enabled":   system_setting.RpiVerifyEnabled(),
			"verify_url":       system_setting.RpiVerifyURL(),
			"verify_required":  system_setting.RpiVerifyRequired(),
			"encrypt_enabled":  system_setting.RpiEncryptEnabled(),
			"encrypt_url":      system_setting.RpiEncryptURL(),
			"encrypt_required": system_setting.RpiEncryptRequired(),
		},
		"stats": rpi.Snapshot(),
	}
}

// GetRpiStatus returns the current RPI signing configuration and telemetry.
func GetRpiStatus(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"success": true,
		"data":    rpiStatusData(),
	})
}

type rpiConfigRequest struct {
	Enabled        *bool   `json:"enabled"`
	Url            *string `json:"url"`
	Required       *bool   `json:"required"`
	VerifyEnabled  *bool   `json:"verify_enabled"`
	VerifyUrl      *string `json:"verify_url"`
	VerifyRequired *bool   `json:"verify_required"`
	EncryptEnabled  *bool   `json:"encrypt_enabled"`
	EncryptUrl      *string `json:"encrypt_url"`
	EncryptRequired *bool   `json:"encrypt_required"`
}

// UpdateRpiConfig persists changes to the RPI signing configuration. Each field
// is optional; only provided fields are written. Persisted values override the
// environment defaults and survive restarts (stored in the options table).
func UpdateRpiConfig(c *gin.Context) {
	var req rpiConfigRequest
	if err := common.DecodeJson(c.Request.Body, &req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"success": false, "message": "invalid params"})
		return
	}

	updates := map[string]string{}
	if req.Enabled != nil {
		updates[system_setting.RpiSignEnabledKey] = strconv.FormatBool(*req.Enabled)
	}
	if req.Url != nil {
		updates[system_setting.RpiSignURLKey] = strings.TrimSpace(*req.Url)
	}
	if req.Required != nil {
		updates[system_setting.RpiSignRequiredKey] = strconv.FormatBool(*req.Required)
	}
	if req.VerifyEnabled != nil {
		updates[system_setting.RpiVerifyEnabledKey] = strconv.FormatBool(*req.VerifyEnabled)
	}
	if req.VerifyUrl != nil {
		updates[system_setting.RpiVerifyURLKey] = strings.TrimSpace(*req.VerifyUrl)
	}
	if req.VerifyRequired != nil {
		updates[system_setting.RpiVerifyRequiredKey] = strconv.FormatBool(*req.VerifyRequired)
	}
	if req.EncryptEnabled != nil {
		updates[system_setting.RpiEncryptEnabledKey] = strconv.FormatBool(*req.EncryptEnabled)
	}
	if req.EncryptUrl != nil {
		updates[system_setting.RpiEncryptURLKey] = strings.TrimSpace(*req.EncryptUrl)
	}
	if req.EncryptRequired != nil {
		updates[system_setting.RpiEncryptRequiredKey] = strconv.FormatBool(*req.EncryptRequired)
	}

	for key, value := range updates {
		if err := model.UpdateOption(key, value); err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"success": false, "message": err.Error()})
			return
		}
	}

	c.JSON(http.StatusOK, gin.H{
		"success": true,
		"message": "saved",
		"data":    rpiStatusData(),
	})
}
