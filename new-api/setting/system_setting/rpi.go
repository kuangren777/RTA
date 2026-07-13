package system_setting

import (
	"github.com/QuantumNous/new-api/common"
)

// RPI response-signing configuration.
//
// Values are sourced from the runtime OptionMap (set via the /api/rpi console
// and persisted in the options table), falling back to environment variables
// so an operator can still configure signing purely through env at boot. An
// explicitly stored value (including "false") always overrides the env default.
const (
	RpiSignEnabledKey  = "RpiSignEnabled"
	RpiSignURLKey      = "RpiSignUrl"
	RpiSignRequiredKey = "RpiSignRequired"

	RpiVerifyEnabledKey  = "RpiVerifyEnabled"
	RpiVerifyURLKey      = "RpiVerifyUrl"
	RpiVerifyRequiredKey = "RpiVerifyRequired"

	RpiEncryptEnabledKey  = "RpiEncryptEnabled"
	RpiEncryptURLKey      = "RpiEncryptUrl"
	RpiEncryptRequiredKey = "RpiEncryptRequired"
)

func rpiOption(key string) (string, bool) {
	common.OptionMapRWMutex.RLock()
	defer common.OptionMapRWMutex.RUnlock()
	value, ok := common.OptionMap[key]
	return value, ok
}

// RpiSignEnabled reports whether the RPI signing middleware should run.
func RpiSignEnabled() bool {
	if value, ok := rpiOption(RpiSignEnabledKey); ok && value != "" {
		return value == "true"
	}
	return common.GetEnvOrDefaultBool("RPI_SIGN_ENABLED", false)
}

// RpiSignURL is the base URL of the RTA Defender sign-service sidecar.
func RpiSignURL() string {
	if value, ok := rpiOption(RpiSignURLKey); ok && value != "" {
		return value
	}
	return common.GetEnvOrDefaultString("RPI_SIGN_URL", "")
}

// RpiSignRequired reports whether a signer failure should fail closed (502)
// instead of emitting the response unsigned (fail-open).
func RpiSignRequired() bool {
	if value, ok := rpiOption(RpiSignRequiredKey); ok && value != "" {
		return value == "true"
	}
	return common.GetEnvOrDefaultBool("RPI_SIGN_REQUIRED", false)
}

// RpiVerifyEnabled reports whether the RPI query-verification middleware should run.
func RpiVerifyEnabled() bool {
	if value, ok := rpiOption(RpiVerifyEnabledKey); ok && value != "" {
		return value == "true"
	}
	return common.GetEnvOrDefaultBool("RPI_VERIFY_ENABLED", false)
}

// RpiVerifyURL is the base URL of the sidecar exposing /rpi/verify-request. It
// falls back to the sign-service URL since verification is served by the same
// sidecar (RPI_VERIFY_URL only needs setting when they are split).
func RpiVerifyURL() string {
	if value, ok := rpiOption(RpiVerifyURLKey); ok && value != "" {
		return value
	}
	if value := common.GetEnvOrDefaultString("RPI_VERIFY_URL", ""); value != "" {
		return value
	}
	return RpiSignURL()
}

// RpiVerifyRequired reports whether a missing/invalid query signature should
// fail closed (reject 4xx) instead of relaying the request anyway (fail-open).
func RpiVerifyRequired() bool {
	if value, ok := rpiOption(RpiVerifyRequiredKey); ok && value != "" {
		return value == "true"
	}
	return common.GetEnvOrDefaultBool("RPI_VERIFY_REQUIRED", false)
}

// RpiEncryptEnabled reports whether the confidentiality layer is active: decrypt
// sealed inbound requests and re-seal outbound responses for the shim hop.
func RpiEncryptEnabled() bool {
	if value, ok := rpiOption(RpiEncryptEnabledKey); ok && value != "" {
		return value == "true"
	}
	return common.GetEnvOrDefaultBool("RPI_ENCRYPT_ENABLED", false)
}

// RpiEncryptURL is the sidecar base URL exposing /rpi/open + /rpi/seal. It falls
// back to the sign-service URL since the same sidecar serves all RPI crypto.
func RpiEncryptURL() string {
	if value, ok := rpiOption(RpiEncryptURLKey); ok && value != "" {
		return value
	}
	if value := common.GetEnvOrDefaultString("RPI_ENCRYPT_URL", ""); value != "" {
		return value
	}
	return RpiSignURL()
}

// RpiEncryptRequired reports whether an undecryptable sealed request should fail
// closed (reject) instead of being relayed as-is (fail-open).
func RpiEncryptRequired() bool {
	if value, ok := rpiOption(RpiEncryptRequiredKey); ok && value != "" {
		return value == "true"
	}
	return common.GetEnvOrDefaultBool("RPI_ENCRYPT_REQUIRED", false)
}
