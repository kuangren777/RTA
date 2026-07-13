package rpi

import (
	"sort"
	"sync"
	"time"
)

// Telemetry for the RPI signing path, surfaced by the /api/rpi console so the
// signing module can be observed (throughput, signing overhead, failures)
// the same way the experiment console observes runs.

const maxSamples = 1024

var stats = struct {
	mu            sync.Mutex
	signed        int64
	failed        int64
	lastSignMs    float64
	lastSignAt    int64 // unix millis
	samples       []float64
	verified      int64
	verifyFailed  int64
	verifySamples []float64
	opened        int64
	openFailed    int64
	openSamples   []float64
	sealed        int64
	sealFailed    int64
	sealSamples   []float64
}{}

// RecordSign records a successful signature and its latency in milliseconds.
func RecordSign(signMs float64) {
	stats.mu.Lock()
	defer stats.mu.Unlock()
	stats.signed++
	stats.lastSignMs = signMs
	stats.lastSignAt = time.Now().UnixMilli()
	stats.samples = append(stats.samples, signMs)
	if len(stats.samples) > maxSamples {
		stats.samples = stats.samples[len(stats.samples)-maxSamples:]
	}
}

// RecordFailure records a signer error (sidecar unreachable, bad response, ...).
func RecordFailure() {
	stats.mu.Lock()
	defer stats.mu.Unlock()
	stats.failed++
}

// RecordVerify records a successful query verification and its latency in ms.
func RecordVerify(verifyMs float64) {
	stats.mu.Lock()
	defer stats.mu.Unlock()
	stats.verified++
	stats.verifySamples = append(stats.verifySamples, verifyMs)
	if len(stats.verifySamples) > maxSamples {
		stats.verifySamples = stats.verifySamples[len(stats.verifySamples)-maxSamples:]
	}
}

// RecordVerifyFailure records a rejected/unsigned query or an unavailable verifier.
func RecordVerifyFailure() {
	stats.mu.Lock()
	defer stats.mu.Unlock()
	stats.verifyFailed++
}

// RecordOpen records a successful inbound request decrypt and its latency in ms.
func RecordOpen(openMs float64) {
	stats.mu.Lock()
	defer stats.mu.Unlock()
	stats.opened++
	stats.openSamples = append(stats.openSamples, openMs)
	if len(stats.openSamples) > maxSamples {
		stats.openSamples = stats.openSamples[len(stats.openSamples)-maxSamples:]
	}
}

// RecordOpenFailure records an undecryptable sealed request or an unavailable sidecar.
func RecordOpenFailure() {
	stats.mu.Lock()
	defer stats.mu.Unlock()
	stats.openFailed++
}

// RecordSeal records a successful outbound response encrypt and its latency in ms.
func RecordSeal(sealMs float64) {
	stats.mu.Lock()
	defer stats.mu.Unlock()
	stats.sealed++
	stats.sealSamples = append(stats.sealSamples, sealMs)
	if len(stats.sealSamples) > maxSamples {
		stats.sealSamples = stats.sealSamples[len(stats.sealSamples)-maxSamples:]
	}
}

// RecordSealFailure records a failed response encrypt (sidecar unreachable/error).
func RecordSealFailure() {
	stats.mu.Lock()
	defer stats.mu.Unlock()
	stats.sealFailed++
}

// StatsSnapshot is the observable signing + verification telemetry.
type StatsSnapshot struct {
	Signed       int64   `json:"signed"`
	Failed       int64   `json:"failed"`
	LastSignMs   float64 `json:"last_sign_ms"`
	LastSignAt   int64   `json:"last_sign_at"`
	SignP50Ms    float64 `json:"sign_p50_ms"`
	SignP95Ms    float64 `json:"sign_p95_ms"`
	SignMeanMs   float64 `json:"sign_mean_ms"`
	Samples      int     `json:"samples"`
	Verified     int64   `json:"verified"`
	VerifyFailed int64   `json:"verify_failed"`
	VerifyP50Ms  float64 `json:"verify_p50_ms"`
	VerifyP95Ms  float64 `json:"verify_p95_ms"`
	Opened       int64   `json:"opened"`
	OpenFailed   int64   `json:"open_failed"`
	OpenP50Ms    float64 `json:"open_p50_ms"`
	OpenP95Ms    float64 `json:"open_p95_ms"`
	Sealed       int64   `json:"sealed"`
	SealFailed   int64   `json:"seal_failed"`
	SealP50Ms    float64 `json:"seal_p50_ms"`
	SealP95Ms    float64 `json:"seal_p95_ms"`
}

func percentile(sorted []float64, q float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n == 1 {
		return sorted[0]
	}
	idx := q * float64(n-1)
	lo := int(idx)
	hi := lo + 1
	if hi >= n {
		hi = n - 1
	}
	frac := idx - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}

// Snapshot returns a point-in-time copy of the signing telemetry.
func Snapshot() StatsSnapshot {
	stats.mu.Lock()
	samples := make([]float64, len(stats.samples))
	copy(samples, stats.samples)
	verifySamples := make([]float64, len(stats.verifySamples))
	copy(verifySamples, stats.verifySamples)
	openSamples := make([]float64, len(stats.openSamples))
	copy(openSamples, stats.openSamples)
	sealSamples := make([]float64, len(stats.sealSamples))
	copy(sealSamples, stats.sealSamples)
	snap := StatsSnapshot{
		Signed:       stats.signed,
		Failed:       stats.failed,
		LastSignMs:   stats.lastSignMs,
		LastSignAt:   stats.lastSignAt,
		Samples:      len(samples),
		Verified:     stats.verified,
		VerifyFailed: stats.verifyFailed,
		Opened:       stats.opened,
		OpenFailed:   stats.openFailed,
		Sealed:       stats.sealed,
		SealFailed:   stats.sealFailed,
	}
	stats.mu.Unlock()

	if len(samples) > 0 {
		sort.Float64s(samples)
		snap.SignP50Ms = percentile(samples, 0.50)
		snap.SignP95Ms = percentile(samples, 0.95)
		var sum float64
		for _, v := range samples {
			sum += v
		}
		snap.SignMeanMs = sum / float64(len(samples))
	}
	if len(verifySamples) > 0 {
		sort.Float64s(verifySamples)
		snap.VerifyP50Ms = percentile(verifySamples, 0.50)
		snap.VerifyP95Ms = percentile(verifySamples, 0.95)
	}
	if len(openSamples) > 0 {
		sort.Float64s(openSamples)
		snap.OpenP50Ms = percentile(openSamples, 0.50)
		snap.OpenP95Ms = percentile(openSamples, 0.95)
	}
	if len(sealSamples) > 0 {
		sort.Float64s(sealSamples)
		snap.SealP50Ms = percentile(sealSamples, 0.50)
		snap.SealP95Ms = percentile(sealSamples, 0.95)
	}
	return snap
}
