/*
Copyright (C) 2023-2026 QuantumNous

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as
published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.

For commercial licensing, please contact support@quantumnous.com
*/
//
// RPI console — control and observe the pluggable response-path-integrity module:
// response signing, request (query) verification, and shim<->new-api encryption.
// Gated to the "exp" group; talks to the new-api backend at /api/rpi/*.
//
import { createFileRoute, redirect } from '@tanstack/react-router'
import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '@/lib/api'
import { useAuthStore } from '@/stores/auth-store'

export const Route = createFileRoute('/_authenticated/signing')({
  beforeLoad: () => {
    const { auth } = useAuthStore.getState()
    if (auth.user?.group !== 'exp') throw redirect({ to: '/' })
  },
  component: SigningPage,
})

// ---------- types ----------
type RpiConfig = {
  enabled: boolean
  url: string
  required: boolean
  verify_enabled: boolean
  verify_url: string
  verify_required: boolean
  encrypt_enabled: boolean
  encrypt_url: string
  encrypt_required: boolean
}
type RpiStats = {
  signed: number
  failed: number
  last_sign_ms: number
  last_sign_at: number
  sign_p50_ms: number
  sign_p95_ms: number
  sign_mean_ms: number
  samples: number
  verified: number
  verify_failed: number
  verify_p50_ms: number
  verify_p95_ms: number
  opened: number
  open_failed: number
  open_p50_ms: number
  open_p95_ms: number
  sealed: number
  seal_failed: number
  seal_p50_ms: number
  seal_p95_ms: number
}
type RpiStatus = { config: RpiConfig; stats: RpiStats }

const DEFAULT_CONFIG: RpiConfig = {
  enabled: false,
  url: '',
  required: false,
  verify_enabled: false,
  verify_url: '',
  verify_required: false,
  encrypt_enabled: false,
  encrypt_url: '',
  encrypt_required: false,
}

// ---------- helpers ----------
const CARD = 'rounded-lg border border-border bg-card p-5'
const INPUT =
  'w-full rounded-md border border-input bg-background px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-ring'
const BTN =
  'rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50'

function errText(e: unknown): string {
  const a = e as { response?: { data?: { message?: string } }; message?: string }
  return a?.response?.data?.message ?? a?.message ?? 'unknown error'
}
const ms = (v?: number) => (v == null ? '—' : `${v.toFixed(2)} ms`)
const ago = (unixMs?: number) => {
  if (!unixMs) return 'never'
  const s = Math.max(0, Math.round((Date.now() - unixMs) / 1000))
  if (s < 60) return `${s}s ago`
  if (s < 3600) return `${Math.round(s / 60)}m ago`
  return `${Math.round(s / 3600)}h ago`
}

function Stat({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="rounded-md border border-border bg-background px-3 py-2">
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className="mt-1 text-lg font-semibold tabular-nums">{value}</div>
    </div>
  )
}

function Toggle({
  checked,
  onChange,
  title,
  hint,
}: {
  checked: boolean
  onChange: (v: boolean) => void
  title: string
  hint: string
}) {
  return (
    <label className="flex items-center gap-3">
      <input
        type="checkbox"
        className="h-4 w-4"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
      />
      <span className="text-sm">
        <span className="font-medium">{title}</span>
        <span className="ml-2 text-muted-foreground">{hint}</span>
      </span>
    </label>
  )
}

function UrlField({
  label,
  value,
  placeholder,
  hint,
  onChange,
}: {
  label: string
  value: string
  placeholder: string
  hint: string
  onChange: (v: string) => void
}) {
  return (
    <div>
      <div className="mb-1 text-sm font-medium">{label}</div>
      <input className={INPUT} placeholder={placeholder} value={value} onChange={(e) => onChange(e.target.value)} />
      <div className="mt-1 text-xs text-muted-foreground">{hint}</div>
    </div>
  )
}

function ConfigCard({
  title,
  active,
  children,
}: {
  title: string
  active: boolean | null
  children: React.ReactNode
}) {
  return (
    <div className={CARD}>
      <div className="mb-4 flex items-center justify-between">
        <h2 className="text-lg font-medium">{title}</h2>
        <span
          className={`rounded-full px-2 py-0.5 text-xs font-medium ${
            active ? 'bg-green-500/15 text-green-600' : 'bg-muted text-muted-foreground'
          }`}
        >
          {active == null ? '…' : active ? 'ACTIVE' : 'INACTIVE'}
        </span>
      </div>
      <div className="space-y-4">{children}</div>
    </div>
  )
}

function SigningPage() {
  const [form, setForm] = useState<RpiConfig>(DEFAULT_CONFIG)
  const [stats, setStats] = useState<RpiStats | null>(null)
  const [live, setLive] = useState<RpiConfig | null>(null)
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [msg, setMsg] = useState('')
  const [err, setErr] = useState('')
  const initialized = useRef(false)

  const set = (patch: Partial<RpiConfig>) => setForm((f) => ({ ...f, ...patch }))

  const refresh = useCallback(async (initForm: boolean) => {
    try {
      const r = await api.get('/api/rpi/status')
      const data = (r.data?.data ?? r.data) as RpiStatus
      setStats(data.stats)
      setLive(data.config)
      if (initForm && !initialized.current) {
        setForm({ ...DEFAULT_CONFIG, ...data.config })
        initialized.current = true
      }
      setErr('')
    } catch (e) {
      setErr(errText(e))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    refresh(true)
    const id = setInterval(() => refresh(false), 3000)
    return () => clearInterval(id)
  }, [refresh])

  const save = useCallback(async () => {
    setSaving(true)
    setMsg('')
    setErr('')
    try {
      const r = await api.post('/api/rpi/config', form)
      const data = (r.data?.data ?? r.data) as RpiStatus
      setForm({ ...DEFAULT_CONFIG, ...data.config })
      setLive(data.config)
      setStats(data.stats)
      setMsg('Saved.')
    } catch (e) {
      setErr(errText(e))
    } finally {
      setSaving(false)
    }
  }, [form])

  return (
    <div className="mx-auto w-full max-w-4xl space-y-6 p-6">
      <div>
        <h1 className="text-2xl font-semibold">Response-Path Integrity (RPI)</h1>
        <p className="mt-1 text-sm text-muted-foreground">
          Pluggable defense for the agent↔model path: <span className="font-medium">signing</span> (integrity of
          execution-bearing response fields), <span className="font-medium">request verification</span> (client→provider
          query integrity), and <span className="font-medium">encryption</span> (confidentiality — the relay only forwards
          ciphertext). All three are delegated to the RTA Defender sign-service sidecar.
        </p>
      </div>

      {err && (
        <div className="rounded-md border border-red-500/40 bg-red-500/10 px-4 py-2 text-sm text-red-600">{err}</div>
      )}

      {/* ----- signing ----- */}
      <ConfigCard title="Response signing" active={live?.enabled ?? null}>
        <Toggle
          checked={form.enabled}
          onChange={(v) => set({ enabled: v })}
          title="Enable signing"
          hint="sign /v1/messages & /v1/chat/completions responses"
        />
        <UrlField
          label="Sign-service URL"
          value={form.url}
          placeholder="http://127.0.0.1:4600"
          hint="Base URL of the RTA Defender sign-service sidecar. Swap signers by repointing this."
          onChange={(v) => set({ url: v })}
        />
        <Toggle
          checked={form.required}
          onChange={(v) => set({ required: v })}
          title="Fail closed"
          hint="on signer error, return 502 instead of emitting unsigned (fail-open)"
        />
      </ConfigCard>

      {/* ----- verification ----- */}
      <ConfigCard title="Request verification" active={live?.verify_enabled ?? null}>
        <Toggle
          checked={form.verify_enabled}
          onChange={(v) => set({ verify_enabled: v })}
          title="Enable query verification"
          hint="verify the client X-RPI-Request-Signature before relaying"
        />
        <UrlField
          label="Verify-service URL"
          value={form.verify_url}
          placeholder="defaults to the sign-service URL"
          hint="Sidecar exposing /rpi/verify-request. Leave blank to reuse the sign-service URL."
          onChange={(v) => set({ verify_url: v })}
        />
        <Toggle
          checked={form.verify_required}
          onChange={(v) => set({ verify_required: v })}
          title="Fail closed"
          hint="reject a missing/invalid query signature instead of relaying it (fail-open)"
        />
      </ConfigCard>

      {/* ----- encryption ----- */}
      <ConfigCard title="Encryption (confidentiality)" active={live?.encrypt_enabled ?? null}>
        <Toggle
          checked={form.encrypt_enabled}
          onChange={(v) => set({ encrypt_enabled: v })}
          title="Enable encryption"
          hint="open sealed requests + re-seal responses (X25519 / ChaCha20-Poly1305)"
        />
        <UrlField
          label="Encrypt-service URL"
          value={form.encrypt_url}
          placeholder="defaults to the sign-service URL"
          hint="Sidecar exposing /rpi/open + /rpi/seal. Leave blank to reuse the sign-service URL."
          onChange={(v) => set({ encrypt_url: v })}
        />
        <Toggle
          checked={form.encrypt_required}
          onChange={(v) => set({ encrypt_required: v })}
          title="Fail closed"
          hint="reject an undecryptable sealed request instead of relaying it (fail-open)"
        />
        <p className="text-xs text-muted-foreground">
          Selective-field: routing fields (<code className="rounded bg-muted px-1">model</code>, …) stay cleartext so
          intermediate hubs can still route; only the message/tool content is sealed. The request signature covers the
          whole request, so a tampered <code className="rounded bg-muted px-1">model</code> is still caught.
        </p>
      </ConfigCard>

      <div className="flex items-center gap-3">
        <button className={BTN} disabled={saving || loading} onClick={save}>
          {saving ? 'Saving…' : 'Save all'}
        </button>
        {msg && <span className="text-sm text-green-600">{msg}</span>}
      </div>

      {/* ----- observability ----- */}
      <div className={CARD}>
        <h2 className="mb-4 text-lg font-medium">Telemetry</h2>
        <div className="mb-2 text-sm font-medium text-muted-foreground">Signing</div>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Stat label="Signed" value={stats?.signed ?? '—'} />
          <Stat label="Failed" value={stats?.failed ?? '—'} />
          <Stat label="Sign p50" value={ms(stats?.sign_p50_ms)} />
          <Stat label="Last sign" value={ago(stats?.last_sign_at)} />
        </div>
        <div className="mb-2 mt-4 text-sm font-medium text-muted-foreground">Verification</div>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Stat label="Verified" value={stats?.verified ?? '—'} />
          <Stat label="Verify failed" value={stats?.verify_failed ?? '—'} />
          <Stat label="Verify p50" value={ms(stats?.verify_p50_ms)} />
          <Stat label="Verify p95" value={ms(stats?.verify_p95_ms)} />
        </div>
        <div className="mb-2 mt-4 text-sm font-medium text-muted-foreground">Encryption</div>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Stat label="Opened (req)" value={stats?.opened ?? '—'} />
          <Stat label="Sealed (resp)" value={stats?.sealed ?? '—'} />
          <Stat label="Open p50" value={ms(stats?.open_p50_ms)} />
          <Stat label="Seal p50" value={ms(stats?.seal_p50_ms)} />
        </div>
        <p className="mt-3 text-xs text-muted-foreground">
          In-gateway latency (sidecar round-trip). Downstream block rate is recorded by the RTA Defender shim
          (see <code className="rounded bg-muted px-1">metrics-report</code>). Auto-refreshes every 3s ·{' '}
          {stats?.samples ?? 0} sign samples.
        </p>
      </div>
    </div>
  )
}
