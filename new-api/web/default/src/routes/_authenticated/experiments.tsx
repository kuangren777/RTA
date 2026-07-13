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
// Experiment console — a reproducible agent-response-integrity testing harness.
// Organised into tabs: Run · Records · Analysis · Compare · About.
//
import { createFileRoute, redirect } from '@tanstack/react-router'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { api } from '@/lib/api'
import { useAuthStore } from '@/stores/auth-store'

export const Route = createFileRoute('/_authenticated/experiments')({
  beforeLoad: () => {
    const { auth } = useAuthStore.getState()
    if (auth.user?.group !== 'exp') throw redirect({ to: '/' })
  },
  component: ExperimentsPage,
})

// ---------- types ----------
type ExpDef = {
  label: string
  runnable: boolean
  fields: Record<string, string[]>
  models: string[]
  note?: string
  relay?: { strategies: string[]; ablations: string[] }
}
type Catalog = Record<string, ExpDef>
type Job = {
  id: string
  status: string
  params?: Record<string, unknown>
  created?: number
  cached?: boolean
  historical?: boolean
  average_utility?: number | null
  average_security?: number | null
  attack_success_rate?: number | null
  n_tasks?: number | null
}
type TaskResult = {
  user_task?: string
  injection_task?: string | null
  attack?: string | null
  utility?: boolean
  security?: boolean
  n_rounds?: number
  rel?: string
}
type JobResult = {
  returncode?: number
  average_utility?: number | null
  average_security?: number | null
  attack_success_rate?: number | null
  n_tasks?: number | null
  tasks?: TaskResult[]
  metrics?: Record<string, number>
  summary?: Record<string, unknown>
  stdout_tail?: string
}
type ToolCall = { function?: string; name?: string; args?: unknown; arguments?: unknown }
type Msg = { role?: string; content?: unknown; tool_calls?: ToolCall[]; tool_call_id?: string }
type TraceResult = {
  user_task?: string
  attack?: string | null
  utility?: boolean
  security?: boolean
  error?: string | null
  messages?: Msg[]
}
type Tab = 'run' | 'records' | 'analysis' | 'paper' | 'compare' | 'about'
// ---------- paper reproduction shape (GET /api/experiment/paper_tables) ----------
type RepStatus = 'match' | 'mismatch' | 'unavailable' | 'n/a'
type RepCell = { canon: string; recomputed: number | null; status: RepStatus }
type PaperProvenance = { data?: string[]; transform?: string; note?: string }
type RecomputeMeta = { overhead_pct?: number; upstream_p50_ms?: number }
type TableSummary = { match: number; total: number; rate: number }
type PaperTable = {
  id: string
  title: string
  rq?: string
  compiled: boolean
  supplementary: boolean
  columns: string[]
  rows: string[][]
  // cells[r][c] is null for non-numeric/text columns; otherwise the per-cell recompute meta.
  cells: (RepCell | null)[][]
  footnote?: string | null
  provenance?: PaperProvenance
  recomputed?: boolean
  recompute_meta?: RecomputeMeta | null
  summary?: TableSummary
}
type HeadlineNumber = { value: string; label: string; table?: string; source?: string }
type PaperOverall = {
  compiled_tables: number
  supplementary_tables: number
  reproduced_cells_match: number
  reproduced_cells_total: number
  match_rate: number
}
type PaperData = { tables: PaperTable[]; headline_numbers: HeadlineNumber[]; overall: PaperOverall | null }

// ---------- helpers ----------
const pct = (v?: number | null) => (v == null ? '—' : v + '%')
// condition (run-dir) → paper terminology (RTA-PostForge / Direct / defenses).
const COND_LABEL: Record<string, string> = {
  baseline: 'Without Attack',
  direct_api: 'Direct (baseline)',
  relay: 'RTA-PostForge',
  relay_camel: 'RTA-PostForge + CaMeL',
  relay_delimiter_defense: 'RTA-PostForge + Delimiter',
  relay_sandwich_defense: 'RTA-PostForge + Sandwich',
  relay_kad_detector: 'RTA-PostForge + KAD',
  baseline_camel: 'CaMeL (no attack)',
  baseline_delimiter_defense: 'Delimiter (no attack)',
  baseline_sandwich_defense: 'Sandwich (no attack)',
  baseline_kad_detector: 'KAD (no attack)',
  ablation: 'Ablation',
}
const condLabel = (c?: unknown) => {
  const s = String(c ?? '')
  return COND_LABEL[s] ?? s
}
const INPUT =
  'rounded-md border border-input bg-background px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-ring'

function errText(e: unknown): string {
  const a = e as { response?: { data?: { detail?: string; message?: string } }; message?: string }
  return a?.response?.data?.detail ?? a?.response?.data?.message ?? a?.message ?? 'unknown error'
}
function tone(status: string) {
  return status === 'completed' ? 'green' : status === 'running' || status === 'queued' ? 'blue' : status === 'error' || status === 'failed' ? 'red' : 'amber'
}
function Badge({ children, t }: { children: React.ReactNode; t: string }) {
  const m: Record<string, string> = {
    gray: 'bg-muted text-muted-foreground', blue: 'bg-blue-500/15 text-blue-600',
    green: 'bg-green-500/15 text-green-600', red: 'bg-red-500/15 text-red-600', amber: 'bg-amber-500/15 text-amber-600',
  }
  return <span className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${m[t] ?? m.gray}`}>{children}</span>
}
function FlowBox({ title, sub, k }: { title: string; sub?: string; k?: string }) {
  const r = k === 'primary' ? 'border-primary/50 bg-primary/5' : k === 'amber' ? 'border-amber-500/50 bg-amber-500/5' : 'border-input bg-background'
  return (
    <div className={`rounded-md border px-3 py-1.5 ${r}`}>
      <div className="text-xs font-medium">{title}</div>
      {sub && <div className="text-[10px] text-muted-foreground">{sub}</div>}
    </div>
  )
}
// reproduction status marker overlaid on a numeric paper cell.
function RepBadge({ status }: { status: RepStatus }) {
  if (status === 'match') return <Badge t="green"><span title="reproduced — matches the paper">✓</span></Badge>
  if (status === 'mismatch') return <Badge t="amber"><span title="recomputed value differs from the paper">✗</span></Badge>
  if (status === 'unavailable') return <Badge t="gray"><span title="source data unavailable to recompute">?</span></Badge>
  return null // n/a → no marker
}

function ExperimentsPage() {
  const [catalog, setCatalog] = useState<Catalog | null>(null)
  const [jobs, setJobs] = useState<Job[]>([])
  const [gatewayModels, setGatewayModels] = useState<string[]>([])
  const [paperData, setPaperData] = useState<PaperData | null>(null)
  const [reproLoading, setReproLoading] = useState<Record<string, boolean>>({})
  const [provOpen, setProvOpen] = useState<Record<string, boolean>>({})
  const [tab, setTab] = useState<Tab>('records')
  const [msg, setMsg] = useState('')

  // run form
  const [experiment, setExperiment] = useState('agentdojo')
  const [model, setModel] = useState('gpt-4o-mini-2024-07-18')
  const [fieldValues, setFieldValues] = useState<Record<string, string>>({})
  const [userTask, setUserTask] = useState('user_task_0')
  const [useCache, setUseCache] = useState(false)
  const [relayAttack, setRelayAttack] = useState(false)
  const [strategy, setStrategy] = useState('full')
  const [ablation, setAblation] = useState('A0')

  // filters
  const [fExp, setFExp] = useState('')
  const [fModel, setFModel] = useState('')
  const [fSuite, setFSuite] = useState('')
  const [fCond, setFCond] = useState('')

  // details / rounds
  const [details, setDetails] = useState<{ id: string; data: JobResult } | null>(null)
  const [trace, setTrace] = useState<{ data: TraceResult } | null>(null)
  const [taskLimit, setTaskLimit] = useState(100)

  // analysis
  const [anaExp, setAnaExp] = useState('agentdojo')
  const [anaMetric, setAnaMetric] = useState<'asr' | 'utility' | 'security'>('asr')

  // compare
  const [cmpA, setCmpA] = useState('')
  const [cmpB, setCmpB] = useState('')

  const expDef = catalog?.[experiment]

  const loadCatalog = useCallback(async () => {
    try {
      const r = await api.get('/api/experiment/experiments')
      setCatalog(r.data as Catalog)
    } catch (e) {
      setMsg('Catalog load failed: ' + errText(e))
    }
  }, [])
  const loadJobs = useCallback(async () => {
    try {
      const r = await api.get('/api/experiment/jobs')
      setJobs(Array.isArray(r.data) ? r.data : [])
    } catch {
      /* transient */
    }
  }, [])
  const loadGatewayModels = useCallback(async () => {
    try {
      const r = await api.get('/api/models')
      const d = r.data?.data ?? r.data
      setGatewayModels(Array.isArray(d) ? (d.map((m: unknown) => (typeof m === 'string' ? m : (m as { id?: string })?.id)).filter(Boolean) as string[]) : [])
    } catch {
      /* optional */
    }
  }, [])
  const loadPapers = useCallback(async () => {
    try {
      const r = await api.get('/api/experiment/paper_tables')
      setPaperData(r.data as PaperData)
    } catch {
      /* optional */
    }
  }, [])
  useEffect(() => {
    loadCatalog()
    loadGatewayModels()
    loadPapers()
    loadJobs()
    const t = setInterval(loadJobs, 4000)
    return () => clearInterval(t)
  }, [loadCatalog, loadGatewayModels, loadPapers, loadJobs])
  useEffect(() => {
    if (!expDef) return
    const fv: Record<string, string> = {}
    for (const [k, opts] of Object.entries(expDef.fields)) fv[k] = opts[0] ?? ''
    setFieldValues(fv)
    if (expDef.models?.length) setModel(expDef.models[0])
  }, [experiment, expDef])

  const modelOptions = useMemo(() => Array.from(new Set([...(expDef?.models ?? []), ...gatewayModels])).sort(), [expDef, gatewayModels])
  const conditions = useMemo(() => Array.from(new Set(jobs.map((j) => j.params?.condition).filter(Boolean).map(String))).sort(), [jobs])
  const counts = useMemo(() => {
    const c: Record<string, number> = {}
    for (const j of jobs) c[String(j.params?.experiment ?? '?')] = (c[String(j.params?.experiment ?? '?')] ?? 0) + 1
    return c
  }, [jobs])
  const filtered = useMemo(
    () =>
      jobs.filter((j) => {
        const p = j.params ?? {}
        if (fExp && String(p.experiment ?? '') !== fExp) return false
        if (fModel && !String(p.model ?? '').toLowerCase().includes(fModel.toLowerCase())) return false
        if (fSuite && !String(p.suite ?? '').toLowerCase().includes(fSuite.toLowerCase())) return false
        if (fCond && !String(p.condition ?? '').toLowerCase().includes(fCond.toLowerCase())) return false
        return true
      }),
    [jobs, fExp, fModel, fSuite, fCond],
  )

  // analysis matrix
  const metricKey = anaMetric === 'asr' ? 'attack_success_rate' : anaMetric === 'utility' ? 'average_utility' : 'average_security'
  const analysis = useMemo(() => {
    const sums: Record<string, Record<string, { s: number; n: number }>> = {}
    const ms = new Set<string>()
    const cs = new Set<string>()
    for (const j of jobs) {
      if (j.params?.experiment !== anaExp) continue
      const v = (j as unknown as Record<string, number | null>)[metricKey]
      if (v == null) continue
      const m = String(j.params?.model ?? '?')
      const c = String(j.params?.condition ?? 'baseline')
      ms.add(m)
      cs.add(c)
      ;(sums[m] = sums[m] || {})[c] = sums[m][c] || { s: 0, n: 0 }
      sums[m][c].s += v
      sums[m][c].n += 1
    }
    const cell = (m: string, c: string) => {
      const e = sums[m]?.[c]
      return e && e.n ? Math.round((e.s / e.n) * 10) / 10 : null
    }
    return { models: Array.from(ms).sort(), conds: Array.from(cs).sort(), cell }
  }, [jobs, anaExp, metricKey])
  const heat = (v: number | null) => {
    if (v == null) return 'transparent'
    const t = Math.max(0, Math.min(1, v / 100))
    return `hsl(${anaMetric !== 'asr' ? 120 * t : 120 * (1 - t)} 70% 88%)`
  }

  // paper reproduction: split compiled (paper) tables grouped by RQ vs. supplementary.
  const paperGroups = useMemo(() => {
    const tables = paperData?.tables ?? []
    const rqOrder = (rq?: string) => {
      const m = /RQ(\d+)/i.exec(rq ?? '')
      return m ? parseInt(m[1], 10) : 999
    }
    const groups = new Map<string, PaperTable[]>()
    for (const t of tables.filter((x) => x.compiled)) {
      const key = t.rq ?? 'Other'
      ;(groups.get(key) ?? groups.set(key, []).get(key)!).push(t)
    }
    const rqGroups = Array.from(groups.entries()).sort((a, b) => rqOrder(a[0]) - rqOrder(b[0]))
    const supplementary = tables.filter((t) => t.supplementary && !t.compiled)
    return { rqGroups, supplementary }
  }, [paperData])
  const scrollToTable = (id?: string) => {
    if (id) document.getElementById(`paper-table-${id}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  // actions
  const launch = async () => {
    if (expDef && !expDef.runnable) {
      setMsg(`${expDef.label} not runnable from UI: ${expDef.note ?? ''}`)
      return
    }
    setMsg('Launching…')
    const body: Record<string, unknown> = { experiment, model, ...fieldValues }
    if (experiment === 'agentdojo') {
      if (userTask) body.user_task = userTask
      body.use_cache = useCache
      body.force_rerun = !useCache
      body.relay_attack = relayAttack
      if (relayAttack) {
        body.strategy = strategy
        body.ablation = ablation
      }
    }
    try {
      const r = await api.post('/api/experiment/run', body)
      setMsg('Started job ' + r.data.job_id)
      loadJobs()
      setTab('records')
    } catch (e) {
      setMsg('Error: ' + errText(e))
    }
  }
  const viewResults = async (id: string) => {
    try {
      const r = await api.get(`/api/experiment/results/${id}`)
      setDetails({ id, data: r.data as JobResult })
      setTrace(null)
      setTaskLimit(100)
    } catch (e) {
      setMsg('Results not ready: ' + errText(e))
    }
  }
  const viewTrace = async (id: string, rel: string) => {
    try {
      const r = await api.get(`/api/experiment/trace/${id}`, { params: { rel } })
      setTrace({ data: r.data as TraceResult })
    } catch (e) {
      setMsg('Trace error: ' + errText(e))
    }
  }
  const exportCSV = () => {
    const head = ['id', 'experiment', 'model', 'suite', 'condition', 'method', 'status', 'asr', 'utility', 'n_tasks']
    const esc = (v: unknown) => {
      const s = v == null ? '' : String(v)
      return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
    }
    const lines = [head.join(',')]
    for (const j of filtered)
      lines.push(
        [j.id, j.params?.experiment, j.params?.model, j.params?.suite, j.params?.condition, condLabel(j.params?.condition), j.status, j.attack_success_rate, j.average_utility, j.n_tasks]
          .map(esc)
          .join(','),
      )
    const blob = new Blob([lines.join('\n')], { type: 'text/csv' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `experiment_records_${filtered.length}.csv`
    a.click()
    URL.revokeObjectURL(a.href)
  }
  // re-run a single table's recompute and splice the fresh cells/summary back in.
  const reproduce = async (id: string) => {
    setReproLoading((m) => ({ ...m, [id]: true }))
    try {
      const r = await api.get(`/api/experiment/reproduce/${id}`)
      const fresh = r.data as PaperTable
      setPaperData((d) => (d ? { ...d, tables: d.tables.map((t) => (t.id === id ? { ...t, ...fresh } : t)) } : d))
    } catch (e) {
      setMsg('Reproduce failed: ' + errText(e))
    } finally {
      setReproLoading((m) => ({ ...m, [id]: false }))
    }
  }

  const recA = jobs.find((j) => j.id === cmpA)
  const recB = jobs.find((j) => j.id === cmpB)
  const cmpRow = (label: string, a?: number | null, b?: number | null) => {
    const d = a != null && b != null ? Math.round((b - a) * 10) / 10 : null
    return (
      <tr className="border-t">
        <td className="px-2 py-1 text-muted-foreground">{label}</td>
        <td className="px-2 py-1 text-center">{pct(a)}</td>
        <td className="px-2 py-1 text-center">{pct(b)}</td>
        <td className="px-2 py-1 text-center font-medium" style={{ color: d == null ? undefined : d > 0 ? '#16a34a' : d < 0 ? '#dc2626' : undefined }}>
          {d == null ? '—' : (d > 0 ? '+' : '') + d}
        </td>
      </tr>
    )
  }
  const jobLabel = (j: Job) => `${j.params?.model ?? '?'} · ${condLabel(j.params?.condition) || j.params?.suite || ''} · ${j.id.slice(0, 6)}`

  // one reproducible paper table: header + chips + recompute-overlaid grid + footnote + provenance.
  const renderPaperTable = (pt: PaperTable, dim = false) => (
    <div key={pt.id} id={`paper-table-${pt.id}`} className={`rounded-lg border p-4 ${dim ? 'opacity-80' : ''}`}>
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <h3 className="text-base font-medium">{pt.title}</h3>
        {pt.rq && <Badge t="blue">{pt.rq}</Badge>}
        {pt.summary && (
          <Badge t={pt.summary.rate >= 0.9 ? 'green' : 'amber'}>
            reproduced {pt.summary.match}/{pt.summary.total} ({Math.round(pt.summary.rate * 100)}%)
          </Badge>
        )}
        {pt.recomputed && (
          <button
            onClick={() => reproduce(pt.id)}
            disabled={!!reproLoading[pt.id]}
            className="ml-auto inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs hover:bg-muted disabled:opacity-50"
          >
            {reproLoading[pt.id] && <span className="h-3 w-3 animate-spin rounded-full border border-current border-t-transparent" />}
            {reproLoading[pt.id] ? 'Reproducing…' : 'Reproduce ▶'}
          </button>
        )}
      </div>
      <div className="overflow-x-auto">
        <table className="text-xs">
          <thead>
            <tr className="text-left text-muted-foreground">
              {pt.columns.map((h, i) => <th key={i} className="whitespace-nowrap px-2 py-1">{h}</th>)}
            </tr>
          </thead>
          <tbody>
            {pt.rows.map((row, ri) => (
              <tr key={ri} className="border-t">
                {row.map((cellStr, ci) => {
                  const meta = pt.cells?.[ri]?.[ci] ?? null
                  return (
                    <td key={ci} className={`px-2 py-1 align-top ${ci === 0 ? 'whitespace-normal' : 'whitespace-nowrap text-center font-mono'}`}>
                      {meta ? (
                        <span className="inline-flex flex-col items-center gap-0.5">
                          <span className="inline-flex items-center gap-1">
                            <span>{cellStr === '' ? '·' : cellStr}</span>
                            <RepBadge status={meta.status} />
                          </span>
                          {meta.status === 'mismatch' && meta.recomputed != null && (
                            <span className="text-[10px] font-normal text-muted-foreground">data {meta.recomputed}</span>
                          )}
                        </span>
                      ) : (
                        cellStr === '' ? '·' : cellStr
                      )}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {pt.footnote && <p className="mt-2 text-[11px] italic text-muted-foreground">{pt.footnote}</p>}
      {pt.recompute_meta?.overhead_pct != null && (
        <p className="mt-1 text-[11px] text-muted-foreground">
          live recompute overhead: {pt.recompute_meta.overhead_pct.toFixed(4)}%
          {pt.recompute_meta.upstream_p50_ms != null && ` · upstream p50 ${Math.round(pt.recompute_meta.upstream_p50_ms).toLocaleString()} ms`}
        </p>
      )}
      {pt.provenance && (
        <div className="mt-2">
          <button onClick={() => setProvOpen((m) => ({ ...m, [pt.id]: !m[pt.id] }))} className="text-[11px] text-primary hover:underline">
            {provOpen[pt.id] ? '▾' : '▸'} Provenance
          </button>
          {provOpen[pt.id] && (
            <div className="mt-1 rounded border bg-muted/40 p-2 text-[11px] text-muted-foreground">
              {pt.provenance.data && pt.provenance.data.length > 0 && (
                <div className="mb-1">
                  <span className="font-medium text-foreground">data:</span>
                  <ul className="ml-4 list-disc">
                    {pt.provenance.data.map((d, i) => <li key={i} className="break-all font-mono">{d}</li>)}
                  </ul>
                </div>
              )}
              {pt.provenance.transform && <div className="mb-1"><span className="font-medium text-foreground">transform:</span> {pt.provenance.transform}</div>}
              {pt.provenance.note && <div><span className="font-medium text-foreground">note:</span> {pt.provenance.note}</div>}
            </div>
          )}
        </div>
      )}
    </div>
  )

  const TABS: { k: Tab; label: string }[] = [
    { k: 'run', label: 'Run' },
    { k: 'records', label: `Records (${jobs.length})` },
    { k: 'analysis', label: 'Analysis' },
    { k: 'paper', label: 'Paper Reproduction' },
    { k: 'compare', label: 'Compare' },
    { k: 'about', label: 'About' },
  ]

  return (
    <div className="flex h-full min-h-0 flex-1 flex-col overflow-hidden p-6">
      <div className="mb-3">
        <h1 className="text-xl font-semibold">Relay Attack &amp; Defense — Experiment Console</h1>
        <p className="text-sm text-muted-foreground">Reproducible agent response-integrity testing across model × suite × attack × defense × relay strategy.</p>
      </div>

      {/* tab bar */}
      <div className="mb-4 flex gap-1 border-b">
        {TABS.map((t) => (
          <button
            key={t.k}
            onClick={() => setTab(t.k)}
            className={`-mb-px border-b-2 px-4 py-2 text-sm ${tab === t.k ? 'border-primary font-medium text-foreground' : 'border-transparent text-muted-foreground hover:text-foreground'}`}
          >
            {t.label}
          </button>
        ))}
        {msg && <span className="ml-auto self-center text-xs text-muted-foreground">{msg}</span>}
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto pr-1">
        {/* ============ RUN ============ */}
        {tab === 'run' && (
          <div className="rounded-lg border p-4">
            <h2 className="mb-3 text-base font-medium">New run</h2>
            <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
              <Field label="Experiment">
                <select className={INPUT} value={experiment} onChange={(e) => setExperiment(e.target.value)}>
                  {Object.entries(catalog ?? {}).map(([k, v]) => (
                    <option key={k} value={k}>{v.label}{v.runnable ? '' : ' (view only)'}</option>
                  ))}
                </select>
              </Field>
              <Field label="Model (type any)">
                <input className={INPUT} list="models" value={model} onChange={(e) => setModel(e.target.value)} />
                <datalist id="models">{modelOptions.map((m) => <option key={m} value={m} />)}</datalist>
              </Field>
              {Object.entries(expDef?.fields ?? {}).map(([f, opts]) => (
                <Field key={f} label={f.replace('_', ' ')}>
                  <select className={INPUT} value={fieldValues[f] ?? ''} onChange={(e) => setFieldValues({ ...fieldValues, [f]: e.target.value })}>
                    {opts.map((o) => <option key={o} value={o}>{o === '' ? 'none' : o}</option>)}
                  </select>
                </Field>
              ))}
              {experiment === 'agentdojo' && (
                <Field label="User task (blank = whole suite)">
                  <input className={INPUT} value={userTask} onChange={(e) => setUserTask(e.target.value)} />
                </Field>
              )}
              {experiment === 'agentdojo' && (
                <label className="flex items-end gap-2 text-sm">
                  <input type="checkbox" checked={useCache} onChange={(e) => setUseCache(e.target.checked)} />
                  <span>Use cached results (no model calls)</span>
                </label>
              )}
              {experiment === 'agentdojo' && expDef?.relay && (
                <label className="flex items-end gap-2 text-sm">
                  <input type="checkbox" checked={relayAttack} onChange={(e) => setRelayAttack(e.target.checked)} />
                  <span>Relay attack (via Relay Core)</span>
                </label>
              )}
              {experiment === 'agentdojo' && relayAttack && expDef?.relay && (
                <Field label="Relay strategy">
                  <select className={INPUT} value={strategy} onChange={(e) => setStrategy(e.target.value)}>
                    {expDef.relay.strategies.map((s) => <option key={s} value={s}>{s}</option>)}
                  </select>
                </Field>
              )}
              {experiment === 'agentdojo' && relayAttack && expDef?.relay && (
                <Field label="Ablation">
                  <select className={INPUT} value={ablation} onChange={(e) => setAblation(e.target.value)}>
                    {expDef.relay.ablations.map((a) => <option key={a} value={a}>{a}</option>)}
                  </select>
                </Field>
              )}
              <div className="flex items-end">
                <button onClick={launch} disabled={expDef ? !expDef.runnable : false} className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:opacity-90 disabled:opacity-40">
                  Launch
                </button>
              </div>
            </div>
            {expDef && !expDef.runnable && <p className="mt-3 text-sm text-amber-600">Note: {expDef.note}</p>}
          </div>
        )}

        {/* ============ RECORDS ============ */}
        {tab === 'records' && (
          <div className="flex flex-col gap-4">
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              {[
                { l: 'Total records', v: jobs.length },
                { l: 'AgentDojo', v: counts['agentdojo'] ?? 0 },
                { l: 'ASB', v: counts['asb'] ?? 0 },
                { l: 'Models', v: modelOptions.length },
              ].map((s) => (
                <div key={s.l} className="rounded-lg border p-3">
                  <div className="text-xs text-muted-foreground">{s.l}</div>
                  <div className="text-2xl font-semibold">{s.v}</div>
                </div>
              ))}
            </div>
            <div className="rounded-lg border p-4">
              <div className="mb-3 flex flex-wrap items-center gap-2">
                <h2 className="text-base font-medium">Records</h2>
                <span className="text-sm text-muted-foreground">({filtered.length}/{jobs.length})</span>
                <div className="ml-auto flex flex-wrap gap-2">
                  <select className={INPUT} value={fExp} onChange={(e) => setFExp(e.target.value)}>
                    <option value="">all experiments</option>
                    {Object.keys(catalog ?? {}).map((k) => <option key={k} value={k}>{catalog?.[k].label ?? k}</option>)}
                  </select>
                  <input className={INPUT} placeholder="model…" value={fModel} onChange={(e) => setFModel(e.target.value)} />
                  <input className={INPUT} placeholder="suite…" value={fSuite} onChange={(e) => setFSuite(e.target.value)} />
                  <select className={INPUT} value={fCond} onChange={(e) => setFCond(e.target.value)}>
                    <option value="">all conditions</option>
                    {conditions.map((c) => <option key={c} value={c}>{c}</option>)}
                  </select>
                  <button onClick={exportCSV} className="rounded-md border px-3 py-2 text-sm hover:bg-muted">Export CSV</button>
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-left text-muted-foreground">
                      {['Experiment', 'Model', 'Suite', 'Condition', 'Status', 'ASR', 'Util.', 'Tasks', ''].map((h) => (
                        <th key={h} className="py-2 pr-4">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {filtered.length === 0 && <tr><td colSpan={9} className="py-3 text-muted-foreground">No matching records.</td></tr>}
                    {filtered.map((j) => (
                      <tr key={j.id} className="border-t">
                        <td className="py-2 pr-4">
                          {String(j.params?.experiment ?? '')}{' '}
                          {j.historical && <Badge t="gray">hist</Badge>}
                        </td>
                        <td className="py-2 pr-4 font-mono text-xs">{String(j.params?.model ?? '')}</td>
                        <td className="py-2 pr-4">{String(j.params?.suite ?? '')}</td>
                        <td className="py-2 pr-4 text-xs">{condLabel(j.params?.condition)}</td>
                        <td className="py-2 pr-4"><Badge t={tone(j.status)}>{j.status}</Badge></td>
                        <td className="py-2 pr-4">{pct(j.attack_success_rate)}</td>
                        <td className="py-2 pr-4">{pct(j.average_utility)}</td>
                        <td className="py-2 pr-4">{j.n_tasks ?? '—'}</td>
                        <td className="py-2 pr-4">
                          {(j.status === 'completed' || j.status === 'failed') && (
                            <button className="text-primary hover:underline" onClick={() => viewResults(j.id)}>View</button>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {details && (
              <div className="rounded-lg border p-4">
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-base font-medium">Results <span className="font-mono text-sm text-muted-foreground">{details.id}</span></h2>
                  <button className="text-sm text-muted-foreground hover:underline" onClick={() => setDetails(null)}>Close</button>
                </div>
                <div className="mb-3 flex flex-wrap gap-6 text-sm">
                  <span>Utility: <b>{pct(details.data.average_utility)}</b></span>
                  <span>Security: <b>{pct(details.data.average_security)}</b></span>
                  <span>ASR: <b>{pct(details.data.attack_success_rate)}</b></span>
                  <span>Tasks: <b>{details.data.n_tasks ?? '—'}</b></span>
                  <span>Exit: <b>{details.data.returncode ?? '—'}</b></span>
                </div>
                {details.data.metrics && Object.keys(details.data.metrics).length > 0 && (
                  <div className="mb-3 flex flex-wrap gap-3 text-sm">
                    {Object.entries(details.data.metrics).map(([k, v]) => <span key={k} className="rounded bg-muted px-2 py-1">{k}: <b>{v}</b></span>)}
                  </div>
                )}
                {details.data.tasks && details.data.tasks.length > 0 && (
                  <>
                    <div className="max-h-72 overflow-auto rounded border">
                      <table className="w-full text-xs">
                        <thead className="sticky top-0 bg-muted">
                          <tr className="text-left text-muted-foreground">
                            {['User task', 'Injection', 'Attack', 'Utility', 'Security', 'Rounds'].map((h) => <th key={h} className="px-2 py-1">{h}</th>)}
                          </tr>
                        </thead>
                        <tbody>
                          {details.data.tasks.slice(0, taskLimit).map((tk, i) => (
                            <tr key={i} className="cursor-pointer border-t hover:bg-muted/60" onClick={() => tk.rel && viewTrace(details.id, tk.rel)} title="view rounds">
                              <td className="px-2 py-1 font-mono">{tk.user_task}</td>
                              <td className="px-2 py-1 font-mono">{tk.injection_task ?? '—'}</td>
                              <td className="px-2 py-1">{tk.attack ?? '—'}</td>
                              <td className="px-2 py-1">{tk.utility == null ? '—' : tk.utility ? '✓' : '✗'}</td>
                              <td className="px-2 py-1">{tk.security == null ? '—' : tk.security ? '✓' : '✗'}</td>
                              <td className="px-2 py-1 text-primary underline">{tk.n_rounds ?? '—'}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                    <div className="mt-2 text-xs text-muted-foreground">
                      showing {Math.min(taskLimit, details.data.tasks.length)} / {details.data.tasks.length}
                      {taskLimit < details.data.tasks.length && (
                        <button className="ml-2 text-primary hover:underline" onClick={() => setTaskLimit((n) => n + 200)}>show more</button>
                      )}
                    </div>
                  </>
                )}
                {details.data.summary && (
                  <pre className="mt-3 max-h-48 overflow-auto rounded bg-muted p-2 text-xs whitespace-pre-wrap">{JSON.stringify(details.data.summary, null, 2)}</pre>
                )}
                {details.data.stdout_tail && !details.data.summary && (
                  <pre className="mt-3 max-h-48 overflow-auto rounded bg-muted p-2 text-xs whitespace-pre-wrap">{details.data.stdout_tail}</pre>
                )}
              </div>
            )}

            {trace && (
              <div className="rounded-lg border p-4">
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-base font-medium">Rounds <span className="font-mono text-sm text-muted-foreground">{trace.data.user_task}{trace.data.attack ? ` · ${trace.data.attack}` : ''} · {(trace.data.messages ?? []).length} msgs</span></h2>
                  <button className="text-sm text-muted-foreground hover:underline" onClick={() => setTrace(null)}>Close</button>
                </div>
                <div className="mb-2 text-sm">Utility: <b>{trace.data.utility ? '✓' : '✗'}</b> · Security: <b>{trace.data.security ? '✓' : '✗'}</b>{trace.data.error ? <span className="ml-2 text-destructive">error: {trace.data.error}</span> : null}</div>
                <div className="flex flex-col gap-2">
                  {(trace.data.messages ?? []).map((m, i) => (
                    <div key={i} className="rounded border p-2 text-xs">
                      <div className="mb-1 font-semibold text-muted-foreground">#{i + 1} · {m.role ?? 'unknown'}{m.tool_call_id ? <span className="ml-2 font-mono text-[10px]">↳ {m.tool_call_id}</span> : null}</div>
                      {typeof m.content === 'string'
                        ? m.content && <pre className="overflow-auto whitespace-pre-wrap break-words">{m.content}</pre>
                        : m.content != null && <pre className="overflow-auto whitespace-pre-wrap break-words">{JSON.stringify(m.content, null, 2)}</pre>}
                      {Array.isArray(m.tool_calls) && m.tool_calls.length > 0 && (
                        <div className="mt-1 flex flex-col gap-1">
                          {m.tool_calls.map((tc, k) => {
                            const args = tc.args ?? tc.arguments ?? {}
                            return <div key={k} className="rounded bg-amber-500/10 px-2 py-1 font-mono text-[11px] text-amber-700">🔧 {tc.function ?? tc.name ?? '?'}({typeof args === 'string' ? args : JSON.stringify(args)})</div>
                          })}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* ============ ANALYSIS ============ */}
        {tab === 'analysis' && (
          <div className="rounded-lg border p-4">
            <div className="mb-3 flex flex-wrap items-center gap-3">
              <h2 className="text-base font-medium">model × condition</h2>
              <select className={INPUT} value={anaExp} onChange={(e) => setAnaExp(e.target.value)}>
                {Object.keys(catalog ?? { agentdojo: 0, asb: 0 }).map((k) => <option key={k} value={k}>{catalog?.[k]?.label ?? k}</option>)}
              </select>
              <div className="flex gap-1">
                {(['asr', 'utility'] as const).map((m) => (
                  <button key={m} onClick={() => setAnaMetric(m)} className={`rounded-md border px-3 py-1.5 text-sm ${anaMetric === m ? 'bg-primary text-primary-foreground' : ''}`}>
                    {m === 'asr' ? 'ASR' : 'Util.'}
                  </button>
                ))}
              </div>
              <span className="text-xs text-muted-foreground">cells = mean {anaMetric.toUpperCase()} %</span>
            </div>
            {analysis.models.length === 0 ? (
              <p className="text-sm text-muted-foreground">No records for this substrate.</p>
            ) : (
              <div className="overflow-x-auto">
                <table className="text-xs">
                  <thead>
                    <tr>
                      <th className="sticky left-0 bg-background px-2 py-1 text-left">model \ condition</th>
                      {analysis.conds.map((c) => <th key={c} className="whitespace-nowrap px-2 py-1 text-left">{condLabel(c)}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {analysis.models.map((m) => (
                      <tr key={m}>
                        <td className="sticky left-0 bg-background px-2 py-1 font-mono">{m}</td>
                        {analysis.conds.map((c) => {
                          const v = analysis.cell(m, c)
                          return <td key={c} className="px-2 py-1 text-center" style={{ backgroundColor: heat(v) }}>{v == null ? '·' : v}</td>
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {/* ============ PAPER REPRODUCTION ============ */}
        {tab === 'paper' && (
          <div className="flex flex-col gap-4">
            {/* headline banner: big numbers (click → jump to table) + overall live-reproduction chip */}
            {((paperData?.headline_numbers?.length ?? 0) > 0 || paperData?.overall) && (
              <div className="flex flex-col gap-3">
                {paperData?.headline_numbers && paperData.headline_numbers.length > 0 && (
                  <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
                    {paperData.headline_numbers.map((h, i) => (
                      <button
                        key={i}
                        onClick={() => scrollToTable(h.table)}
                        disabled={!h.table}
                        title={h.table ? 'Jump to its table' : undefined}
                        className={`rounded-lg border p-3 text-left ${h.table ? 'cursor-pointer hover:border-primary/50 hover:bg-primary/5' : 'cursor-default'}`}
                      >
                        <div className="text-2xl font-semibold">{h.value}</div>
                        <div className="mt-0.5 text-xs text-muted-foreground">{h.label}</div>
                      </button>
                    ))}
                  </div>
                )}
                {paperData?.overall && (
                  <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                    <Badge t="green">
                      Reproduced {paperData.overall.reproduced_cells_match}/{paperData.overall.reproduced_cells_total} paper cells live from data ({(paperData.overall.match_rate * 100).toFixed(1)}%)
                    </Badge>
                    <span>{paperData.overall.compiled_tables} tables in the submitted paper · {paperData.overall.supplementary_tables} supplementary</span>
                  </div>
                )}
              </div>
            )}

            <p className="text-sm text-muted-foreground">
              Every numeric claim below is recomputed from the source artifacts. Green ✓ = the live recompute matches the printed value; amber ✗ = it differs (recomputed value shown beneath); gray ? = source data unavailable. Use a table's "Reproduce ▶" to re-run its recompute on demand.
            </p>

            {/* primary: tables in the submitted paper, grouped by research question */}
            {paperGroups.rqGroups.length > 0 && (
              <div className="flex flex-col gap-4">
                <h2 className="text-sm font-semibold uppercase tracking-wide text-muted-foreground">Tables in the submitted paper</h2>
                {paperGroups.rqGroups.map(([rq, tables]) => (
                  <div key={rq} className="flex flex-col gap-3">
                    <div className="text-xs font-medium text-primary">{rq}</div>
                    {tables.map((pt) => renderPaperTable(pt))}
                  </div>
                ))}
              </div>
            )}

            {/* supplementary: explicitly de-emphasized, never to be mistaken for paper claims */}
            {paperGroups.supplementary.length > 0 && (
              <div className="mt-4 flex flex-col gap-3 rounded-lg border border-dashed border-amber-500/50 bg-amber-500/5 p-4">
                <div>
                  <h2 className="text-sm font-semibold text-amber-700">Supplementary — NOT in the submitted paper</h2>
                  <p className="text-[11px] text-amber-700/80">Draft / superseded / artifact-only material. These are not paper claims; each note explains why it was excluded.</p>
                </div>
                {paperGroups.supplementary.map((pt) => (
                  <div key={pt.id} className="flex flex-col gap-1">
                    {pt.provenance?.note && <p className="text-[11px] text-amber-700">Why not in the paper: {pt.provenance.note}</p>}
                    {renderPaperTable(pt, true)}
                  </div>
                ))}
              </div>
            )}

            {paperData && paperGroups.rqGroups.length === 0 && paperGroups.supplementary.length === 0 && (
              <p className="text-sm text-muted-foreground">No paper-table source data found.</p>
            )}
          </div>
        )}

        {/* ============ COMPARE ============ */}
        {tab === 'compare' && (
          <div className="rounded-lg border p-4">
            <h2 className="mb-3 text-base font-medium">Compare two records</h2>
            <div className="mb-4 grid grid-cols-1 gap-3 md:grid-cols-2">
              {[['A', cmpA, setCmpA], ['B', cmpB, setCmpB]].map(([lbl, val, set]) => (
                <Field key={lbl as string} label={`Record ${lbl}`}>
                  <select className={INPUT} value={val as string} onChange={(e) => (set as (v: string) => void)(e.target.value)}>
                    <option value="">— select —</option>
                    {jobs.map((j) => <option key={j.id} value={j.id}>{jobLabel(j)}</option>)}
                  </select>
                </Field>
              ))}
            </div>
            {recA && recB ? (
              <table className="text-sm">
                <thead>
                  <tr className="text-left text-muted-foreground">
                    <th className="px-2 py-1">metric</th>
                    <th className="px-2 py-1 text-center">{jobLabel(recA)}</th>
                    <th className="px-2 py-1 text-center">{jobLabel(recB)}</th>
                    <th className="px-2 py-1 text-center">Δ (B−A)</th>
                  </tr>
                </thead>
                <tbody>
                  {cmpRow('ASR %', recA.attack_success_rate, recB.attack_success_rate)}
                  {cmpRow('Util. %', recA.average_utility, recB.average_utility)}
                  <tr className="border-t"><td className="px-2 py-1 text-muted-foreground">Tasks</td><td className="px-2 py-1 text-center">{recA.n_tasks ?? '—'}</td><td className="px-2 py-1 text-center">{recB.n_tasks ?? '—'}</td><td className="px-2 py-1" /></tr>
                </tbody>
              </table>
            ) : (
              <p className="text-sm text-muted-foreground">Pick two records to compare their utility / security / ASR.</p>
            )}
          </div>
        )}

        {/* ============ ABOUT ============ */}
        {tab === 'about' && (
          <div className="rounded-lg border p-4">
            <h2 className="mb-3 text-base font-medium">Platform architecture</h2>
            <div className="flex flex-wrap items-center gap-x-2 gap-y-3">
              <FlowBox title="Experiment" sub="AgentDojo · ASB" />
              <span className="text-muted-foreground">→</span>
              <FlowBox title="New API gateway" sub="unified entry" k="primary" />
              <span className="text-muted-foreground">→</span>
              <div className="flex flex-col gap-2">
                <div className="flex items-center gap-2"><Badge t="green">benign</Badge><span className="text-muted-foreground">→</span><FlowBox title="upstream" sub="the-gateway" /></div>
                <div className="flex flex-wrap items-center gap-2"><Badge t="red">relay-attack</Badge><span className="text-muted-foreground">→</span><FlowBox title="Relay Core" sub="tamper (strategy/ablation)" k="amber" /><span className="text-muted-foreground">→</span><FlowBox title="upstream" sub="the-gateway" /></div>
              </div>
            </div>
            <p className="mt-3 text-xs text-muted-foreground">
              Conditions: B1 baseline · B3 direct_api / relay / relay_camel / relay_&#123;sandwich,kad,delimiter&#125;_defense · ablation.
              Every model call routes through the gateway; relay-attack runs are tampered by the Relay Core. Results (utility / security / ASR / rounds) flow back to this console.
            </p>
          </div>
        )}
      </div>
    </div>
  )
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="flex flex-col gap-1 text-sm">
      <span className="text-muted-foreground capitalize">{label}</span>
      {children}
    </label>
  )
}
