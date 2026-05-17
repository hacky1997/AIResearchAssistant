"use client"

import { useEffect, useState, useCallback } from "react"
import { useParams, useRouter } from "next/navigation"
import {
  CheckCircle2, XCircle, Clock, Loader2, AlertCircle,
  Download, FileText, FlaskConical, Presentation,
  BookOpen, ChevronDown, ChevronUp, Send,
} from "lucide-react"
import { api, ApiError, PipelineStatusResponse, PipelineStage, StageResult } from "@/lib/api"
import { session } from "@/lib/session"

// ── Stage display config ────────────────────────────────────────────────────

const STAGE_META: Record<PipelineStage, { label: string; emoji: string }> = {
  input_gateway:     { label: "Topic validation",     emoji: "🎯" },
  literature_search: { label: "Literature search",    emoji: "📚" },
  q1_validation:     { label: "Q1 validation",        emoji: "✅" },
  summarisation:     { label: "Summarisation",         emoji: "✍️" },
  venue_ranking:     { label: "Venue ranking",         emoji: "🏛️" },
  gap_analysis:      { label: "Gap analysis",          emoji: "🔍" },
  dataset_fetch:     { label: "Dataset fetch",         emoji: "💾" },
  latex_draft:       { label: "LaTeX draft",           emoji: "📄" },
  hitl_review:       { label: "Your review",           emoji: "👤" },
  experiment_build:  { label: "Experiment notebook",   emoji: "🧪" },
  results_parse:     { label: "Results parsing",       emoji: "📊" },
  final_paper:       { label: "Final paper",           emoji: "🎓" },
  ppt_generation:    { label: "Presentation",          emoji: "📊" },
}

// ── Sub-components ──────────────────────────────────────────────────────────

function StageRow({ stage }: { stage: StageResult }) {
  const meta   = STAGE_META[stage.stage] || { label: stage.stage, emoji: "•" }
  const status = stage.status

  return (
    <div className="flex items-start gap-3 py-2.5">
      <div className="mt-0.5 shrink-0">
        {status === "completed" && <CheckCircle2 className="w-4 h-4 text-green-500" />}
        {status === "running"   && <Loader2 className="w-4 h-4 text-accent animate-spin" />}
        {status === "failed"    && <XCircle className="w-4 h-4 text-red-500" />}
        {status === "waiting_for_human" && <Clock className="w-4 h-4 text-amber-500" />}
        {status === "pending"   && <div className="w-4 h-4 rounded-full border-2 border-slate-200" />}
      </div>
      <div className="flex-1 min-w-0">
        <div className="flex items-center gap-2">
          <span className="text-sm font-medium text-slate-700">
            {meta.emoji} {meta.label}
          </span>
          {status === "running" && (
            <span className="text-xs text-accent animate-pulse">in progress</span>
          )}
          {status === "waiting_for_human" && (
            <span className="text-xs text-amber-600 font-medium">needs your input</span>
          )}
        </div>
        {stage.summary && (
          <p className="text-xs text-slate-400 mt-0.5 truncate">{stage.summary}</p>
        )}
        {stage.error && (
          <p className="text-xs text-red-500 mt-0.5">{stage.error}</p>
        )}
      </div>
    </div>
  )
}

function ProgressBar({ pct }: { pct: number }) {
  return (
    <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
      <div
        className={`h-full rounded-full transition-all duration-700 ${
          pct === 100 ? "bg-green-500" : "progress-animated"
        }`}
        style={{ width: `${Math.max(4, pct)}%` }}
      />
    </div>
  )
}

// ── HITL Review panel ────────────────────────────────────────────────────────

function HITLPanel({ pipelineId, onDone }: { pipelineId: string; onDone: () => void }) {
  const [action, setAction]     = useState<"approve" | "edit" | "reject">("approve")
  const [latex, setLatex]       = useState("")
  const [reason, setReason]     = useState("")
  const [submitting, setSubmitting] = useState(false)
  const [error, setError]       = useState<string | null>(null)

  async function submit() {
    setSubmitting(true)
    setError(null)
    try {
      await api.submitHITLReview(
        pipelineId, action,
        action === "edit" ? latex : undefined,
        action === "reject" ? reason : undefined,
      )
      onDone()
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Submission failed.")
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="bg-amber-50 border border-amber-200 rounded-2xl p-5 mt-4">
      <h3 className="font-semibold text-slate-800 mb-1 flex items-center gap-2">
        <span>👤</span> Review your LaTeX draft
      </h3>
      <p className="text-xs text-slate-500 mb-4">
        The first draft is ready. Review it, make edits if needed, then approve
        to continue to the experiment notebook.
      </p>

      <div className="flex gap-2 mb-4">
        {(["approve", "edit", "reject"] as const).map(a => (
          <button
            key={a}
            onClick={() => setAction(a)}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium capitalize transition-colors ${
              action === a
                ? a === "approve" ? "bg-green-100 text-green-700 border border-green-200"
                  : a === "reject" ? "bg-red-100 text-red-700 border border-red-200"
                  : "bg-accent/10 text-accent border border-accent/20"
                : "bg-white text-slate-500 border border-slate-200 hover:border-slate-300"
            }`}
          >
            {a}
          </button>
        ))}
      </div>

      {action === "edit" && (
        <textarea
          rows={8}
          placeholder="Paste your edited LaTeX here…"
          value={latex}
          onChange={e => setLatex(e.target.value)}
          className="w-full px-3 py-2 text-xs font-mono border border-slate-200
                     rounded-lg resize-none focus:outline-none focus:ring-2
                     focus:ring-accent/40 mb-3 latex-editor"
        />
      )}

      {action === "reject" && (
        <input
          type="text"
          placeholder="Reason for rejection…"
          value={reason}
          onChange={e => setReason(e.target.value)}
          className="w-full px-3 py-2 text-sm border border-slate-200 rounded-lg
                     focus:outline-none focus:ring-2 focus:ring-accent/40 mb-3"
        />
      )}

      {error && (
        <p className="text-xs text-red-600 mb-3 flex items-center gap-1.5">
          <AlertCircle className="w-3.5 h-3.5" />
          {error}
        </p>
      )}

      <button
        onClick={submit}
        disabled={submitting}
        className="flex items-center gap-2 px-4 py-2 bg-navy text-white text-sm
                   font-medium rounded-lg hover:bg-navy/90 disabled:opacity-50
                   disabled:cursor-not-allowed transition-colors"
      >
        {submitting ? (
          <><Loader2 className="w-3.5 h-3.5 animate-spin" /> Submitting…</>
        ) : (
          <><Send className="w-3.5 h-3.5" /> Submit review</>
        )}
      </button>
    </div>
  )
}

// ── Results upload panel ─────────────────────────────────────────────────────

function ResultsPanel({ pipelineId, onDone }: { pipelineId: string; onDone: () => void }) {
  const [source, setSource]       = useState<"huggingface" | "google_drive">("huggingface")
  const [hfRepo, setHfRepo]       = useState("")
  const [driveUrl, setDriveUrl]   = useState("")
  const [submitting, setSubmitting] = useState(false)
  const [error, setError]         = useState<string | null>(null)

  async function submit() {
    setSubmitting(true)
    setError(null)
    try {
      await api.uploadResults(
        pipelineId, source,
        source === "huggingface" ? hfRepo : undefined,
        source === "google_drive" ? driveUrl : undefined,
      )
      onDone()
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Failed to submit results.")
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="bg-blue-50 border border-blue-200 rounded-2xl p-5 mt-4">
      <h3 className="font-semibold text-slate-800 mb-1 flex items-center gap-2">
        <span>📊</span> Share your experiment results
      </h3>
      <p className="text-xs text-slate-500 mb-4">
        Run your notebook and upload <code className="font-mono bg-white px-1 rounded">results/results.json</code> to
        HuggingFace or Google Drive. Then share the link here.
      </p>

      <div className="flex gap-2 mb-4">
        {(["huggingface", "google_drive"] as const).map(s => (
          <button
            key={s}
            onClick={() => setSource(s)}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
              source === s
                ? "bg-accent/10 text-accent border border-accent/20"
                : "bg-white text-slate-500 border border-slate-200 hover:border-slate-300"
            }`}
          >
            {s === "huggingface" ? "🤗 HuggingFace" : "📁 Google Drive"}
          </button>
        ))}
      </div>

      {source === "huggingface" ? (
        <input
          type="text"
          placeholder="username/repo-name"
          value={hfRepo}
          onChange={e => setHfRepo(e.target.value)}
          className="w-full px-3 py-2 text-sm border border-slate-200 rounded-lg
                     focus:outline-none focus:ring-2 focus:ring-accent/40 mb-3 font-mono"
        />
      ) : (
        <input
          type="text"
          placeholder="https://drive.google.com/file/d/..."
          value={driveUrl}
          onChange={e => setDriveUrl(e.target.value)}
          className="w-full px-3 py-2 text-sm border border-slate-200 rounded-lg
                     focus:outline-none focus:ring-2 focus:ring-accent/40 mb-3"
        />
      )}

      {error && (
        <p className="text-xs text-red-600 mb-3 flex items-center gap-1.5">
          <AlertCircle className="w-3.5 h-3.5" />
          {error}
        </p>
      )}

      <button
        onClick={submit}
        disabled={submitting || (!hfRepo && !driveUrl)}
        className="flex items-center gap-2 px-4 py-2 bg-navy text-white text-sm
                   font-medium rounded-lg hover:bg-navy/90 disabled:opacity-50
                   disabled:cursor-not-allowed transition-colors"
      >
        {submitting ? (
          <><Loader2 className="w-3.5 h-3.5 animate-spin" /> Submitting…</>
        ) : (
          <><Send className="w-3.5 h-3.5" /> Submit results</>
        )}
      </button>
    </div>
  )
}

// ── Outputs panel ────────────────────────────────────────────────────────────

function OutputsPanel({ pipelineId }: { pipelineId: string }) {
  const [outputs, setOutputs] = useState<Awaited<ReturnType<typeof api.getOutputs>> | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    api.getOutputs(pipelineId)
      .then(setOutputs)
      .catch(() => {})
      .finally(() => setLoading(false))
  }, [pipelineId])

  if (loading) return (
    <div className="flex items-center gap-2 py-4 text-sm text-slate-500">
      <Loader2 className="w-4 h-4 animate-spin" />
      Loading outputs…
    </div>
  )

  if (!outputs) return null

  const links = [
    { label: "Final paper (.tex)",       url: outputs.latex_url,      icon: FileText },
    { label: "PDF",                       url: outputs.pdf_url,        icon: BookOpen },
    { label: "Experiment notebook",       url: outputs.notebook_url,   icon: FlaskConical },
    { label: "Presentation (.pptx)",      url: outputs.ppt_url,        icon: Presentation },
    { label: "Paper summaries (.md)",     url: outputs.summaries_url,  icon: FileText },
    { label: "Gap report (.md)",          url: outputs.gap_report_url, icon: FileText },
  ].filter(l => l.url)

  return (
    <div className="bg-green-50 border border-green-200 rounded-2xl p-5 mt-4">
      <h3 className="font-semibold text-slate-800 mb-3 flex items-center gap-2">
        <CheckCircle2 className="w-4 h-4 text-green-500" />
        Pipeline complete — your outputs
      </h3>
      <div className="space-y-2">
        {links.map(({ label, url, icon: Icon }) => (
          <a
            key={label}
            href={url!}
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center gap-3 p-3 bg-white rounded-xl border border-slate-200
                       hover:border-green-300 transition-colors group"
          >
            <Icon className="w-4 h-4 text-slate-400 group-hover:text-green-600" />
            <span className="text-sm text-slate-700 flex-1">{label}</span>
            <Download className="w-3.5 h-3.5 text-slate-300 group-hover:text-green-500" />
          </a>
        ))}
      </div>
      <p className="text-xs text-slate-400 mt-3">
        Links expire in 24 hours. Download your files now.
      </p>
    </div>
  )
}

// ── Main pipeline page ────────────────────────────────────────────────────────

export default function PipelinePage() {
  const params   = useParams()
  const router   = useRouter()
  const pipelineId = params.id as string

  const [status, setStatus]         = useState<PipelineStatusResponse | null>(null)
  const [showAllStages, setShowAll] = useState(false)
  const [error, setError]           = useState<string | null>(null)
  const [hitlDone, setHitlDone]     = useState(false)
  const [resultsDone, setResultsDone] = useState(false)

  const poll = useCallback(async () => {
    if (!pipelineId) return
    try {
      const s = await api.getPipelineStatus(pipelineId)
      setStatus(s)
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Failed to load pipeline status.")
    }
  }, [pipelineId])

  useEffect(() => {
    if (!session.isActive()) { router.replace("/"); return }
    poll()
    const interval = setInterval(() => {
      if (status?.status !== "completed" && status?.status !== "failed") {
        poll()
      }
    }, 3000)
    return () => clearInterval(interval)
  }, [poll, status?.status, router])

  if (!status) return (
    <div className="flex items-center justify-center py-20">
      <Loader2 className="w-6 h-6 animate-spin text-accent" />
    </div>
  )

  const isWaitingHITL = status.status === "waiting_for_human" &&
                        status.current_stage === "hitl_review"
  const isWaitingResults = status.status === "waiting_for_human" &&
                           status.current_stage === "results_parse"
  const isComplete = status.status === "completed"
  const isFailed   = status.status === "failed"

  const displayedStages = showAllStages
    ? status.stages
    : status.stages.filter(s => s.status !== "pending").slice(-6)

  return (
    <div className="max-w-2xl mx-auto">
      {/* Header */}
      <div className="flex items-start justify-between mb-6">
        <div>
          <h1 className="text-xl font-bold text-slate-800 mb-0.5">
            {isComplete ? "🎓 Pipeline complete" :
             isFailed   ? "❌ Pipeline failed" :
             isWaitingHITL ? "👤 Review needed" :
             isWaitingResults ? "📊 Awaiting results" :
             "⚙️ Running pipeline…"}
          </h1>
          <p className="text-xs text-slate-400 font-mono">{pipelineId}</p>
        </div>
        <div className="text-right">
          <span className="text-2xl font-bold text-slate-800">{status.progress_pct}%</span>
        </div>
      </div>

      {/* Progress bar */}
      <ProgressBar pct={status.progress_pct} />

      {/* Stages */}
      <div className="mt-5 bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
        <div className="divide-y divide-slate-50">
          {displayedStages.map(s => (
            <StageRow key={s.stage} stage={s} />
          ))}
        </div>

        {status.stages.length > 6 && (
          <button
            onClick={() => setShowAll(v => !v)}
            className="mt-3 flex items-center gap-1 text-xs text-slate-400
                       hover:text-slate-600 transition-colors"
          >
            {showAllStages ? (
              <><ChevronUp className="w-3.5 h-3.5" /> Show less</>
            ) : (
              <><ChevronDown className="w-3.5 h-3.5" /> Show all {status.stages.length} stages</>
            )}
          </button>
        )}
      </div>

      {/* Action panels */}
      {isWaitingHITL && !hitlDone && (
        <HITLPanel pipelineId={pipelineId} onDone={() => { setHitlDone(true); poll() }} />
      )}

      {isWaitingResults && !resultsDone && (
        <ResultsPanel pipelineId={pipelineId} onDone={() => { setResultsDone(true); poll() }} />
      )}

      {isComplete && (
        <OutputsPanel pipelineId={pipelineId} />
      )}

      {isFailed && (
        <div className="mt-4 bg-red-50 border border-red-200 rounded-2xl p-5">
          <h3 className="font-semibold text-red-800 mb-1 flex items-center gap-2">
            <XCircle className="w-4 h-4" /> Pipeline failed
          </h3>
          <p className="text-xs text-red-600 mb-3">
            {status.stages.find(s => s.status === "failed")?.error ||
             "An unexpected error occurred."}
          </p>
          <button
            onClick={() => router.push("/pipeline/new")}
            className="text-xs text-red-700 underline hover:no-underline"
          >
            Start a new pipeline
          </button>
        </div>
      )}

      {error && (
        <div className="mt-4 flex items-start gap-2 p-3 bg-red-50 rounded-lg border border-red-100">
          <AlertCircle className="w-4 h-4 text-red-500 mt-0.5 shrink-0" />
          <p className="text-xs text-red-700">{error}</p>
        </div>
      )}
    </div>
  )
}
