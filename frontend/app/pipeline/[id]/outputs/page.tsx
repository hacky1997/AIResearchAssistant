"use client"

import { useState, useEffect } from "react"
import { useParams, useRouter } from "next/navigation"
import {
  FileText, FlaskConical, Presentation, BookOpen,
  BarChart2, ArrowLeft, Download,
  Loader2, AlertCircle, CheckCircle2, Clock,
} from "lucide-react"
import { api, ApiError, PipelineOutputsResponse, PipelineStatusResponse } from "@/lib/api"
import { session } from "@/lib/session"

interface OutputFile {
  key: keyof PipelineOutputsResponse
  label: string
  description: string
  icon: React.ElementType
  ext: string
}

const OUTPUT_FILES: OutputFile[] = [
  {
    key: "latex_url",
    label: "Final LaTeX paper",
    description: "Complete .tex file (v2 with results)",
    icon: FileText,
    ext: ".tex",
  },
  {
    key: "pdf_url",
    label: "PDF (compiled)",
    description: "Compiled PDF — requires LaTeX on your machine",
    icon: FileText,
    ext: ".pdf",
  },
  {
    key: "notebook_url",
    label: "Experiment notebook",
    description: "Jupyter .ipynb — open in Colab or Kaggle",
    icon: FlaskConical,
    ext: ".ipynb",
  },
  {
    key: "summaries_url",
    label: "Feynman summaries",
    description: "All paper summaries in Markdown",
    icon: BookOpen,
    ext: ".md",
  },
  {
    key: "gap_report_url",
    label: "Gap analysis report",
    description: "Ranked gaps with evidence and experiments",
    icon: BarChart2,
    ext: ".md",
  },
  {
    key: "ppt_url",
    label: "Presentation",
    description: ".pptx — open in PowerPoint or Keynote",
    icon: Presentation,
    ext: ".pptx",
  },
]

interface Venue {
  name?: string
  rationale?: string
  venue_type?: string
  sjr_score?: number
  acceptance_rate?: number
}

function VenueCard({ venue, rank }: { venue: Venue; rank: number }) {
  return (
    <div className="flex items-start gap-3 p-3 rounded-xl border border-slate-200 bg-white">
      <div className="w-7 h-7 rounded-lg bg-navy/10 flex items-center justify-center
                      shrink-0 text-xs font-bold text-navy">
        {rank}
      </div>
      <div className="min-w-0">
        <p className="text-sm font-semibold text-slate-800 truncate">
          {String(venue.name || "")}
        </p>
        <p className="text-xs text-slate-500 mt-0.5">{String(venue.rationale || "")}</p>
        <div className="flex items-center gap-2 mt-1.5">
          <span className="text-xs bg-slate-100 text-slate-600 px-2 py-0.5 rounded-full">
            {String(venue.venue_type || "")}
          </span>
          <span className="text-xs text-slate-500">
            SJR {Number(venue.sjr_score || 0).toFixed(2)}
          </span>
          {Number(venue.acceptance_rate || 0) > 0 && (
            <span className="text-xs text-slate-500">
              {(Number(venue.acceptance_rate) * 100).toFixed(0)}% acceptance
            </span>
          )}
        </div>
      </div>
    </div>
  )
}

export default function OutputsPage() {
  const { id: pipelineId } = useParams<{ id: string }>()
  const router = useRouter()

  const [outputs, setOutputs] = useState<PipelineOutputsResponse | null>(null)
  const [status, setStatus] = useState<PipelineStatusResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!session.isActive()) { router.replace("/"); return }

    async function load() {
      try {
        const [s, o] = await Promise.all([
          api.getPipelineStatus(pipelineId),
          api.getOutputs(pipelineId).catch(() => null),
        ])
        setStatus(s)
        setOutputs(o)
      } catch (e) {
        setError(e instanceof ApiError ? e.message : "Failed to load outputs.")
      } finally {
        setLoading(false)
      }
    }
    load()
  }, [pipelineId, router])

  if (loading) {
    return (
      <div className="flex items-center justify-center py-24 gap-3">
        <Loader2 className="w-5 h-5 text-accent animate-spin" />
        <span className="text-sm text-slate-500">Loading outputs…</span>
      </div>
    )
  }

  const isPending = status?.status === "running" || status?.status === "pending"
  const isCompleted = status?.status === "completed"
  const isFailed = status?.status === "failed"

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <button
          onClick={() => router.push(`/pipeline/${pipelineId}`)}
          className="flex items-center gap-1.5 text-sm text-slate-500
                     hover:text-slate-700 mb-2 transition-colors"
        >
          <ArrowLeft className="w-3.5 h-3.5" />
          Back to pipeline
        </button>
        <h1 className="text-xl font-bold text-slate-800">Pipeline Outputs</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Download your research artefacts. Links expire after 24 hours.
        </p>
      </div>

      {/* Status banner */}
      {isPending && (
        <div className="flex items-center gap-3 p-4 bg-blue-50 rounded-xl
                        border border-blue-100">
          <Loader2 className="w-4 h-4 text-accent animate-spin shrink-0" />
          <p className="text-sm text-blue-700">
            Pipeline is still running. Outputs will appear here when complete.
          </p>
        </div>
      )}

      {isFailed && (
        <div className="flex items-start gap-3 p-4 bg-red-50 rounded-xl
                        border border-red-100">
          <AlertCircle className="w-4 h-4 text-red-500 mt-0.5 shrink-0" />
          <div>
            <p className="text-sm font-medium text-red-700">Pipeline failed</p>
            <p className="text-xs text-red-600 mt-0.5">
              Some outputs may still be available from stages that completed.
            </p>
          </div>
        </div>
      )}

      {isCompleted && (
        <div className="flex items-center gap-3 p-4 bg-green-50 rounded-xl
                        border border-green-100">
          <CheckCircle2 className="w-4 h-4 text-green-500 shrink-0" />
          <p className="text-sm text-green-700 font-medium">
            Pipeline complete — all outputs are ready.
          </p>
        </div>
      )}

      {error && (
        <div className="flex items-start gap-2 p-4 bg-red-50 rounded-xl border border-red-100">
          <AlertCircle className="w-4 h-4 text-red-500 mt-0.5 shrink-0" />
          <p className="text-sm text-red-700">{error}</p>
        </div>
      )}

      {/* Download grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        {OUTPUT_FILES.map(({ key, label, description, icon: Icon, ext }) => {
          const url = outputs?.[key] as string | null | undefined
          const available = Boolean(url)

          return (
            <div
              key={key}
              className={`bg-white rounded-xl border p-4 shadow-sm transition-all ${available
                  ? "border-slate-200 hover:border-accent/40 hover:shadow-md"
                  : "border-slate-100 opacity-50"
                }`}
            >
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-start gap-3">
                  <div className={`w-9 h-9 rounded-lg flex items-center justify-center
                                   shrink-0 ${available ? "bg-navy/10" : "bg-slate-100"
                    }`}>
                    <Icon className={`w-4 h-4 ${available ? "text-navy" : "text-slate-300"
                      }`} />
                  </div>
                  <div>
                    <p className="text-sm font-semibold text-slate-800">{label}</p>
                    <p className="text-xs text-slate-500 mt-0.5">{description}</p>
                  </div>
                </div>

                {available ? (
                  <a
                    href={url!}
                    target="_blank"
                    rel="noopener noreferrer"
                    download
                    className="flex items-center gap-1.5 px-3 py-1.5 bg-navy text-white
                               text-xs font-medium rounded-lg hover:bg-navy/90
                               transition-colors shrink-0"
                  >
                    <Download className="w-3 h-3" />
                    {ext}
                  </a>
                ) : (
                  <div className="flex items-center gap-1.5 px-3 py-1.5 bg-slate-100
                                  text-slate-400 text-xs font-medium rounded-lg shrink-0">
                    <Clock className="w-3 h-3" />
                    Pending
                  </div>
                )}
              </div>
            </div>
          )
        })}
      </div>

      {/* Venue recommendations */}
      {outputs && outputs.venue_list && outputs.venue_list.length > 0 && (
        <div>
          <h2 className="text-base font-semibold text-slate-800 mb-3">
            Recommended submission venues
          </h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {outputs.venue_list.slice(0, 6).map((venue, i) => (
              <VenueCard key={i} venue={venue as Venue} rank={i + 1} />
            ))}
          </div>
        </div>
      )}

      {/* Expiry notice */}
      {outputs && outputs.expires_at && (
        <p className="text-xs text-slate-400 text-center">
          Download links expire{" "}
          {new Date(outputs.expires_at).toLocaleString(undefined, {
            dateStyle: "medium",
            timeStyle: "short",
          })}
          . After that, contact support to regenerate them.
        </p>
      )}
    </div>
  )
}
