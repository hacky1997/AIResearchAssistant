"use client"

import { useState, useEffect } from "react"
import { useParams, useRouter } from "next/navigation"
import {
  CheckCircle2, Edit3, XCircle, AlertCircle,
  FileText, Download, Loader2, ArrowLeft,
} from "lucide-react"
import { api, ApiError } from "@/lib/api"
import { session } from "@/lib/session"

// Fetch the LaTeX draft content from the pipeline outputs
async function fetchLatexDraft(pipelineId: string): Promise<string> {
  try {
    const outputs = await api.getOutputs(pipelineId)
    if (outputs.latex_url) {
      const resp = await fetch(outputs.latex_url)
      if (resp.ok) return resp.text()
    }
  } catch {}
  return "% LaTeX draft not yet available.\n% The pipeline may still be generating it.\n"
}

type Action = "approve" | "edit" | "reject"

export default function HITLReviewPage() {
  const { id: pipelineId } = useParams<{ id: string }>()
  const router = useRouter()

  const [latex, setLatex]                 = useState<string>("")
  const [loading, setLoading]             = useState(true)
  const [submitting, setSubmitting]       = useState(false)
  const [action, setAction]               = useState<Action>("approve")
  const [rejectionReason, setRejectionReason] = useState("")
  const [error, setError]                 = useState<string | null>(null)
  const [submitted, setSubmitted]         = useState(false)

  useEffect(() => {
    if (!session.isActive()) { router.replace("/"); return }
    fetchLatexDraft(pipelineId).then(text => {
      setLatex(text)
      setLoading(false)
    })
  }, [pipelineId, router])

  async function handleSubmit() {
    if (action === "reject" && !rejectionReason.trim()) {
      setError("Please provide a reason for rejection.")
      return
    }
    setSubmitting(true)
    setError(null)
    try {
      await api.submitHITLReview(
        pipelineId,
        action,
        action === "edit" ? latex : undefined,
        action === "reject" ? rejectionReason : undefined,
      )
      setSubmitted(true)
      setTimeout(() => router.push(`/pipeline/${pipelineId}`), 1500)
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Failed to submit review.")
    } finally {
      setSubmitting(false)
    }
  }

  if (submitted) {
    return (
      <div className="flex flex-col items-center justify-center py-24 gap-4">
        <CheckCircle2 className="w-12 h-12 text-green-500" />
        <p className="text-lg font-semibold text-slate-800">Review submitted</p>
        <p className="text-sm text-slate-500">Returning to pipeline status…</p>
      </div>
    )
  }

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <button
            onClick={() => router.push(`/pipeline/${pipelineId}`)}
            className="flex items-center gap-1.5 text-sm text-slate-500
                       hover:text-slate-700 mb-2 transition-colors"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to pipeline
          </button>
          <h1 className="text-xl font-bold text-slate-800">
            Review LaTeX Draft
          </h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Review and approve, edit, or reject the v1 draft before experiments begin.
          </p>
        </div>
      </div>

      {/* Main layout */}
      <div className="grid grid-cols-1 lg:grid-cols-5 gap-5">
        {/* LaTeX editor — 3/5 width */}
        <div className="lg:col-span-3 bg-white rounded-2xl border border-slate-200 overflow-hidden shadow-sm">
          <div className="flex items-center justify-between px-4 py-3
                          border-b border-slate-100 bg-slate-50">
            <div className="flex items-center gap-2">
              <FileText className="w-4 h-4 text-slate-400" />
              <span className="text-sm font-medium text-slate-700">
                Draft v1 — edit directly below
              </span>
            </div>
            {!loading && (
              <span className="text-xs text-slate-400">
                {latex.split("\n").length} lines
              </span>
            )}
          </div>

          {loading ? (
            <div className="flex items-center justify-center py-20 gap-3">
              <Loader2 className="w-5 h-5 text-accent animate-spin" />
              <span className="text-sm text-slate-500">Loading draft…</span>
            </div>
          ) : (
            <textarea
              value={latex}
              onChange={e => setLatex(e.target.value)}
              spellCheck={false}
              className="latex-editor w-full h-[60vh] p-4 resize-none border-0
                         outline-none bg-white text-slate-800"
              placeholder="LaTeX content will appear here…"
            />
          )}
        </div>

        {/* Review panel — 2/5 width */}
        <div className="lg:col-span-2 space-y-4">
          {/* Action selector */}
          <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
            <p className="text-sm font-semibold text-slate-700 mb-4">
              Your decision
            </p>

            <div className="space-y-2.5">
              {/* Approve */}
              <button
                onClick={() => setAction("approve")}
                className={`w-full flex items-center gap-3 p-3 rounded-xl border
                            text-left transition-all ${
                              action === "approve"
                                ? "border-green-300 bg-green-50"
                                : "border-slate-200 hover:border-slate-300"
                            }`}
              >
                <CheckCircle2 className={`w-5 h-5 shrink-0 ${
                  action === "approve" ? "text-green-500" : "text-slate-300"
                }`} />
                <div>
                  <p className="text-sm font-medium text-slate-800">Approve</p>
                  <p className="text-xs text-slate-500">
                    Draft is good — proceed to experiment notebook.
                  </p>
                </div>
              </button>

              {/* Edit */}
              <button
                onClick={() => setAction("edit")}
                className={`w-full flex items-center gap-3 p-3 rounded-xl border
                            text-left transition-all ${
                              action === "edit"
                                ? "border-blue-300 bg-blue-50"
                                : "border-slate-200 hover:border-slate-300"
                            }`}
              >
                <Edit3 className={`w-5 h-5 shrink-0 ${
                  action === "edit" ? "text-blue-500" : "text-slate-300"
                }`} />
                <div>
                  <p className="text-sm font-medium text-slate-800">
                    Approve with edits
                  </p>
                  <p className="text-xs text-slate-500">
                    Edit the LaTeX above, then submit your version.
                  </p>
                </div>
              </button>

              {/* Reject */}
              <button
                onClick={() => setAction("reject")}
                className={`w-full flex items-center gap-3 p-3 rounded-xl border
                            text-left transition-all ${
                              action === "reject"
                                ? "border-red-300 bg-red-50"
                                : "border-slate-200 hover:border-slate-300"
                            }`}
              >
                <XCircle className={`w-5 h-5 shrink-0 ${
                  action === "reject" ? "text-red-500" : "text-slate-300"
                }`} />
                <div>
                  <p className="text-sm font-medium text-slate-800">Reject</p>
                  <p className="text-xs text-slate-500">
                    Stop pipeline. You'll need to start a new one.
                  </p>
                </div>
              </button>
            </div>

            {/* Rejection reason */}
            {action === "reject" && (
              <div className="mt-4">
                <label className="block text-xs font-medium text-slate-600 mb-1.5">
                  Reason (required)
                </label>
                <textarea
                  rows={3}
                  value={rejectionReason}
                  onChange={e => setRejectionReason(e.target.value)}
                  placeholder="e.g. Methodology section is wrong — wrong problem formulation"
                  className="w-full px-3 py-2 text-sm border border-slate-200 rounded-lg
                             resize-none focus:outline-none focus:ring-2
                             focus:ring-accent/40 focus:border-accent"
                />
              </div>
            )}

            {error && (
              <div className="mt-4 flex items-start gap-2 p-3 bg-red-50
                              rounded-lg border border-red-100">
                <AlertCircle className="w-4 h-4 text-red-500 mt-0.5 shrink-0" />
                <p className="text-xs text-red-700">{error}</p>
              </div>
            )}

            <button
              onClick={handleSubmit}
              disabled={submitting || loading}
              className={`mt-5 w-full flex items-center justify-center gap-2
                         text-white text-sm font-medium py-2.5 px-4 rounded-lg
                         transition-colors disabled:opacity-50 ${
                           action === "reject"
                             ? "bg-red-500 hover:bg-red-600"
                             : "bg-navy hover:bg-navy/90"
                         }`}
            >
              {submitting ? (
                <><Loader2 className="w-4 h-4 animate-spin" /> Submitting…</>
              ) : action === "approve" ? (
                <><CheckCircle2 className="w-4 h-4" /> Approve & Continue</>
              ) : action === "edit" ? (
                <><Edit3 className="w-4 h-4" /> Submit Edited Draft</>
              ) : (
                <><XCircle className="w-4 h-4" /> Reject Pipeline</>
              )}
            </button>
          </div>

          {/* Quick guide */}
          <div className="bg-slate-50 rounded-xl border border-slate-200 p-4">
            <p className="text-xs font-semibold text-slate-600 mb-3">
              What to check
            </p>
            <ul className="space-y-2 text-xs text-slate-500">
              {[
                "Abstract accurately describes your approach",
                "Introduction cites the right papers",
                "Methodology section describes your actual method",
                "TODO comments mark sections to fill after experiments",
                "\\cite{} keys follow the authorYEARword format",
              ].map(item => (
                <li key={item} className="flex items-start gap-1.5">
                  <span className="text-accent mt-0.5">•</span>
                  {item}
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  )
}
