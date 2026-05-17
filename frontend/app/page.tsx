"use client"

import { useState } from "react"
import { useRouter } from "next/navigation"
import { KeyRound, ArrowRight, AlertCircle, FlaskConical } from "lucide-react"
import { api, ApiError } from "@/lib/api"
import { session } from "@/lib/session"

export default function HomePage() {
  const router = useRouter()
  const [openaiKey, setOpenaiKey]       = useState("")
  const [anthropicKey, setAnthropicKey] = useState("")
  const [loading, setLoading]           = useState(false)
  const [error, setError]               = useState<string | null>(null)

  async function handleStart() {
    if (!openaiKey.trim().startsWith("sk-")) {
      setError("OpenAI key must start with 'sk-'")
      return
    }
    setLoading(true)
    setError(null)
    try {
      const resp = await api.createSession(
        openaiKey.trim(),
        anthropicKey.trim() || undefined,
      )
      session.setSessionId(resp.session_id)
      router.push("/pipeline/new")
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Failed to create session.")
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="max-w-lg mx-auto mt-12">
      {/* Hero */}
      <div className="text-center mb-10">
        <div className="inline-flex items-center justify-center w-14 h-14 rounded-2xl bg-navy mb-4">
          <FlaskConical className="w-7 h-7 text-white" />
        </div>
        <h1 className="text-3xl font-bold text-slate-800 mb-2">
          Research Assistant
        </h1>
        <p className="text-slate-500 text-sm leading-relaxed">
          From a research topic to a complete paper draft —
          literature search, gap analysis, LaTeX draft, and experiment notebook.
        </p>
      </div>

      {/* Key input card */}
      <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
        <div className="flex items-center gap-2 mb-5">
          <KeyRound className="w-4 h-4 text-slate-400" />
          <span className="text-sm font-medium text-slate-700">Your API Keys</span>
        </div>

        <p className="text-xs text-slate-500 mb-5 leading-relaxed">
          Your keys are encrypted and stored only for this browser session.
          They are deleted when you close the tab. We never log them.
        </p>

        <div className="space-y-3">
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1.5">
              OpenAI API Key <span className="text-red-500">*</span>
            </label>
            <input
              type="password"
              placeholder="sk-..."
              value={openaiKey}
              onChange={e => setOpenaiKey(e.target.value)}
              onKeyDown={e => e.key === "Enter" && handleStart()}
              className="w-full px-3 py-2 text-sm border border-slate-200 rounded-lg
                         focus:outline-none focus:ring-2 focus:ring-accent/40
                         focus:border-accent font-mono"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1.5">
              Anthropic API Key{" "}
              <span className="text-slate-400 font-normal">(optional — improves gap analysis)</span>
            </label>
            <input
              type="password"
              placeholder="sk-ant-..."
              value={anthropicKey}
              onChange={e => setAnthropicKey(e.target.value)}
              className="w-full px-3 py-2 text-sm border border-slate-200 rounded-lg
                         focus:outline-none focus:ring-2 focus:ring-accent/40
                         focus:border-accent font-mono"
            />
          </div>
        </div>

        {error && (
          <div className="mt-4 flex items-start gap-2 p-3 bg-red-50 rounded-lg border border-red-100">
            <AlertCircle className="w-4 h-4 text-red-500 mt-0.5 shrink-0" />
            <p className="text-xs text-red-700">{error}</p>
          </div>
        )}

        <button
          onClick={handleStart}
          disabled={loading || !openaiKey.trim()}
          className="mt-5 w-full flex items-center justify-center gap-2
                     bg-navy text-white text-sm font-medium py-2.5 px-4
                     rounded-lg hover:bg-navy/90 disabled:opacity-50
                     disabled:cursor-not-allowed transition-colors"
        >
          {loading ? (
            <span className="animate-pulse">Creating session…</span>
          ) : (
            <>
              Start Research Session
              <ArrowRight className="w-4 h-4" />
            </>
          )}
        </button>
      </div>

      {/* What it does */}
      <div className="mt-8 grid grid-cols-2 gap-3 text-xs text-slate-500">
        {[
          ["📚", "Literature search", "Q1 papers from Semantic Scholar + arXiv"],
          ["🔍", "Gap analysis",      "Structured gaps ranked by tractability"],
          ["📝", "LaTeX draft",       "Full paper draft from your template"],
          ["🧪", "Experiment notebook","Reproducible .ipynb for Colab/Kaggle"],
        ].map(([icon, title, desc]) => (
          <div key={title} className="bg-white rounded-xl border border-slate-200 p-3">
            <div className="text-base mb-1">{icon}</div>
            <div className="font-medium text-slate-700 mb-0.5">{title}</div>
            <div>{desc}</div>
          </div>
        ))}
      </div>
    </div>
  )
}
