"use client"

import { useState, useEffect } from "react"
import { useRouter } from "next/navigation"
import { Search, Sparkles, AlertCircle, ChevronRight } from "lucide-react"
import { api, ApiError, TopicSuggestion } from "@/lib/api"
import { session } from "@/lib/session"

export default function NewPipelinePage() {
  const router = useRouter()
  const [mode, setMode]               = useState<"topic" | "suggest">("topic")
  const [topic, setTopic]             = useState("")
  const [generatePpt, setGeneratePpt] = useState(false)
  const [loading, setLoading]         = useState(false)
  const [error, setError]             = useState<string | null>(null)
  const [suggestions, setSuggestions] = useState<TopicSuggestion[]>([])
  const [loadingSuggestions, setLoadingSuggestions] = useState(false)

  useEffect(() => {
    if (!session.isActive()) router.replace("/")
  }, [router])

  async function handleStartWithTopic() {
    if (!topic.trim()) return
    setLoading(true)
    setError(null)
    const sid = session.getSessionId()!
    try {
      const resp = await api.startPipeline(sid, topic.trim(), undefined, generatePpt)
      session.setPipelineId(resp.pipeline_id)
      router.push(`/pipeline/${resp.pipeline_id}`)
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Failed to start pipeline.")
    } finally {
      setLoading(false)
    }
  }

  async function handleGetSuggestions() {
    setLoadingSuggestions(true)
    setError(null)
    const sid = session.getSessionId()!
    try {
      // Start pipeline without topic to trigger inference
      const resp = await api.startPipeline(sid, undefined, undefined, generatePpt)
      session.setPipelineId(resp.pipeline_id)

      // Poll for suggestions (they're generated in background)
      let attempts = 0
      const poll = async () => {
        attempts++
        try {
          const s = await api.getTopicSuggestions(resp.pipeline_id)
          setSuggestions(s.suggestions)
          setLoadingSuggestions(false)
        } catch {
          if (attempts < 15) setTimeout(poll, 2000)
          else {
            setError("Suggestions took too long. Try entering a topic manually.")
            setLoadingSuggestions(false)
          }
        }
      }
      setTimeout(poll, 3000)
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Failed to get suggestions.")
      setLoadingSuggestions(false)
    }
  }

  async function handleSelectSuggestion(index: number) {
    const pid = session.getPipelineId()!
    setLoading(true)
    try {
      await api.confirmTopic(pid, index)
      router.push(`/pipeline/${pid}`)
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Failed to confirm topic.")
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="max-w-2xl mx-auto">
      <div className="mb-8">
        <h1 className="text-2xl font-bold text-slate-800 mb-1">New Research Pipeline</h1>
        <p className="text-sm text-slate-500">
          Enter your research topic or let the system suggest active areas.
        </p>
      </div>

      {/* Mode toggle */}
      <div className="flex gap-2 mb-6 p-1 bg-slate-100 rounded-xl w-fit">
        {[
          { id: "topic",   icon: Search,    label: "I have a topic" },
          { id: "suggest", icon: Sparkles,  label: "Suggest for me" },
        ].map(({ id, icon: Icon, label }) => (
          <button
            key={id}
            onClick={() => setMode(id as "topic" | "suggest")}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium
                        transition-all ${
                          mode === id
                            ? "bg-white text-slate-800 shadow-sm"
                            : "text-slate-500 hover:text-slate-700"
                        }`}
          >
            <Icon className="w-3.5 h-3.5" />
            {label}
          </button>
        ))}
      </div>

      <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
        {mode === "topic" ? (
          <>
            <label className="block text-sm font-medium text-slate-700 mb-2">
              Research topic
            </label>
            <textarea
              rows={3}
              placeholder="e.g. sparse attention mechanisms for long clinical documents"
              value={topic}
              onChange={e => setTopic(e.target.value)}
              className="w-full px-3 py-2.5 text-sm border border-slate-200 rounded-lg
                         resize-none focus:outline-none focus:ring-2 focus:ring-accent/40
                         focus:border-accent"
            />
            <p className="text-xs text-slate-400 mt-1.5">
              Be specific — "sparse attention for clinical NLP" works better than "NLP".
            </p>
          </>
        ) : (
          <>
            <p className="text-sm text-slate-600 mb-4">
              The system will suggest 4 active research areas based on recent
              high-impact publications. You can select one or type your own.
            </p>

            {!suggestions.length && !loadingSuggestions && (
              <button
                onClick={handleGetSuggestions}
                className="flex items-center gap-2 px-4 py-2 bg-accent/10 text-accent
                           text-sm font-medium rounded-lg hover:bg-accent/20 transition-colors"
              >
                <Sparkles className="w-3.5 h-3.5" />
                Generate suggestions
              </button>
            )}

            {loadingSuggestions && (
              <div className="flex items-center gap-3 py-4">
                <div className="w-5 h-5 border-2 border-accent border-t-transparent
                                rounded-full animate-spin" />
                <span className="text-sm text-slate-500">
                  Scanning recent literature…
                </span>
              </div>
            )}

            {suggestions.length > 0 && (
              <div className="space-y-3">
                {suggestions.map(s => (
                  <button
                    key={s.index}
                    onClick={() => handleSelectSuggestion(s.index)}
                    disabled={loading}
                    className="w-full text-left p-4 rounded-xl border border-slate-200
                               hover:border-accent hover:bg-accent/5 transition-all group"
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="flex-1 min-w-0">
                        <p className="text-sm font-semibold text-slate-800 mb-1">
                          {s.topic}
                        </p>
                        <p className="text-xs text-slate-500 mb-2 leading-relaxed">
                          {s.problem_statement}
                        </p>
                        <p className="text-xs text-accent font-medium">
                          {s.why_now}
                        </p>
                      </div>
                      <ChevronRight className="w-4 h-4 text-slate-300 group-hover:text-accent
                                               shrink-0 mt-0.5 transition-colors" />
                    </div>
                  </button>
                ))}
              </div>
            )}
          </>
        )}

        {/* PPT toggle */}
        <div className="mt-5 flex items-center gap-3 pt-4 border-t border-slate-100">
          <input
            type="checkbox"
            id="ppt"
            checked={generatePpt}
            onChange={e => setGeneratePpt(e.target.checked)}
            className="w-4 h-4 accent-accent"
          />
          <label htmlFor="ppt" className="text-sm text-slate-600 cursor-pointer">
            Also generate a presentation (.pptx) at the end
          </label>
        </div>

        {error && (
          <div className="mt-4 flex items-start gap-2 p-3 bg-red-50 rounded-lg border border-red-100">
            <AlertCircle className="w-4 h-4 text-red-500 mt-0.5 shrink-0" />
            <p className="text-xs text-red-700">{error}</p>
          </div>
        )}

        {mode === "topic" && (
          <button
            onClick={handleStartWithTopic}
            disabled={loading || !topic.trim()}
            className="mt-5 w-full flex items-center justify-center gap-2
                       bg-navy text-white text-sm font-medium py-2.5 px-4
                       rounded-lg hover:bg-navy/90 disabled:opacity-50
                       disabled:cursor-not-allowed transition-colors"
          >
            {loading ? (
              <span className="animate-pulse">Starting…</span>
            ) : (
              <>
                Start Pipeline
                <ChevronRight className="w-4 h-4" />
              </>
            )}
          </button>
        )}
      </div>
    </div>
  )
}
