/**
 * lib/api.ts
 *
 * Typed API client for the Research Assistant backend.
 * All fetch calls go through here — never use fetch() directly in components.
 *
 * Error handling:
 *   - Non-2xx responses throw ApiError with the backend's error message
 *   - Network failures throw the raw Error
 *   - Components can catch ApiError to show user-facing messages
 */

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    public detail?: string,
  ) {
    super(message)
    this.name = "ApiError"
  }
}

async function request<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const resp = await fetch(`${API_URL}${path}`, {
    headers: { "Content-Type": "application/json", ...options.headers },
    ...options,
  })

  if (!resp.ok) {
    let body: { error?: string; detail?: string } = {}
    try { body = await resp.json() } catch {}
    throw new ApiError(
      resp.status,
      body.error || `HTTP ${resp.status}`,
      body.detail,
    )
  }

  // 204 No Content
  if (resp.status === 204) return undefined as T
  return resp.json()
}

// ── Types ────────────────────────────────────────────────────────────────────

export interface SessionCreateResponse {
  session_id: string
  created_at: string
  message: string
}

export interface PipelineStartResponse {
  pipeline_id: string
  session_id: string
  status: PipelineStatus
  current_stage: PipelineStage
  message: string
}

export type PipelineStatus =
  | "pending"
  | "running"
  | "waiting_for_human"
  | "completed"
  | "failed"
  | "cancelled"

export type PipelineStage =
  | "input_gateway"
  | "literature_search"
  | "q1_validation"
  | "summarisation"
  | "venue_ranking"
  | "gap_analysis"
  | "dataset_fetch"
  | "latex_draft"
  | "hitl_review"
  | "experiment_build"
  | "results_parse"
  | "final_paper"
  | "ppt_generation"

export interface StageResult {
  stage: PipelineStage
  status: PipelineStatus
  started_at: string | null
  completed_at: string | null
  summary: string | null
  error: string | null
}

export interface PipelineStatusResponse {
  pipeline_id: string
  status: PipelineStatus
  current_stage: PipelineStage | null
  progress_pct: number
  stages: StageResult[]
  created_at: string
  updated_at: string
}

export interface TopicSuggestion {
  index: number
  topic: string
  domain: string
  sub_domain: string | null
  problem_statement: string
  keywords: string[]
  why_now: string
}

export interface TopicSuggestionsResponse {
  pipeline_id: string
  suggestions: TopicSuggestion[]
  message: string
}

export interface PipelineOutputsResponse {
  pipeline_id: string
  latex_url: string | null
  pdf_url: string | null
  notebook_url: string | null
  ppt_url: string | null
  summaries_url: string | null
  gap_report_url: string | null
  venue_list: Record<string, unknown>[]
  expires_at: string
}

// ── API calls ────────────────────────────────────────────────────────────────

export const api = {
  /** Create a new session with user-supplied API key */
  createSession: (openaiKey: string, anthropicKey?: string) =>
    request<SessionCreateResponse>("/session", {
      method: "POST",
      body: JSON.stringify({
        openai_api_key: openaiKey,
        anthropic_api_key: anthropicKey || undefined,
      }),
    }),

  /** Delete session and all encrypted keys */
  deleteSession: (sessionId: string) =>
    request<void>(`/session/${sessionId}`, { method: "DELETE" }),

  /** Start a pipeline (topic optional — omit for inference mode) */
  startPipeline: (
    sessionId: string,
    topic?: string,
    domainHint?: string,
    generatePpt = false,
  ) =>
    request<PipelineStartResponse>("/pipeline", {
      method: "POST",
      body: JSON.stringify({
        session_id: sessionId,
        topic: topic || undefined,
        domain_hint: domainHint || undefined,
        generate_ppt: generatePpt,
      }),
    }),

  /** Poll pipeline status */
  getPipelineStatus: (pipelineId: string) =>
    request<PipelineStatusResponse>(`/pipeline/${pipelineId}/status`),

  /** Get topic suggestions (inference mode) */
  getTopicSuggestions: (pipelineId: string) =>
    request<TopicSuggestionsResponse>(`/pipeline/${pipelineId}/suggestions`),

  /** Confirm selected or custom topic */
  confirmTopic: (pipelineId: string, selectedIndex?: number, customTopic?: string) =>
    request<PipelineStartResponse>(`/pipeline/${pipelineId}/confirm-topic`, {
      method: "POST",
      body: JSON.stringify({
        pipeline_id: pipelineId,
        selected_index: selectedIndex,
        custom_topic: customTopic || undefined,
      }),
    }),

  /** Submit HITL review (approve / edit / reject) */
  submitHITLReview: (
    pipelineId: string,
    action: "approve" | "edit" | "reject",
    editedLatex?: string,
    rejectionReason?: string,
  ) =>
    request(`/pipeline/${pipelineId}/hitl-review`, {
      method: "POST",
      body: JSON.stringify({
        pipeline_id: pipelineId,
        action,
        edited_latex: editedLatex || undefined,
        rejection_reason: rejectionReason || undefined,
      }),
    }),

  /** Provide experiment results location */
  uploadResults: (
    pipelineId: string,
    source: "huggingface" | "google_drive",
    hfRepoId?: string,
    driveFolderUrl?: string,
  ) =>
    request(`/pipeline/${pipelineId}/results`, {
      method: "POST",
      body: JSON.stringify({
        pipeline_id: pipelineId,
        source,
        hf_repo_id: hfRepoId || undefined,
        drive_folder_url: driveFolderUrl || undefined,
      }),
    }),

  /** Get signed download URLs for all outputs */
  getOutputs: (pipelineId: string) =>
    request<PipelineOutputsResponse>(`/pipeline/${pipelineId}/outputs`),

  /** Health check */
  health: () => request<{ status: string }>("/health"),
}
