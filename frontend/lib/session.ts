/**
 * lib/session.ts
 *
 * Session management for the frontend.
 * session_id and pipeline_id are stored in sessionStorage (tab-scoped).
 * They are cleared when the tab is closed.
 *
 * API keys are NEVER stored in the frontend — they go to the backend
 * once on session creation and are stored encrypted server-side.
 */

const KEYS = {
  SESSION_ID:  "ra_session_id",
  PIPELINE_ID: "ra_pipeline_id",
} as const

export const session = {
  setSessionId: (id: string) =>
    typeof window !== "undefined" && sessionStorage.setItem(KEYS.SESSION_ID, id),

  getSessionId: (): string | null =>
    typeof window !== "undefined" ? sessionStorage.getItem(KEYS.SESSION_ID) : null,

  setPipelineId: (id: string) =>
    typeof window !== "undefined" && sessionStorage.setItem(KEYS.PIPELINE_ID, id),

  getPipelineId: (): string | null =>
    typeof window !== "undefined" ? sessionStorage.getItem(KEYS.PIPELINE_ID) : null,

  clear: () => {
    if (typeof window === "undefined") return
    sessionStorage.removeItem(KEYS.SESSION_ID)
    sessionStorage.removeItem(KEYS.PIPELINE_ID)
  },

  isActive: (): boolean =>
    Boolean(session.getSessionId()),
}
