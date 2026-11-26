export const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");
export const API_KEY = import.meta.env.VITE_API_KEY || "opsagent-dev-api-key";

export interface Alarm {
  alarm_id: string;
  asset_id: string;
  alarm_type: string;
  severity: string;
  triggered_at: string;
  status: string;
  description: string;
}

export interface ToolCallRecord {
  tool: string;
  args: Record<string, unknown>;
  result_summary: string;
}

export interface RunbookSection {
  section_id: string;
  asset_type: string;
  title: string;
  content: string;
  rrf_score?: number;
  bm25_rank?: number;
  vector_rank?: number;
}

export interface DiagnosisRecord {
  root_cause: string;
  confidence: number;
  evidence: string[];
  is_false_alarm: boolean;
  source?: string;
  fallback_reason?: string | null;
}

export interface WorkOrderDraft {
  work_order_id?: string | null;
  asset_id: string;
  title: string;
  summary: string;
  priority: "P1" | "P2" | "P3" | "P4";
  root_cause: string;
  steps: string[];
  evidence: string[];
  cited_sections: string[];
  approval_token?: string | null;
  status: string;
}

export interface RunSummary {
  run_id: string;
  alarm_id: string;
  asset_id: string;
  status: string;
  diagnosis_mode: string;
  tokens_used: number;
  tool_calls: ToolCallRecord[];
  runbook_sections: RunbookSection[];
  diagnosis: DiagnosisRecord | null;
  work_order: WorkOrderDraft | null;
  execution_result: Record<string, unknown> | null;
  final_status: string | null;
  resolution_notes: string | null;
  created_at: string;
}

export interface WorkOrderHistoryItem {
  work_order_id: string;
  asset_id: string;
  title: string;
  root_cause: string;
  priority: string;
  created_at: string;
  closed_at: string | null;
  resolution_notes: string;
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      "X-API-Key": API_KEY,
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    const errBody = await res.text();
    throw new Error(`API ${res.status}: ${errBody}`);
  }
  return res.json() as Promise<T>;
}

export const fetchAlarms = () => apiFetch<Alarm[]>("/alarms");
export const fetchWorkOrders = () => apiFetch<WorkOrderHistoryItem[]>("/work-orders");
export const fetchRun = (runId: string) => apiFetch<RunSummary>(`/runs/${runId}`);

export const startRun = (alarmId: string, diagnosisMode: "hybrid" | "rules" = "hybrid") =>
  apiFetch<{ run_id: string; alarm_id: string; asset_id: string; status: string }>("/runs", {
    method: "POST",
    body: JSON.stringify({ alarm_id: alarmId, diagnosis_mode: diagnosisMode }),
  });

export const approveRun = (
  runId: string,
  edits?: { title?: string; summary?: string; priority?: string; steps?: string[] }
) =>
  apiFetch<RunSummary>(`/runs/${runId}/approve`, {
    method: "POST",
    body: JSON.stringify(edits || {}),
  });

export const rejectRun = (runId: string) =>
  apiFetch<RunSummary>(`/runs/${runId}/reject`, {
    method: "POST",
  });

export function getRunStreamUrl(runId: string): string {
  return `${API_URL}/runs/${runId}/stream?api_key=${encodeURIComponent(API_KEY)}`;
}
