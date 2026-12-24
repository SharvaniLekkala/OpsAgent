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
  llm_provider?: string | null;
  llm_model?: string | null;
  llm_latency_ms?: number;
  estimated_cost_usd?: number | null;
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

export interface LatencyStats {
  avg: number;
  p50: number;
  p95: number;
  p99: number;
}

export interface ProviderInfo {
  provider: string;
  model: string;
  configured: boolean;
  reachable: boolean | null;
  model_available?: boolean;
  active: boolean;
  is_local: boolean;
  error?: string;
}

export interface BenchmarkRetrievalRow {
  retriever: string;
  queries: number;
  recall_at_1: number;
  recall_at_2: number;
  recall_at_3: number;
  mrr: number;
  context_precision: number;
  context_recall: number;
  avg_latency_ms: number;
}

export interface MonitoringSnapshot {
  application: {
    uptime_seconds: number;
    total_requests: number;
    successful_requests: number;
    failed_requests: number;
    api_latency_ms: LatencyStats;
    sse_connection_failures: number;
    tool_execution_success: Record<string, number>;
    tool_execution_failures: Record<string, number>;
  };
  ai: {
    llm_inference_latency_ms: LatencyStats;
    llm_provider_usage: Record<string, number>;
    llm_provider_errors: Record<string, number>;
    llm_tokens_total: Record<string, number>;
    estimated_cost_usd_total: number;
    retrieval_latency_ms: LatencyStats;
    retrieved_documents_total: number;
    fallback_activations: number;
  };
  security: {
    prompt_injection_attempts: number;
    pii_detection_events: number;
    unauthorized_tool_attempts: number;
    invalid_approval_attempts: number;
    approved_operations: number;
    rejected_operations: number;
  };
  latest_benchmark: {
    run_name: string;
    retrieval: BenchmarkRetrievalRow[];
    llm_eval: Record<string, unknown>;
  } | null;
  providers: {
    active_provider: string;
    providers: ProviderInfo[];
  };
  privacy: {
    policy: string;
    presidio_available: boolean;
    active_backend: string;
  };
}

export interface AuditLogEntry {
  log_id: string;
  timestamp: string;
  caller: string;
  tool_name: string;
  args_json: string;
  status: string;
  result_summary: string;
}

export interface MeResponse {
  actor: string;
  role: string;
  permissions: string[];
}

export interface HealthReadyResponse {
  status: string;
  checks: {
    duckdb: boolean;
    runbooks: boolean;
    checkpoints_dir: boolean;
  };
  active_provider: string;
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

export const fetchAlarms = () => apiFetch<Alarm[]>("/v1/alarms");
export const fetchWorkOrders = () => apiFetch<WorkOrderHistoryItem[]>("/v1/work-orders");
export const fetchRun = (runId: string) => apiFetch<RunSummary>(`/v1/runs/${runId}`);
export const fetchMonitoring = () => apiFetch<MonitoringSnapshot>("/v1/monitoring");
export const fetchAuditLogs = () => apiFetch<AuditLogEntry[]>("/v1/audit-logs?limit=25");
export const fetchMe = () => apiFetch<MeResponse>("/v1/me");
export const fetchHealthReady = () => apiFetch<HealthReadyResponse>("/v1/health/ready");

export const selectProvider = (provider: string) =>
  apiFetch<{ active_provider: string; providers: ProviderInfo[] }>("/v1/providers/select", {
    method: "POST",
    body: JSON.stringify({ provider }),
  });

export const startRun = (alarmId: string, diagnosisMode: "hybrid" | "rules" = "hybrid") =>
  apiFetch<{ run_id: string; alarm_id: string; asset_id: string; status: string }>("/v1/runs", {
    method: "POST",
    body: JSON.stringify({ alarm_id: alarmId, diagnosis_mode: diagnosisMode }),
  });

export const approveRun = (
  runId: string,
  edits?: { title?: string; summary?: string; priority?: string; steps?: string[] }
) =>
  apiFetch<RunSummary>(`/v1/runs/${runId}/approve`, {
    method: "POST",
    body: JSON.stringify(edits || {}),
  });

export const rejectRun = (runId: string) =>
  apiFetch<RunSummary>(`/v1/runs/${runId}/reject`, {
    method: "POST",
  });

export function getRunStreamUrl(runId: string): string {
  return `${API_URL}/v1/runs/${runId}/stream?api_key=${encodeURIComponent(API_KEY)}`;
}
