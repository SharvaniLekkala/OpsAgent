import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  BarChart3,
  Cpu,
  HeartPulse,
  RefreshCw,
  ShieldAlert,
  Wrench,
} from "lucide-react";
import {
  fetchAuditLogs,
  fetchHealthReady,
  fetchMe,
  fetchMonitoring,
  selectProvider,
} from "../api";

export default function Monitoring() {
  const queryClient = useQueryClient();

  const { data: snap, isLoading, isError, error, refetch } = useQuery({
    queryKey: ["monitoring"],
    queryFn: fetchMonitoring,
    refetchInterval: 10000,
  });

  const { data: me } = useQuery({
    queryKey: ["me"],
    queryFn: fetchMe,
  });

  const { data: health } = useQuery({
    queryKey: ["health-ready"],
    queryFn: fetchHealthReady,
    refetchInterval: 15000,
  });

  const { data: audits } = useQuery({
    queryKey: ["audit-logs"],
    queryFn: fetchAuditLogs,
    refetchInterval: 15000,
  });

  const switchMutation = useMutation({
    mutationFn: (provider: string) => selectProvider(provider),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["monitoring"] });
      queryClient.invalidateQueries({ queryKey: ["health-ready"] });
    },
  });

  const canManageConfig = Boolean(me?.permissions?.includes("manage_config"));

  if (isLoading) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-10 text-center text-slate-400">
        Loading observability metrics...
      </div>
    );
  }

  if (isError || !snap) {
    return (
      <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-6 text-rose-200">
        <p className="font-medium">Unable to load monitoring metrics</p>
        <p className="text-xs text-rose-300 mt-1">{(error as Error)?.message}</p>
      </div>
    );
  }

  const toolNames = Array.from(
    new Set([
      ...Object.keys(snap.application.tool_execution_success),
      ...Object.keys(snap.application.tool_execution_failures),
    ])
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-semibold text-white">Observability & System Health</h2>
          <p className="text-sm text-slate-400">
            Live request volume, LLM provider status, RAG metrics, security counters, and benchmark results
          </p>
        </div>
        <button
          onClick={() => refetch()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh
        </button>
      </div>

      {/* Top KPI Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400 flex items-center gap-1.5">
            <Activity className="h-3.5 w-3.5 text-sky-400" /> Total Requests
          </div>
          <div className="text-2xl font-bold text-white mt-1">{snap.application.total_requests}</div>
          <div className="text-xs text-slate-400 mt-1">
            OK: <span className="text-emerald-400">{snap.application.successful_requests}</span> · Err:{" "}
            <span className="text-rose-400">{snap.application.failed_requests}</span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">API Latency (avg / p95)</div>
          <div className="text-2xl font-bold text-white mt-1">
            {snap.application.api_latency_ms.avg.toFixed(1)} ms
          </div>
          <div className="text-xs text-slate-400 mt-1">
            p50: {snap.application.api_latency_ms.p50.toFixed(1)} · p95:{" "}
            {snap.application.api_latency_ms.p95.toFixed(1)} · p99:{" "}
            {snap.application.api_latency_ms.p99.toFixed(1)}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">LLM Latency & Fallbacks</div>
          <div className="text-2xl font-bold text-white mt-1">
            {snap.ai.llm_inference_latency_ms.avg.toFixed(1)} ms
          </div>
          <div className="text-xs text-slate-400 mt-1">
            Fallbacks: <span className="text-amber-300">{snap.ai.fallback_activations}</span> · RAG docs:{" "}
            <span className="text-purple-300">{snap.ai.retrieved_documents_total}</span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400 flex items-center gap-1.5">
            <ShieldAlert className="h-3.5 w-3.5 text-amber-400" /> Security Events
          </div>
          <div className="text-2xl font-bold text-white mt-1">
            {snap.security.prompt_injection_attempts +
              snap.security.unauthorized_tool_attempts +
              snap.security.invalid_approval_attempts}
          </div>
          <div className="text-xs text-slate-400 mt-1">
            PII masked: <span className="text-sky-300">{snap.security.pii_detection_events}</span> · Approved:{" "}
            <span className="text-emerald-400">{snap.security.approved_operations}</span>
          </div>
        </div>
      </div>

      {/* System Health & Provider Status */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
            <Cpu className="h-4 w-4 text-emerald-400" />
            LLM Providers ({snap.providers.active_provider})
          </h3>
          {switchMutation.isError && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2 text-xs text-rose-200">
              {(switchMutation.error as Error).message}
            </div>
          )}
          <div className="space-y-2">
            {snap.providers.providers.map((p) => (
              <div
                key={p.provider}
                className="flex items-center justify-between gap-3 rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs"
              >
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-semibold text-white uppercase">{p.provider}</span>
                    <span className="font-mono text-slate-400">{p.model}</span>
                    {p.active && (
                      <span className="rounded-full bg-emerald-500/20 border border-emerald-500/40 px-2 py-0.5 text-[10px] text-emerald-300">
                        ACTIVE
                      </span>
                    )}
                  </div>
                  <div className="text-slate-400 mt-1">
                    {p.is_local ? "Local" : "Cloud"} · Configured: {p.configured ? "Yes" : "No"}
                    {p.reachable !== null && ` · Reachable: ${p.reachable ? "Yes" : "No"}`}
                  </div>
                </div>
                {canManageConfig && !p.active && (
                  <button
                    onClick={() => switchMutation.mutate(p.provider)}
                    disabled={switchMutation.isPending || !p.configured}
                    className="rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                  >
                    Use
                  </button>
                )}
              </div>
            ))}
          </div>
          <div className="text-xs text-slate-400 pt-1">
            PII Backend: <strong className="text-sky-300">{snap.privacy.active_backend}</strong> (policy:{" "}
            {snap.privacy.policy})
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
            <HeartPulse className="h-4 w-4 text-rose-400" />
            Service Health & Security Summary
          </h3>
          <div className="grid grid-cols-3 gap-2 text-xs">
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <div className="text-slate-400">DuckDB</div>
              <div className={health?.checks.duckdb ? "text-emerald-400 font-semibold" : "text-rose-400 font-semibold"}>
                {health?.checks.duckdb ? "Healthy" : "Down"}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <div className="text-slate-400">Runbooks</div>
              <div className={health?.checks.runbooks ? "text-emerald-400 font-semibold" : "text-rose-400 font-semibold"}>
                {health?.checks.runbooks ? "Healthy" : "Missing"}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              <div className="text-slate-400">Checkpoints</div>
              <div
                className={health?.checks.checkpoints_dir ? "text-emerald-400 font-semibold" : "text-rose-400 font-semibold"}
              >
                {health?.checks.checkpoints_dir ? "Ready" : "Error"}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2 text-xs pt-2">
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              Prompt injections blocked: <strong className="text-amber-300">{snap.security.prompt_injection_attempts}</strong>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              Unauthorized attempts: <strong className="text-rose-300">{snap.security.unauthorized_tool_attempts}</strong>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              Invalid approvals: <strong className="text-rose-300">{snap.security.invalid_approval_attempts}</strong>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
              Rejected ops: <strong className="text-slate-200">{snap.security.rejected_operations}</strong>
            </div>
          </div>

          <div className="text-xs text-slate-400">
            RAG retrieval latency: avg{" "}
            <strong className="text-purple-300">{snap.ai.retrieval_latency_ms.avg.toFixed(1)} ms</strong> · p95{" "}
            <strong className="text-purple-300">{snap.ai.retrieval_latency_ms.p95.toFixed(1)} ms</strong>
          </div>
        </div>
      </div>

      {/* Tool Execution & Benchmark Results */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
            <Wrench className="h-4 w-4 text-sky-400" />
            MCP Tool Execution Counts
          </h3>
          {toolNames.length === 0 ? (
            <p className="text-xs text-slate-400">No tool calls recorded in this server session yet.</p>
          ) : (
            <div className="space-y-1.5 text-xs">
              {toolNames.map((t) => (
                <div
                  key={t}
                  className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-2"
                >
                  <span className="font-mono text-sky-300">{t}</span>
                  <span>
                    <span className="text-emerald-400">OK {snap.application.tool_execution_success[t] || 0}</span>
                    {" · "}
                    <span className="text-rose-400">ERR {snap.application.tool_execution_failures[t] || 0}</span>
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
            <BarChart3 className="h-4 w-4 text-purple-400" />
            Latest Retrieval Benchmark
          </h3>
          {!snap.latest_benchmark ? (
            <p className="text-xs text-slate-400">Run evals/eval_framework.py to populate benchmark results.</p>
          ) : (
            <>
              <p className="text-[11px] font-mono text-slate-400">{snap.latest_benchmark.run_name}</p>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-800 text-slate-400">
                    <tr>
                      <th className="py-1.5">Mode</th>
                      <th className="py-1.5">R@1</th>
                      <th className="py-1.5">R@2</th>
                      <th className="py-1.5">MRR</th>
                      <th className="py-1.5">CtxP</th>
                      <th className="py-1.5">ms</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {snap.latest_benchmark.retrieval.map((r) => (
                      <tr key={r.retriever}>
                        <td className="py-1.5 font-mono text-white">{r.retriever}</td>
                        <td className="py-1.5">{r.recall_at_1.toFixed(3)}</td>
                        <td className="py-1.5">{r.recall_at_2.toFixed(3)}</td>
                        <td className="py-1.5 text-emerald-400">{r.mrr.toFixed(3)}</td>
                        <td className="py-1.5">{r.context_precision.toFixed(3)}</td>
                        <td className="py-1.5">{r.avg_latency_ms.toFixed(1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      </div>

      {/* Recent Tool Audit History */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
        <h3 className="text-sm font-semibold text-white">Recent Tool Audit History (Sanitized)</h3>
        {!audits || audits.length === 0 ? (
          <p className="text-xs text-slate-400">No audit records yet.</p>
        ) : (
          <div className="overflow-x-auto max-h-64 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-3">Time</th>
                  <th className="py-2 pr-3">Tool</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2">Summary</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {audits.map((a) => (
                  <tr key={a.log_id}>
                    <td className="py-1.5 pr-3 font-mono text-slate-400 whitespace-nowrap">{a.timestamp.slice(0, 19)}</td>
                    <td className="py-1.5 pr-3 font-mono text-sky-300">{a.tool_name}</td>
                    <td className="py-1.5 pr-3">
                      <span
                        className={
                          a.status === "SUCCESS"
                            ? "text-emerald-400"
                            : a.status.includes("REJECTED")
                            ? "text-rose-400 font-semibold"
                            : "text-amber-300"
                        }
                      >
                        {a.status}
                      </span>
                    </td>
                    <td className="py-1.5 text-slate-300 max-w-md truncate">{a.result_summary}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
