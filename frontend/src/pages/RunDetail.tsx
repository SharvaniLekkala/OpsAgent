import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  BookOpen,
  CheckCircle2,
  Cpu,
  ShieldAlert,
  Wrench,
  XCircle,
} from "lucide-react";
import {
  approveRun,
  DiagnosisRecord,
  fetchRun,
  getRunStreamUrl,
  rejectRun,
  RunbookSection,
  ToolCallRecord,
  WorkOrderDraft,
} from "../api";

interface RunDetailProps {
  runId: string | null;
  onWorkOrderCreated: () => void;
}

interface TimelineNode {
  node: string;
  timestamp: string;
}

export default function RunDetail({ runId, onWorkOrderCreated }: RunDetailProps) {
  const queryClient = useQueryClient();
  const [streamNodes, setStreamNodes] = useState<TimelineNode[]>([]);
  const [streamTools, setStreamTools] = useState<ToolCallRecord[]>([]);
  const [streamRunbooks, setStreamRunbooks] = useState<RunbookSection[]>([]);
  const [streamDiagnosis, setStreamDiagnosis] = useState<DiagnosisRecord | null>(null);
  const [streamWoDraft, setStreamWoDraft] = useState<WorkOrderDraft | null>(null);

  // Editable approval form state
  const [editTitle, setEditTitle] = useState("");
  const [editSummary, setEditSummary] = useState("");
  const [editPriority, setEditPriority] = useState<"P1" | "P2" | "P3" | "P4">("P2");
  const [editStepsText, setEditStepsText] = useState("");

  const { data: run, isLoading, isError, error } = useQuery({
    queryKey: ["run", runId],
    queryFn: () => fetchRun(runId!),
    enabled: Boolean(runId),
  });

  // Subscribe to SSE stream when runId changes
  useEffect(() => {
    if (!runId) return;
    setStreamNodes([]);
    setStreamTools([]);
    setStreamRunbooks([]);
    setStreamDiagnosis(null);
    setStreamWoDraft(null);

    const es = new EventSource(getRunStreamUrl(runId));

    es.addEventListener("node_completed", (e) => {
      const data = JSON.parse((e as MessageEvent).data);
      setStreamNodes((prev) => [...prev, { node: data.node, timestamp: new Date().toLocaleTimeString() }]);
    });

    es.addEventListener("tool_call", (e) => {
      const data = JSON.parse((e as MessageEvent).data) as ToolCallRecord;
      setStreamTools((prev) => [...prev, data]);
    });

    es.addEventListener("runbook_section", (e) => {
      const data = JSON.parse((e as MessageEvent).data) as RunbookSection;
      setStreamRunbooks((prev) => [...prev, data]);
    });

    es.addEventListener("diagnosis", (e) => {
      const data = JSON.parse((e as MessageEvent).data) as DiagnosisRecord;
      setStreamDiagnosis(data);
    });

    es.addEventListener("work_order_draft", (e) => {
      const data = JSON.parse((e as MessageEvent).data) as WorkOrderDraft;
      setStreamWoDraft(data);
    });

    const handleTerminal = () => {
      queryClient.invalidateQueries({ queryKey: ["run", runId] });
      es.close();
    };

    es.addEventListener("run_paused", handleTerminal);
    es.addEventListener("run_completed", handleTerminal);
    es.addEventListener("error", () => {
      queryClient.invalidateQueries({ queryKey: ["run", runId] });
      es.close();
    });

    return () => es.close();
  }, [runId, queryClient]);

  const activeWo = run?.work_order || streamWoDraft;

  // Sync editable form when work order draft loads
  useEffect(() => {
    if (activeWo) {
      setEditTitle(activeWo.title || "");
      setEditSummary(activeWo.summary || "");
      setEditPriority(activeWo.priority || "P2");
      setEditStepsText((activeWo.steps || []).join("\n"));
    }
  }, [activeWo?.title, activeWo?.summary, activeWo?.priority]);

  const approveMutation = useMutation({
    mutationFn: () =>
      approveRun(runId!, {
        title: editTitle,
        summary: editSummary,
        priority: editPriority,
        steps: editStepsText
          .split("\n")
          .map((s) => s.trim())
          .filter(Boolean),
      }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["run", runId] });
      queryClient.invalidateQueries({ queryKey: ["work-orders"] });
      onWorkOrderCreated();
    },
  });

  const rejectMutation = useMutation({
    mutationFn: () => rejectRun(runId!),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["run", runId] });
    },
  });

  if (!runId) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-12 text-center text-slate-400">
        Select an alarm from the <span className="text-white font-medium">Alarm Inbox</span> and click{" "}
        <span className="text-emerald-400 font-medium">Run Agent</span> to watch live execution.
      </div>
    );
  }

  if (isLoading) {
    return <div className="p-8 text-slate-400">Loading run {runId}...</div>;
  }

  if (isError) {
    return (
      <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-6 text-rose-200">
        Error loading run: {(error as Error).message}
      </div>
    );
  }

  const tools = run?.tool_calls?.length ? run.tool_calls : streamTools;
  const runbooks = run?.runbook_sections?.length ? run.runbook_sections : streamRunbooks;
  const diagnosis = run?.diagnosis || streamDiagnosis;
  const isPaused = run?.status === "awaiting_approval";

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800 bg-slate-900/80 p-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="font-mono text-xs text-sky-400">{runId}</span>
            <span
              className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${
                run?.status === "awaiting_approval"
                  ? "bg-amber-500/20 text-amber-300 border border-amber-500/40"
                  : run?.status === "work_order_created"
                  ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                  : run?.status === "rejected_by_human" || run?.status === "error"
                  ? "bg-rose-500/20 text-rose-300 border border-rose-500/40"
                  : "bg-slate-800 text-slate-200"
              }`}
            >
              {run?.status || "running"}
            </span>
          </div>
          <h2 className="text-lg font-semibold text-white mt-1">
            Alarm {run?.alarm_id} · Asset {run?.asset_id}
          </h2>
        </div>
        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-400">
          <span>Mode: <strong className="text-slate-200">{run?.diagnosis_mode}</strong></span>
          {run?.llm_provider && (
            <span>Provider: <strong className="text-sky-300">{run.llm_provider}/{run.llm_model}</strong></span>
          )}
          {Boolean(run?.llm_latency_ms) && (
            <span>Latency: <strong className="text-purple-300">{run?.llm_latency_ms?.toFixed(0)} ms</strong></span>
          )}
          <span>Tokens: <strong className="text-emerald-400">{run?.tokens_used ?? 0}</strong></span>
        </div>
      </div>

      {/* Live Graph Nodes Timeline */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <h3 className="flex items-center gap-2 text-sm font-semibold text-white mb-3">
          <Activity className="h-4 w-4 text-emerald-400" />
          Execution Timeline (SSE Stream)
        </h3>
        {streamNodes.length === 0 && !run?.final_status && !isPaused ? (
          <p className="text-xs text-slate-400">Streaming LangGraph execution...</p>
        ) : (
          <div className="flex flex-wrap gap-2">
            {streamNodes.map((n, idx) => (
              <span
                key={`${n.node}-${idx}`}
                className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-xs text-emerald-300"
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                {n.node}
              </span>
            ))}
            {isPaused && (
              <span className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/15 px-2.5 py-1 text-xs text-amber-300">
                <ShieldAlert className="h-3.5 w-3.5" />
                human_approval (paused)
              </span>
            )}
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* MCP Tool Calls */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
            <Wrench className="h-4 w-4 text-sky-400" />
            MCP Tool Calls ({tools.length})
          </h3>
          {tools.length === 0 ? (
            <p className="text-xs text-slate-400">Waiting for tool executions...</p>
          ) : (
            <div className="space-y-2 max-h-80 overflow-y-auto pr-1">
              {tools.map((tc, i) => (
                <div key={i} className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 text-xs">
                  <div className="font-mono font-semibold text-sky-300">{tc.tool}</div>
                  <div className="text-slate-400 truncate mt-0.5">{JSON.stringify(tc.args)}</div>
                  <div className="text-emerald-300 mt-1">{tc.result_summary}</div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Retrieved Runbooks (Hybrid RAG) */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
            <BookOpen className="h-4 w-4 text-purple-400" />
            Retrieved Runbook Sections (Hybrid RAG)
          </h3>
          {runbooks.length === 0 ? (
            <p className="text-xs text-slate-400">No runbook sections retrieved yet.</p>
          ) : (
            <div className="space-y-2.5 max-h-80 overflow-y-auto pr-1">
              {runbooks.map((rb, i) => (
                <div key={i} className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-purple-300 font-semibold">{rb.section_id}</span>
                    {rb.rrf_score !== undefined && (
                      <span className="text-slate-400">RRF: {rb.rrf_score.toFixed(4)}</span>
                    )}
                  </div>
                  <div className="font-medium text-white">{rb.title}</div>
                  <p className="text-slate-300 whitespace-pre-line line-clamp-4">{rb.content}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Diagnosis Panel */}
      {diagnosis && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
              <Cpu className="h-4 w-4 text-amber-400" />
              Diagnosis
            </h3>
            <div className="flex items-center gap-2 text-xs">
              <span className="rounded-full bg-indigo-500/20 border border-indigo-500/40 px-2.5 py-0.5 text-indigo-300">
                Source: {diagnosis.source || "rules"}
              </span>
              <span className="rounded-full bg-slate-800 px-2.5 py-0.5 text-slate-200">
                Confidence: {(diagnosis.confidence * 100).toFixed(0)}%
              </span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <span className="text-base font-semibold text-emerald-400 font-mono">
              {diagnosis.root_cause}
            </span>
            {diagnosis.is_false_alarm && (
              <span className="rounded-full bg-amber-500/20 px-2.5 py-0.5 text-xs text-amber-300">
                False Alarm (No Work Order)
              </span>
            )}
          </div>

          {diagnosis.fallback_reason && (
            <div className="text-xs text-amber-300 bg-amber-500/10 border border-amber-500/30 rounded-lg p-2">
              Fallback reason: {diagnosis.fallback_reason}
            </div>
          )}

          <ul className="list-disc list-inside text-xs text-slate-300 space-y-1">
            {diagnosis.evidence.map((ev, idx) => (
              <li key={idx}>{ev}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Human Approval Panel */}
      {isPaused && activeWo && (
        <div className="rounded-xl border-2 border-amber-500/50 bg-amber-500/5 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-2 text-base font-semibold text-amber-300">
              <ShieldAlert className="h-5 w-5" />
              Human Approval Required — Draft Work Order
            </h3>
            <span className="text-xs text-slate-400">
              Cited: {(activeWo.cited_sections || []).join(", ") || "N/A"}
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div className="md:col-span-3">
              <label className="block text-xs text-slate-400 mb-1">Work Order Title</label>
              <input
                value={editTitle}
                onChange={(e) => setEditTitle(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-amber-400 focus:outline-none"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Priority</label>
              <select
                value={editPriority}
                onChange={(e) => setEditPriority(e.target.value as "P1" | "P2" | "P3" | "P4")}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-amber-400 focus:outline-none"
              >
                <option value="P1">P1 (Emergency)</option>
                <option value="P2">P2 (High)</option>
                <option value="P3">P3 (Medium)</option>
                <option value="P4">P4 (Low)</option>
              </select>
            </div>
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-1">Technical Summary</label>
            <input
              value={editSummary}
              onChange={(e) => setEditSummary(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-amber-400 focus:outline-none"
            />
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-1">Remediation Steps (one per line)</label>
            <textarea
              rows={4}
              value={editStepsText}
              onChange={(e) => setEditStepsText(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-amber-400 focus:outline-none"
            />
          </div>

          <div className="flex flex-wrap items-center gap-3 pt-2">
            <button
              onClick={() => approveMutation.mutate()}
              disabled={approveMutation.isPending || rejectMutation.isPending}
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              <CheckCircle2 className="h-4 w-4" />
              {approveMutation.isPending ? "Issuing Token & Creating..." : "Approve & Create Work Order"}
            </button>

            <button
              onClick={() => rejectMutation.mutate()}
              disabled={approveMutation.isPending || rejectMutation.isPending}
              className="inline-flex items-center gap-2 rounded-lg border border-rose-500/50 bg-rose-500/10 px-4 py-2 text-sm font-semibold text-rose-300 hover:bg-rose-500/20 disabled:opacity-50"
            >
              <XCircle className="h-4 w-4" />
              Reject
            </button>
          </div>
        </div>
      )}

      {/* Final Outcome Banner */}
      {run?.final_status && (
        <div
          className={`rounded-xl border p-4 ${
            run.final_status === "work_order_created"
              ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
              : run.final_status === "rejected_by_human"
              ? "border-rose-500/40 bg-rose-500/10 text-rose-200"
              : "border-sky-500/40 bg-sky-500/10 text-sky-200"
          }`}
        >
          <div className="font-semibold text-sm">Final Status: {run.final_status}</div>
          {run.resolution_notes && <p className="text-xs mt-1">{run.resolution_notes}</p>}
        </div>
      )}
    </div>
  );
}
