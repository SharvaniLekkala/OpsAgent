import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { AlertTriangle, Play, RefreshCw } from "lucide-react";
import { Alarm, fetchAlarms, startRun } from "../api";

interface AlarmInboxProps {
  onRunStarted: (runId: string) => void;
}

export default function AlarmInbox({ onRunStarted }: AlarmInboxProps) {
  const [mode, setMode] = useState<"hybrid" | "rules">("hybrid");
  const {
    data: alarms,
    isLoading,
    isError,
    error,
    refetch,
  } = useQuery({
    queryKey: ["alarms"],
    queryFn: fetchAlarms,
  });

  const runMutation = useMutation({
    mutationFn: ({ alarmId }: { alarmId: string }) => startRun(alarmId, mode),
    onSuccess: (data) => {
      onRunStarted(data.run_id);
    },
  });

  const severityBadge = (sev: string) => {
    const s = sev.toUpperCase();
    if (s === "CRITICAL") {
      return "bg-rose-500/20 text-rose-300 border-rose-500/40";
    }
    if (s === "WARNING") {
      return "bg-amber-500/20 text-amber-300 border-amber-500/40";
    }
    return "bg-sky-500/20 text-sky-300 border-sky-500/40";
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-semibold text-white">Alarm Inbox</h2>
          <p className="text-sm text-slate-400">
            Open building telemetry alarms ready for autonomous investigation
          </p>
        </div>

        <div className="flex items-center gap-3">
          <label className="flex items-center gap-2 text-xs text-slate-300 bg-slate-900 border border-slate-800 rounded-lg px-3 py-1.5">
            <span>Diagnosis Mode:</span>
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as "hybrid" | "rules")}
              className="bg-transparent text-emerald-400 font-medium focus:outline-none"
            >
              <option value="hybrid" className="bg-slate-900">hybrid (LLM + RAG)</option>
              <option value="rules" className="bg-slate-900">rules</option>
            </select>
          </label>
          <button
            onClick={() => refetch()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
        </div>
      </div>

      {runMutation.isError && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-200">
          Failed to start agent: {(runMutation.error as Error).message}
        </div>
      )}

      {isLoading ? (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-10 text-center text-slate-400">
          Loading open alarms...
        </div>
      ) : isError ? (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-6 text-rose-200">
          <p className="font-medium">Unable to load alarms</p>
          <p className="text-xs text-rose-300 mt-1">{(error as Error).message}</p>
        </div>
      ) : !alarms || alarms.length === 0 ? (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-10 text-center text-slate-400">
          No open alarms found.
        </div>
      ) : (
        <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-800 bg-slate-900 text-xs uppercase text-slate-400">
              <tr>
                <th className="px-4 py-3">Alarm</th>
                <th className="px-4 py-3">Asset</th>
                <th className="px-4 py-3">Severity</th>
                <th className="px-4 py-3">Triggered</th>
                <th className="px-4 py-3">Description</th>
                <th className="px-4 py-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {alarms.map((alarm: Alarm) => (
                <tr key={alarm.alarm_id} className="hover:bg-slate-800/40 transition-colors">
                  <td className="px-4 py-3 font-mono text-xs text-sky-300 whitespace-nowrap">
                    <div className="flex items-center gap-1.5">
                      <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
                      {alarm.alarm_id}
                    </div>
                  </td>
                  <td className="px-4 py-3 font-medium text-white whitespace-nowrap">{alarm.asset_id}</td>
                  <td className="px-4 py-3 whitespace-nowrap">
                    <span className={`inline-flex rounded-full border px-2 py-0.5 text-xs font-medium ${severityBadge(alarm.severity)}`}>
                      {alarm.severity}
                    </span>
                  </td>
                  <td className="px-4 py-3 font-mono text-xs text-slate-400 whitespace-nowrap">
                    {alarm.triggered_at.slice(0, 19)}
                  </td>
                  <td className="px-4 py-3 text-slate-300 max-w-md">{alarm.description}</td>
                  <td className="px-4 py-3 text-right whitespace-nowrap">
                    <button
                      onClick={() => runMutation.mutate({ alarmId: alarm.alarm_id })}
                      disabled={runMutation.isPending}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
                    >
                      <Play className="h-3.5 w-3.5" />
                      Run Agent
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
