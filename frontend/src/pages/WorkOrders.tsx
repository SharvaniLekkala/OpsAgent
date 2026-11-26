import { useQuery } from "@tanstack/react-query";
import { ClipboardCheck, RefreshCw } from "lucide-react";
import { fetchWorkOrders, WorkOrderHistoryItem } from "../api";

export default function WorkOrders() {
  const {
    data: workOrders,
    isLoading,
    isError,
    error,
    refetch,
  } = useQuery({
    queryKey: ["work-orders"],
    queryFn: fetchWorkOrders,
  });

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-xl font-semibold text-white">Work Orders</h2>
          <p className="text-sm text-slate-400">
            Approved & historical maintenance work orders stored in DuckDB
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

      {isLoading ? (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-10 text-center text-slate-400">
          Loading work orders...
        </div>
      ) : isError ? (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-6 text-rose-200">
          Error loading work orders: {(error as Error).message}
        </div>
      ) : !workOrders || workOrders.length === 0 ? (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-10 text-center text-slate-400">
          No work orders created yet.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-3">
          {workOrders.map((wo: WorkOrderHistoryItem) => (
            <div
              key={wo.work_order_id}
              className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-2"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <ClipboardCheck className="h-4 w-4 text-emerald-400" />
                  <span className="font-mono text-xs text-sky-400">{wo.work_order_id}</span>
                  <span className="font-semibold text-white">{wo.title}</span>
                </div>
                <div className="flex items-center gap-2 text-xs">
                  <span className="rounded-md bg-slate-800 px-2 py-0.5 font-medium text-slate-200">
                    {wo.asset_id}
                  </span>
                  <span className="rounded-md bg-amber-500/20 border border-amber-500/40 px-2 py-0.5 font-semibold text-amber-300">
                    {wo.priority}
                  </span>
                  <span className="font-mono text-slate-400">{wo.created_at.slice(0, 19)}</span>
                </div>
              </div>
              <div className="text-xs text-slate-400">
                Root Cause: <span className="font-mono text-emerald-300">{wo.root_cause}</span>
              </div>
              {wo.resolution_notes && (
                <pre className="text-xs text-slate-300 whitespace-pre-wrap font-sans bg-slate-950/60 rounded-lg p-2.5 border border-slate-800/80">
                  {wo.resolution_notes}
                </pre>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
