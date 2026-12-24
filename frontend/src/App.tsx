import { useState } from "react";
import { Activity, AlertTriangle, BarChart3, ClipboardList, ShieldCheck } from "lucide-react";
import AlarmInbox from "./pages/AlarmInbox";
import Monitoring from "./pages/Monitoring";
import RunDetail from "./pages/RunDetail";
import WorkOrders from "./pages/WorkOrders";

type Tab = "alarms" | "run" | "work-orders" | "monitoring";

export default function App() {
  const [activeTab, setActiveTab] = useState<Tab>("alarms");
  const [activeRunId, setActiveRunId] = useState<string | null>(null);

  const handleRunStarted = (runId: string) => {
    setActiveRunId(runId);
    setActiveTab("run");
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur sticky top-0 z-10">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="h-8 w-8 rounded-lg bg-emerald-600/20 border border-emerald-500/40 flex items-center justify-center">
              <ShieldCheck className="h-5 w-5 text-emerald-400" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-white">OpsAgent</h1>
              <p className="text-xs text-slate-400">Human-in-the-Loop Facilities Maintenance</p>
            </div>
          </div>

          <nav className="flex items-center gap-1.5">
            <button
              onClick={() => setActiveTab("alarms")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                activeTab === "alarms"
                  ? "bg-slate-800 text-white"
                  : "text-slate-400 hover:text-white hover:bg-slate-800/50"
              }`}
            >
              <AlertTriangle className="h-3.5 w-3.5" />
              Alarm Inbox
            </button>
            <button
              onClick={() => setActiveTab("run")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                activeTab === "run"
                  ? "bg-slate-800 text-white"
                  : "text-slate-400 hover:text-white hover:bg-slate-800/50"
              }`}
            >
              <Activity className="h-3.5 w-3.5" />
              Run Detail
            </button>
            <button
              onClick={() => setActiveTab("work-orders")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                activeTab === "work-orders"
                  ? "bg-slate-800 text-white"
                  : "text-slate-400 hover:text-white hover:bg-slate-800/50"
              }`}
            >
              <ClipboardList className="h-3.5 w-3.5" />
              Work Orders
            </button>
            <button
              onClick={() => setActiveTab("monitoring")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                activeTab === "monitoring"
                  ? "bg-slate-800 text-white"
                  : "text-slate-400 hover:text-white hover:bg-slate-800/50"
              }`}
            >
              <BarChart3 className="h-3.5 w-3.5" />
              Monitoring
            </button>
          </nav>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6">
        {activeTab === "alarms" && <AlarmInbox onRunStarted={handleRunStarted} />}
        {activeTab === "run" && (
          <RunDetail
            runId={activeRunId}
            onWorkOrderCreated={() => {}}
          />
        )}
        {activeTab === "work-orders" && <WorkOrders />}
        {activeTab === "monitoring" && <Monitoring />}
      </main>
    </div>
  );
}
