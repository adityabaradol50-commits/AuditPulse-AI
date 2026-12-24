"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Shield,
  Activity,
  CheckCircle2,
  AlertTriangle,
  Clock,
  Cpu,
  Database,
  ArrowRight,
  Terminal,
  FileCode2,
  Sparkles,
  Copy,
  Download,
  Check,
} from "lucide-react";

export interface StreamEvent {
  node: string;
  step: string;
  node_history: string[];
  pr_url?: string | null;
  retrieved_docs?: Array<{
    file_path: string;
    code_snippet: string;
    line_numbers: { start: number; end: number };
    score: number;
  }>;
  static_analysis_results?: {
    status?: string;
    files_analyzed?: string[];
    summary?: {
      critical?: number;
      medium?: number;
      low?: number;
      passed_checks?: number;
    };
    findings?: Array<{
      rule_id: string;
      severity: string;
      file: string;
      lines: number[];
      title: string;
      description: string;
      remediation: string;
      engine: string;
    }>;
  };
  report?: string;
  is_complete?: boolean;
}

interface AgentStreamViewerProps {
  isStreaming: boolean;
  activeNode: string | null;
  nodeHistory: string[];
  streamEvents: StreamEvent[];
  finalReport: string;
  staticResults: StreamEvent["static_analysis_results"] | null;
  retrievedDocs: StreamEvent["retrieved_docs"] | null;
  onSelectFindingLine?: (start: number, end: number) => void;
}

export const AgentStreamViewer: React.FC<AgentStreamViewerProps> = ({
  isStreaming,
  activeNode,
  nodeHistory,
  streamEvents,
  finalReport,
  staticResults,
  retrievedDocs,
  onSelectFindingLine,
}) => {
  const isRouterDone = nodeHistory.includes("router_node");
  const isStaticDone = nodeHistory.includes("static_analysis_node");
  const isRetrieverDone = nodeHistory.includes("retriever_node");
  const isSynthesisDone = nodeHistory.includes("synthesis_node");

  const isRouterActive = activeNode === "router_node";
  const isBranchActive =
    activeNode === "static_analysis_node" || activeNode === "retriever_node";
  const isSynthesisActive = activeNode === "synthesis_node";
  const reportReady = !isStreaming && finalReport.length > 0;

  const [copied, setCopied] = useState(false);
  const copyResetRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    setCopied(false);
  }, [finalReport]);

  useEffect(() => {
    return () => {
      if (copyResetRef.current) {
        clearTimeout(copyResetRef.current);
      }
    };
  }, []);

  const copyReport = async () => {
    if (!reportReady) return;
    try {
      await navigator.clipboard.writeText(finalReport);
      setCopied(true);
      if (copyResetRef.current) {
        clearTimeout(copyResetRef.current);
      }
      copyResetRef.current = setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };

  const downloadReport = () => {
    if (!reportReady) return;
    const blob = new Blob([finalReport], {
      type: "text/markdown;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "auditpulse-report.md";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex h-full flex-col overflow-hidden bg-slate-950/60 p-4 space-y-4">
      {/* 1. Real-time Node Execution Trail Pipeline */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 shadow-lg backdrop-blur">
        <div className="flex items-center justify-between pb-3 border-b border-slate-800 text-xs font-semibold uppercase tracking-wider text-slate-400">
          <span className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-cyan-400" />
            LangGraph Execution Trail
          </span>
          <span className="flex items-center gap-1.5 font-mono text-[11px] text-slate-400">
            {isStreaming ? (
              <span className="flex items-center gap-1 text-cyan-400">
                <span className="h-2 w-2 rounded-full bg-cyan-400 animate-ping" />
                Live Streaming SSE
              </span>
            ) : isSynthesisDone ? (
              <span className="text-emerald-400 flex items-center gap-1">
                <CheckCircle2 className="h-3.5 w-3.5" /> Pipeline Completed
              </span>
            ) : (
              <span className="text-slate-500">Standby</span>
            )}
          </span>
        </div>

        {/* Trail Flow Nodes */}
        <div className="grid grid-cols-3 gap-3 pt-3">
          {/* Node 1: Router */}
          <div
            className={`relative flex flex-col items-center justify-center rounded-lg border p-3 transition-all ${
              isRouterActive
                ? "border-cyan-500 bg-cyan-950/30 shadow-md shadow-cyan-900/30"
                : isRouterDone
                ? "border-emerald-500/40 bg-emerald-950/10 text-slate-200"
                : "border-slate-800 bg-slate-900/30 text-slate-500"
            }`}
          >
            <div className="flex items-center gap-2 font-medium text-xs">
              <Cpu className="h-4 w-4 text-cyan-400" />
              <span>1. Router Node</span>
            </div>
            <span className="text-[10px] text-slate-400 mt-1">
              {isRouterActive
                ? "Classifying Intent..."
                : isRouterDone
                ? "PR / Query Classified"
                : "Pending"}
            </span>
          </div>

          {/* Node 2: Analysis / RAG */}
          <div
            className={`relative flex flex-col items-center justify-center rounded-lg border p-3 transition-all ${
              isBranchActive
                ? "border-cyan-500 bg-cyan-950/30 shadow-md shadow-cyan-900/30"
                : isStaticDone || isRetrieverDone
                ? "border-emerald-500/40 bg-emerald-950/10 text-slate-200"
                : "border-slate-800 bg-slate-900/30 text-slate-500"
            }`}
          >
            <div className="flex items-center gap-2 font-medium text-xs">
              {isStaticDone ? (
                <Shield className="h-4 w-4 text-red-400" />
              ) : (
                <Database className="h-4 w-4 text-indigo-400" />
              )}
              <span>
                {isStaticDone
                  ? "2. Static Analysis"
                  : isRetrieverDone
                  ? "2. Hybrid RAG"
                  : "2. Analysis Engine"}
              </span>
            </div>
            <span className="text-[10px] text-slate-400 mt-1">
              {isBranchActive
                ? "Scanning AST / Index..."
                : isStaticDone
                ? "Semgrep/Ruff Passed"
                : isRetrieverDone
                ? "BM25+Qdrant Fused"
                : "Pending"}
            </span>
          </div>

          {/* Node 3: Synthesis */}
          <div
            className={`relative flex flex-col items-center justify-center rounded-lg border p-3 transition-all ${
              isSynthesisActive
                ? "border-cyan-500 bg-cyan-950/30 shadow-md shadow-cyan-900/30"
                : isSynthesisDone
                ? "border-emerald-500/40 bg-emerald-950/10 text-slate-200"
                : "border-slate-800 bg-slate-900/30 text-slate-500"
            }`}
          >
            <div className="flex items-center gap-2 font-medium text-xs">
              <Sparkles className="h-4 w-4 text-amber-400" />
              <span>3. Synthesis Node</span>
            </div>
            <span className="text-[10px] text-slate-400 mt-1">
              {isSynthesisActive
                ? "Generating Audit Report..."
                : isSynthesisDone
                ? "Audit Report Ready"
                : "Pending"}
            </span>
          </div>
        </div>
      </div>

      {/* 2. Main Content Split: Stream Log & Markdown Synthesis */}
      <div className="grid grid-cols-2 gap-4 flex-1 min-h-0">
        {/* Left Column: Live Event Log Terminal */}
        <div className="flex flex-col rounded-xl border border-slate-800 bg-slate-950/80 p-3 shadow overflow-hidden">
          <div className="flex items-center justify-between pb-2 border-b border-slate-800/80 text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
            <span className="flex items-center gap-1.5 font-mono text-cyan-400">
              <Terminal className="h-3.5 w-3.5" />
              Real-time SSE Stream
            </span>
            <span>{streamEvents.length} frames</span>
          </div>

          <div className="flex-1 overflow-y-auto space-y-2 pt-2 text-xs font-mono">
            {streamEvents.length === 0 ? (
              <div className="flex h-32 items-center justify-center text-slate-600 text-xs">
                No active stream frames received yet.
              </div>
            ) : (
              streamEvents.map((ev, idx) => (
                <div
                  key={idx}
                  className="rounded-lg border border-slate-800/60 bg-slate-900/40 p-2 space-y-1 transition hover:border-slate-700"
                >
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-semibold text-cyan-300">
                      [{ev.node || "stream"}]
                    </span>
                    <span className="text-[10px] text-slate-500">
                      Step: {ev.step}
                    </span>
                  </div>

                  {ev.node === "router_node" && (
                    <div className="text-slate-400 text-[11px]">
                      Route decided:{" "}
                      <span className="text-emerald-400 font-semibold">
                        {ev.step}
                      </span>
                      {ev.pr_url && (
                        <div className="text-[10px] text-slate-500 truncate mt-0.5">
                          Target PR: {ev.pr_url}
                        </div>
                      )}
                    </div>
                  )}

                  {ev.node === "static_analysis_node" && ev.static_analysis_results && (
                    <div className="text-slate-300 text-[11px] space-y-0.5">
                      <div>
                        Analyzed{" "}
                        <span className="text-cyan-300">
                          {ev.static_analysis_results.files_analyzed?.length || 0}
                        </span>{" "}
                        files with Semgrep & Ruff.
                      </div>
                      <div className="text-red-400 text-[11px]">
                        Found{" "}
                        {ev.static_analysis_results.summary?.critical || 0}{" "}
                        Critical,{" "}
                        {ev.static_analysis_results.summary?.medium || 0} Medium
                        vulnerabilities.
                      </div>
                    </div>
                  )}

                  {ev.node === "retriever_node" && ev.retrieved_docs && (
                    <div className="text-slate-300 text-[11px]">
                      Retrieved{" "}
                      <span className="text-indigo-400 font-semibold">
                        {ev.retrieved_docs.length}
                      </span>{" "}
                      relevant code chunks via BM25 + Qdrant RRF.
                    </div>
                  )}

                  {ev.node === "synthesis_node" && (
                    <div className="text-emerald-400 text-[11px] font-semibold">
                      Synthesis report generated ({ev.report?.length || 0} bytes).
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        </div>

        {/* Right Column: Streaming Markdown Synthesis Report */}
        <div className="flex flex-col rounded-xl border border-slate-800 bg-slate-900/40 p-4 shadow overflow-hidden">
          <div className="flex items-center justify-between pb-2 border-b border-slate-800/80 text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
            <span className="flex items-center gap-1.5 text-slate-200">
              <FileCode2 className="h-4 w-4 text-cyan-400" />
              Synthesized Audit Report
            </span>
            <div className="flex items-center gap-1.5">
              {reportReady && (
                <>
                  <button
                    type="button"
                    onClick={() => void copyReport()}
                    className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950/70 px-2 py-1 text-[11px] font-medium normal-case tracking-normal text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-200"
                  >
                    {copied ? (
                      <>
                        <Check className="h-3 w-3 text-emerald-400" />
                        Copied!
                      </>
                    ) : (
                      <>
                        <Copy className="h-3 w-3" />
                        Copy Markdown
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={downloadReport}
                    className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950/70 px-2 py-1 text-[11px] font-medium normal-case tracking-normal text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-200"
                  >
                    <Download className="h-3 w-3" />
                    Download .md
                  </button>
                </>
              )}
              {isStreaming && (
                <span className="text-[10px] text-cyan-400 animate-pulse">
                  Rendering...
                </span>
              )}
            </div>
          </div>

          <div className="flex-1 overflow-y-auto pt-3 text-xs text-slate-300 leading-relaxed font-sans space-y-3">
            {finalReport ? (
              <div className="whitespace-pre-wrap font-mono text-[12px] bg-slate-950/40 p-3 rounded-lg border border-slate-800/80 text-slate-200">
                {finalReport}
              </div>
            ) : (
              <div className="flex h-48 flex-col items-center justify-center text-slate-600 gap-2">
                <Clock className="h-6 w-6 text-slate-700" />
                <p>Awaiting audit synthesis completion...</p>
              </div>
            )}

            {/* Clickable findings navigation */}
            {staticResults?.findings && staticResults.findings.length > 0 && (
              <div className="pt-2 border-t border-slate-800 space-y-2">
                <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
                  Quick Inspect Vulnerabilities:
                </span>
                <div className="flex flex-col gap-1.5">
                  {staticResults.findings.map((f, i) => (
                    <button
                      key={i}
                      onClick={() =>
                        onSelectFindingLine &&
                        onSelectFindingLine(f.lines[0], f.lines[f.lines.length - 1])
                      }
                      className="flex items-center justify-between rounded-md border border-slate-800 bg-slate-950/60 px-2.5 py-1.5 text-left text-[11px] hover:border-cyan-500/50 hover:bg-slate-900 transition"
                    >
                      <span className="flex items-center gap-1.5 text-red-400 font-medium">
                        <AlertTriangle className="h-3.5 w-3.5" />
                        {f.title}
                      </span>
                      <span className="text-cyan-400 font-mono text-[10px] flex items-center gap-1">
                        Lines {f.lines[0]}-{f.lines[f.lines.length - 1]}
                        <ArrowRight className="h-3 w-3" />
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
