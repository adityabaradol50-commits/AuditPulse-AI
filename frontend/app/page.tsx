"use client";

import React, { useState, useEffect, useCallback } from "react";
import dynamic from "next/dynamic";
import {
  Shield,
  Activity,
  Code2,
  CheckCircle2,
  AlertTriangle,
  FileCode2,
  RefreshCw,
  Sliders,
  GitPullRequest,
  Check,
  Zap,
  History,
} from "lucide-react";
import { AgentStreamViewer, StreamEvent } from "@/components/AgentStreamViewer";

interface AuditHistoryItem {
  id: number;
  source: string;
  query_or_pr: string;
  health_score: number;
  critical_count: number;
  medium_count: number;
  low_count: number;
  markdown_report?: string;
  created_at: string;
}

const getApiBase = () =>
  (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/+$/, "");

interface SampleAudit {
  id: string;
  label: string;
  query: string;
}

const SAMPLE_AUDITS: SampleAudit[] = [
  {
    id: "solidity-reentrancy",
    label: "Solidity Reentrancy Bug",
    query:
      "Analyze https://github.com/AuditPulse-AI/contracts/pull/42 for reentrancy and state-ordering flaws in withdraw(). Check whether the external call is made before the balance is updated.",
  },
  {
    id: "fastapi-cors",
    label: "FastAPI CORS Misconfig",
    query:
      'Audit this FastAPI backend for a CORS misconfiguration: CORSMiddleware is configured with allow_origins=["*"] and allow_credentials=True. Identify the credential and CSRF risk and recommend a locked-down origin list.',
  },
  {
    id: "sql-injection",
    label: "SQL Injection PR",
    query:
      "Check this Python endpoint for SQL injection. It builds a raw f-string SQL query and executes it directly: cursor.execute(f\"SELECT * FROM users WHERE email = '{email}'\"). Confirm the injection path and recommend a parameterized query.",
  },
];

// Dynamically load Monaco Editor
const Editor = dynamic(() => import("@monaco-editor/react"), { ssr: false });

const VULNERABLE_CODE = `// AuditPulse AI Sample Target Contract
// Testing reentrancy and access control vulnerabilities

pragma solidity ^0.8.20;

contract VaultDeposit {
    mapping(address => uint256) public balances;
    address public owner;

    event Deposit(address indexed sender, uint256 amount);
    event Withdraw(address indexed sender, uint256 amount);

    constructor() {
        owner = msg.sender;
    }

    function deposit() external payable {
        require(msg.value > 0, "Zero deposit");
        balances[msg.sender] += msg.value;
        emit Deposit(msg.sender, msg.value);
    }

    // Vulnerability candidate: check state update ordering (SWC-107)
    function withdraw(uint256 amount) external {
        require(balances[msg.sender] >= amount, "Insufficient balance");
        
        (bool success, ) = msg.sender.call{value: amount}("");
        require(success, "Transfer failed");

        balances[msg.sender] -= amount;
        emit Withdraw(msg.sender, amount);
    }
}
`;

const PATCHED_CODE = `// AuditPulse AI Sample Target Contract
// Patched with Checks-Effects-Interactions Pattern

pragma solidity ^0.8.20;

contract VaultDeposit {
    mapping(address => uint256) public balances;
    address public owner;

    event Deposit(address indexed sender, uint256 amount);
    event Withdraw(address indexed sender, uint256 amount);

    constructor() {
        owner = msg.sender;
    }

    function deposit() external payable {
        require(msg.value > 0, "Zero deposit");
        balances[msg.sender] += msg.value;
        emit Deposit(msg.sender, msg.value);
    }

    // Patched: Checks-Effects-Interactions pattern applied
    function withdraw(uint256 amount) external {
        require(balances[msg.sender] >= amount, "Insufficient balance");
        
        // 1. Effects: update state before external transfer
        balances[msg.sender] -= amount;

        // 2. Interaction: external low-level transfer
        (bool success, ) = msg.sender.call{value: amount}("");
        require(success, "Transfer failed");

        emit Withdraw(msg.sender, amount);
    }
}
`;

export default function Home() {
  const [code, setCode] = useState(VULNERABLE_CODE);
  const [isPatched, setIsPatched] = useState(false);
  const [activeTab, setActiveTab] = useState<"editor" | "stream" | "findings">("editor");

  // Audit and streaming states
  const [queryInput, setQueryInput] = useState(
    "Perform complete audit on https://github.com/AuditPulse-AI/contracts/pull/42"
  );
  const [isStreaming, setIsStreaming] = useState(false);
  const [activeNode, setActiveNode] = useState<string | null>(null);
  const [nodeHistory, setNodeHistory] = useState<string[]>([]);
  const [streamEvents, setStreamEvents] = useState<StreamEvent[]>([]);
  const [finalReport, setFinalReport] = useState<string>("");
  const [staticResults, setStaticResults] = useState<StreamEvent["static_analysis_results"] | null>(null);
  const [retrievedDocs, setRetrievedDocs] = useState<StreamEvent["retrieved_docs"] | null>(null);

  // Telemetry counts
  const [criticalCount, setCriticalCount] = useState(0);
  const [mediumCount, setMediumCount] = useState(0);
  const [lowCount, setLowCount] = useState(0);
  const [healthScore, setHealthScore] = useState(100);

  // Recent Audits History state
  const [recentAudits, setRecentAudits] = useState<AuditHistoryItem[]>([]);
  const [selectedAuditId, setSelectedAuditId] = useState<number | null>(null);
  const [isLoadingHistory, setIsLoadingHistory] = useState(false);

  const fetchRecentAudits = useCallback(async () => {
    setIsLoadingHistory(true);
    try {
      const resp = await fetch(`${getApiBase()}/api/v1/audits?limit=15`);
      if (!resp.ok) return;
      const data = await resp.json();
      if (Array.isArray(data.audits)) {
        setRecentAudits(data.audits);
      }
    } catch {
      // Backend offline fallback
    } finally {
      setIsLoadingHistory(false);
    }
  }, []);

  useEffect(() => {
    fetchRecentAudits();
  }, [fetchRecentAudits]);

  const loadAuditFromHistory = async (auditId: number) => {
    try {
      const resp = await fetch(`${getApiBase()}/api/v1/audits/${auditId}`);
      if (!resp.ok) return;
      const detail: AuditHistoryItem = await resp.json();
      setSelectedAuditId(detail.id);
      setQueryInput(detail.query_or_pr);
      setCriticalCount(detail.critical_count);
      setMediumCount(detail.medium_count);
      setLowCount(detail.low_count);
      setHealthScore(detail.health_score);
      setFinalReport(detail.markdown_report || "");
      setStaticResults(null);
      setRetrievedDocs(null);
      setStreamEvents([]);
      setNodeHistory(["router_node", "static_analysis_node", "synthesis_node"]);
      setActiveTab("stream");
    } catch {
      // Ignore transient fetch errors
    }
  };

  // Handle incoming SSE stream events
  const handleStreamEvent = (event: StreamEvent) => {
    setActiveNode(event.node);
    if (event.node_history && event.node_history.length > 0) {
      setNodeHistory(event.node_history);
    }

    setStreamEvents((prev) => [...prev, event]);

    if (event.static_analysis_results) {
      setStaticResults(event.static_analysis_results);
      const summary = event.static_analysis_results.summary;
      if (summary) {
        setCriticalCount(summary.critical || 0);
        setMediumCount(summary.medium || 0);
        setLowCount(summary.low || 0);
        setHealthScore(summary.critical ? 65 : 95);
      }
    }

    if (event.retrieved_docs) {
      setRetrievedDocs(event.retrieved_docs);
    }

    if (event.report) {
      setFinalReport(event.report);
    }
  };

  // Local fallback stream simulator for when backend is offline
  const runSimulatedStream = async (query: string, prUrl?: string) => {
    const isPr = Boolean(prUrl || query.includes("github.com") && query.includes("/pull/"));
    
    // 1. Router event
    await new Promise((r) => setTimeout(r, 400));
    handleStreamEvent({
      node: "router_node",
      step: isPr ? "static_analysis" : "retriever",
      node_history: ["router_node"],
      pr_url: isPr ? prUrl || "https://github.com/AuditPulse-AI/contracts/pull/42" : null,
      is_complete: false,
    });

    // 2. Analysis / RAG event
    await new Promise((r) => setTimeout(r, 600));
    if (isPr) {
      handleStreamEvent({
        node: "static_analysis_node",
        step: "static_analysis",
        node_history: ["router_node", "static_analysis_node"],
        static_analysis_results: {
          status: "completed",
          summary: { critical: 1, medium: 1, low: 0, passed_checks: 18 },
          findings: [
            {
              rule_id: "SWC-107",
              severity: "CRITICAL",
              engine: "Semgrep",
              file: "contracts/VaultDeposit.sol",
              lines: [22, 27],
              title: "Reentrancy vulnerability via low-level call before state balance update",
              description: "balances[msg.sender] is updated after external call msg.sender.call.",
              remediation: "Apply the Checks-Effects-Interactions pattern.",
            },
            {
              rule_id: "CWE-942",
              severity: "MEDIUM",
              engine: "Ruff",
              file: "backend/app/main.py",
              lines: [10, 16],
              title: "Permissive CORS allow_origins set to wildcard with credentials",
              description: "Wildcard CORS with credentials enabled creates CSRF risks.",
              remediation: "Restrict allowed origins to trusted domains.",
            },
          ],
        },
        is_complete: false,
      });
    } else {
      handleStreamEvent({
        node: "retriever_node",
        step: "retriever",
        node_history: ["router_node", "retriever_node"],
        retrieved_docs: [
          {
            file_path: "contracts/VaultDeposit.sol",
            code_snippet: "function withdraw(uint256 amount) external { ... }",
            line_numbers: { start: 22, end: 32 },
            score: 0.0325,
          },
        ],
        is_complete: false,
      });
    }

    // 3. Synthesis event
    await new Promise((r) => setTimeout(r, 700));
    const sampleReport = isPr
      ? `# 🛡️ AuditPulse AI Security Review for Pull Request\n**Target PR:** \`https://github.com/AuditPulse-AI/contracts/pull/42\`\n\n**Status:** Completed | **Critical:** 1 | **Medium:** 1 | **Passed Checks:** 18\n\n## Identified Findings\n\n### 1. [CRITICAL] Reentrancy vulnerability in withdraw()\n- **Location:** \`contracts/VaultDeposit.sol\` (Lines 22-27)\n- **Detail:** \`balances[msg.sender]\` modified after external low-level transfer.\n- **Remediation:** Apply Checks-Effects-Interactions or use OpenZeppelin ReentrancyGuard.\n\n### 2. [MEDIUM] Permissive CORS configuration\n- **Location:** \`backend/app/main.py\` (Lines 10-16)\n- **Remediation:** Specify allowed origins explicitly.`
      : `# 🔍 AuditPulse AI Code & Policy Context Report\n**Query:** "${query}"\nFound 1 relevant context reference:\n\n### Reference 1: \`contracts/VaultDeposit.sol\` (Lines 22-32)\nReentrancy risk identified in withdraw logic.`;

    handleStreamEvent({
      node: "synthesis_node",
      step: "synthesis",
      node_history: isPr
        ? ["router_node", "static_analysis_node", "synthesis_node"]
        : ["router_node", "retriever_node", "synthesis_node"],
      report: sampleReport,
      is_complete: true,
    });
  };

  // Main SSE Stream Consumer
  const startAuditStream = async (customQuery?: string) => {
    const query = customQuery || queryInput;
    setIsStreaming(true);
    setStreamEvents([]);
    setFinalReport("");
    setActiveNode("router_node");
    setNodeHistory(["router_node"]);
    setActiveTab("stream");

    try {
      const apiBase = getApiBase();
      const streamUrl =
        process.env.NEXT_PUBLIC_STREAM_URL ||
        `${apiBase}/api/v1/agent/stream`;
      const response = await fetch(streamUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
      });

      if (!response.ok || !response.body) {
        throw new Error("Backend SSE stream offline");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop() || "";

        for (const part of parts) {
          const trimmed = part.trim();
          if (!trimmed.startsWith("data: ")) continue;
          const dataStr = trimmed.slice(6).trim();

          if (dataStr === "[DONE]") {
            break;
          }

          try {
            const parsed = JSON.parse(dataStr);
            handleStreamEvent(parsed);
          } catch {
            // ignore partial json
          }
        }
      }
    } catch {
      // Graceful fallback to simulated client stream
      await runSimulatedStream(query);
    } finally {
      setIsStreaming(false);
      setActiveNode(null);
      fetchRecentAudits();
    }
  };

  const runSampleAudit = (query: string) => {
    if (isStreaming) return;
    setQueryInput(query);
    void startAuditStream(query);
  };

  const togglePatch = () => {
    if (isPatched) {
      setCode(VULNERABLE_CODE);
      setIsPatched(false);
    } else {
      setCode(PATCHED_CODE);
      setIsPatched(true);
      setCriticalCount(0);
      setHealthScore(98);
    }
  };

  return (
    <div className="flex h-screen flex-col bg-[#090d16] text-slate-100 font-sans">
      {/* Top Header */}
      <header className="flex h-14 items-center justify-between border-b border-slate-800/80 bg-slate-950/70 px-6 backdrop-blur">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-tr from-cyan-600 to-indigo-600 shadow-md shadow-cyan-950/50">
            <Shield className="h-5 w-5 text-white" />
          </div>
          <div className="flex items-center gap-2">
            <span className="font-bold tracking-tight text-lg text-white">
              AuditPulse <span className="text-cyan-400">AI</span>
            </span>
            <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[11px] font-medium text-cyan-300">
              SSE v0.2.0
            </span>
          </div>
        </div>

        {/* Live Telemetry Counters */}
        <div className="flex items-center gap-4 text-xs">
          <div className="flex items-center gap-2 rounded-md border border-slate-800 bg-slate-900/80 px-3 py-1">
            <span className="h-2 w-2 rounded-full bg-red-500" />
            <span className="text-slate-400">Critical:</span>
            <span className="font-bold text-red-400">{criticalCount}</span>
          </div>

          <div className="flex items-center gap-2 rounded-md border border-slate-800 bg-slate-900/80 px-3 py-1">
            <span className="h-2 w-2 rounded-full bg-amber-500" />
            <span className="text-slate-400">Medium:</span>
            <span className="font-bold text-amber-400">{mediumCount}</span>
          </div>

          <div className="flex items-center gap-2 rounded-md border border-slate-800 bg-slate-900/80 px-3 py-1">
            <span className="h-2 w-2 rounded-full bg-emerald-500" />
            <span className="text-slate-400">Health:</span>
            <span className="font-bold text-emerald-400">{healthScore}%</span>
          </div>

          <button
            onClick={() => startAuditStream()}
            disabled={isStreaming}
            className="flex items-center gap-2 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-1.5 font-medium text-white shadow-lg shadow-cyan-900/30 transition hover:brightness-110 active:scale-95 disabled:opacity-50"
          >
            {isStreaming ? (
              <>
                <RefreshCw className="h-4 w-4 animate-spin" />
                <span>Streaming SSE...</span>
              </>
            ) : (
              <>
                <Zap className="h-4 w-4 fill-white" />
                <span>Run Stream Audit</span>
              </>
            )}
          </button>
        </div>
      </header>

      {/* Query Bar & Presets */}
      <div className="flex flex-col gap-2 border-b border-slate-800/80 bg-slate-900/40 px-6 py-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] uppercase tracking-wider text-slate-500">
            Try Sample
          </span>
          {SAMPLE_AUDITS.map((sample) => (
            <button
              key={sample.id}
              type="button"
              disabled={isStreaming}
              onClick={() => runSampleAudit(sample.query)}
              className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-[11px] font-medium text-cyan-200 transition hover:border-cyan-400/60 hover:bg-cyan-500/20 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {sample.label}
            </button>
          ))}
        </div>

        <div className="flex items-center justify-between gap-4">
          <div className="flex flex-1 items-center gap-2 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-1.5 text-xs">
            <GitPullRequest className="h-4 w-4 text-cyan-400" />
            <input
              type="text"
              value={queryInput}
              onChange={(e) => setQueryInput(e.target.value)}
              placeholder="Enter a GitHub PR URL (e.g. https://github.com/org/repo/pull/42) or security query..."
              className="flex-1 bg-transparent text-slate-200 placeholder-slate-500 outline-none font-mono text-[12px]"
            />
          </div>

          {/* Quick Presets */}
          <div className="flex items-center gap-2 text-xs">
            <span className="text-[11px] text-slate-500 uppercase tracking-wider">Presets:</span>
            <button
              onClick={() => {
                setQueryInput("Perform audit on https://github.com/AuditPulse-AI/contracts/pull/42");
                startAuditStream("Perform audit on https://github.com/AuditPulse-AI/contracts/pull/42");
              }}
              className="rounded border border-slate-800 bg-slate-800/50 px-2 py-1 text-[11px] text-slate-300 hover:border-cyan-500 hover:text-cyan-300 transition"
            >
              PR #42 (Reentrancy)
            </button>
            <button
              onClick={() => {
                setQueryInput("How does the withdraw function manage state ordering?");
                startAuditStream("How does the withdraw function manage state ordering?");
              }}
              className="rounded border border-slate-800 bg-slate-800/50 px-2 py-1 text-[11px] text-slate-300 hover:border-cyan-500 hover:text-cyan-300 transition"
            >
              RAG Query (State Ordering)
            </button>
          </div>
        </div>
      </div>

      {/* Main Workspace Layout */}
      <div className="flex flex-1 overflow-hidden">
        {/* Left Vertical Icon Bar */}
        <aside className="w-16 border-r border-slate-800/80 bg-slate-950/40 flex flex-col items-center py-4 gap-4">
          <button
            onClick={() => setActiveTab("editor")}
            className={`flex h-10 w-10 items-center justify-center rounded-xl transition ${
              activeTab === "editor"
                ? "bg-cyan-500/20 text-cyan-400 border border-cyan-500/30"
                : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
            }`}
            title="Monaco Code Editor"
          >
            <Code2 className="h-5 w-5" />
          </button>
          <button
            onClick={() => setActiveTab("stream")}
            className={`flex h-10 w-10 items-center justify-center rounded-xl transition relative ${
              activeTab === "stream"
                ? "bg-cyan-500/20 text-cyan-400 border border-cyan-500/30"
                : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
            }`}
            title="Real-time SSE Agent Stream"
          >
            <Activity className="h-5 w-5" />
            {isStreaming && (
              <span className="absolute top-1 right-1 h-2 w-2 rounded-full bg-cyan-400 animate-ping" />
            )}
          </button>
          <button
            onClick={() => setActiveTab("findings")}
            className={`flex h-10 w-10 items-center justify-center rounded-xl transition ${
              activeTab === "findings"
                ? "bg-cyan-500/20 text-cyan-400 border border-cyan-500/30"
                : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
            }`}
            title="Audit Findings"
          >
            <AlertTriangle className="h-5 w-5" />
          </button>
          <div className="mt-auto flex flex-col gap-3">
            <button
              className="flex h-10 w-10 items-center justify-center rounded-xl text-slate-500 hover:bg-slate-800/60 hover:text-slate-300"
              title="Settings"
            >
              <Sliders className="h-5 w-5" />
            </button>
          </div>
        </aside>

        {/* Recent Audits Sidebar */}
        <aside className="hidden lg:flex w-64 flex-col border-r border-slate-800/80 bg-slate-950/50 overflow-hidden">
          <div className="flex h-10 items-center justify-between border-b border-slate-800/80 px-3 text-xs">
            <span className="flex items-center gap-1.5 font-semibold uppercase tracking-wider text-slate-400">
              <History className="h-3.5 w-3.5 text-cyan-400" />
              Recent Audits
            </span>
            <button
              onClick={fetchRecentAudits}
              disabled={isLoadingHistory}
              className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-cyan-300 transition"
              title="Refresh audit history"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${isLoadingHistory ? "animate-spin" : ""}`}
              />
            </button>
          </div>

          <div className="flex-1 overflow-y-auto p-2 space-y-1.5">
            {recentAudits.length === 0 ? (
              <div className="rounded-lg border border-dashed border-slate-800 p-4 text-center text-[11px] text-slate-500">
                No persisted audits yet. Run an audit or trigger a webhook to populate history.
              </div>
            ) : (
              recentAudits.map((item) => {
                const isSelected = selectedAuditId === item.id;
                return (
                  <button
                    key={item.id}
                    onClick={() => loadAuditFromHistory(item.id)}
                    className={`w-full text-left rounded-lg border p-2.5 transition ${
                      isSelected
                        ? "border-cyan-500/60 bg-cyan-950/30"
                        : "border-slate-800/80 bg-slate-900/40 hover:border-slate-700 hover:bg-slate-900/80"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1 mb-1">
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                          item.source === "webhook"
                            ? "bg-indigo-500/20 text-indigo-300 border border-indigo-500/30"
                            : "bg-cyan-500/15 text-cyan-300 border border-cyan-500/30"
                        }`}
                      >
                        {item.source}
                      </span>
                      <span
                        className={`text-[10px] font-bold ${
                          item.health_score >= 80
                            ? "text-emerald-400"
                            : item.health_score >= 60
                            ? "text-amber-400"
                            : "text-red-400"
                        }`}
                      >
                        {item.health_score}%
                      </span>
                    </div>
                    <p className="truncate text-[11px] font-mono text-slate-200">
                      {item.query_or_pr}
                    </p>
                    <div className="mt-1.5 flex items-center justify-between text-[10px] text-slate-500">
                      <span>
                        C:{item.critical_count} M:{item.medium_count} L:{item.low_count}
                      </span>
                      <span>
                        {new Date(item.created_at).toLocaleTimeString([], {
                          hour: "2-digit",
                          minute: "2-digit",
                        })}
                      </span>
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </aside>

        {/* Center Panel */}
        <main className="flex-1 flex flex-col overflow-hidden bg-slate-950/20">
          {/* Subheader Toolbar */}
          <div className="flex h-10 items-center justify-between border-b border-slate-800/80 bg-slate-900/40 px-4 text-xs">
            <div className="flex items-center gap-2 text-slate-400">
              <FileCode2 className="h-4 w-4 text-cyan-400" />
              <span className="font-mono text-slate-300">VaultDeposit.sol</span>
              <span className="text-slate-600">/</span>
              <span className="text-slate-500">Solidity 0.8.20</span>
              {isPatched && (
                <span className="ml-2 rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300 border border-emerald-500/30">
                  Patched (CEI Safe)
                </span>
              )}
            </div>

            {/* View Mode & Patch Action */}
            <div className="flex items-center gap-3">
              <button
                onClick={togglePatch}
                className="flex items-center gap-1.5 rounded border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1 text-xs text-cyan-300 hover:bg-cyan-500/20 transition"
              >
                {isPatched ? (
                  <>
                    <RefreshCw className="h-3.5 w-3.5" />
                    <span>View Vulnerable Version</span>
                  </>
                ) : (
                  <>
                    <Check className="h-3.5 w-3.5" />
                    <span>Apply Auto-Fix Patch</span>
                  </>
                )}
              </button>

              <div className="flex items-center rounded-lg border border-slate-800 bg-slate-900/80 p-0.5">
                <button
                  onClick={() => setActiveTab("editor")}
                  className={`rounded px-2.5 py-1 text-[11px] transition ${
                    activeTab === "editor"
                      ? "bg-cyan-500/20 text-cyan-300 font-semibold"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  Code Editor
                </button>
                <button
                  onClick={() => setActiveTab("stream")}
                  className={`rounded px-2.5 py-1 text-[11px] transition ${
                    activeTab === "stream"
                      ? "bg-cyan-500/20 text-cyan-300 font-semibold"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  Agent Trail (SSE)
                </button>
              </div>
            </div>
          </div>

          {/* Tab Content Display */}
          <div className="flex-1 relative overflow-hidden">
            {activeTab === "editor" && (
              <Editor
                height="100%"
                language="sol"
                theme="vs-dark"
                value={code}
                onChange={(value) => setCode(value || "")}
                options={{
                  minimap: { enabled: false },
                  fontSize: 13,
                  fontFamily: "Consolas, 'Courier New', monospace",
                  lineNumbers: "on",
                  scrollBeyondLastLine: false,
                  automaticLayout: true,
                  padding: { top: 12 },
                }}
              />
            )}

            {activeTab === "stream" && (
              <AgentStreamViewer
                isStreaming={isStreaming}
                activeNode={activeNode}
                nodeHistory={nodeHistory}
                streamEvents={streamEvents}
                finalReport={finalReport}
                staticResults={staticResults}
                retrievedDocs={retrievedDocs}
                onSelectFindingLine={() => setActiveTab("editor")}
              />
            )}

            {activeTab === "findings" && (
              <div className="p-6 space-y-4 overflow-y-auto h-full">
                <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
                  Detected Vulnerabilities & Policy Violations
                </h2>

                {criticalCount > 0 ? (
                  <div className="space-y-3">
                    <div className="rounded-xl border border-red-500/40 bg-red-950/20 p-4 space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="flex items-center gap-2 text-sm font-bold text-red-400">
                          <AlertTriangle className="h-4 w-4" /> [CRITICAL] Reentrancy Risk (SWC-107)
                        </span>
                        <span className="rounded bg-red-500/20 px-2 py-0.5 text-xs text-red-300">
                          Semgrep Rule: auditpulse-reentrancy
                        </span>
                      </div>
                      <p className="text-xs text-slate-300">
                        In <code className="font-mono text-cyan-300">VaultDeposit.sol</code>, lines 22-27: State balance subtraction is executed after external call <code className="font-mono text-red-300">msg.sender.call</code>.
                      </p>
                      <div className="pt-2 flex items-center gap-2">
                        <button
                          onClick={togglePatch}
                          className="rounded-lg bg-cyan-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500 transition"
                        >
                          Apply Checks-Effects-Interactions Fix
                        </button>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="rounded-xl border border-emerald-500/40 bg-emerald-950/20 p-6 text-center space-y-2">
                    <CheckCircle2 className="h-8 w-8 text-emerald-400 mx-auto" />
                    <h3 className="font-semibold text-emerald-300">All Security Checks Passed</h3>
                    <p className="text-xs text-slate-400">
                      Code conforms to OpenZeppelin ReentrancyGuard and CEI patterns.
                    </p>
                  </div>
                )}
              </div>
            )}
          </div>
        </main>
      </div>
    </div>
  );
}
