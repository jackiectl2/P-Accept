"""Node ESM regression tests for GUI app.js SSE snapshot, progress/cache, and error handling."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
JS_DIR = REPO_ROOT / "src" / "p_accept" / "gui" / "static" / "js"
APP_JS = JS_DIR / "app.js"

_BOOT_LINES = (
    "detectInitialModes();",
    "wireEvents();",
    "bootstrapApp();",
)


def _prepare_testable_app_module(tmp_path: Path) -> Path:
    source = APP_JS.read_text(encoding="utf-8")
    rewritten = re.sub(
        r'from "(\./[^"]+)"',
        lambda m: f'from "{(JS_DIR / m.group(1)).resolve().as_uri()}"',
        source,
    )
    lines = rewritten.splitlines()
    for boot in _BOOT_LINES:
        assert boot in lines, f"Expected boot line {boot!r} in app.js"
    lines = [ln for ln in lines if ln.strip() not in _BOOT_LINES]
    lines.append(
        "export { state, buildEvalRequest, formatJobError, computeStagesProgressPct, loadInitialData, renderReport, "
        "applyJobSnapshot, handleJobEvent, renderLive, runPageCheck, selectReferencePool, runPreflight };"
    )
    out = tmp_path / "app_under_test.mjs"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _run_node_harness(tmp_path: Path, body_js: str) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")

    app_mod = _prepare_testable_app_module(tmp_path)
    api_mod = (JS_DIR / "api.js").resolve().as_uri()
    script = f"""
const nodes = new Map();
class MockClassList {{
  constructor(node) {{ this.node = node; this.set = new Set(); }}
  add(...names) {{ for (const n of names) this.set.add(n); }}
  remove(...names) {{ for (const n of names) this.set.delete(n); }}
  toggle(name, force) {{
    if (force === undefined) {{
      if (this.set.has(name)) {{ this.set.delete(name); return false; }}
      this.set.add(name); return true;
    }}
    if (force) this.set.add(name); else this.set.delete(name);
    return Boolean(force);
  }}
  contains(name) {{ return this.set.has(name); }}
}}
class MockNode {{
  constructor(tag, id = "") {{
    this.tagName = tag;
    this.id = id;
    this.className = "";
    this.classList = new MockClassList(this);
    this.children = [];
    this.attributes = {{}};
    this.events = {{}};
    this.style = {{ setProperty() {{}} }};
    this.textContent = "";
    this.disabled = false;
  }}
  appendChild(ch) {{
    this.children.push(ch);
    if (ch?.id) nodes.set(ch.id, ch);
    return ch;
  }}
  append(...list) {{ for (const c of list) this.appendChild(c); }}
  removeChild(ch) {{ this.children = this.children.filter((x) => x !== ch); return ch; }}
  replaceChildren(...list) {{ this.children = list.flat(); }}
  setAttribute(k, v) {{ this.attributes[k] = String(v); if (k === "id") nodes.set(String(v), this); }}
  getAttribute(k) {{ return this.attributes[k] ?? null; }}
  addEventListener(kind, handler) {{ this.events[kind] = handler; }}
  querySelector(sel) {{
    if (sel.startsWith("#")) return nodes.get(sel.slice(1)) || new MockNode("div", sel.slice(1));
    return null;
  }}
  querySelectorAll() {{ return []; }}
}}
function getEl(id) {{
  if (!nodes.has(id)) nodes.set(id, new MockNode("div", id));
  return nodes.get(id);
}}

globalThis.document = {{
  documentElement: new MockNode("html"),
  getElementById: getEl,
  createElement: (tag) => new MockNode(tag),
  createElementNS: (_ns, tag) => new MockNode(tag),
  createDocumentFragment: () => new MockNode("#fragment"),
  createTextNode: (t) => Object.assign(new MockNode("#text"), {{ textContent: String(t) }}),
  querySelectorAll: () => [],
  addEventListener: () => {{}},
}};
globalThis.window = {{
  innerWidth: 1280,
  scrollX: 0,
  scrollY: 0,
  scrollTo() {{}},
  addEventListener() {{}},
  matchMedia: () => ({{ matches: false }}),
}};
globalThis.requestAnimationFrame = (cb) => cb();

const {{ api }} = await import({json.dumps(api_mod)});
const mod = await import({json.dumps(app_mod.as_uri())});
const {{ state, formatJobError, computeStagesProgressPct, applyJobSnapshot, handleJobEvent, renderLive }} = mod;

const flush = () => new Promise((r) => setTimeout(r, 0));
const flatten = (node) => [node, ...node.children.flatMap(flatten)];
const content = (id) => flatten(getEl(id)).map(n => n.textContent).join(" ");
const button = (id, text) => flatten(getEl(id)).find(n => n.tagName === "button" && n.textContent === text);
const out = await (async () => {{
{body_js}
}})();
process.stdout.write(JSON.stringify(out));
process.exit(0);
"""
    proc = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    return json.loads(proc.stdout)


def test_new_review_defaults_and_manual_overrides(tmp_path: Path) -> None:
    result = _run_node_harness(tmp_path, """
const initial = mod.buildEvalRequest();
Object.assign(state.form, { model: "auto", codexEffort: "", tokenMode: "save" });
return { initial, manual: mod.buildEvalRequest() };
""")
    initial = result["initial"]
    assert initial["model"] == "codex:gpt-6.3-astra"
    assert initial["codex_reasoning_effort"] == "xhigh"
    assert initial["token_mode"] == "standard"
    assert initial["k"] is None and initial["permutations"] is None
    manual = result["manual"]
    assert manual["model"] == "auto"
    assert manual["codex_reasoning_effort"] is None
    assert manual["token_mode"] == "save"


def test_page_check_tracks_pool_changes_and_ignores_stale_results(tmp_path: Path) -> None:
    result = _run_node_harness(tmp_path, """
state.candidate = { id: "f_draft", name: "draft.pdf", pages: 5 };
state.uploadedRefPool = { refs_id: "f_pool", pdf_count: 10 };
let finishOld;
const requests = [];
api.pageCheck = async (id, req) => {
  requests.push(req.refs_id);
  if (requests.length === 1) return new Promise(resolve => { finishOld = resolve; });
  return { status: req.refs_id ? "no_limit" : "reject" };
};
const old = mod.runPageCheck();
mod.selectReferencePool("local");
await flush();
finishOld({ status: "reject" });
await old;
const local = state.pageCheckResult.status;
api.preflightCheck = async () => ({ compliant: true, page_check: { status: "reject", limit: 8, will_reject: true } });
await mod.runPreflight();
const limit = state.pageCheckResult.limit;
const tone = getEl("toast").className;
mod.selectReferencePool("preset");
await flush();
return { requests, local, limit, tone, preset: state.pageCheckResult.status };
""")
    assert result == {
        "requests": [None, "f_pool", None], "local": "no_limit", "limit": 8, "tone": "toast error", "preset": "reject",
    }


def test_format_job_error_and_progress_pct_helpers(tmp_path: Path) -> None:
    res = _run_node_harness(
        tmp_path,
        """
return {
  errNull: formatJobError(null),
  errUndef: formatJobError(undefined),
  errEmpty: formatJobError(""),
  errStr: formatJobError("plain failure"),
  errObjMsg: formatJobError({ code: "EVAL_FAILED", message: "boom" }),
  errObjCode: formatJobError({ code: "TIMEOUT" }),
  errObjEmpty: formatJobError({}),
  pctEmpty: computeStagesProgressPct([]),
  pctOne: computeStagesProgressPct([{ id: "preflight", state: "completed" }]),
  pctThree: computeStagesProgressPct([
    { id: "preflight", state: "completed" },
    { id: "peers", state: "completed" },
    { id: "blinding", state: "skipped" },
  ]),
  pctAll: computeStagesProgressPct([
    "preflight", "peers", "blinding", "stage_a", "stage_b", "sanity",
    "stage_c1", "stage_c2", "stage_c3", "stage_d", "stage_2", "pdf_render",
  ].map((id, i) => ({ id, state: i % 2 === 0 ? "completed" : "skipped" }))),
};
""",
    )
    assert res["errNull"] == ""
    assert res["errUndef"] == ""
    assert res["errEmpty"] == ""
    assert res["errStr"] == "plain failure"
    assert res["errObjMsg"] == "boom"
    assert res["errObjCode"] == "TIMEOUT"
    assert res["errObjEmpty"] == ""
    assert res["pctEmpty"] == 0
    assert res["pctOne"] == 8.3
    assert res["pctThree"] == 25
    assert res["pctAll"] == 100


def test_partial_artifact_opens_stage1_report_and_resumes_only_its_job(tmp_path: Path) -> None:
    res = _run_node_harness(tmp_path, """
const partial = {
  job_id: "j2", state: "partial", report_id: "rep_2", can_resume: true, resume_stage: "stage_2",
  stages: [{id: "stage_2", state: "failed", message: "Stage 2 failed"}],
  progress_pct: 91.7, error: {message: "Timed out after 1200 seconds, token=private123"},
  logs_tail: ["API_KEY=private123", "Authorization: Bearer private123"],
};
let closed = 0;
let resumed = [];
state.activeJob = {job_id: "j2", state: "running"};
state.sseUnsub = () => { closed++; };
state.elapsedTimer = setInterval(() => {}, 60000);
api.getJob = async id => id === "j2" ? partial : {job_id: id, state: "failed", can_resume: false};
api.getReport = async report_id => ({report_id, payload: {
  oral_comparison: {status: "failed", error_type: "RuntimeError"},
  peer_replacements: [{stage: "stage_2", failed_paper_id: "ref_1", replacement_paper_id: "ref_2", reason: "timeout"}],
}});
api.resumeJob = async id => { resumed.push(id); return {job_id: "j3"}; };
handleJobEvent({kind: "artifact", ...partial});
await flush();
const report = content("view-report");
const live = content("view-live");
const before = {
  closed, stopped: state.elapsedTimer === null, view: state.view, state: state.activeJob.state,
  pct: getEl("ribbon-progress").textContent, label: getEl("ribbon-stage").textContent,
  warns: report.includes("Stage 1 is complete") && live.includes("Stage 1 is complete"),
  timeout: report.includes("1200 seconds"), replacement: report.includes("ref_1 → ref_2"),
  secure: !report.includes("private123") && !live.includes("private123"),
  resume: !!button("view-live", "Resume Stage 2"), canRead: !!button("view-live", "View Stage 1 report"),
};
await button("view-report", "Resume Stage 2").events.click();
return {before, resumed, current: state.activeJob.job_id, saved: state.resumableJobs.length};
""")
    assert res == {
        "before": {
            "closed": 1, "stopped": True, "view": "report", "state": "partial",
            "pct": "92%", "label": "Partial success", "warns": True, "timeout": True,
            "replacement": True, "secure": True, "resume": True, "canRead": True,
        },
        "resumed": ["j2"], "current": "j3", "saved": 0,
    }


def test_reopen_checkpoint_and_legacy_partial_without_starting_work(tmp_path: Path) -> None:
    res = _run_node_harness(tmp_path, """
const previous = [
  {job_id: "j3", state: "cancelled", can_resume: true, resume_stage: "stage_a"},
  {job_id: "j2", state: "failed", can_resume: true, resume_stage: "stage_c"},
];
api.getConfig = api.getPresets = api.getModels = api.getExamples = async () => ({});
api.listJobs = async () => ({jobs: previous});
api.getJob = async id => previous.find(job => job.job_id === id);
let starts = 0;
api.resumeJob = api.startJob = async () => { starts++; };
state.form.model = "custom";
await mod.loadInitialData();
const stageA = !!button("view-live", "Resume Stage A");
const choices = flatten(getEl("view-configure")).filter(n => n.textContent === "View run");
await choices[1].events.click();
const stageC = !!button("view-live", "Resume Stage C");
applyJobSnapshot({job_id: "j1", state: "succeeded", stages: [{id: "stage_2", state: "failed"}]});
const label = getEl("ribbon-stage").textContent;
state.activeReport = {report_id: "legacy", payload: {oral_comparison: {status: "failed", error_type: "RuntimeError"}}};
mod.renderReport();
const legacy = content("view-report");
const noResume = !button("view-report", "Resume Stage 2");
state.activeReport.payload.oral_comparison.status = "below_threshold";
mod.renderReport();
return {stageA, stageC, label, noResume, starts, model: state.form.model,
        legacy: legacy.includes("Partial success") && legacy.includes("RuntimeError"),
        below: content("view-report").includes("Partial success")};
""")
    assert res == {
        "stageA": True, "stageC": True, "label": "Partial success", "noResume": True,
        "starts": 0, "model": "custom", "legacy": True, "below": False,
    }


def test_snapshot_event_syncs_state_logs_handoff_and_terminal_cleanup(tmp_path: Path) -> None:
    res = _run_node_harness(
        tmp_path,
        """
let closed = 0;
let handoffCalls = 0;
let reportCalls = [];
state.activeJob = { job_id: "j1", state: "running", stages: [], current_stage: "preflight" };
state.jobLogs = ["l1", "l2"];
state.sseUnsub = () => { closed += 1; };
state.elapsedTimer = setInterval(() => {}, 60000);
api.getHandoff = async (id) => { handoffCalls += 1; return { job_id: id, skill_prompt: "run" }; };
api.getReport = async (id) => { reportCalls.push(id); return { report_id: id, payload: null, artifacts: {} }; };

// Shorter logs_tail must not wipe existing logs; awaiting_host fetches handoff when missing
handleJobEvent({
  job_id: "j1",
  state: "awaiting_host",
  stages: [{ id: "preflight", state: "completed" }],
  logs_tail: ["l1"],
  progress_pct: 8.3,
  cache_hits: 2,
}, "snapshot");
await flush();
const afterWait = {
  state: state.activeJob.state,
  logs: state.jobLogs.slice(),
  handoff: state.handoff,
  handoffCalls,
  cacheText: getEl("ribbon-cache").textContent,
  progText: getEl("ribbon-progress").textContent,
};

// Terminal snapshot closes SSE, stops ticker, replaces longer logs, and opens report once
handleJobEvent({
  job_id: "j1",
  state: "succeeded",
  report_id: "rep_42",
  stages: [{ id: "preflight", state: "completed" }],
  logs_tail: ["l1", "l2", "l3"],
  progress_pct: 100,
  cache_hits: 5,
}, "snapshot");
await flush();
const timerAfterTerm = state.elapsedTimer;
handleJobEvent({
  job_id: "j1",
  state: "succeeded",
  report_id: "rep_42",
  stages: [],
  logs_tail: [],
}, "snapshot");
await flush();

return {
  afterWait,
  closed,
  timerStopped: timerAfterTerm === null,
  logsAfterTerm: state.jobLogs,
  reportCalls,
};
""",
    )
    assert res["afterWait"]["state"] == "awaiting_host"
    assert res["afterWait"]["logs"] == ["l1", "l2"]
    assert res["afterWait"]["handoff"] == {"job_id": "j1", "skill_prompt": "run"}
    assert res["afterWait"]["handoffCalls"] == 1
    assert res["afterWait"]["cacheText"] == "2"
    assert res["afterWait"]["progText"] == "8%"
    assert res["closed"] == 1
    assert res["timerStopped"] is True
    assert res["logsAfterTerm"] == ["l1", "l2", "l3"]
    assert res["reportCalls"] == ["rep_42"]


def test_stage_and_cache_events_and_terminal_failure_rendering(tmp_path: Path) -> None:
    res = _run_node_harness(
        tmp_path,
        """
let closed = 0;
state.activeJob = {
  job_id: "j2",
  state: "running",
  current_stage: "peers",
  stages: [{ id: "peers", state: "running", message: "" }],
  progress_pct: 0,
  cache_hits: 0,
  error: null,
};
state.sseUnsub = () => { closed += 1; };

// Completed stage without progress_pct recomputes pct and preserves running current_stage
handleJobEvent({ kind: "stage", stage: "preflight", state: "completed", message: "ok" }, "stage");
const afterStage = {
  current_stage: state.activeJob.current_stage,
  progress_pct: state.activeJob.progress_pct,
};

// Cache-only stage event updates cache_hits + progress_pct without touching stages
handleJobEvent({ kind: "stage", cache_hits: 4, progress_pct: 25 }, "stage");
const afterCache = {
  cache_hits: state.activeJob.cache_hits,
  progress_pct: state.activeJob.progress_pct,
  stageCount: state.activeJob.stages.length,
  cacheText: getEl("ribbon-cache").textContent,
  progText: getEl("ribbon-progress").textContent,
};

// Terminal failure renders immediately before api.getJob settles, and surfaces refresh errors via toast
let rejectRefresh;
api.getJob = () => new Promise((_res, rej) => { rejectRefresh = rej; });
handleJobEvent({ kind: "state", state: "failed", message: "CLI crashed" }, "state");
const immediate = {
  state: state.activeJob.state,
  closed,
  error: state.activeJob.error,
  msgText: getEl("ribbon-msg").textContent,
};
rejectRefresh(new Error("refresh boom"));
await flush();
const afterReject = {
  toastText: getEl("toast").textContent,
  msgText: getEl("ribbon-msg").textContent,
};

// Structured error object in renderLive never prints [object Object]
state.activeJob.error = { code: "PROTOCOL_BLOCKED", message: "Override required" };
renderLive();
const structuredMsg = getEl("ribbon-msg").textContent;

return { afterStage, afterCache, immediate, afterReject, structuredMsg };
""",
    )
    assert res["afterStage"] == {"current_stage": "peers", "progress_pct": 8.3}
    assert res["afterCache"] == {
        "cache_hits": 4,
        "progress_pct": 25,
        "stageCount": 2,
        "cacheText": "4",
        "progText": "25%",
    }
    assert res["immediate"] == {
        "state": "failed",
        "closed": 1,
        "error": {"message": "CLI crashed"},
        "msgText": "CLI crashed",
    }
    assert res["afterReject"] == {
        "toastText": "refresh boom",
        "msgText": "CLI crashed",
    }
    assert res["structuredMsg"] == "Override required"
