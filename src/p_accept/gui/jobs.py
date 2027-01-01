"""Job lifecycle orchestration, isolated workspaces, SSE publishing, and host handoff."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import logging
from pathlib import Path
import secrets
import threading
import time
from typing import Any

from p_accept.evaluators.subagent import EXIT_SUBAGENT_PENDING
from p_accept.gui.contracts import EvaluationRequest, GuiError
from p_accept.gui.events import EventBroker
from p_accept.gui.files import FileRegistry
from p_accept.gui.preflight import PreflightService
from p_accept.gui.recovery import (
    input_paths, prepare_resume, read_recovery, redact_diagnostic, resume_stage, save_recovery,
)
from p_accept.gui.reports import ReportService
from p_accept.gui.runner import (
    SubprocessRunner,
    build_evaluate_argv,
    build_handoff_spec,
    extract_tasks_path,
    parse_fallback_line,
    write_handoff_json,
)
from p_accept.gui.watcher import JobWatcher
from p_accept.progress import STAGE_IDS

_ACTIVE_STATES = frozenset({"queued", "running", "awaiting_host"})
_LOG = logging.getLogger(__name__)


class JobManager:
    """Manages isolated evaluation jobs, subprocess execution, and live event streams."""

    def __init__(
        self,
        workspace: Path,
        files: FileRegistry,
        preflight: PreflightService,
        reports: ReportService,
        broker: EventBroker,
    ) -> None:
        self._workspace = Path(workspace).resolve()
        self._jobs_root = self._workspace / "jobs"
        if self._jobs_root.is_symlink():
            raise GuiError(400, "INVALID_PATH", "Job storage cannot be a symlink.")
        self._jobs_root.mkdir(parents=True, exist_ok=True)
        self._files = files
        self._preflight = preflight
        self._reports = reports
        self._broker = broker
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._runners: dict[str, SubprocessRunner] = {}
        self._watchers: dict[str, JobWatcher] = {}
        self._recover_jobs()

    def _recover_jobs(self) -> None:
        """Reattach recoverable checkpoints without launching a runner or an API call."""
        for directory in self._jobs_root.glob("job_*"):
            try:
                data = read_recovery(directory, self._files)
                if not data:
                    continue
                paths = _job_paths(directory)
                stages = _new_stages()
                for entry in data.get("stages", []):
                    sid = entry["id"]
                    if sid in stages:
                        stages[sid].update(entry)
                stage = data["current_stage"]
                if stage not in stages:
                    continue
                if stages[stage]["state"] == "running":
                    stages[stage].update(state="failed", message="Evaluation interrupted.")
                start = data["started_at"]
                finish = data.get("finished_at") or _utc_now()
                elapsed = (datetime.fromisoformat(finish) - datetime.fromisoformat(start)).total_seconds()
                job = {
                    "job_id": directory.name, "state": data["state"], "request": data["request"],
                    "inputs": data["inputs"], "paths": paths, "eval_args": [], "resuming": data.get("resuming"),
                    "created_at": data["created_at"], "started_at": start, "finished_at": finish,
                    "started_mono": time.monotonic() - elapsed, "stages": stages, "current_stage": stage,
                    "cache_hits": 0, "error": data.get("error"), "logs": deque(data.get("logs_tail", []), maxlen=400),
                    "handoff": None, "report_id": None, "artifacts": {}, "montage_ids": [], "saw_sidecar": True,
                }
                if not resume_stage(job) and job["state"] != "partial":
                    continue
                if paths["cache_file"].is_file() and not paths["cache_file"].is_symlink():
                    with paths["cache_file"].open("rb") as cache:
                        job["cache_hits"] = sum(bool(line.strip()) for line in cache)
                if job["state"] == "partial":
                    if paths["report_json"].is_symlink():
                        continue
                    record = self._files.register_path(paths["report_json"], role="report_json")
                    loaded = self._reports.load_report(record["id"])
                    job.update(report_id=loaded["report_id"], artifacts=loaded["artifacts"])
                self._jobs[directory.name] = job
            except (GuiError, KeyError, OSError, TypeError, ValueError, OverflowError) as exc:
                _LOG.warning("Ignoring unavailable GUI checkpoint %s: %s", directory.name, exc)

    def resume(self, job_id: str) -> dict[str, Any]:
        """Start a fresh event stream using only the failed job's original inputs."""
        with self._lock:
            original = self._jobs.get(job_id)
            if original is None:
                raise GuiError(404, "JOB_NOT_FOUND", f"Job not found: {job_id}")
            if not resume_stage(original):
                raise GuiError(409, "NOT_RESUMABLE", "No eligible Stage A, Stage C or Stage 2 checkpoint.")
            req = EvaluationRequest.from_dict(original["request"])
        return self.start_evaluation(req, resume_from=job_id)

    def start_evaluation(self, req: EvaluationRequest, *, resume_from: str | None = None) -> dict[str, Any]:
        """Re-validate preflight, create isolated job workspace, and launch evaluation."""
        check = self._preflight.check(req)
        if check["requires_protocol_override"] or check["requires_weak_override"]:
            raise GuiError(
                422,
                "PREFLIGHT_BLOCKED",
                "Protocol or model-capability deviations require explicit approval before running.",
            )
        with self._lock:
            for j in self._jobs.values():
                if j["state"] in _ACTIVE_STATES:
                    raise GuiError(
                        409,
                        "JOB_ALREADY_RUNNING",
                        f"Job {j['job_id']} is already {j['state']}. Cancel it before starting a new run.",
                    )
            job_id = f"job_{secrets.token_hex(6)}"
            job_paths = _make_job_paths(self._jobs_root / job_id)
            now_iso = _utc_now()
            eval_args = build_evaluate_argv(req, files=self._files, job_paths=job_paths)
            inputs = input_paths(req, self._files)
            resuming = None
            if resume_from is not None:
                previous = self._jobs[resume_from]
                if req.to_dict() != previous["request"]:
                    raise GuiError(409, "NOT_RESUMABLE", "Original job is no longer resumable.")
                resuming = prepare_resume(previous, job_paths, eval_args)
            job: dict[str, Any] = {
                "job_id": job_id,
                "state": "running",
                "request": req.to_dict(),
                "inputs": inputs,
                "resuming": resuming,
                "eval_args": eval_args,
                "paths": job_paths,
                "created_at": now_iso,
                "started_at": now_iso,
                "started_mono": time.monotonic(),
                "finished_at": None,
                "stages": _new_stages(),
                "current_stage": "preflight",
                "cache_hits": 0,
                "logs": deque(maxlen=400),
                "error": None,
                "handoff": None,
                "report_id": None,
                "artifacts": {},
                "montage_ids": [],
                "saw_sidecar": False,
            }
            job["stages"]["preflight"]["state"] = "running"
            self._jobs[job_id] = job
            if resume_from is not None:
                previous["resumed_by"] = job_id
            save_recovery(job)

        watcher = self._create_watcher(job_id, job_paths)
        runner = SubprocessRunner(
            eval_args,
            progress_file=job_paths["progress_file"],
            on_line=lambda line: self._handle_log_line(job_id, line),
            on_exit=lambda rc, output: self._handle_exit(job_id, rc, output),
        )
        with self._lock:
            self._watchers[job_id] = watcher
            self._runners[job_id] = runner
        self._publish(job_id, {"kind": "state", "state": "running", "stage": "preflight", "message": "Started evaluation"})
        with self._lock:
            cancelled_before_start = self._jobs[job_id]["state"] == "cancelled"
        if cancelled_before_start:
            watcher.stop()
            return {"job_id": job_id, "state": "cancelled"}
        try:
            watcher.start()
            runner.start()
        except (OSError, RuntimeError, ValueError) as exc:
            watcher.stop()
            detail = f"Failed to start evaluation subprocess: {exc}"
            self._mark_failed(job_id, detail, code="JOB_START_FAILED")
            if resume_from is not None:
                with self._lock:
                    previous.pop("resumed_by", None)
                    previous["paths"]["claim"].unlink(missing_ok=True)
            raise GuiError(500, "JOB_START_FAILED", detail) from exc
        with self._lock:
            cancelled_during_start = self._jobs[job_id]["state"] == "cancelled"
            if job["state"] == "running":
                job["worker_pid"] = runner.pid
                save_recovery(job)
        if cancelled_during_start:
            watcher.stop()
            return {"job_id": job_id, "state": "cancelled"}
        return {"job_id": job_id, "state": "running"}

    def get_job(self, job_id: str) -> dict[str, Any]:
        """Return a JSON-safe snapshot of a job."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise GuiError(404, "JOB_NOT_FOUND", f"Job not found: {job_id}")
            return _snapshot(job)

    def list_jobs(self) -> list[dict[str, Any]]:
        """Return snapshots for all jobs ordered newest first."""
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j["created_at"], reverse=True)
            return [_snapshot(j) for j in ordered]

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Cancel a running subprocess or mark an awaiting_host job cancelled."""
        with self._lock:
            watcher = self._watchers.get(job_id)
        if watcher is not None:
            watcher.flush_progress()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise GuiError(404, "JOB_NOT_FOUND", f"Job not found: {job_id}")
            if job["state"] not in _ACTIVE_STATES:
                return _snapshot(job)
            runner = self._runners.get(job_id)
            watcher = self._watchers.get(job_id)
            job["state"] = "cancelled"
            job["finished_at"] = _utc_now()
            cancelled_stages: list[str] = []
            for sid, entry in job["stages"].items():
                if entry["state"] == "running":
                    entry["state"] = "cancelled"
                    entry["message"] = "Cancelled by user"
                    cancelled_stages.append(sid)
            snap = _snapshot(job)
            save_recovery(job)
        if runner is not None:
            runner.cancel()
        if watcher is not None:
            watcher.stop()
        for sid in cancelled_stages:
            self._publish(job_id, {"kind": "stage", "stage": sid, "state": "cancelled", "message": "Cancelled by user"})
        self._publish(job_id, {"kind": "state", "state": "cancelled", "message": "Cancelled by user", "snapshot": snap})
        return snap

    def get_handoff(self, job_id: str) -> dict[str, Any]:
        """Return the host-subagent handoff specification for a job."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise GuiError(404, "JOB_NOT_FOUND", f"Job not found: {job_id}")
            handoff = job["handoff"]
        if handoff is None:
            raise GuiError(404, "NO_HANDOFF", f"Job {job_id} has no host-subagent handoff payload.")
        return dict(handoff)

    def attach_watch(self, job_id: str) -> dict[str, Any]:
        """Idempotently ensure the job's disk/progress watcher thread is running."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise GuiError(404, "JOB_NOT_FOUND", f"Job not found: {job_id}")
            paths = job["paths"]
            watcher = self._watchers.get(job_id)
        if watcher is None:
            watcher = self._create_watcher(job_id, paths)
            with self._lock:
                self._watchers[job_id] = watcher
        watcher.start()
        return {"job_id": job_id, "watching": watcher.is_running()}

    def shutdown(self) -> None:
        """Stop all active runners and watcher threads cleanly."""
        with self._lock:
            runners = list(self._runners.values())
            watchers = list(self._watchers.values())
        for runner in runners:
            runner.cancel(timeout_s=2.0)
        for watcher in watchers:
            watcher.stop()

    def _can_watcher_finalize(self, job_id: str) -> bool:
        # Local subprocess runs finalize in _handle_exit so report.pdf and exit code are authoritative.
        with self._lock:
            job = self._jobs.get(job_id)
            return job is not None and job["state"] == "awaiting_host"

    def _create_watcher(self, job_id: str, job_paths: dict[str, Path]) -> JobWatcher:
        return JobWatcher(
            job_paths,
            on_event=lambda ev: self._handle_progress_event(job_id, ev),
            on_cache_count=lambda count: self._handle_cache_count(job_id, count),
            on_report_ready=lambda path: self._finalize_from_report(job_id, path),
            can_finalize_report=lambda: self._can_watcher_finalize(job_id),
        )

    def _handle_progress_event(self, job_id: str, ev: dict[str, Any]) -> None:
        stage_id = str(ev.get("stage") or "")
        state = str(ev.get("state") or "")
        source = str(ev.get("source") or "sidecar")
        if ev.get("message"):
            ev = {**ev, "message": redact_diagnostic(str(ev["message"]))}
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["state"] not in _ACTIVE_STATES:
                return
            if source == "sidecar":
                job["saw_sidecar"] = True
            if stage_id in job["stages"] and state in {"pending", "running", "completed", "skipped", "failed", "cancelled"}:
                # Other workers may still be retrying when a Stage C call has failed.
                current = job["current_stage"]
                # Stage 2 emits a nested copy of the blind pipeline. Its inner events
                # must not overwrite the completed Stage 1 rows or resume selector.
                if (job["stages"]["stage_2"]["state"] == "running"
                        and stage_id not in {"stage_2", "pdf_render"}):
                    stage_id, state = "stage_2", "running"
                    ev = {**ev, "stage": stage_id, "state": state}
                if (current in {"stage_c1", "stage_c2", "stage_c3"}
                        and job["stages"][current]["state"] == "failed" and stage_id.startswith("stage_c")):
                    return
                entry = job["stages"][stage_id]
                entry["state"] = state
                if ev.get("completed") is not None:
                    entry["completed"] = int(ev["completed"])
                if ev.get("total") is not None:
                    entry["total"] = int(ev["total"])
                if ev.get("unit"):
                    entry["unit"] = str(ev["unit"])
                if ev.get("message"):
                    entry["message"] = str(ev["message"])
                if state in {"running", "failed"}:
                    job["current_stage"] = stage_id
                if job["current_stage"] != current:
                    save_recovery(job)
            pct = _compute_progress_pct(job["stages"])
            cache_hits = int(job["cache_hits"])
        self._publish(job_id, {**ev, "progress_pct": pct, "cache_hits": cache_hits})

    def _handle_cache_count(self, job_id: str, count: int) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["cache_hits"] = count
            pct = _compute_progress_pct(job["stages"])
        self._publish(job_id, {"kind": "stage", "cache_hits": count, "progress_pct": pct})

    def _handle_log_line(self, job_id: str, line: str) -> None:
        line = redact_diagnostic(line)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["logs"].append(line)
            use_fallback = not job["saw_sidecar"]
        self._publish(job_id, {"kind": "log", "message": line, "source": "stdout"})
        if use_fallback:
            parsed = parse_fallback_line(line)
            if parsed is not None:
                stage_id, state = parsed
                self._handle_progress_event(job_id, {
                    "kind": "stage",
                    "stage": stage_id,
                    "state": state,
                    "message": line[:180],
                    "source": "fallback",
                })

    def _handle_exit(self, job_id: str, rc: int, output_text: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["state"] == "cancelled":
                return
            paths = job["paths"]
            eval_args = list(job["eval_args"])
            watcher = self._watchers.get(job_id)

        if rc == 0:
            if watcher is not None:
                watcher.stop()
                watcher.flush_progress()
            if paths["report_json"].is_file():
                self._finalize_from_report(job_id, paths["report_json"])
            else:
                self._mark_failed(job_id, "CLI exited 0 but report.json was not written.")
            return

        if rc == EXIT_SUBAGENT_PENDING:
            tasks_path = extract_tasks_path(output_text)
            handoff = build_handoff_spec(
                job_id=job_id,
                eval_args=eval_args,
                job_paths=paths,
                tasks_path=tasks_path,
            )
            write_handoff_json(paths["handoff_file"], handoff)
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None and job["state"] != "cancelled":
                    job["state"] = "awaiting_host"
                    job["handoff"] = handoff
            self._publish(job_id, {
                "kind": "state",
                "state": "awaiting_host",
                "message": "Paused for host-subagent workflow execution (exit 3).",
            })
            return

        if watcher is not None:
            watcher.stop()
            watcher.flush_progress()
        err_code = "PROTOCOL_BLOCKED" if rc == 2 else "EVAL_FAILED"
        tail = "\n".join(output_text.splitlines()[-20:]).strip()
        self._mark_failed(job_id, tail or f"p-accept exited with code {rc}", code=err_code)

    def _finalize_from_report(self, job_id: str, report_json: Path) -> None:
        try:
            json_rec = self._files.register_path(report_json, role="report_json")
            loaded = self._reports.load_report(json_rec["id"])
        except GuiError as exc:
            self._mark_failed(job_id, f"Failed to load finished report: {exc.message}")
            return
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["state"] not in _ACTIVE_STATES:
                return
            comparison = loaded["payload"].get("oral_comparison") or {}
            partial = isinstance(comparison, dict) and comparison.get("status") == "failed"
            job["state"] = "partial" if partial else "succeeded"
            if partial:
                detail = redact_diagnostic(str(comparison.get("error_message") or comparison.get("error_type") or "Stage 2 failed"))
                job["current_stage"] = "stage_2"
                job["error"] = {"code": "STAGE_2_FAILED", "message": detail}
                job["stages"]["stage_2"].update(state="failed", message=detail)
            job["finished_at"] = _utc_now()
            job["report_id"] = loaded["report_id"]
            job["artifacts"] = dict(loaded["artifacts"])
            for entry in job["stages"].values():
                if entry["state"] in {"pending", "running"}:
                    entry["state"] = "completed"
            save_recovery(job)
            snap = _snapshot(job)
            watcher = self._watchers.get(job_id)
        if watcher is not None:
            watcher.stop()
        self._publish(job_id, {
            "kind": "artifact",
            "state": snap["state"],
            "can_resume": snap["can_resume"],
            "resume_stage": snap["resume_stage"],
            "error": snap["error"],
            "report_id": loaded["report_id"],
            "artifacts": loaded["artifacts"],
            "message": snap["error"]["message"] if partial else "Evaluation complete.",
        })

    def _mark_failed(self, job_id: str, message: str, *, code: str = "EVAL_FAILED") -> None:
        message = redact_diagnostic(message)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["state"] not in _ACTIVE_STATES:
                return
            job["state"] = "failed"
            job["finished_at"] = _utc_now()
            job["error"] = {"code": code, "message": message}
            cur = job["current_stage"]
            if cur in job["stages"] and job["stages"][cur]["state"] == "running":
                job["stages"][cur].update(state="failed", message=message)
            save_recovery(job)
            target = resume_stage(job)
        self._publish(job_id, {"kind": "state", "state": "failed", "message": message,
                               "can_resume": target is not None, "resume_stage": target})

    def _publish(self, job_id: str, event: dict[str, Any]) -> None:
        self._broker.publish(job_id, event)


def _make_job_paths(job_dir: Path) -> dict[str, Path]:
    paths = _job_paths(job_dir)
    job_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    paths["subagent_dir"].mkdir(mode=0o700, exist_ok=True)
    return paths


def _job_paths(job_dir: Path) -> dict[str, Path]:
    return {
        "job_dir": job_dir,
        "subagent_dir": job_dir / ".p_accept_subagent",
        "progress_file": job_dir / "progress.jsonl",
        "cache_file": job_dir / "eval_cache.jsonl",
        "manifest": job_dir / "eval_resume.json",
        "recovery": job_dir / "gui_resume.json",
        "claim": job_dir / "gui_resumed",
        "stage1_report": job_dir / "stage1_report.json",
        "report_pdf": job_dir / "report.pdf",
        "report_md": job_dir / "report.md",
        "report_json": job_dir / "report.json",
        "handoff_file": job_dir / "handoff.json",
    }


def _new_stages() -> dict[str, dict[str, Any]]:
    return {
        sid: {"id": sid, "state": "pending", "completed": None, "total": None, "unit": None, "message": ""}
        for sid in STAGE_IDS
    }


def _compute_progress_pct(stages: dict[str, dict[str, Any]]) -> float:
    done = sum(1 for entry in stages.values() if entry["state"] in {"completed", "skipped"})
    return round(100.0 * done / max(len(stages), 1), 1)


def _snapshot(job: dict[str, Any]) -> dict[str, Any]:
    stages = [dict(job["stages"][sid]) for sid in STAGE_IDS]
    pct = _compute_progress_pct(job["stages"])
    elapsed = time.monotonic() - float(job["started_mono"])
    if job["finished_at"]:
        elapsed = (datetime.fromisoformat(job["finished_at"]) - datetime.fromisoformat(job["started_at"])).total_seconds()
    target = resume_stage(job)
    return {
        "job_id": job["job_id"],
        "state": job["state"],
        "request": dict(job["request"]),
        "created_at": job["created_at"],
        "started_at": job["started_at"],
        "finished_at": job["finished_at"],
        "elapsed_s": round(max(0.0, elapsed), 2),
        "stages": stages,
        "current_stage": job["current_stage"],
        "can_resume": target is not None,
        "resume_stage": target,
        "progress_pct": pct,
        "cache_hits": int(job["cache_hits"]),
        "logs_tail": list(job["logs"])[-80:],
        "error": dict(job["error"]) if job["error"] else None,
        "handoff": dict(job["handoff"]) if job["handoff"] else None,
        "report_id": job["report_id"],
        "artifacts": dict(job["artifacts"]),
        "montage_ids": list(job["montage_ids"]),
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
