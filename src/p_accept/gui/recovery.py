"""Local recovery metadata for GUI jobs. No process starts during discovery."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

from p_accept.gui.contracts import EvaluationRequest, GuiError
from p_accept.gui.files import FileRegistry

_LOG = logging.getLogger(__name__)
_ROLES = {"candidate_id": "candidate", "refs_id": "refs_dir", "oral_refs_id": "oral_refs_dir"}
_CREDENTIAL = re.compile(
    r"""(\bBearer\s+|(?:[\w-]*api[_-]?key|[\w-]*token|authorization)["']?\s*(?:[:=]|,|\s)\s*["']?"""
    r"""(?:Bearer\s+)?)[^\s"&,']+""", re.I
)


def redact_diagnostic(message: str) -> str:
    """Mask credentials in CLI errors before they reach logs, SSE and recovery files."""
    message = re.sub(r"\b(?:sk-|ghp_|github_pat_)[\w-]{8,}", "[redacted]", message)
    return _CREDENTIAL.sub(r"\1[redacted]", message)


def input_paths(req: EvaluationRequest, files: FileRegistry) -> dict[str, str]:
    return {
        key: str(files.get_record(file_id)["path"])
        for key in _ROLES if (file_id := getattr(req, key))
    }


def _present(path: Path) -> bool:
    return path.is_file() and not path.is_symlink() and path.stat().st_size > 0


def stage1_report(paths: dict[str, Path]) -> Path:
    return paths["report_json"] if _present(paths["report_json"]) else paths["stage1_report"]


def resume_stage(job: dict[str, Any]) -> str | None:
    if (job["state"] not in {"failed", "cancelled", "partial"} or job.get("resumed_by")
            or (job.get("error") or {}).get("code") == "JOB_START_FAILED"
            or not job["request"].get("use_cache")):
        return None
    paths = job["paths"]
    directory = paths["job_dir"]
    if directory.is_symlink() or directory.parent.is_symlink() or paths["claim"].exists():
        return None
    cache, manifest = paths["cache_file"], paths["manifest"]
    if cache.is_symlink() or manifest.is_symlink():
        return None
    stage = job["current_stage"]
    if stage in {"preflight", "peers", "blinding"} and job.get("resuming"):
        stage = job["resuming"]
    if job["state"] == "partial" or stage == "stage_2":
        if _present(stage1_report(paths)):
            return "stage_2"
    if stage == "stage_a" and _present(manifest):
        return "stage_a"
    if stage in {"stage_c", "stage_c1", "stage_c2", "stage_c3"} and _present(cache):
        return "stage_c"
    return None


def prepare_resume(previous: dict[str, Any], paths: dict[str, Path], args: list[str]) -> str:
    """Fork the checkpoint, preserving original inputs and preventing duplicate submissions."""
    prior = previous["paths"]
    stage = resume_stage(previous)
    if not stage:
        raise GuiError(409, "NOT_RESUMABLE", "Original job is no longer resumable.")
    try:
        prior["claim"].touch(mode=0o600, exist_ok=False)
    except FileExistsError as exc:
        raise GuiError(409, "NOT_RESUMABLE", "Job already resumed.") from exc
    try:
        for key in ("cache_file", "manifest"):
            if _present(prior[key]):
                shutil.copyfile(prior[key], paths[key])
        paths["cache_file"].touch(mode=0o600, exist_ok=True)
        if stage == "stage_2":
            report = stage1_report(prior)
            shutil.copyfile(report, paths["stage1_report"])
            args.extend(["--resume-stage-2", str(report)])
        else:
            args.append("--resume-stage-a" if stage == "stage_a" else "--resume-stage-c")
    except OSError as exc:
        prior["claim"].unlink(missing_ok=True)
        raise GuiError(500, "CHECKPOINT_COPY_FAILED", "Could not prepare a checkpoint copy.") from exc
    return stage


def save_recovery(job: dict[str, Any]) -> None:
    """Keep a private, atomic snapshot alongside the CLI checkpoint, without credentials or argv."""
    if "inputs" not in job:
        return
    path = job["paths"]["recovery"]
    data = {key: job.get(key) for key in (
        "state", "request", "inputs", "created_at", "started_at", "finished_at",
        "current_stage", "error", "resumed_by", "resuming", "worker_pid",
    )}
    data.update(version=1, server_pid=os.getpid(), stages=list(job["stages"].values()))
    data["logs_tail"] = [line for line in job["logs"] if line.startswith("[Stage 2]")][-6:]
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as fh:
            tmp = Path(fh.name)
            json.dump(data, fh, ensure_ascii=False)
        os.replace(tmp, path)
    except OSError as exc:
        _LOG.warning("Could not persist GUI recovery for %s: %s", job["job_id"], exc)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 1:
        return False
    if os.name != "posix":
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_recovery(directory: Path, files: FileRegistry) -> dict[str, Any] | None:
    """Revalidate all input paths against this server's roots, issuing fresh opaque file IDs."""
    path = directory / "gui_resume.json"
    if (not re.fullmatch(r"job_[0-9a-f]{12}", directory.name) or directory.is_symlink()
            or not _present(path) or path.stat().st_size > 2 * 1024 * 1024):
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("version") != 1 or data.get("resumed_by")
            or (directory / "gui_resumed").exists()):
        return None
    if data["state"] == "running":
        if _alive(data.get("server_pid")) or _alive(data.get("worker_pid")):
            return None
        data.update(state="failed", error={"code": "INTERRUPTED", "message": "Evaluation interrupted."})
    if data["state"] not in {"partial", "failed", "cancelled"}:
        return None
    if data.get("error") is not None and not isinstance(data["error"], dict):
        return None
    if not isinstance(data.get("created_at"), str):
        return None
    req = EvaluationRequest.from_dict(data["request"])
    fields = req.to_dict()
    for key, role in _ROLES.items():
        if fields[key]:
            fields[key] = files.register_path(data["inputs"][key], role=role)["id"]
    data["request"] = fields
    return data
