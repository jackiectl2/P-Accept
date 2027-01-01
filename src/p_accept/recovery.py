"""Review-specific recovery metadata alongside the content-addressed model cache."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from p_accept.blind import RawPaper, blind_pdf_file
from p_accept.oral import audit_oral_cohort, eligible
from p_accept.presets import read_peer_provenance
from p_accept.protocol import PoolAuditResult, audit_reference_pool


class RecoveryError(ValueError):
    """Resume would mix different reviews or use invalid inputs."""


class PeerFailure(RuntimeError):
    """A specific reference exhausted extraction attempts, before any ranking."""

    def __init__(self, paper_id: str, reason: str):
        self.paper_id = paper_id
        self.reason = reason
        super().__init__(f"Reference extraction failed ({reason})")


def failure_reason(exc: BaseException) -> str | None:
    """Only retry paper-specific failures. Auth, quota, and process errors must propagate."""
    if isinstance(exc, (subprocess.TimeoutExpired, TimeoutError)):
        return "timeout"
    if isinstance(exc, ValueError) and str(exc).startswith("Rubric v41_stage_a failed schema validation"):
        return "invalid_dossier"
    if isinstance(exc, RuntimeError) and isinstance(exc.__cause__, (subprocess.TimeoutExpired, TimeoutError)):
        return "timeout"
    return None


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, ValueError) as exc:
        raise RecoveryError(f"Cannot read saved review: {path.name}") from exc
    raise RecoveryError("Invalid review metadata")


class ReviewRecovery:
    """Keep the exact peer order across retries, including replacements."""

    def __init__(self, args: Any, candidate: Path):
        self.manifest: Path | None = None
        self.snapshot: Path | None = None
        self.data: dict[str, Any] = {"version": 1, "peer_replacements": []}
        self.saved_report: dict | None = None
        stage2 = getattr(args, "resume_stage_2", None)
        stage_a = getattr(args, "resume_stage_a", False)
        resume = stage2 or stage_a or getattr(args, "resume_stage_c", False)
        checkpoint = getattr(args, "checkpoint", None)
        if not checkpoint or getattr(args, "no_cache", False):
            if resume:
                raise RecoveryError("Resume requires caching and the original --checkpoint.")
            return
        path = Path(checkpoint)
        if path.name == "eval_cache.jsonl":
            self.manifest = path.with_name("eval_resume.json")
            self.snapshot = path.with_name("stage1_report.json")
        else:
            self.manifest = path.with_name(path.name + ".resume.json")
            self.snapshot = path.with_name(path.name + ".stage1.json")
        targets = (path, self.manifest, self.snapshot)
        if any(x.resolve() == candidate.resolve() or (x.is_file() and x.samefile(candidate)) for x in targets):
            raise RecoveryError("Checkpoint paths must not overwrite the manuscript.")
        if len({x.resolve() for x in targets}) != len(targets):
            raise RecoveryError("Checkpoint and recovery files must have distinct paths.")
        if resume and self.manifest.is_file():
            self.data = _read(self.manifest)
            if (self.data.get("version") != 1 or not isinstance(self.data.get("stage_1"), list)
                    or not isinstance(self.data.get("identity"), dict)
                    or not isinstance(self.data.get("peer_replacements"), list)):
                raise RecoveryError("Invalid resume manifest.")
        if resume and not path.is_file() and not (stage_a and self.data.get("stage_1")):
            raise RecoveryError("Missing original checkpoint file.")
        if stage_a and not self.data.get("stage_1"):
            raise RecoveryError("Stage A resume requires the original reference manifest.")
        candidate_hash = _digest(candidate)
        if stage2:
            report = self.saved_report = _read(Path(stage2))
            if getattr(args, "no_oral", False):
                raise RecoveryError("Cannot resume Stage 2 with --no-oral.")
            if (report.get("oral_comparison") or {}).get("status") not in (None, "failed", "pending"):
                raise RecoveryError("This report does not have an unfinished Stage 2.")
            if not eligible(report.get("calibration", {}).get("positioning", {})):
                raise RecoveryError("Stage 1 did not qualify for Stage 2.")
            if (report.get("venue"), report.get("year"), report.get("ref_venue", report.get("venue")),
                    report.get("token_mode")) != (args.venue, args.year, args.ref_venue, args.token_mode):
                raise RecoveryError("Stage 1 venue, year or token mode differs.")
            if report.get("ranking", {}).get("candidate_key") != f"CAND_{candidate.stem}":
                raise RecoveryError("Stage 1 manuscript does not match.")
            if report.get("resume_sha256", candidate_hash) != candidate_hash:
                raise RecoveryError("Stage 1 manuscript content changed.")
            if not report.get("reference_pool") or not report.get("dossier"):
                raise RecoveryError("A complete Stage 1 report is required.")
            if "stage_1" in self.data:
                actual = [(p.get("paper_id"), p.get("sha256", "")[:12]) for p in self.data["stage_1"]]
                expected = [(p.get("paper_id"), p.get("sha256_short")) for p in report["reference_pool"]]
                if actual != expected:
                    raise RecoveryError("Stage 1 reference fingerprints do not match the report.")
            if "stage_1" not in self.data:  # Reports created before recovery metadata existed.
                self.data["stage_1"] = report["reference_pool"]
                self.data["peer_replacements"] = list(report.get("peer_replacements", []))
        identity = {
            "candidate_sha256": candidate_hash,
            **{name: getattr(args, name, None) for name in (
                "venue", "year", "ref_venue", "ref_year", "token_mode", "model", "ensemble_model",
                "codex_reasoning_effort", "ref_selection", "k", "permutations", "seed", "oral_k",
                "oral_awards", "no_vision", "no_pairwise", "no_swap_pairwise", "max_chars",
                "pairwise_alpha", "accept_rate", "recency_offset", "no_noise_scaling",
                "main_page_limit", "ref_topic", "no_oral",
            )},
        }
        if self.data.get("identity", identity) != identity:
            raise RecoveryError("Resume requires the original manuscript and evaluation settings.")
        self.data["identity"] = identity

    @property
    def replacements(self) -> list[dict]:
        return self.data["peer_replacements"]

    def bind_models(self, models: list[str]) -> None:
        if self.data.get("models", models) != models:
            raise RecoveryError("The resolved evaluator changed since the original run.")
        if self.saved_report:
            specs = self.saved_report.get("sanity_check", {}).get("model_classification", [])
            if specs and [m["spec"] for m in specs] != models:
                raise RecoveryError("Model does not match the Stage 1 report.")
        self.data["models"] = models

    def save_stage1(self, payload: dict) -> None:
        if self.snapshot:
            payload["resume_sha256"] = self.data["identity"]["candidate_sha256"]
            _save(self.snapshot, payload)

    def pin(self, stage: str, peers: list[RawPaper]) -> None:
        if not self.manifest:
            return
        self.data[stage] = [
            {"file": Path(p.source_path).name, "sha256": _digest(Path(p.source_path)),
             "paper_id": p.paper_id, "label": p.label, "title": p.title,
             "metadata": {k: p.metadata[k] for k in ("award_name", "ref_year", "tier", "source_venue",
                                                    "tier_unverified") if k in p.metadata}}
            for p in peers
        ]
        _save(self.manifest, self.data)

    def restore(self, stage: str, directory: Path, candidate: RawPaper, *, venue: str, k: int,
                selection: str = "topic_matched", min_pages: int = 4) -> PoolAuditResult | None:
        records = self.data.get(stage)
        if records is None:
            return None
        if (not isinstance(records, list) or len(records) != k
                or not all(isinstance(row, dict) and row.get("paper_id") for row in records)):
            raise RecoveryError("The saved peer pool does not match this review.")
        if stage == "stage_2":
            first = self.data["stage_1"]
            ids = {row["paper_id"] for row in first}
            hashes = {row.get("sha256", "")[:12] or row.get("sha256_short") for row in first}
            if any(row["paper_id"] in ids or row.get("sha256", "")[:12] in hashes for row in records):
                raise RecoveryError("Stage 2 must not reuse Stage 1 papers.")
        refs = []
        for row in records:
            name = row.get("file") or Path(row.get("source_path", "")).name
            path = directory / name
            if (Path(name).name != name or path.suffix.lower() != ".pdf" or not path.is_file()
                    or path.resolve().parent != directory.resolve()):
                raise RecoveryError("A saved reference PDF is unavailable in the original pool.")
            digest = _digest(path)
            if row.get("sha256", row.get("sha256_short")) != (digest if "sha256" in row else digest[:12]):
                raise RecoveryError(f"Reference contents changed: {name}")
            peer = blind_pdf_file(path, paper_id=row["paper_id"], venue=venue,
                                  label=row.get("label") or "reference")
            if "file" in row:
                peer.title = row["title"]
                peer.metadata.update(row["metadata"])
            refs.append(peer)
        provenance = read_peer_provenance(directory)
        if stage == "stage_2":
            pool = audit_oral_cohort(candidate, refs, k=k, min_pages=min_pages, provenance=provenance)
        else:
            pool = audit_reference_pool(candidate, refs, required_k=k, min_pages=min_pages,
                                        ref_selection=selection, peer_provenance=provenance)
        if len(pool.valid_refs) != k or len({p.paper_id for p in refs}) != k:
            raise RecoveryError("Saved reference pool failed its integrity check.")
        # Award-only pools were audited when selected. Do not rerank them against new spares.
        return pool
