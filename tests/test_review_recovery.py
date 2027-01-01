"""Offline tests for pinned peer pools, bounded substitution and Stage 1 reuse."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from p_accept import cli, recovery
from p_accept.blind import RawPaper
from p_accept.evaluators import CheckpointStore
from p_accept.protocol import audit_reference_pool
from p_accept.recovery import PeerFailure, RecoveryError, ReviewRecovery


@pytest.fixture
def review(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("draft.md").write_text("Inference study\nshared algorithm model inference training")
    cand = cli._load_candidate(Path("draft.md"))
    cmd = ["evaluate", "--candidate", "draft.md", "--venue", "ACL", "--year", "2027",
           "--token-mode", "standard", "--model", "codex:gpt-6.3-astra",
           "--codex-reasoning-effort", "xhigh", "--checkpoint", "eval_cache.jsonl",
           "--no-pdf", "--out", "new.md"]
    args = cli._resolve_reference_args(cli.build_parser().parse_args(cmd))
    papers = {}

    def pool(top):
        directory = Path("refs_ACL_2025")
        if top:
            directory /= "oral"
        directory.mkdir(exist_ok=True)
        refs = []
        for i in range(10):
            key = ("award" if top else "main") + str(i)
            path = directory / f"{key}.pdf"
            path.write_bytes(key.encode())
            paper = RawPaper(key, key, f"shared algorithm model inference training {key} {key} {key}",
                             source_path=str(path), label="award" if top else "reference")
            papers[path.name] = paper
            refs.append(paper)
        audit = audit_reference_pool(cand, refs, required_k=10)
        assert not audit.low_relevance and len(audit.valid_refs) == 10
        return audit

    monkeypatch.setattr(recovery, "blind_pdf_file", lambda path, **kw: papers[path.name])
    monkeypatch.setattr(cli, "fetch_venue_references", lambda **kw: pytest.fail("unexpected download"))
    return cmd, args, cand, pool(False), pool(True)


def test_stage_a_resume_preserves_order_and_rejects_modified_inputs(review, monkeypatch):
    cmd, args, cand, pool, _ = review
    state = ReviewRecovery(args, Path("draft.md"))
    state.pin("stage_1", pool.valid_refs)
    args.resume_stage_a = True
    restored = ReviewRecovery(args, Path("draft.md"))
    actual = restored.restore("stage_1", Path("refs_ACL_2025"), cand, venue="ACL", k=10)
    assert actual.valid_refs == pool.valid_refs
    monkeypatch.setattr(cli, "_load_stage1_pool", lambda *a, **k: pytest.fail("pool reselected"))
    def stop_after_restore(**kw):
        assert kw["refs"] == pool.valid_refs
        raise PeerFailure("main5", "timeout")
    monkeypatch.setattr(cli, "_run_blind_cohort_pipeline", stop_after_restore)
    monkeypatch.setattr(cli, "find_replacement", lambda *a, **k: None)
    assert cli.main([*cmd, "--resume-stage-a"]) == 1
    Path(pool.valid_refs[0].source_path).write_bytes(b"changed")
    with pytest.raises(RecoveryError, match="contents changed"):
        restored.restore("stage_1", Path("refs_ACL_2025"), cand, venue="ACL", k=10)
    Path("draft.md").write_text("new content")
    assert cli.main([*cmd, "--resume-stage-a"]) == 2


def test_stage_a_uses_only_missing_calls(review, monkeypatch, tmp_path):
    _, _, cand, pool, _ = review
    refs = pool.valid_refs[:3]
    cache = tmp_path / "eval_cache.jsonl"
    calls = []

    def extract(key, text, ev, *, checkpoint, **kwargs):
        if not checkpoint.get(key):
            calls.append(key)
            if key == "main1" and calls.count(key) == 1:
                raise subprocess.TimeoutExpired("codex", 1200)
            checkpoint.put(key, {"ok": True})
        return key

    monkeypatch.setattr(cli, "extract_dossier", extract)
    monkeypatch.setattr(cli, "run_comparative_ranking", lambda *a, **k: "rank")
    def run():
        return cli._run_single_model_stages(
            "codex:test", cand, "text", None, refs, ["t"] * 3, [None] * 3,
            prompt_ver="v4_1", permutations=3, seed=42, workers=2, ckpt=CheckpointStore(cache),
        )
    with pytest.raises(PeerFailure, match="timeout"):
        run()
    assert run()[2] == "rank"
    assert calls.count(cand.paper_id) == 1
    assert sorted(k for k in calls if k.startswith("main")) == ["main0", "main1", "main1", "main2"]


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("failure", ["candidate", "quota", "auth", "multiple"])
def test_only_one_isolated_peer_failure_can_trigger_a_spare(review, monkeypatch, failure, workers):
    _, _, cand, pool, _ = review

    def extract(key, *args, **kwargs):
        if failure == "candidate" and key == cand.paper_id:
            raise subprocess.TimeoutExpired("codex", 1200)
        if failure == "multiple" and key in {"main0", "main2"}:
            raise RuntimeError("codex failed") from subprocess.TimeoutExpired("codex", 1200)
        if failure in {"quota", "auth"} and key == "main0":
            raise RuntimeError(failure)
        return key

    monkeypatch.setattr(cli, "extract_dossier", extract)
    monkeypatch.setattr(cli, "run_comparative_ranking", lambda *a, **k: pytest.fail("unexpected ranking"))
    with pytest.raises((RuntimeError, subprocess.TimeoutExpired)) as caught:
        cli._run_single_model_stages(
            "codex:test", cand, "text", None, pool.valid_refs[:3], ["t"] * 3, [None] * 3,
            prompt_ver="v4_1", permutations=3, seed=42, workers=workers, ckpt=None,
        )
    assert not isinstance(caught.value, PeerFailure)
    if failure == "multiple":
        assert "Multiple reference" in str(caught.value)


def test_checkpoint_is_protected_and_restored_pools_are_disjoint(review):
    cmd, args, cand, first, second = review
    state = ReviewRecovery(args, Path("draft.md"))
    state.pin("stage_1", first.valid_refs)
    state.pin("stage_2", second.valid_refs)
    original = Path("eval_resume.json").read_bytes()
    assert cli.main([*cmd, "--resume-stage-a", "--out", "eval_resume.json"]) == 2
    assert Path("eval_resume.json").read_bytes() == original
    state.data["stage_2"][0] = state.data["stage_1"][0]
    with pytest.raises(RecoveryError, match="must not reuse"):
        state.restore("stage_2", Path("refs_ACL_2025/oral"), cand, venue="ACL", k=10)
    state.data["stage_1"][0]["file"] = "../other.pdf"
    with pytest.raises(RecoveryError, match="unavailable"):
        state.restore("stage_1", Path("refs_ACL_2025"), cand, venue="ACL", k=10)


@pytest.mark.parametrize("stage", ["stage_1", "stage_2"])
def test_one_replacement_reblinds_and_persists_audit(review, monkeypatch, stage):
    _, args, cand, first, second = review
    pool = first if stage == "stage_1" else second
    refs = pool.valid_refs
    failed = refs[0]
    base = Path(failed.source_path).parent
    spare_path = base / "spare.pdf"
    spare_path.write_bytes(b"spare")
    spare = RawPaper("spare", "spare", "shared model inference training spare spare spare spare",
                     label=failed.label, source_path=str(spare_path))
    state = ReviewRecovery(args, Path("draft.md"))
    seen = []

    def pipeline(**kw):
        seen.append(kw["refs"][0].paper_id)
        if len(seen) == 1:
            raise PeerFailure(failed.paper_id, "timeout")
        return "complete"

    monkeypatch.setattr(cli, "_run_blind_cohort_pipeline", pipeline)
    monkeypatch.setattr(cli, "find_replacement", lambda *a, **k: spare)
    result = cli._run_with_spare(
        recovery=state, pool=pool, directory=base, fetch=False, ref_venue="ACL",
        year=2025, stage=stage, args=args, excluded=[], refs=refs, cand=cand,
    )
    assert result == "complete" and seen == [failed.paper_id, "spare"]
    assert len(pool.valid_refs) == 10 and pool.peer_audits[0].paper_id == "spare"
    data = json.loads(Path("eval_resume.json").read_text())
    assert data[stage][0]["paper_id"] == "spare"
    assert data["peer_replacements"] == [{"stage": stage, "failed_paper_id": failed.paper_id,
                                          "replacement_paper_id": "spare", "reason": "timeout"}]


def test_legacy_stage2_resume_skips_first_round_and_continues_after_another_failure(review, monkeypatch):
    cmd, _, cand, first, second = review
    example = Path(__file__).resolve().parents[1] / "examples/example_report_ICLR2025_Oral.json"
    report = json.loads(example.read_text())
    report.update(venue="ACL", year=2027, ref_year=2025, ref_venue="ACL", token_mode="standard",
                  prompt_version="v4_1", reference_pool=[p.to_dict() for p in first.peer_audits],
                  oral_comparison={"status": "failed", "error_type": "RuntimeError"})
    report["ranking"]["candidate_key"] = cand.paper_id
    original = json.dumps(report)
    Path("prior.json").write_text(original)
    CheckpointStore("eval_cache.jsonl").put("previous", {"ok": True})
    monkeypatch.setattr(cli, "_score_stage_d", lambda *a, **k: pytest.fail("Stage 1 rescored"))
    monkeypatch.setattr(cli, "oral_references", lambda *a, **k: (second, "award"))

    def pipeline(**kw):
        assert kw["stage_prefix"] == "[Stage 2] "
        assert kw["ckpt"].get("previous")["ok"]
        assert Path("stage1_report.json").is_file()
        raise RuntimeError("provider temporarily unavailable")

    monkeypatch.setattr(cli, "_run_blind_cohort_pipeline", pipeline)
    assert cli.main([*cmd, "--resume-stage-2", "prior.json"]) == 0
    result = json.loads(Path("new.json").read_text())
    assert result["oral_comparison"]["status"] == "failed"
    assert result["calibration"]["p_accept"] == report["calibration"]["p_accept"]
    assert Path("prior.json").read_text() == original
    monkeypatch.setattr(cli, "oral_references", lambda *a, **k: pytest.fail("Stage 2 pool reselected"))

    def finish(**kw):
        assert kw["stage_prefix"] == "[Stage 2] "
        assert [p.paper_id for p in kw["refs"]] == [p.paper_id for p in second.valid_refs]
        rank = cli.ComparativeRankResult(**report["ranking"])
        rank.dim_percentiles["overall"] = 0.3
        return None, rank, [("codex:gpt-6.3-astra", None, rank)], None

    monkeypatch.setattr(cli, "_run_blind_cohort_pipeline", finish)
    assert cli.main([*cmd, "--resume-stage-2", "new.json", "--out", "finished.md"]) == 0
    result = json.loads(Path("finished.json").read_text())
    assert result["oral_comparison"]["status"] == "scored"
    assert result["calibration"]["p_accept"] == report["calibration"]["p_accept"]
    assert result["calibration"]["positioning"]["stage2_capped"]
    assert result["calibration"]["positioning"]["tier_key"] == "accept"
