"""Stage A replacement eligibility, local priority and cohort isolation."""

from pathlib import Path

import pymupdf
import pytest

from p_accept import replacement
from p_accept.blind import RawPaper
from p_accept.presets import read_peer_provenance, write_peer_provenance


DRAFT = RawPaper("draft", "Editing via quoted spans", "language models edit code with verified quotes")
FAILED = RawPaper("failed", "Repository tests", "language models assess code coverage", label="reference")
AWARD = RawPaper("award", "Grounded tools", "language models map code references", label="award")


def _pdf(root: Path, name: str, title: str, *, pages=7, tier="main", year=2025, venue="ACL") -> Path:
    path = root / f"{name}.pdf"
    with pymupdf.open() as doc:
        doc.set_metadata({"title": title})
        for i in range(pages):
            text = f"{title}. Experiment {i} in language models for {name} code tasks."
            doc.new_page().insert_text((60, 200), text)
        doc.save(path)
    if tier:
        info = read_peer_provenance(root)
        info[path.name] = dict(paper_id=name, title=title, tier=tier, year=year, venue=venue)
        write_peer_provenance(root, info)
    return path


def _find(root: Path, *, failed=FAILED, stage="stage_1", fetch=False, **kwargs):
    return replacement.find_replacement(
        DRAFT, [failed], failed, stage=stage, directory=root, venue="ACL", year=2025, fetch=fetch, **kwargs,
    )


def test_manual_spares_avoid_repeating_draft_retired_and_prior_peers(tmp_path, monkeypatch):
    monkeypatch.setattr(replacement, "search_preset_peers", lambda *a, **k: pytest.fail("local only"))
    prior = RawPaper("prior", "Source file adaptation", "language models learn templates")
    for i, paper in enumerate((DRAFT, FAILED, AWARD, prior)):
        _pdf(tmp_path, f"copy{i}", paper.title)
    _pdf(tmp_path, "short", "Incomplete abstract", pages=2)
    (tmp_path / "corrupt.pdf").write_bytes(b"invalid")
    assert _find(tmp_path, excluded=[prior, AWARD]) is None
    _pdf(tmp_path, "spare", "Patch planning", tier=None)
    found = _find(tmp_path, excluded=[prior, AWARD])
    assert found.paper_id == "spare" and found.label == "reference"
    with pytest.raises(ValueError, match="current reference"):
        _find(tmp_path, failed=DRAFT)


def test_stage2_keeps_award_tier_and_prefers_cached_same_venue(tmp_path, monkeypatch):
    monkeypatch.setattr(replacement, "search_preset_peers", lambda *a, **k: pytest.fail("local spare exists"))
    _pdf(tmp_path, "main", "Prompt templates")
    _pdf(tmp_path, "wrong", "Testing strategy", tier="award", venue="EMNLP")
    _pdf(tmp_path, "old", "Trial setup", tier="award", year=2023)
    _pdf(tmp_path, "oral", "Tool integrations", tier="oral")
    _pdf(tmp_path, "unmarked", "Model pruning", tier=None)
    assert _find(tmp_path, failed=AWARD) is None
    assert _find(tmp_path, failed=AWARD, stage="stage_2") is None
    _pdf(tmp_path, "prior", "Structured rewriting", tier="award", year=2024)
    assert _find(tmp_path, failed=AWARD) is None
    peer = _find(tmp_path, stage="stage_2", failed=AWARD, fetch=True)
    assert (peer.paper_id, peer.label, peer.metadata["ref_year"]) == ("prior", "award", 2024)
    _pdf(tmp_path, "recent", "Attention interventions", tier="award")
    peer = _find(tmp_path, stage="stage_2", failed=AWARD, fetch=True)
    assert peer.paper_id == "recent"


def test_provisional_slot_requires_a_matching_catalog_record(tmp_path, monkeypatch):
    preset = {"year": 2025, "venue": "ACL"}
    tier = "provisional_top"
    failed = RawPaper("original", "Augmented edits", "language models for programming", label=tier)
    monkeypatch.setattr(replacement, "provisional_preset", lambda *a: preset)
    monkeypatch.setattr(replacement, "load_preset_papers", lambda entry: [
        {"id": "proxy", "title": "Neural editing", "tier": tier}
    ])
    _pdf(tmp_path, "impostor", "Unverified submission", tier=tier)
    _pdf(tmp_path, "mismatch", "Neural editing", tier=tier)
    assert _find(tmp_path, failed=failed, stage="stage_2") is None
    _pdf(tmp_path, "proxy", "Neural editing", tier=tier)
    assert _find(tmp_path, failed=failed, stage="stage_2").paper_id == "proxy"


def test_manual_replacements_preserve_cross_venue_catalog(tmp_path, monkeypatch):
    _pdf(tmp_path, "other", "Outside the catalog")
    preset = {"year": 2025, "venue": "ACL"}
    valid = {"id": "listed", "title": "Neural editing", "tier": "main"}
    monkeypatch.setattr(replacement, "load_preset_papers", lambda entry: [valid])
    assert _find(tmp_path, comparison_preset=preset) is None
    _pdf(tmp_path, "listed", "Neural editing")
    assert _find(tmp_path, comparison_preset=preset).paper_id == "listed"


def test_automatic_fetch_filters_metadata_and_reaudits(tmp_path, monkeypatch):
    matches = [
        {"id": "draft", "title": DRAFT.title, "tier": "main"},
        {"id": "failed", "title": FAILED.title, "tier": "main"},
        {"id": "prior", "title": "Other reference", "tier": "main"},
        {"id": "award", "title": "Honors", "tier": "award"},
        {"id": "legit", "title": "Measuring latency", "tier": "main"},
    ]
    prior = RawPaper("prior", "Training standards", "language models learn ideas")

    def download(preset, records, **kwargs):
        assert records == [matches[-1]]
        return {"pdf_paths": [_pdf(tmp_path, "legit", "Measuring latency")]}

    preset = {"year": 2024, "venue": "ACL"}
    monkeypatch.setattr(replacement, "search_preset_peers", lambda *a, **k: (preset, matches))
    monkeypatch.setattr(replacement, "download_preset_peers", download)
    assert _find(tmp_path, fetch=True, excluded=[prior]) is None
    preset["year"] = 2025
    assert _find(tmp_path, fetch=True, excluded=[prior]).paper_id == "legit"


def test_off_topic_spare_fails_the_pool_audit(tmp_path):
    _pdf(tmp_path, "spare", "Measuring latency")
    candidate = RawPaper("draft", "Crops", "soil weather irrigation")
    assert replacement.find_replacement(
        candidate, [FAILED], FAILED, stage="stage_1", directory=tmp_path, venue="ACL", year=2025, fetch=False,
    ) is None
