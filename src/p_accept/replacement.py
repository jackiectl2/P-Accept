"""Select one audited spare when a reference's Stage A retries are exhausted."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from p_accept.blind import RawPaper
from p_accept.oral import (
    MAIN_TIERS,
    PROVISIONAL_TIERS,
    TOP_TIER_FALLBACK,
    PeerLoader,
    _compact,
    _topic,
    audit_oral_cohort,
)
from p_accept.presets import (
    download_preset_peers,
    load_preset_papers,
    min_pages_for_venue,
    normalize_venue_name,
    peer_source_priority,
    provisional_preset,
    read_peer_provenance,
    search_preset_peers,
)
from p_accept.protocol import MIN_PEER_PAGES, audit_reference_pool


def find_replacement(
    candidate: RawPaper,
    refs: list[RawPaper],
    failed: RawPaper,
    *,
    stage: str,
    directory: Path,
    venue: str,
    year: int,
    fetch: bool,
    excluded: Sequence[RawPaper] = (),
    ref_selection: str = "topic_matched",
    comparison_preset: dict | None = None,
) -> RawPaper | None:
    """Return an eligible replacement without mutating the caller's cohort.

    Pass earlier failures and, for Stage 2, every Stage 1 peer in ``excluded``.
    Manual folders are never augmented over the network.
    """
    if stage not in {"stage_1", "stage_2"}:
        raise ValueError(f"Unknown review stage {stage!r}")
    if failed.paper_id == candidate.paper_id or sum(p.paper_id == failed.paper_id for p in refs) != 1:
        raise ValueError("Only a current reference paper can be replaced")

    top = stage == "stage_2"
    directory = Path(directory)
    provenance = read_peer_provenance(directory)
    old = provenance.get(Path(failed.source_path).name, {})
    tier = str(failed.metadata.get("tier") or old.get("tier") or failed.label or "").strip().lower()
    if not top and tier in {"reference", "regular"}:
        tier = ""
    if (top or tier) and tier not in TOP_TIER_FALLBACK | MAIN_TIERS | PROVISIONAL_TIERS:
        return None
    allowed = frozenset({tier}) if tier else MAIN_TIERS | {""}
    venue = normalize_venue_name(str(failed.metadata.get("source_venue") or venue))
    years = {year, year - 1} if top and tier == "award" else {year}
    pinned = provisional_preset(venue, year) if top else comparison_preset
    if pinned and (pinned["year"] != year or pinned["venue"] != venue):
        return None
    if top and bool(pinned) != (tier in PROVISIONAL_TIERS):
        return None
    catalog = {_compact(p["title"]): p for p in load_preset_papers(pinned)} if pinned else {}

    min_pages = min_pages_for_venue(venue) if fetch else (5 if top else MIN_PEER_PAGES)
    blocked = [candidate, *refs, *excluded]
    loader = PeerLoader(blocked, venue, fetch=fetch, min_pages=min_pages)
    used_paths = {Path(p.source_path).resolve() for p in blocked if p.source_path}

    def try_spare(path: Path) -> RawPaper | None:
        if path.is_symlink() or not path.is_file() or path.resolve() in used_paths:
            return None
        meta = provenance.get(path.name, {})
        if fetch and not (meta.get("venue") and meta.get("year")):
            return None
        if not meta.get("tier") and not pinned and (top or tier in TOP_TIER_FALLBACK | PROVISIONAL_TIERS):
            return None
        if meta.get("year") and str(meta["year"]) not in {str(y) for y in years}:
            return None
        # A manual PDF without a sidecar can still match the pinned catalog by title.
        records = {path.name: meta} if meta else {}
        # A failed trial must not shadow a different valid copy later in the directory.
        papers = loader.load_paths([path], records, allowed, allowed_years=years, register=False)
        if not papers:
            return None
        spare = papers[0]
        actual = str(meta.get("tier") or "").lower()
        if pinned:
            match = catalog.get(_compact(spare.title))
            if not match or match["tier"] not in allowed:
                return None
            if meta.get("paper_id") and meta["paper_id"] not in (match.get("id"), match.get("openreview_id")):
                return None
            actual = match["tier"]
            spare.metadata.pop("tier_unverified", None)
        if actual:
            spare.metadata["tier"] = actual
        if top:
            spare.label = actual
        else:
            # Match iter_local_pdfs identifiers so checkpoints survive a new scan.
            spare.paper_id, spare.label = path.stem, "reference"
            spare.metadata.pop("tier_unverified", None)

        # Also catch near-duplicate re-encodings of retired or Stage 1 papers.
        disjoint = audit_reference_pool(candidate, [*excluded, failed, spare], required_k=1)
        if not any(p is spare for p in disjoint.valid_refs):
            return None
        trial = [spare if p.paper_id == failed.paper_id else p for p in refs]
        if top:
            result = audit_oral_cohort(
                candidate, trial, k=len(trial), min_pages=min_pages, provenance=provenance,
            )
        else:
            result = audit_reference_pool(
                candidate, trial, required_k=len(trial), ref_selection=ref_selection,
                min_pages=min_pages, peer_provenance=provenance,
            )
        return spare if len(result.valid_refs) == len(trial) and not result.low_relevance else None

    def priority(path: Path) -> tuple:
        meta = provenance.get(path.name, {})
        similarity = meta.get("similarity")
        return (
            str(meta.get("year", year)) != str(year),
            peer_source_priority(str(meta.get("provenance"))),
            -similarity if isinstance(similarity, (int, float)) else 0,
            path.name,
        )

    for path in sorted(directory.glob("*.pdf"), key=priority):
        spare = try_spare(path)
        if spare:
            return spare
    if not fetch:
        return None

    # Only the public catalog records go to the downloader. TF-IDF runs locally.
    preset, matches = search_preset_peers(
        _topic(candidate), venue, ref_year=year, candidate_title=candidate.title,
        top_k=max(40, len(blocked) + 10), balanced_tiers=False, allowed_tiers=allowed,
    )
    if not preset or preset["year"] != year or preset["venue"] != venue:
        return None
    matches = [m for m in matches if m.get("tier") in allowed and loader.distinct(m)]
    if matches:
        paths = download_preset_peers(
            preset, matches, k=3, cache_dir=directory, max_attempts=8, timeout=15,
        )["pdf_paths"]
        provenance = read_peer_provenance(directory)
        for path in paths:
            spare = try_spare(path)
            if spare:
                return spare
    return None
