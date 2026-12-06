"""Unified novel-wash pipeline & CLI entrypoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .audit_logs import (
    AUDIT_CATEGORIES,
    audit_edit_logs,
    export_golden_fixtures,
    format_audit_summary_markdown,
)
from .chapter_health import analyze_chapter_health
from . import __version__
from .contracts import (
    DecisionVerdict,
    EXIT_INCOMPLETE,
    EXIT_USAGE,
    ProtectionSpan,
    STAGE_TIMING_KEYS_V1,
    escape_json_line_separators,
)
from .edit_log import (
    BookEditLog,
    EditOp,
    apply_and_verify,
    render_ai_edition,
    render_reader_edition,
)
from .encoding import DecodedFile, read_novel_file, split_physical_lines
from .epub_export import build_epub, infer_title_and_author
from .epub_fix import check_and_repair_epub
from .group_soup import detect_explicit_ads_only, detect_soup_and_ads
from .harmony_restore import restore_known_slots
from .inline_rules import WORD_INTERNAL_CENSOR_RE, analyze_inline_pollution, cleanup_post_edit_artifacts
from .llm_cleaner import run_llm_inline_cleaning
from .llm_client import LLMRouter, RouterConfigError, RouterContentPolicyError
from .policy_scan import scan_book_policy, scan_path_policy
from .pua_solver import solve_pua_cipher
from .profile import extract_features, profile_book, evaluate_wash_report
from .protections import extract_protection_spans, reconcile_edit_ops
from .triage import triage_decoded, triage_file


def _merge_non_overlapping(edits: list[EditOp]) -> list[EditOp]:
    """Merge edits across layers with strict approval precedence (`approved` beats `review`) and no overlaps."""
    by_line: dict[int, list[EditOp]] = {}
    for e in edits:
        by_line.setdefault(e.line, []).append(e)

    merged: list[EditOp] = []
    for ln in sorted(by_line):
        ops = by_line[ln]
        approved_clears = [e for e in ops if e.op == "clear_line" and e.status == "approved"]
        if approved_clears:
            merged.append(approved_clears[0])
            continue
        review_clears = [e for e in ops if e.op == "clear_line"]
        if review_clears and not any(e.status == "approved" for e in ops):
            merged.append(review_clears[0])
            continue
        span_ops = [e for e in ops if e.op != "clear_line"]
        # Approved edits always claim spans before review edits; longer spans win ties at same start.
        span_ops.sort(key=lambda e: (0 if e.status == "approved" else 1, e.start, -(e.end - e.start)))
        claimed: list[tuple[int, int]] = []
        for e in span_ops:
            if any(not (e.end <= st or e.start >= en) for st, en in claimed):
                continue
            merged.append(e)
            claimed.append((e.start, e.end))
    return merged


def _compose_pua_and_stage_b(
    orig_lines: list[str],
    pua_edits: list[EditOp],
    merged_stage_b: list[EditOp],
    review_queue: list[dict[str, Any]],
) -> list[EditOp]:
    """Compose Stage A (1-to-1 PUA subs) and Stage B edits cleanly onto original line coordinates."""
    if not pua_edits:
        return merged_stage_b

    pua_by_line: dict[int, list[EditOp]] = {}
    for e in pua_edits:
        pua_by_line.setdefault(e.line, []).append(e)

    b_by_line: dict[int, list[EditOp]] = {}
    for e in merged_stage_b:
        b_by_line.setdefault(e.line, []).append(e)

    composed: list[EditOp] = []
    for ln in sorted(set(pua_by_line) | set(b_by_line)):
        orig_line = orig_lines[ln - 1]
        p_ops = pua_by_line.get(ln, [])
        b_ops = b_by_line.get(ln, [])

        approved_clears = [e for e in b_ops if e.op == "clear_line" and e.status == "approved"]
        if approved_clears:
            c = approved_clears[0]
            composed.append(
                EditOp(
                    line=ln,
                    start=0,
                    end=len(orig_line),
                    op="clear_line",
                    before=orig_line,
                    after="",
                    tier=c.tier,
                    reason=c.reason,
                    source=c.source,
                    status="approved",
                    confidence=c.confidence,
                )
            )
            continue

        suppressed_pua: set[int] = set()
        approved_spans: list[tuple[int, int]] = []
        for e in b_ops:
            if e.status != "approved" or e.op == "clear_line":
                continue
            orig_before = orig_line[e.start : e.end]
            rebased_reason = f"{e.reason}+rebased_pua" if orig_before != e.before else e.reason
            composed.append(
                EditOp(
                    line=ln,
                    start=e.start,
                    end=e.end,
                    op=e.op,
                    before=orig_before,
                    after=e.after,
                    tier=e.tier,
                    reason=rebased_reason,
                    source=e.source,
                    status="approved",
                    confidence=e.confidence,
                )
            )
            approved_spans.append((e.start, e.end))
            for idx_p, p in enumerate(p_ops):
                if not (p.end <= e.start or p.start >= e.end):
                    suppressed_pua.add(idx_p)

        kept_pua_spans: list[tuple[int, int]] = []
        for idx_p, p in enumerate(p_ops):
            if idx_p not in suppressed_pua:
                composed.append(p)
                kept_pua_spans.append((p.start, p.end))

        blocked_spans = approved_spans + kept_pua_spans
        review_clears = [e for e in b_ops if e.op == "clear_line" and e.status == "review"]
        if review_clears:
            rc = review_clears[0]
            if not p_ops and not any(e.status == "approved" for e in b_ops):
                composed.append(rc)
            else:
                review_queue.append(
                    {
                        "line": ln,
                        "start": 0,
                        "end": len(orig_line),
                        "before_decoded": rc.before,
                        "reason": f"{rc.reason}_deferred_for_approved_overlap",
                        "original": orig_line,
                    }
                )
        for e in b_ops:
            if e.status != "review" or e.op == "clear_line":
                continue
            if any(not (e.end <= st or e.start >= en) for st, en in blocked_spans):
                review_queue.append(
                    {
                        "line": ln,
                        "start": e.start,
                        "end": e.end,
                        "before_decoded": e.before,
                        "reason": f"{e.reason}_deferred_for_pua_overlap",
                        "original": orig_line,
                    }
                )
                continue
            orig_before = orig_line[e.start : e.end]
            if orig_before == e.before:
                composed.append(e)

    return composed


def _router_supports_model(router: Any, model: str, provider: str | None) -> bool:
    fn = getattr(router, "supports_model", None)
    if callable(fn):
        return bool(fn(model, provider))
    return True


def _build_render_to_orig_map(orig_line: str, approved_ops: list[EditOp]) -> list[int]:
    """Map each char offset in the post-edit line back to its 0-based offset in `orig_line` (-1 if inserted/replaced)."""
    ordered = sorted((e for e in approved_ops if e.op != "clear_line"), key=lambda e: (e.start, e.end))
    r_to_orig: list[int] = []
    cursor = 0
    for e in ordered:
        r_to_orig.extend(range(cursor, e.start))
        r_to_orig.extend([-1] * len(e.after))
        cursor = e.end
    r_to_orig.extend(range(cursor, len(orig_line)))
    return r_to_orig


def _rebase_harmony_edits(
    orig_lines: list[str],
    composed_ab: list[EditOp],
    raw_harmony_edits: list[EditOp],
    review_queue: list[dict[str, Any]],
) -> tuple[list[EditOp], int]:
    """Map harmony EditOps produced on post-`composed_ab` lines back to original coordinates without overlaps."""
    if not raw_harmony_edits:
        return [], 0

    approved_by_line: dict[int, list[EditOp]] = {}
    for e in composed_ab:
        if e.status == "approved" and e.op != "clear_line":
            approved_by_line.setdefault(e.line, []).append(e)

    map_cache: dict[int, list[int]] = {}
    rebased: list[EditOp] = []
    skipped = 0

    for h_op in raw_harmony_edits:
        ln = h_op.line
        orig_line = orig_lines[ln - 1]
        prior_ops = approved_by_line.get(ln)
        if not prior_ops:
            if 0 <= h_op.start <= h_op.end <= len(orig_line) and orig_line[h_op.start : h_op.end] == h_op.before:
                rebased.append(h_op)
            else:
                skipped += 1
                review_queue.append(
                    {
                        "line": ln,
                        "start": h_op.start,
                        "end": h_op.end,
                        "before_rendered": h_op.before,
                        "after": h_op.after,
                        "reason": f"{h_op.reason}_deferred_for_edit_overlap",
                        "original": orig_line,
                    }
                )
            continue

        r_to_orig = map_cache.get(ln)
        if r_to_orig is None:
            r_to_orig = _build_render_to_orig_map(orig_line, prior_ops)
            map_cache[ln] = r_to_orig

        span_len = h_op.end - h_op.start
        mapped = r_to_orig[h_op.start : h_op.end] if 0 <= h_op.start < h_op.end <= len(r_to_orig) else []
        if (
            span_len > 0
            and len(mapped) == span_len
            and all(idx >= 0 for idx in mapped)
            and mapped == list(range(mapped[0], mapped[0] + span_len))
        ):
            o_st = mapped[0]
            o_en = o_st + span_len
            overlaps_prior = any(not (o_en <= ab.start or o_st >= ab.end) for ab in prior_ops)
            if not overlaps_prior and orig_line[o_st:o_en] == h_op.before:
                rebased.append(
                    EditOp(
                        line=ln,
                        start=o_st,
                        end=o_en,
                        op=h_op.op,
                        before=h_op.before,
                        after=h_op.after,
                        tier=h_op.tier,
                        reason=h_op.reason,
                        source=h_op.source,
                        status=h_op.status,
                        confidence=h_op.confidence,
                    )
                )
                continue

        skipped += 1
        review_queue.append(
            {
                "line": ln,
                "start": h_op.start,
                "end": h_op.end,
                "before_rendered": h_op.before,
                "after": h_op.after,
                "reason": f"{h_op.reason}_deferred_for_edit_overlap",
                "original": orig_line,
            }
        )

    return rebased, skipped


_MAX_ARTIFACT_SUFFIX_BYTES = len(".wash_report.json".encode("utf-8"))
_MAX_SLUG_BYTES = 255 - len(".edit_log.json")
_MAX_REPORT_SLUG_BYTES = 255 - _MAX_ARTIFACT_SUFFIX_BYTES


def _slug_collision_key(value: str) -> str:
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", value).casefold())


def _truncate_utf8(text: str, max_bytes: int) -> str:
    if max_bytes <= 0 or not text:
        return ""
    if len(text.encode("utf-8")) <= max_bytes:
        return text
    out: list[str] = []
    used = 0
    for ch in text:
        ch_len = len(ch.encode("utf-8"))
        if used + ch_len > max_bytes:
            break
        out.append(ch)
        used += ch_len
    return "".join(out)


def _safe_slug(path: Path, max_bytes: int = _MAX_SLUG_BYTES) -> str:
    s = path.stem.strip()
    s = re.sub(r"[\\/:*?\"<>|\s]+", "_", s)
    return _truncate_utf8(s, max_bytes) or "book"


def _allocate_batch_slugs(paths: list[Path]) -> list[str]:
    # Allocate M1 artifact names independently of the report suffix.
    base_slugs = [_safe_slug(p, _MAX_SLUG_BYTES) for p in paths]
    base_keys = [_slug_collision_key(s) for s in base_slugs]
    counts = Counter(base_keys)
    # Reserve unique names before allocating any hash-suffixed names.
    reserved = {key for key in base_keys if counts[key] == 1}
    slugs: list[tuple[str, str]] = []
    for path, base, base_key in zip(paths, base_slugs, base_keys):
        if counts[base_key] == 1:
            slugs.append((base, ""))
            continue
        digest = hashlib.sha256(str(path.resolve()).encode()).hexdigest()
        for length in range(8, 17, 2):
            sfx = f"_{digest[:length]}"
            prefix = _truncate_utf8(base, _MAX_SLUG_BYTES - len(sfx.encode("utf-8")))
            slug = f"{prefix}{sfx}"
            if _slug_collision_key(slug) not in reserved:
                break
        else:
            counter = 2
            while True:
                sfx = f"_{digest[:16]}_{counter}"
                prefix = _truncate_utf8(base, _MAX_SLUG_BYTES - len(sfx.encode("utf-8")))
                slug = f"{prefix}{sfx}"
                if _slug_collision_key(slug) not in reserved:
                    break
                counter += 1
        reserved.add(_slug_collision_key(slug))
        slugs.append((prefix, sfx))
    return [prefix + suffix for prefix, suffix in slugs]


def _output_paths(out_dir: Path, slug: str) -> tuple[Path, Path, Path, Path]:
    return (
        out_dir / "ai" / f"{slug}.ai.txt",
        out_dir / "reader" / f"{slug}.reader.txt",
        out_dir / "edit_logs" / f"{slug}.edit_log.json",
        out_dir / "epub" / f"{slug}.epub",
    )


def _report_path(out_dir: Path, slug: str) -> Path:
    slug = slug or "book"
    if len(slug.encode("utf-8")) > _MAX_REPORT_SLUG_BYTES:
        suffix = "_" + hashlib.sha256(slug.encode("utf-8")).hexdigest()[:16]
        slug = _truncate_utf8(slug, _MAX_REPORT_SLUG_BYTES - len(suffix)) + suffix
    return out_dir / "reports" / f"{slug}.wash_report.json"


def _check_output_paths(targets: tuple[Path, ...], sources: list[Path]) -> None:
    for src_path in sources:
        src_resolved = src_path.resolve()
        for target_p in targets:
            if target_p.resolve() == src_resolved or (
                target_p.exists() and src_path.exists() and os.path.samefile(target_p, src_path)
            ):
                raise ValueError(f"Refusing to overwrite source path: {src_path} (output: {target_p})")


def _atomic_write_text(path: Path, text: str) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".nw_tmp_", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _fsync_file(path: Path) -> None:
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def wash_book(
    src_path: Path,
    *,
    project_root: Path,
    out_dir: Path,
    use_model: bool = True,
    primary_model: str | None = None,
    secondary_model: str | None = "USE_DEFAULT",
    group_override: str | None = None,
    force_full_rules: bool = False,
    render_epub: bool = True,
    restore_harmony_with_llm: bool = False,
    use_pools: bool = False,
    router: LLMRouter | None = None,
    config_path: Path | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    api_format: str | None = None,
    slug_override: str | None = None,
    enable_harmony: bool | None = None,
    strict_v2: bool = False,
    report_sources: list[Path] | None = None,
) -> dict[str, Any]:
    """Wash a single novel file end-to-end and write edit-log, AI/Reader TXTs, and EPUB3."""
    strict_v2 = strict_v2 or os.environ.get("NOVEL_WASH_V2_STRICT") == "1"
    if enable_harmony is None:
        enable_harmony = not (strict_v2 and not use_model and not restore_harmony_with_llm)
    # V1 stages are interleaved; accumulate their elapsed times, attributing
    # nested PUA/harmony model calls to llm rather than counting them twice.
    stage_timings = dict.fromkeys(STAGE_TIMING_KEYS_V1, 0.0)

    def record_stage(stage: str, started: float, *, exclude_ms: float = 0.0) -> None:
        stage_timings[stage] += max(0.0, (time.perf_counter() - started) * 1000 - exclude_ms)

    slug = (_safe_slug(src_path) if slug_override is None else _truncate_utf8(slug_override, _MAX_SLUG_BYTES)) or "book"
    ai_path, reader_path, log_path, epub_candidate = _output_paths(out_dir, slug)
    _check_output_paths((ai_path, reader_path, log_path, epub_candidate), [src_path])
    report_path = None
    wash_report_verdict = None
    report_error = None

    def report_failed(exc: Exception) -> None:
        nonlocal report_path, wash_report_verdict, report_error
        report_path = None
        wash_report_verdict = None
        report_error = f"{type(exc).__name__}: {exc}"
        print(f"Warning: wash report unavailable: {report_error}", file=sys.stderr)

    started = time.perf_counter()
    decoded = read_novel_file(src_path)
    record_stage("decode", started)
    lines = decoded.lines
    profile = None
    try:
        started = time.perf_counter()
        try:
            profile = profile_book(lines, decoded=decoded)
        finally:
            record_stage("profile", started)
        report_path = _report_path(out_dir, slug)
        _check_output_paths((report_path,), report_sources or [src_path])
    except Exception as exc:
        report_failed(exc)
    cache_dir = project_root / "cache" / "pua_maps"
    ckpt_dir = project_root / "runs" / ".checkpoints"

    own_router = False
    if use_model and router is None:
        router = LLMRouter(
            project_root,
            config_path=config_path,
            base_url=base_url,
            api_key=api_key,
            api_format=api_format,
        )
        own_router = True

    eff_primary = primary_model or (router.default_primary if router is not None else "deepseek-v4.1-flash-1017")
    if secondary_model == "USE_DEFAULT":
        eff_secondary: str | None = router.default_secondary if router is not None else None
        if eff_secondary is None and use_pools and router is not None:
            raw_env_sec = os.environ.get("NOVEL_WASH_SECONDARY_MODEL")
            cfg_dict = getattr(router, "config", None) or {}
            cfg_dr = cfg_dict.get("default_routing") if isinstance(cfg_dict, dict) else None
            cfg_dr = cfg_dr if isinstance(cfg_dr, dict) else {}
            explicitly_disabled = raw_env_sec is not None or (
                "secondary" in cfg_dr
                and (
                    cfg_dr["secondary"] is None
                    or str(cfg_dr["secondary"]).strip().lower() in ("", "none", "off", "null")
                )
            )
            if not explicitly_disabled:
                cfg_pools = cfg_dict.get("pools") if isinstance(cfg_dict, dict) else None
                sec_pool = cfg_pools.get("secondary") if isinstance(cfg_pools, dict) else None
                if isinstance(sec_pool, list):
                    for route in sec_pool:
                        r_str = str(route).strip()
                        if not r_str:
                            continue
                        eff_secondary = r_str.split("/", 1)[1].strip() if "/" in r_str else r_str
                        if eff_secondary:
                            break
    elif secondary_model is None or str(secondary_model).strip().lower() in ("", "none", "off", "null"):
        eff_secondary = None
    else:
        eff_secondary = secondary_model

    cost_before = router.ledger.total_cost_cny() if router else 0.0
    all_review: list[dict[str, Any]] = []

    try:
        started = time.perf_counter()
        llm_before = stage_timings["llm"]
        # Layer 1: PUA Cipher Solver (before other rules so decoded lines enter soup/inline passes!)
        pua_cand = (
            str(router.config.get("default_routing", {}).get("pua_solver") or "").strip()
            if router is not None
            else ""
        )
        pua_primary = (
            pua_cand
            if (router is not None and pua_cand and _router_supports_model(router, pua_cand, group_override))
            else eff_primary
        )
        arb_cand = (
            str(router.config.get("default_routing", {}).get("arbitrator") or "").strip()
            if router is not None
            else ""
        )
        if eff_primary != pua_primary and (router is None or _router_supports_model(router, eff_primary, group_override)):
            pua_secondary: str | None = eff_primary
        elif eff_secondary and eff_secondary != pua_primary and (router is None or _router_supports_model(router, eff_secondary, group_override)):
            pua_secondary = eff_secondary
        elif router is not None and arb_cand and arb_cand != pua_primary and _router_supports_model(router, arb_cand, group_override):
            pua_secondary = arb_cand
        else:
            pua_secondary = None

        pua_llm_attempts = pua_llm_failures = 0
        pua_config_error: RouterConfigError | None = None

        def _pua_llm(sys_p: str, usr_p: str, model_name: str | None) -> str:
            assert router is not None
            nonlocal pua_llm_attempts, pua_llm_failures, pua_config_error
            if pua_config_error is not None:
                raise pua_config_error
            chosen_m = model_name or pua_primary
            call_started = time.perf_counter()
            try:
                pua_llm_attempts += 1
                txt, metrics = router.chat(chosen_m, sys_p, usr_p, group=group_override)
                if getattr(metrics, "finish_reason", None) == "length":
                    raise RuntimeError("PUA response truncated (finish_reason=length)")
                return txt
            except RouterConfigError as exc:
                pua_config_error = exc
                raise
            except Exception:
                pua_llm_failures += 1
                raise
            finally:
                record_stage("llm", call_started)

        pua_res = solve_pua_cipher(
            lines,
            cache_dir,
            llm_call=_pua_llm if use_model else None,
            primary_model=pua_primary,
            secondary_model=pua_secondary,
        )
        # The solver catches callback exceptions while retrying batches. Fatal
        # configuration errors must still escape the pipeline.
        if pua_config_error is not None:
            raise pua_config_error
        if pua_res.edits:
            working_lines, _ = apply_and_verify(lines, pua_res.edits)
        else:
            working_lines = list(lines)

        record_stage("rules", started, exclude_ms=stage_timings["llm"] - llm_before)
        started = time.perf_counter()
        work_decoded = (
            DecodedFile(
                path=decoded.path,
                sha256=decoded.sha256,
                encoding=decoded.encoding,
                text="\n".join(working_lines),
                lines=working_lines,
                line_ending=decoded.line_ending,
                is_mixed=decoded.is_mixed,
            )
            if pua_res.edits
            else decoded
        )
        post_pua_triage = triage_decoded(work_decoded, file_label=str(src_path))
        is_clean_safe = (not force_full_rules) and (
            post_pua_triage.grade in ("clean", "encoding_only")
            or (
                pua_res.pua_count > 50
                and post_pua_triage.circled_lines < 5
                and post_pua_triage.hard_cjk_lines < 5
                and post_pua_triage.yueyi_block_lines < 5
            )
        )

        record_stage("rules", started)
        started = time.perf_counter()
        clusters: list[str] = []
        cleared_lines: set[int] = set()
        proper_nouns_out: list[str] = []
        rule_pre_count = 0
        llm_tasks_count = 0
        llm_stats: dict[str, Any] = {
            "primary_tasks": 0,
            "tier_c_crosscheck_tasks": 0,
            "rejected_ops": 0,
            "primary_unresolved": 0,
            "secondary_unresolved": 0,
            "incomplete": False,
            "clean_safe_mode": is_clean_safe,
        }
        stage_b_edits: list[EditOp] = []
        protections: list[ProtectionSpan] | None = None

        if is_clean_safe:
            # Conservative mode: preserve clean prose/kaomoji/percentages; strip explicit site ads & word-internal ^/` only
            ad_edits = detect_explicit_ads_only(working_lines)
            stage_b_edits.extend(ad_edits)
            cleared_lines = {e.line for e in ad_edits if e.op == "clear_line"}
            censor_edits: list[EditOp] = []
            for idx, wline in enumerate(working_lines, start=1):
                if idx in cleared_lines:
                    continue
                for m in WORD_INTERNAL_CENSOR_RE.finditer(wline):
                    censor_edits.append(
                        EditOp(
                            line=idx,
                            start=m.start(),
                            end=m.end(),
                            op="del",
                            before=m.group(),
                            after="",
                            tier="rule_sym",
                            reason="word_internal_censor_symbol",
                            source="rule:clean_safe",
                            status="approved",
                        )
                    )
            stage_b_edits.extend(censor_edits)
            rule_pre_count = len(censor_edits)
        else:
            # Layer 2: Standalone group-number soup & site banners
            soup_edits, soup_review, clusters, soup_nums = detect_soup_and_ads(working_lines)
            stage_b_edits.extend(soup_edits)
            all_review.extend(soup_review)

            # Layer 3: Inline anti-censor & watermark pre-peeling + self-learning + candidate tagging
            inline_res = analyze_inline_pollution(working_lines, soup_edits, soup_nums)
            proper_nouns_out = inline_res.proper_nouns
            rule_pre_count = len(inline_res.pre_edits)
            llm_tasks_count = len(inline_res.tasks)
            stage_b_edits.extend(inline_res.pre_edits)
            peeled_lines, _ = apply_and_verify(working_lines, soup_edits + inline_res.pre_edits)

            record_stage("rules", started)
            started = time.perf_counter()
            # Layer 4 & 5: Batched LLM numbered-candidate cleaning + point-wise verify
            if use_model and inline_res.tasks and router is not None:
                protections = extract_protection_spans(
                    working_lines, proper_nouns=set(proper_nouns_out)
                )
                ckpt_sfx = f"_{decoded.sha256[:12]}.json"
                ckpt_path = ckpt_dir / f"{_truncate_utf8(slug, 255 - len(ckpt_sfx.encode('utf-8')))}{ckpt_sfx}"
                llm_edits, llm_review, llm_stats = run_llm_inline_cleaning(
                    inline_res,
                    peeled_lines,
                    router,
                    primary_model=eff_primary,
                    secondary_model=eff_secondary,
                    source_sha256=decoded.sha256,
                    checkpoint_path=ckpt_path,
                    group_override=group_override,
                    use_pools=use_pools,
                    protections=protections,
                )
                llm_stats["clean_safe_mode"] = False
                stage_b_edits.extend(llm_edits)
                all_review.extend(llm_review)
                record_stage("llm", started)
            started = time.perf_counter()
            cleared_lines = {e.line for e in soup_edits if e.op == "clear_line"}

        record_stage("rules", started)
        started = time.perf_counter()
        merged_stage_b = _merge_non_overlapping(stage_b_edits)
        expected_after_b, _ = apply_and_verify(working_lines, merged_stage_b, include_review=False)
        composed_ab = _compose_pua_and_stage_b(lines, pua_res.edits, merged_stage_b, all_review)
        replayed_after_b, cleared_after_b = apply_and_verify(lines, composed_ab, include_review=False)
        if replayed_after_b != expected_after_b:
            raise AssertionError("Cross-layer PUA + Stage B replay parity mismatch")
        apply_and_verify(lines, composed_ab, include_review=True)

        record_stage("verify", started)
        started = time.perf_counter()
        llm_before = stage_timings["llm"]
        # Layer 3b: Censored `**` / `〇〇` slot restoration on post-`composed_ab` lines (rebased cleanly to original coordinates)
        harmony_skip = {
            e.line for e in composed_ab if e.op == "clear_line" and e.status == "approved"
        } | cleared_after_b
        harmony_model = (
            str(router.config.get("default_routing", {}).get("harmony_filler") or "").strip()
            if router is not None
            else ""
        )
        harmony_primary = (
            harmony_model
            if (router is not None and harmony_model and _router_supports_model(router, harmony_model, group_override))
            else eff_primary
        )

        harmony_llm_failures = 0

        def _harmony_llm(sys_p: str, usr_p: str) -> str:
            assert router is not None
            nonlocal harmony_llm_failures
            call_started = time.perf_counter()
            try:
                if use_pools and router.config.get("pools"):
                    if group_override is not None:
                        txt, metrics = router.chat_pool("primary", sys_p, usr_p, group_override=group_override)
                    else:
                        txt, metrics = router.chat_pool("primary", sys_p, usr_p)
                else:
                    txt, metrics = router.chat(harmony_primary, sys_p, usr_p, group=group_override)
                if getattr(metrics, "finish_reason", None) == "length":
                    raise RuntimeError("Harmony response truncated (finish_reason=length)")
                return txt
            except RouterConfigError:
                raise
            except RouterContentPolicyError:
                harmony_llm_failures += 1
                if use_pools and router.config.get("pools"):
                    return "{}"
                raise
            except Exception:
                harmony_llm_failures += 1
                raise
            finally:
                record_stage("llm", call_started)

        harmony_edits: list[EditOp] = []
        harmony_stats: dict[str, Any] = {}
        harmony_mapping_skipped = 0
        if enable_harmony:
            raw_harmony_edits = restore_known_slots(
                replayed_after_b,
                skip_lines=harmony_skip,
                llm_fill=_harmony_llm if (use_model and restore_harmony_with_llm and router is not None) else None,
                stats_out=harmony_stats,
            )
            harmony_edits, harmony_mapping_skipped = _rebase_harmony_edits(
                lines, composed_ab, raw_harmony_edits, all_review
            )
        harmony_failed_batches = int(harmony_stats.get("failed_batches", 0))
        llm_stats.update(
            pua_llm_failures=pua_llm_failures,
            harmony_llm_failures=harmony_llm_failures,
            harmony_failed_batches=harmony_failed_batches,
        )
        if use_model and restore_harmony_with_llm and router is not None and (
            harmony_failed_batches > 0
            or harmony_stats.get("truncated_lines", 0) > 0
            or harmony_stats.get("incomplete")
            or harmony_mapping_skipped > 0
        ):
            llm_stats["incomplete"] = True
        if use_model and (
            pua_llm_failures or harmony_llm_failures
            or (pua_llm_attempts and any(x.startswith("gate_failed:") for x in pua_res.uncertain_codepoints))
        ):
            llm_stats["incomplete"] = True
        merged_pre_cleanup = _merge_non_overlapping(composed_ab + harmony_edits)
        if protections is None:
            protections = extract_protection_spans(
                working_lines, proper_nouns=set(proper_nouns_out)
            )
        pre_reconciled, pre_decisions, veto_review_rows = reconcile_edit_ops(
            lines, merged_pre_cleanup, protections,
        )
        all_review.extend(veto_review_rows)
        # Composition suppresses PUA substitutions covered by a Stage B edit.
        # If that edit is now vetoed, restore those original PUA substitutions
        # before post-edit cleanup inspects surviving edits.
        if veto_review_rows and pua_res.edits:
            veto_lines = {row["line"] for row in veto_review_rows}
            surviving_by_line: dict[int, list[EditOp]] = {}
            for edit in pre_reconciled:
                if edit.status == "approved":
                    surviving_by_line.setdefault(edit.line, []).append(edit)
            recovered_pua = [
                edit for edit in pua_res.edits if edit.line in veto_lines and not any(
                    edit.start < other.end and other.start < edit.end
                    for other in surviving_by_line.get(edit.line, ())
                )
            ]
            if recovered_pua:
                pre_reconciled = _merge_non_overlapping(pre_reconciled + recovered_pua)

        post_cleanup_edits = cleanup_post_edit_artifacts(lines, pre_reconciled)
        if post_cleanup_edits:
            pre_approved_cnt = sum(1 for e in pre_reconciled if e.status == "approved")
            merged_edits, post_all_decisions, post_veto_rows = reconcile_edit_ops(
                lines, pre_reconciled + post_cleanup_edits, protections,
            )
            post_decisions = post_all_decisions[pre_approved_cnt:]
            all_review.extend(post_veto_rows)
            veto_review_rows.extend(post_veto_rows)
        else:
            merged_edits = pre_reconciled
            post_decisions = []
        reconcile_decisions = pre_decisions + post_decisions
        reconciler_rejected = sum(
            1 for d in reconcile_decisions if d.verdict == DecisionVerdict.REJECTED
        )
        apply_and_verify(lines, merged_edits, include_review=True)

        record_stage("rules", started, exclude_ms=stage_timings["llm"] - llm_before)
        started = time.perf_counter()
        # Validate replay & render both editions from the single edit-log
        ai_text = render_ai_edition(lines, merged_edits, include_review=False, line_ending="\n")
        reader_text = render_reader_edition(lines, merged_edits, include_review=False)

        record_stage("render", started)
        _check_output_paths((ai_path, reader_path, log_path, epub_candidate), [src_path])
        for path in (ai_path, reader_path, log_path):
            path.parent.mkdir(parents=True, exist_ok=True)

        cost_after = router.ledger.total_cost_cny() if router else 0.0
        book_cost = round(cost_after - cost_before, 6)
        started = time.perf_counter()
        reader_lines = split_physical_lines(reader_text)
        policy_res = scan_book_policy(reader_lines)
        health_summary = analyze_chapter_health(reader_lines, source_lines=working_lines)
        chapter_health = health_summary.to_dict()
        record_stage("verify", started)

        with ExitStack() as stack:
            epub_path_str: str | None = None
            epub_stage: Path | None = None
            chapters_count = 0
            started = time.perf_counter()
            if render_epub and reader_text.strip():
                epub_candidate.parent.mkdir(parents=True, exist_ok=True)
                epub_stage = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=epub_candidate.parent))) / epub_candidate.name
                title, author = infer_title_and_author(src_path)
                chapters_count = build_epub(reader_text, epub_stage, title=title, author=author)
                epub_path_str = str(epub_candidate)

            record_stage("render", started)
            stats = {
                "encoding_detected": decoded.encoding,
                "is_mixed_encoding": decoded.is_mixed,
                "lines_total": len(lines),
                "pua_total": pua_res.pua_count,
                "pua_unique": pua_res.unique_codepoints,
                "pua_jieba_before": pua_res.jieba_ratio_before,
                "pua_jieba_after": pua_res.jieba_ratio_after,
                "soup_cleared_lines": len(cleared_lines),
                "soup_clusters": clusters[:10],
                "rule_pre_edits": rule_pre_count,
                "harmony_edits": len(harmony_edits),
                "llm_tasks": llm_tasks_count,
                "llm_stats": llm_stats,
                "total_approved_edits": sum(1 for e in merged_edits if e.status == "approved"),
                "total_review_edits": sum(1 for e in merged_edits if e.status == "review"),
                "review_queue_count": len(all_review),
                "vetoed_by_protection": len(veto_review_rows),
                "epub_chapters": chapters_count,
                "cost_cny": book_cost,
                "policy_scan": policy_res,
                "stage_timings_ms": stage_timings,
                "chapter_health": chapter_health,
            }

            report_text = None
            if report_path is not None:
                try:
                    post = extract_features(reader_lines)
                    wash_report = evaluate_wash_report(
                        input_sha256=decoded.sha256,
                        output_sha256=hashlib.sha256(reader_text.encode("utf-8")).hexdigest(),
                        encoding=decoded.encoding, profile=profile, pre=profile.features, post=post,
                        decision_counts={"applied": stats["total_approved_edits"],
                                         "review": stats["total_review_edits"],
                                         "review_queue": stats["review_queue_count"],
                                         "rejected": (
                                             int(llm_stats.get("rejected_ops", 0))
                                             + int(harmony_stats.get("rejected_fills", 0))
                                             + len(veto_review_rows)
                                             + reconciler_rejected
                                         )},
                        incomplete=bool(llm_stats.get("incomplete", False)), stage_timings_ms=stage_timings,
                        chapter_health=health_summary, tool_version=__version__, use_model=use_model,
                    )
                    report_text = escape_json_line_separators(
                        json.dumps(wash_report.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)
                    ) + "\n"
                except Exception as exc:
                    report_failed(exc)

            edit_log = BookEditLog(
                source_file=str(src_path),
                source_sha256=decoded.sha256,
                encoding=decoded.encoding,
                line_count=len(lines),
                edits=merged_edits,
                review_queue=all_review,
                proper_nouns=proper_nouns_out,
                pua_map_info={
                    "unique": pua_res.unique_codepoints,
                    "cache_hit": pua_res.cache_hit,
                    "uncertain": pua_res.uncertain_codepoints,
                },
                stats=stats,
                cost_summary={"book_cost_cny": book_cost},
            )
            # Serialize the log before publishing any edition; staging also isolates EPUB's
            # internal fixed temporary filename from other concurrent wash runs.
            log_stage = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=log_path.parent))) / log_path.name
            edit_log.save(log_stage)
            _atomic_write_text(ai_path, ai_text)
            _atomic_write_text(reader_path, reader_text)
            os.replace(log_stage, log_path)
            if epub_stage is not None:
                _fsync_file(epub_stage)
                os.replace(epub_stage, epub_candidate)
            else:
                epub_candidate.unlink(missing_ok=True)

        if report_path is not None:
            try:
                _check_output_paths((report_path,), report_sources or [src_path])
                report_path.parent.mkdir(parents=True, exist_ok=True)
                _atomic_write_text(report_path, report_text)
                wash_report_verdict = wash_report.verdict.value
            except Exception as exc:
                report_failed(exc)

        return {
            "source_file": str(src_path),
            "ai_path": str(ai_path),
            "reader_path": str(reader_path),
            "epub_path": epub_path_str,
            "log_path": str(log_path),
            "report_path": str(report_path) if report_path is not None else None,
            "wash_report_verdict": wash_report_verdict,
            "report_error": report_error,
            "stats": stats,
        }
    finally:
        if own_router and router is not None:
            router.close()


def _run_doctor(
    *,
    project_root: Path,
    config_path: Path | None,
    base_url: str | None,
    api_key: str | None,
    api_format: str | None,
    primary: str | None,
    secondary: str | None,
    provider: str | None,
    dry_run: bool,
) -> int:
    router = LLMRouter(
        project_root,
        config_path=config_path,
        base_url=base_url,
        api_key=api_key,
        api_format=api_format,
    )
    try:
        p_mod = primary or router.resolve_default_primary(provider)
        if secondary is None or str(secondary) == "USE_DEFAULT":
            s_mod: str | None = None if provider is not None else router.default_secondary
        elif secondary.strip().lower() in ("", "none", "off", "null"):
            s_mod = None
        else:
            s_mod = secondary

        targets = [("primary", p_mod)]
        if s_mod and s_mod != p_mod:
            targets.append(("secondary", s_mod))

        checks: list[dict[str, Any]] = []
        all_ok = True
        for role, mod_name in targets:
            info = router.describe_route(mod_name, provider)
            entry: dict[str, Any] = {"role": role, **info}
            if not info.get("eligible"):
                entry["ok"] = False
                entry["error"] = info.get("error") or "No eligible route."
                all_ok = False
            elif dry_run:
                entry["ok"] = True
            else:
                try:
                    txt, metrics = router.chat(
                        mod_name,
                        "Return strict JSON.",
                        'Reply with {"ok":true}',
                        group=provider,
                        max_tokens=64,
                        max_retries=2,
                    )
                    if not txt.strip():
                        entry["ok"] = False
                        entry["error"] = "Probe returned empty response."
                        all_ok = False
                    elif metrics.finish_reason == "length":
                        entry["ok"] = False
                        entry["error"] = "Probe response truncated (finish_reason=length)."
                        all_ok = False
                    else:
                        entry["ok"] = True
                    entry["latency_s"] = metrics.latency_s
                    entry["finish_reason"] = metrics.finish_reason
                    entry["usage"] = {
                        "prompt_tokens": metrics.prompt_tokens,
                        "cached_tokens": metrics.cached_tokens,
                        "completion_tokens": metrics.completion_tokens,
                        "reasoning_tokens": metrics.reasoning_tokens,
                    }
                    entry["sample_reply"] = txt[:80]
                except Exception as exc:
                    entry["ok"] = False
                    entry["error"] = str(exc)
                    all_ok = False
            checks.append(entry)
        print(json.dumps({"ok": all_ok, "checks": checks}, ensure_ascii=False, indent=2))
        return 0 if all_ok else 1
    finally:
        router.close()


def _collect_audit_sibling_artifacts(
    log_paths: list[Path],
    *,
    reader_dir: Path | None,
    report_dir: Path | None,
) -> list[Path]:
    """Discover existing sibling reader/report/ai artifacts for output-overwrite protection."""
    siblings: list[Path] = []
    seen: set[Path] = set()

    def _add_if_file(d: Path, fname: str) -> None:
        if len(fname.encode("utf-8")) > 255:
            return
        cand = d / fname
        try:
            if cand.is_file():
                resolved = cand.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    siblings.append(cand)
        except OSError:
            return

    for lp in log_paths:
        name = lp.name
        slug = (name[: -len(".edit_log.json")] if name.endswith(".edit_log.json") else lp.stem) or "book"
        parent_root = lp.parent.parent if lp.parent.name == "edit_logs" else None

        reader_dirs = [
            d for d in (reader_dir, parent_root / "reader" if parent_root else None, lp.parent, lp.parent / "reader")
            if d is not None
        ]
        for d in reader_dirs:
            _add_if_file(d, f"{slug}.reader.txt")

        report_names = (
            [_report_path(lp.parent, slug).name]
            if len(slug.encode("utf-8")) > _MAX_REPORT_SLUG_BYTES
            else [f"{slug}.wash_report.json"]
        )
        report_dirs = [
            d for d in (report_dir, parent_root / "reports" if parent_root else None, lp.parent, lp.parent / "reports")
            if d is not None
        ]
        for d in report_dirs:
            for rname in report_names:
                _add_if_file(d, rname)

        ai_dirs = [
            d for d in (parent_root / "ai" if parent_root else None, lp.parent, lp.parent / "ai")
            if d is not None
        ]
        for d in ai_dirs:
            _add_if_file(d, f"{slug}.ai.txt")

    return siblings


def _expand_audit_inputs(paths: list[Path]) -> tuple[Path | list[Path], list[Path], list[Path]]:
    """Validate audit input paths and return `(audit_target, protected_source_paths, discovered_logs)`."""
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Audit input path does not exist: {p}")

    protected: list[Path] = list(paths)
    if len(paths) == 1:
        p0 = paths[0]
        discovered: list[Path] = []
        if p0.is_file():
            discovered = [p0]
        elif p0.is_dir():
            sub_logs = p0 / "edit_logs"
            direct = sorted(p0.glob("*.edit_log.json"), key=lambda x: str(x))
            if sub_logs.is_dir():
                sub_found = sorted(sub_logs.glob("*.edit_log.json"), key=lambda x: str(x))
                discovered = sub_found if (sub_found or not direct) else direct
                protected.extend(sub_found)
            else:
                discovered = direct
            protected.extend(direct)
        else:
            raise ValueError(f"Unsupported audit input path: {p0}")
        return p0, protected, discovered

    expanded: list[Path] = []
    seen: set[Path] = set()
    for p in paths:
        if p.is_file():
            items = [p]
        elif p.is_dir():
            sub_logs = p / "edit_logs"
            direct = sorted(p.glob("*.edit_log.json"), key=lambda x: str(x))
            if sub_logs.is_dir():
                sub_found = sorted(sub_logs.glob("*.edit_log.json"), key=lambda x: str(x))
                items = sub_found if (sub_found or not direct) else direct
            else:
                items = direct
        else:
            raise ValueError(f"Unsupported audit input path: {p}")
        for item in items:
            resolved = item.resolve()
            if resolved not in seen:
                seen.add(resolved)
                expanded.append(item)
    expanded.sort(key=lambda x: str(x))
    protected.extend(expanded)
    return expanded, protected, expanded


def _validate_audit_output_targets(
    out_path: Path | None,
    export_golden: Path | None,
    protected_sources: list[Path],
) -> None:
    targets = tuple(p for p in (out_path, export_golden) if p is not None)
    if not targets:
        return
    for target in targets:
        if target.exists() and target.is_dir():
            raise ValueError(f"Output path cannot be an existing directory: {target}")
        for ancestor in target.parents:
            if ancestor.exists() and not ancestor.is_dir():
                raise ValueError(f"Output parent path is not a directory: {ancestor}")
    _check_output_paths(targets, protected_sources)
    if out_path is not None and export_golden is not None:
        out_keys = {
            _slug_collision_key(str(out_path.absolute())),
            _slug_collision_key(str(out_path.resolve())),
        }
        golden_keys = {
            _slug_collision_key(str(export_golden.absolute())),
            _slug_collision_key(str(export_golden.resolve())),
        }
        same_inode = out_path.exists() and export_golden.exists() and os.path.samefile(out_path, export_golden)
        if (out_keys & golden_keys) or same_inode:
            raise ValueError(f"Refusing colliding output paths: --out '{out_path}' and --export-golden '{export_golden}'")


def _run_audit_logs(
    *,
    paths: list[Path],
    reader_dir: Path | None,
    report_dir: Path | None,
    scan_readers: bool,
    max_findings_per_book: int,
    output_format: str,
    out_path: Path | None,
    export_golden: Path | None,
    max_golden_cases: int,
    categories: list[str] | None,
    fail_on_high: bool,
) -> int:
    try:
        if max_findings_per_book < 1:
            raise ValueError(f"--max-findings-per-book must be >= 1, got {max_findings_per_book}")
        if max_golden_cases < 0:
            raise ValueError(f"--max-golden-cases must be >= 0, got {max_golden_cases}")
        if reader_dir is not None and not reader_dir.is_dir():
            raise ValueError(f"--reader-dir must be an existing directory: {reader_dir}")
        if report_dir is not None and not report_dir.is_dir():
            raise ValueError(f"--report-dir must be an existing directory: {report_dir}")
        if categories is not None:
            invalid = [c for c in categories if c not in AUDIT_CATEGORIES]
            if invalid:
                raise ValueError(
                    f"Unknown --categories value(s): {', '.join(invalid)} "
                    f"(expected one of: {', '.join(AUDIT_CATEGORIES)})"
                )

        audit_target, protected, discovered_logs = _expand_audit_inputs(paths)
        protected.extend(
            _collect_audit_sibling_artifacts(
                discovered_logs,
                reader_dir=reader_dir,
                report_dir=report_dir,
            )
        )
        _validate_audit_output_targets(out_path, export_golden, protected)

        report = audit_edit_logs(
            audit_target,
            reader_dir=reader_dir,
            report_dir=report_dir,
            scan_readers=scan_readers,
            max_findings_per_book=max_findings_per_book,
        )

        sibling_sources = list(protected)
        for book in report.books:
            sibling_sources.append(Path(book.log_path))
            if book.reader_path is not None:
                sibling_sources.append(Path(book.reader_path))
            if book.report_path is not None:
                sibling_sources.append(Path(book.report_path))
        _validate_audit_output_targets(out_path, export_golden, sibling_sources)

        if output_format == "markdown":
            payload = format_audit_summary_markdown(report)
            file_text = payload
        else:
            payload = escape_json_line_separators(
                json.dumps(report.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)
            )
            file_text = payload + "\n"

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(out_path, file_text)

        if export_golden is not None:
            export_golden_fixtures(
                report,
                export_golden,
                max_cases=max_golden_cases,
                categories=categories,
            )

        if output_format == "markdown":
            print(payload, end="")
        else:
            print(payload)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    if fail_on_high and report.findings_by_severity.get("high", 0) > 0:
        return 1
    return 0


def _add_llm_connection_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--project-root", type=Path, default=Path.cwd())
    p.add_argument("--config", type=Path, default=None, help="Optional models JSON path (defaults to config/models.json if present)")
    p.add_argument("--base-url", default=None, help="Override API Base URL")
    p.add_argument("--api-key", default=None, help="Override API Key")
    p.add_argument("--api-format", choices=["openai", "anthropic", "gemini"], default=None, help="Override API format")
    p.add_argument("--primary", default=None, help="Primary model ID (defaults to env or config default_routing)")
    p.add_argument("--secondary", default="USE_DEFAULT", help="Secondary Tier-C model ID (pass 'none' to disable)")
    p.add_argument("--provider", "--group", dest="group", default=None, help="Override configured provider name")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="novel-wash")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tri = sub.add_parser("triage", help="Scan TXT files for encoding & pollution triage")
    p_tri.add_argument("paths", nargs="+", type=Path)

    p_wash = sub.add_parser("wash", help="Wash one or more TXT novels")
    p_wash.add_argument("paths", nargs="+", type=Path)
    p_wash.add_argument("--out", type=Path, default=Path("output"))
    p_wash.add_argument("--no-model", action="store_true")
    _add_llm_connection_args(p_wash)
    p_wash.add_argument("--force-full-rules", action="store_true")
    p_wash.add_argument("--no-epub", action="store_true")
    harmony = p_wash.add_mutually_exclusive_group()
    harmony.add_argument("--harmony", dest="enable_harmony", action="store_true", default=None)
    harmony.add_argument("--no-harmony", dest="enable_harmony", action="store_false")
    p_wash.add_argument("--harmony-llm", action="store_true")
    p_wash.add_argument("--strict-v2", action="store_true", help="Opt into v2 archival defaults and incomplete exit status")
    p_wash.add_argument("--use-pools", action="store_true")

    p_doc = sub.add_parser("doctor", help="Check API connectivity, format normalization, and routing")
    _add_llm_connection_args(p_doc)
    p_doc.set_defaults(secondary=None)
    p_doc.add_argument("--dry-run", action="store_true", help="Inspect resolved URL/format/key presence without network call")

    p_ep = sub.add_parser("epub-check", help="Validate and repair malformed EPUB archives")
    p_ep.add_argument("paths", nargs="+", type=Path)
    p_ep.add_argument("--out", type=Path, default=Path("output/epub_fixed"))
    p_ep.add_argument("--strip-telegram", action="store_true")

    p_pol = sub.add_parser("scan-policy", help="Read-only political & fadeout scan across TXT/EPUB files")
    p_pol.add_argument("paths", nargs="+", type=Path)
    p_pol.add_argument("--terms", type=Path, default=None)
    p_pol.add_argument("--no-fadeout", action="store_true")
    p_pol.add_argument("--out", type=Path, default=None)

    p_aud = sub.add_parser(
        "audit-logs",
        help="Read-only batch anomaly miner & post-wash residual toxicity auditor for edit logs",
    )
    p_aud.add_argument("paths", nargs="+", type=Path)
    p_aud.add_argument("--reader-dir", type=Path, default=None)
    p_aud.add_argument("--report-dir", type=Path, default=None)
    p_aud.add_argument("--no-scan-readers", action="store_true")
    p_aud.add_argument("--max-findings-per-book", type=int, default=50)
    p_aud.add_argument("--format", choices=["json", "markdown"], default="json")
    p_aud.add_argument("--out", type=Path, default=None)
    p_aud.add_argument("--export-golden", type=Path, default=None)
    p_aud.add_argument("--max-golden-cases", type=int, default=100)
    p_aud.add_argument("--categories", nargs="+", default=None)
    p_aud.add_argument("--fail-on-high", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "triage":
        res = [triage_file(p).to_dict() for p in args.paths]
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "doctor":
        return _run_doctor(
            project_root=args.project_root,
            config_path=args.config,
            base_url=args.base_url,
            api_key=args.api_key,
            api_format=args.api_format,
            primary=args.primary,
            secondary=args.secondary,
            provider=args.group,
            dry_run=args.dry_run,
        )
    if args.cmd == "scan-policy":
        if args.out is not None:
            out_resolved = args.out.resolve()
            input_resolved = {p.resolve() for p in args.paths}
            same_inode = args.out.exists() and any(
                p.exists() and os.path.samefile(args.out, p) for p in args.paths
            )
            if out_resolved in input_resolved or same_inode:
                print(
                    f"Error: --out path '{args.out}' cannot match an input path.",
                    file=sys.stderr,
                )
                return 2
        res = [
            scan_path_policy(p, terms_path=args.terms, include_fadeout_hints=not args.no_fadeout)
            for p in args.paths
        ]
        payload = json.dumps(res, ensure_ascii=False, indent=2)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(payload + "\n", encoding="utf-8")
        print(payload)
        return 0
    if args.cmd == "epub-check":
        res = [
            check_and_repair_epub(p, args.out, strip_telegram_banner=args.strip_telegram).to_dict()
            for p in args.paths
        ]
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "audit-logs":
        return _run_audit_logs(
            paths=args.paths,
            reader_dir=args.reader_dir,
            report_dir=args.report_dir,
            scan_readers=not args.no_scan_readers,
            max_findings_per_book=args.max_findings_per_book,
            output_format=args.format,
            out_path=args.out,
            export_golden=args.export_golden,
            max_golden_cases=args.max_golden_cases,
            categories=args.categories,
            fail_on_high=args.fail_on_high,
        )
    if args.cmd == "wash":
        strict_v2 = args.strict_v2 or os.environ.get("NOVEL_WASH_V2_STRICT") == "1"
        try:
            slugs = _allocate_batch_slugs(args.paths)
            reserved_outputs: set[str] = set()
            for slug in slugs:
                targets = _output_paths(args.out, slug)
                _check_output_paths(targets, args.paths)
                for target in targets:
                    # Check both the planned location and its resolved alias,
                    # conservatively normalizing Unicode NFC and folding case for
                    # case/normalization-insensitive filesystems.
                    keys = {
                        _slug_collision_key(str(target.absolute())),
                        _slug_collision_key(str(target.resolve())),
                    }
                    if keys & reserved_outputs:
                        raise ValueError(f"Refusing colliding output path: {target}")
                    reserved_outputs.update(keys)
        except (ValueError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 2

        router = (
            None
            if args.no_model
            else LLMRouter(
                args.project_root,
                config_path=args.config,
                base_url=args.base_url,
                api_key=args.api_key,
                api_format=args.api_format,
            )
        )
        try:
            out = []
            for p, slug in zip(args.paths, slugs):
                out.append(
                    wash_book(
                        p,
                        project_root=args.project_root,
                        out_dir=args.out,
                        use_model=not args.no_model,
                        primary_model=args.primary,
                        secondary_model=args.secondary,
                        group_override=args.group,
                        force_full_rules=args.force_full_rules,
                        render_epub=not args.no_epub,
                        restore_harmony_with_llm=args.harmony_llm,
                        use_pools=args.use_pools,
                        router=router,
                        slug_override=slug,
                        report_sources=args.paths,
                        enable_harmony=args.enable_harmony,
                        strict_v2=strict_v2,
                    )
                )
            print(json.dumps(out, ensure_ascii=False, indent=2))
        finally:
            if router is not None:
                router.close()
        if strict_v2 and any(item["stats"]["llm_stats"].get("incomplete") is True for item in out):
            return EXIT_INCOMPLETE
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
