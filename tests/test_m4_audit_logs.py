"""Unit and integration tests for Milestone M4a: edit-log anomaly miner & residual toxicity auditor."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from novel_wash import audit_logs as audit_logs_mod, cli
from novel_wash.audit_logs import (
    AUDIT_CATEGORIES,
    AUDIT_SEVERITIES,
    AuditFinding,
    BatchAuditReport,
    BookAuditSummary,
    MAX_SAMPLE_CHARS,
    audit_edit_logs,
    export_golden_fixtures,
    format_audit_summary_markdown,
)
from novel_wash.contracts import (
    ChapterHealthSummary,
    ReportVerdict,
    STAGE_TIMING_KEYS_V1,
)
from novel_wash.edit_log import BookEditLog, EditOp, render_ai_edition, render_reader_edition
from novel_wash.profile import evaluate_wash_report, profile_book


def _write_book_artifacts(
    out_dir: Path,
    slug: str,
    orig_lines: list[str],
    edits: list[EditOp],
    *,
    proper_nouns: list[str] | None = None,
    review_queue: list[dict[str, Any]] | None = None,
    llm_stats: dict[str, Any] | None = None,
    extra_stats: dict[str, Any] | None = None,
    write_ai: bool = True,
    write_reader: bool = True,
    reader_override: str | None = None,
    write_source: bool = False,
) -> dict[str, Path]:
    """Helper to materialize realistic novel-wash artifacts under `out_dir`."""
    paths: dict[str, Path] = {}
    src_path = out_dir / "sources" / f"{slug}.txt"
    if write_source:
        src_path.parent.mkdir(parents=True, exist_ok=True)
        src_path.write_text("\n".join(orig_lines) + "\n", encoding="utf-8")
        paths["source"] = src_path

    approved_cnt = sum(1 for e in edits if e.status == "approved")
    review_cnt = sum(1 for e in edits if e.status == "review")
    rq = list(review_queue or [])
    stats: dict[str, Any] = {
        "encoding_detected": "utf-8",
        "lines_total": len(orig_lines),
        "total_approved_edits": approved_cnt,
        "total_review_edits": review_cnt,
        "review_queue_count": len(rq),
        "llm_stats": {
            "clean_safe_mode": False,
            "incomplete": False,
            "pua_llm_failures": 0,
            "harmony_llm_failures": 0,
            "harmony_failed_batches": 0,
            **(llm_stats or {}),
        },
        **(extra_stats or {}),
    }

    log = BookEditLog(
        source_file=str(src_path),
        source_sha256="a" * 64,
        encoding="utf-8",
        line_count=len(orig_lines),
        edits=edits,
        review_queue=rq,
        proper_nouns=list(proper_nouns or []),
        stats=stats,
    )
    log_path = out_dir / "edit_logs" / f"{slug}.edit_log.json"
    log.save(log_path)
    paths["log"] = log_path

    if write_ai:
        ai_path = out_dir / "ai" / f"{slug}.ai.txt"
        ai_path.parent.mkdir(parents=True, exist_ok=True)
        ai_path.write_text(render_ai_edition(orig_lines, edits, include_review=False), encoding="utf-8")
        paths["ai"] = ai_path

    if write_reader:
        reader_path = out_dir / "reader" / f"{slug}.reader.txt"
        reader_path.parent.mkdir(parents=True, exist_ok=True)
        txt = (
            reader_override
            if reader_override is not None
            else render_reader_edition(orig_lines, edits, include_review=False)
        )
        reader_path.write_text(txt, encoding="utf-8")
        paths["reader"] = reader_path

    return paths


def _del_op(line_num: int, line_text: str, sub: str, *, reason: str = "inline_noise") -> EditOp:
    st = line_text.index(sub)
    return EditOp(
        line=line_num,
        start=st,
        end=st + len(sub),
        op="del",
        before=sub,
        after="",
        tier="rule_sym",
        reason=reason,
        source="rule:test",
        status="approved",
    )


def _clear_op(line_num: int, line_text: str, *, reason: str = "group_soup") -> EditOp:
    return EditOp(
        line=line_num,
        start=0,
        end=len(line_text),
        op="clear_line",
        before=line_text,
        after="",
        tier="soup",
        reason=reason,
        source="rule:soup",
        status="approved",
    )


# ---- 1. Lexicon Collision Tests ----


@pytest.mark.parametrize(
    "orig_line,deleted_sub,expected_rule",
    [
        ("他在电脑上学习C语言编程。", "C", "lexicon_modern_token"),
        ("把重要资料拷贝到U盘里面。", "U", "lexicon_modern_token"),
        ("实验室意外泄露了T病毒样本。", "T", "lexicon_modern_token"),
        ("医生建议明天去做一个B超检查。", "B", "lexicon_modern_token"),
        ("他拿到了A级猎人评定证书。", "A", "lexicon_modern_token"),
        ("主板上的CPU温度已经飙升。", "CPU", "lexicon_modern_token"),
        ("酒店房间连不上WiFi信号。", "WiFi", "lexicon_modern_token"),
        ("后端采用socket.io推送实时消息。", ".io", "lexicon_modern_token"),
        ("服务运行在node.js环境之下。", ".js", "lexicon_modern_token"),
        ("属下参见伍大人，有急报呈上。", "伍", "lexicon_cjk_name_or_idiom"),
        ("张肆闻言微微一笑，摆了摆手。", "肆", "lexicon_cjk_name_or_idiom"),
        ("陆月怡轻轻合上折扇走了出去。", "月怡", "lexicon_cjk_name_or_idiom"),
        ("修行之道绝非一蹴而就之事。", "蹴", "lexicon_cjk_name_or_idiom"),
    ],
)
def test_lexicon_collision_with_surrounding_context(
    tmp_path: Path, orig_line: str, deleted_sub: str, expected_rule: str
) -> None:
    lines = ["第一章 序幕", orig_line, "正文继续推进，一切风平浪静。"]
    edit = _del_op(2, orig_line, deleted_sub)
    _write_book_artifacts(tmp_path, "lex_book", lines, [edit], write_ai=True, write_reader=True)

    report = audit_edit_logs(tmp_path)
    assert report.scanned_logs == 1
    assert report.flagged_books == 1
    lex = [f for f in report.anomalies if f.category == "lexicon_collision"]
    assert len(lex) == 1
    assert lex[0].rule_id == expected_rule
    assert lex[0].line == 2
    assert lex[0].severity == "high"
    assert len(lex[0].sample) <= MAX_SAMPLE_CHARS


def test_lexicon_collision_proper_nouns_and_clean_prose_recurrence(tmp_path: Path) -> None:
    lines = [
        "第一章 宗门风云",
        "慕容雪手持玄冥剑立于山巅。",
        "星陨阁的弟子们纷纷抬头望去。",
        "星陨阁建于千年前的古战场。",
        "星陨阁长老缓缓走下石阶。",
        "他推开了星陨阁的大门。",
        "集群运行在Kubernetes平台之上。",
        "运维团队升级了Kubernetes版本。",
        "所有节点接入Kubernetes调度器。",
        "今天排查Kubernetes网络故障。",
        "孤立词翠竹轩只出现过两次，这是第一次。",
        "翠竹轩在这里是第二次，之后被误删不算高频。",
        "翠竹轩被删除一次。",
    ]
    edits = [
        _del_op(2, lines[1], "冥"),           # collides with proper_nouns ["玄冥剑"]
        _del_op(6, lines[5], "陨"),           # collides with "星陨阁" (3x untouched in lines 3-5)
        _del_op(10, lines[9], "Kube"),        # collides with "Kubernetes" (3x untouched in lines 7-9)
        _del_op(13, lines[12], "轩"),         # "翠竹轩" appears only 2x untouched -> must NOT flag
    ]
    _write_book_artifacts(
        tmp_path,
        "proper_and_prose",
        lines,
        edits,
        proper_nouns=["玄冥剑", "慕容雪"],
        write_ai=True,
        write_reader=True,
    )

    report = audit_edit_logs(tmp_path)
    lex_by_line = {f.line: f for f in report.anomalies if f.category == "lexicon_collision"}
    assert lex_by_line[2].rule_id == "lexicon_proper_noun_collision"
    assert lex_by_line[6].rule_id == "lexicon_clean_prose_collision"
    assert "星陨阁" in lex_by_line[6].detail
    assert lex_by_line[10].rule_id == "lexicon_clean_prose_collision"
    assert "Kubernetes" in lex_by_line[10].detail
    assert 13 not in lex_by_line


def test_lexicon_collision_direct_token_without_ai_or_source(tmp_path: Path) -> None:
    """Even when neither ai.txt nor source_file exists, direct deletion of protected tokens is caught."""
    lines = ["占位第一行", "C语言与陆月怡和socket.io"]
    edits = [
        EditOp(line=2, start=0, end=3, op="del", before="C语言", after="", tier="rule_sym", reason="bad", source="test"),
        EditOp(line=2, start=4, end=7, op="del", before="陆月怡", after="", tier="rule_tier_r", reason="bad", source="test"),
        EditOp(line=2, start=8, end=17, op="del", before="socket.io", after="", tier="rule_sym", reason="bad", source="test"),
    ]
    _write_book_artifacts(tmp_path, "no_ctx", lines, edits, write_ai=False, write_reader=False, write_source=False)

    report = audit_edit_logs(tmp_path)
    rules = sorted(f.rule_id for f in report.anomalies if f.category == "lexicon_collision")
    assert rules == ["lexicon_cjk_name_or_idiom", "lexicon_modern_token", "lexicon_modern_token"]


def test_legitimate_watermark_deletions_have_zero_false_positives(tmp_path: Path) -> None:
    lines = [
        "第一章 初入江湖",
        "他缓步走进客栈月漪首发点了壶茶。",
        "窗外传来①②③④⑤的喧哗声。",
        "社会和^谐发展需要共同努力。",
        "老张壹贰叁肆伍走了过来。",
        "记住网址：www.biquge.com 免费阅读",
    ]
    edits = [
        _del_op(2, lines[1], "月漪首发", reason="yueyi_brand"),
        _del_op(3, lines[2], "①②③④⑤", reason="circled_noise"),
        _del_op(4, lines[3], "^", reason="word_internal_censor_symbol"),
        _del_op(5, lines[4], "壹贰叁肆伍", reason="financial_watermark"),
        _clear_op(6, lines[5], reason="site_ad_banner"),
    ]
    _write_book_artifacts(tmp_path, "clean_wash", lines, edits, write_ai=True, write_reader=True)

    report = audit_edit_logs(tmp_path)
    assert report.flagged_books == 0
    assert report.anomalies == ()
    assert all(v == 0 for v in report.findings_by_category.values())


# ---- 2. Name / Panel / Structural Damage Tests ----


def test_name_or_panel_damage_all_subtypes(tmp_path: Path) -> None:
    lines = [
        "第12章 风云再起",
        "第13章 新的征程 月漪首发",
        "【属性面板】",
        "角色状态：Lv.5 HP 100/100 MP 80/80",
        "那是二〇〇一年冬天发生的事情。",
        "卦象显示为乾卦䷀，大吉之兆。",
        "爱因斯坦写下了著名公式 E = mc^2。",
        "算法的时间复杂度达到了2^n级别。",
        "芯片制程精度已经缩小至5μm以内。",
        "她吓得跳了起来Σ(ŎдŎ|||)ﾉﾉ",
        "小猫眯起眼睛蹭了蹭(￣ω￣=)",
    ]
    edits = [
        _clear_op(1, lines[0]),                                   # heading wiped
        _del_op(2, lines[1], "月漪首发", reason="yueyi_brand"),     # legitimate ad strip on heading -> OK!
        _clear_op(3, lines[2]),                                   # panel header wiped
        _del_op(4, lines[3], "HP"),                               # LitRPG stat touched
        _del_op(5, lines[4], "〇〇"),                              # Chinese year touched
        _del_op(6, lines[5], "䷀"),                                # hexagram touched
        _del_op(7, lines[6], "mc^2"),                             # equation touched
        _del_op(8, lines[7], "^"),                                # exponent touched
        _del_op(9, lines[8], "μm"),                               # Greek unit touched
        _del_op(10, lines[9], "ŎдŎ"),                             # kaomoji 1 touched
        _clear_op(11, lines[10]),                                 # kaomoji 2 wiped
    ]
    _write_book_artifacts(tmp_path, "panel_book", lines, edits, write_ai=True, write_reader=True)

    report = audit_edit_logs(tmp_path)
    dmg = {f.line: f for f in report.anomalies if f.category == "name_or_panel_damage"}
    assert dmg[1].rule_id == "damage_chapter_heading"
    assert 2 not in dmg  # stripping trailing watermark on a chapter heading is safe
    assert dmg[3].rule_id == "damage_litrpg_panel"
    assert dmg[4].rule_id == "damage_litrpg_panel"
    assert dmg[5].rule_id == "damage_chinese_year"
    assert dmg[6].rule_id == "damage_hexagram"
    assert dmg[7].rule_id == "damage_math_science"
    assert dmg[8].rule_id == "damage_math_science"
    assert dmg[9].rule_id == "damage_math_science"
    assert dmg[10].rule_id == "damage_kaomoji"
    assert dmg[11].rule_id == "damage_kaomoji"
    # Ensure LitRPG HP deletion did NOT double-flag as lexicon_collision
    assert not any(f.category == "lexicon_collision" and f.line == 4 for f in report.anomalies)


def test_source_file_fallback_when_ai_missing(tmp_path: Path) -> None:
    """When ai.txt is absent, original context is safely reconstructed from source_file."""
    lines = ["他按下了Lv.5升级按钮。"]
    edits = [_del_op(1, lines[0], "Lv.5")]
    _write_book_artifacts(tmp_path, "src_only", lines, edits, write_ai=False, write_reader=False, write_source=True)

    report = audit_edit_logs(tmp_path)
    assert any(f.category == "name_or_panel_damage" and f.rule_id == "damage_litrpg_panel" for f in report.anomalies)


# ---- 3. Batch Density Outlier & WashReport Tests ----


def test_batch_density_outlier_iqr_and_pipeline_flags(tmp_path: Path) -> None:
    # 5 clean baseline books (edit_rate = 0.001..0.003 across 1000 lines)
    for idx, edit_cnt in enumerate((1, 2, 2, 3, 3), start=1):
        lines = [f"正常正文第{i}行。" for i in range(1, 1001)]
        edits = [
            EditOp(
                line=k,
                start=0,
                end=1,
                op="sub",
                before="正",
                after="正",
                tier="pua",
                reason="pua_decode",
                source="pua",
            )
            for k in range(1, edit_cnt + 1)
        ]
        _write_book_artifacts(
            tmp_path,
            f"clean_{idx}",
            lines,
            edits,
            write_ai=False,
            write_reader=False,
            llm_stats={"clean_safe_mode": True},
        )

    # 6th book: statistical IQR outlier (edit_rate = 0.05 < 0.15, approved_edits = 50 >= 20)
    outlier_lines = [f"正常正文第{i}行。" for i in range(1, 1001)]
    outlier_edits = [
        EditOp(
            line=k,
            start=0,
            end=1,
            op="sub",
            before="正",
            after="正",
            tier="pua",
            reason="pua_decode",
            source="pua",
        )
        for k in range(1, 51)
    ]
    _write_book_artifacts(
        tmp_path,
        "outlier_iqr",
        outlier_lines,
        outlier_edits,
        write_ai=False,
        write_reader=False,
        llm_stats={"clean_safe_mode": True},
    )

    # 7th book: absolute high_edit_rate (>= 0.15), incomplete=True, pua_llm_failures, harmony_failed_batches, high review ratio
    bad_lines = [f"正文第{i}行。" for i in range(1, 101)]
    _write_book_artifacts(
        tmp_path,
        "broken_book",
        bad_lines,
        [],
        write_ai=False,
        write_reader=False,
        llm_stats={
            "clean_safe_mode": False,
            "incomplete": True,
            "pua_llm_failures": 2,
            "harmony_failed_batches": 1,
        },
        extra_stats={
            "total_approved_edits": 25,
            "total_review_edits": 10,
            "review_queue_count": 5,
        },
    )

    # Attach canonical WashReport with verdict=quarantine to broken_book and fail to a separate book
    quarantine_lines = ["正常" + ("\ufffd" * 60)]
    q_prof = profile_book(quarantine_lines)
    q_report = evaluate_wash_report(
        input_sha256="a" * 64,
        output_sha256="b" * 64,
        encoding="utf-8",
        profile=q_prof,
        pre=q_prof.features,
        post=q_prof.features,
        decision_counts={"applied": 25, "review": 10},
        incomplete=True,
        stage_timings_ms=dict.fromkeys(STAGE_TIMING_KEYS_V1, 1.0),
        chapter_health=ChapterHealthSummary(chapters_scanned=10),
        tool_version="test",
    )
    assert q_report.verdict == ReportVerdict.QUARANTINE
    rep_dir = tmp_path / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "broken_book.wash_report.json").write_text(
        json.dumps(q_report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 8th book: fail wash_report
    _write_book_artifacts(tmp_path, "fail_report_book", ["正文行。"] * 50, [], write_ai=False, write_reader=False)
    pre_prof = profile_book(["正常正文。"])
    post_bad = dict(pre_prof.features, pua_count=3.0)
    f_report = evaluate_wash_report(
        input_sha256="a" * 64,
        output_sha256="c" * 64,
        encoding="utf-8",
        profile=pre_prof,
        pre=pre_prof.features,
        post=post_bad,
        decision_counts={"applied": 0, "review": 0},
        incomplete=False,
        stage_timings_ms=dict.fromkeys(STAGE_TIMING_KEYS_V1, 0.5),
        chapter_health=ChapterHealthSummary(chapters_scanned=5),
        tool_version="test",
    )
    assert f_report.verdict == ReportVerdict.FAIL
    (rep_dir / "fail_report_book.wash_report.json").write_text(
        json.dumps(f_report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = audit_edit_logs(tmp_path)
    by_slug = {b.book_slug: b for b in report.books}

    for idx in range(1, 6):
        assert by_slug[f"clean_{idx}"].findings == ()

    outlier_rules = {f.rule_id for f in by_slug["outlier_iqr"].findings}
    assert "batch_edit_rate_outlier" in outlier_rules

    broken_rules = {f.rule_id for f in by_slug["broken_book"].findings}
    assert {
        "high_edit_rate",
        "high_review_ratio",
        "incomplete_wash",
        "pua_llm_failures",
        "harmony_failed_batches",
        "wash_report_quarantine",
    }.issubset(broken_rules)
    assert by_slug["broken_book"].incomplete is True
    assert by_slug["broken_book"].report_verdict == "quarantine"

    fail_rules = {f.rule_id for f in by_slug["fail_report_book"].findings}
    assert "wash_report_fail" in fail_rules
    assert by_slug["fail_report_book"].report_verdict == "fail"


# ---- 4. Residual Toxicity Audit Tests ----


def test_residual_toxicity_on_reader_and_chapter_health(tmp_path: Path) -> None:
    # Book A: surviving deformed URL (fullwidth yeudusk)
    _write_book_artifacts(
        tmp_path,
        "deformed_url_book",
        ["第一章 启程", "普通正文。"],
        [],
        write_ai=False,
        write_reader=True,
        reader_override="第一章 启程\n\nｈｔｔｐｓ://ｗｗｗ.ｙｅｕｄｕｓｋ.ｃｏｍ\n正常正文继续。\n",
    )

    # Book B: surviving PUA + U+FFFD + 3 piracy URLs
    _write_book_artifacts(
        tmp_path,
        "toxic_reader",
        ["正文。"],
        [],
        write_ai=False,
        write_reader=True,
        reader_override=(
            "正文第一行出现私用区\ue001字符。\n"
            "第二行残留替换符\ufffd无法阅读。\n"
            "www.alpha-novel.com\n"
            "www.beta-novel.net\n"
            "www.gamma-novel.org\n"
        ),
    )

    # Book C: chapter health defects stored in edit_log.stats.chapter_health
    ch = ChapterHealthSummary(
        chapters_scanned=10,
        stub_chapters=(2, 3),
        truncated_chapters=(5,),
        splice_suspect_chapters=(8, 9),
    )
    _write_book_artifacts(
        tmp_path,
        "health_defect_book",
        ["正文。"],
        [],
        write_ai=False,
        write_reader=True,
        reader_override="第一章 正常\n\n这是一段干净的正文，提到了socket.io技术。\n",
        extra_stats={"chapter_health": ch.to_dict()},
    )

    # Book D: completely clean reader (including socket.io without protocol) -> 0 findings!
    _write_book_artifacts(
        tmp_path,
        "spotless_book",
        ["第一章 晴空", "阳光洒在书桌上，他在笔记里写下socket.io框架介绍。"],
        [],
        write_ai=False,
        write_reader=True,
        extra_stats={"chapter_health": ChapterHealthSummary(chapters_scanned=1).to_dict()},
    )

    report = audit_edit_logs(tmp_path)
    by_slug = {b.book_slug: b for b in report.books}

    deformed_rules = {f.rule_id for f in by_slug["deformed_url_book"].findings}
    assert "residual_attack_deformed_url" in deformed_rules
    assert all(f.category == "residual_toxicity" for f in by_slug["deformed_url_book"].findings)

    toxic_rules = {f.rule_id for f in by_slug["toxic_reader"].findings}
    assert {"residual_pua", "residual_replacement_char", "residual_url_lines"}.issubset(toxic_rules)

    health_rules = {f.rule_id for f in by_slug["health_defect_book"].findings}
    assert {"chapter_health_stub", "chapter_health_truncated", "chapter_health_splice"} == health_rules

    assert by_slug["spotless_book"].findings == ()

    # Verify scan_readers=False skips reader-text scanning while retaining chapter_health metadata checks
    no_scan = audit_edit_logs(tmp_path, scan_readers=False)
    no_scan_by_slug = {b.book_slug: b for b in no_scan.books}
    assert no_scan_by_slug["deformed_url_book"].findings == ()
    assert no_scan_by_slug["toxic_reader"].findings == ()
    assert {f.rule_id for f in no_scan_by_slug["health_defect_book"].findings} == {
        "chapter_health_stub",
        "chapter_health_truncated",
        "chapter_health_splice",
    }


# ---- 5. Corrupt JSON Resilience & Discovery Modes ----


def test_corrupt_edit_log_and_corrupt_wash_report_resilience(tmp_path: Path) -> None:
    logs_dir = tmp_path / "edit_logs"
    logs_dir.mkdir(parents=True)
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True)

    # Corrupt syntax JSON
    (logs_dir / "broken_json.edit_log.json").write_text("{not valid json", encoding="utf-8")
    # Valid JSON but wrong root type
    (logs_dir / "wrong_type.edit_log.json").write_text("[]", encoding="utf-8")
    # Valid edit log with a corrupt sibling wash report
    _write_book_artifacts(tmp_path, "valid_book", ["正常一行。"], [], write_ai=False, write_reader=True)
    (reports_dir / "valid_book.wash_report.json").write_text("{bad report", encoding="utf-8")

    # Test passing edit_logs subdir directly (auto-discovers sibling reports/ and reader/)
    report = audit_edit_logs(logs_dir)
    assert report.scanned_logs == 3
    by_slug = {b.book_slug: b for b in report.books}

    for slug in ("broken_json", "wrong_type"):
        assert len(by_slug[slug].findings) == 1
        f = by_slug[slug].findings[0]
        assert f.category == "density_outlier"
        assert f.severity == "high"
        assert f.rule_id == "corrupt_edit_log"

    assert any(f.rule_id == "corrupt_wash_report" for f in by_slug["valid_book"].findings)

    # Test explicit sequence of paths
    explicit = audit_edit_logs(
        [logs_dir / "broken_json.edit_log.json", logs_dir / "valid_book.edit_log.json"],
        report_dir=reports_dir,
    )
    assert explicit.scanned_logs == 2


# ---- 6. Golden Fixtures Export & Markdown Formatting ----


def test_export_golden_fixtures_dedup_filtering_and_line_separators(tmp_path: Path) -> None:
    # Construct report with duplicates, low severity, and U+2028/U+2029 characters
    f_dup1 = AuditFinding(
        book_slug="book_a",
        source_file="a.txt",
        category="lexicon_collision",
        severity="high",
        rule_id="lexicon_modern_token",
        line=10,
        sample="他用C语言\u2028写代码\u2029很快",
        detail="Deleted 'C' inside 'C语言'\u2028",
    )
    f_dup2 = AuditFinding(
        book_slug="book_b",
        source_file="b.txt",
        category="lexicon_collision",
        severity="high",
        rule_id="lexicon_modern_token",
        line=25,
        sample="他用C语言\u2028写代码\u2029很快",  # exact duplicate (category, rule_id, sample, detail)
        detail="Deleted 'C' inside 'C语言'\u2028",
    )
    f_med = AuditFinding(
        book_slug="book_a",
        source_file="a.txt",
        category="name_or_panel_damage",
        severity="medium",
        rule_id="damage_kaomoji",
        line=30,
        sample="(￣ω￣=)",
        detail="Kaomoji damaged",
    )
    f_low = AuditFinding(
        book_slug="book_a",
        source_file="a.txt",
        category="density_outlier",
        severity="low",
        rule_id="minor_note",
        line=None,
        sample="minor",
        detail="Should be skipped by export_golden_fixtures",
    )
    report = BatchAuditReport(
        scanned_logs=2,
        flagged_books=2,
        findings_by_category={
            "lexicon_collision": 2,
            "name_or_panel_damage": 1,
            "density_outlier": 1,
            "residual_toxicity": 0,
        },
        findings_by_severity={"high": 2, "medium": 1, "low": 1},
        top_deleted_tokens=[{"token": "C|test`", "count": 5, "books": 2}],
        books=(
            BookAuditSummary(
                book_slug="book_a",
                log_path="a.edit_log.json",
                report_path=None,
                reader_path=None,
                lines_total=100,
                approved_edits=5,
                review_edits=0,
                review_queue_count=0,
                edit_rate=0.05,
                incomplete=False,
                report_verdict=None,
                findings=(f_dup1, f_med, f_low),
                top_reasons={"inline_noise": 5},
            ),
            BookAuditSummary(
                book_slug="book_b",
                log_path="b.edit_log.json",
                report_path=None,
                reader_path=None,
                lines_total=100,
                approved_edits=1,
                review_edits=0,
                review_queue_count=0,
                edit_rate=0.01,
                incomplete=False,
                report_verdict=None,
                findings=(f_dup2,),
                top_reasons={"inline_noise": 1},
            ),
        ),
        anomalies=(f_dup1, f_dup2, f_med, f_low),
    )

    # JSON export: dedup drops f_dup2, severity filter drops f_low -> 2 cases
    json_out = tmp_path / "fixtures" / "golden.json"
    count = export_golden_fixtures(report, json_out)
    assert count == 2
    assert not list(json_out.parent.glob(".nw_tmp_*"))

    raw_json = json_out.read_text(encoding="utf-8")
    assert "\u2028" not in raw_json
    assert "\u2029" not in raw_json
    assert "\\u2028" in raw_json
    assert "\\u2029" in raw_json

    loaded = json.loads(raw_json)
    assert len(loaded) == 2
    assert loaded[0]["sample"] == "他用C语言\u2028写代码\u2029很快"
    for case in loaded:
        assert {
            "book_slug",
            "category",
            "rule_id",
            "line",
            "sample",
            "detail",
            "expected_behavior",
        }.issubset(case.keys())
        assert case["expected_behavior"]

    # JSONL export + category filtering
    jsonl_out = tmp_path / "fixtures" / "golden.jsonl"
    jsonl_count = export_golden_fixtures(report, jsonl_out, categories=["name_or_panel_damage"])
    assert jsonl_count == 1
    jsonl_lines = jsonl_out.read_text(encoding="utf-8").splitlines()
    assert len(jsonl_lines) == 1
    parsed_line = json.loads(jsonl_lines[0])
    assert parsed_line["category"] == "name_or_panel_damage"
    assert parsed_line["rule_id"] == "damage_kaomoji"

    # max_cases limit
    capped_out = tmp_path / "fixtures" / "capped.json"
    assert export_golden_fixtures(report, capped_out, max_cases=1) == 1

    # Serialization & Markdown formatting sanity
    report_dict = report.to_dict()
    assert json.loads(json.dumps(report_dict, ensure_ascii=False))["scanned_logs"] == 2

    md = format_audit_summary_markdown(report)
    assert "# Novel-Wash Edit Log Audit Summary" in md
    assert "| `lexicon_collision` | 2 |" in md
    assert "| `high` | 2 |" in md
    assert "book_a" in md
    assert "C\\|test'" in md  # escaped pipe and backtick in Markdown cell


def test_format_audit_summary_markdown_empty_batch(tmp_path: Path) -> None:
    report = audit_edit_logs(tmp_path)
    assert report.scanned_logs == 0
    assert report.flagged_books == 0
    assert set(report.findings_by_category) == set(AUDIT_CATEGORIES)
    assert set(report.findings_by_severity) == set(AUDIT_SEVERITIES)
    md = format_audit_summary_markdown(report)
    assert "_No deleted tokens recorded._" in md
    assert "_No flagged books._" in md


# ---- 7. Performance & ReDoS Sanity ----


def test_redos_and_long_line_performance_sanity(tmp_path: Path) -> None:
    pathological_lines = [
        "(" * 50_000 + "a" + ")" * 50_000,
        "A" * 50_000 + "=" + "B" * 50_000,
        "a^" * 30_000 + "z",
        "他" * 40_000 + "C语言" + "啊" * 20_000,
    ]
    edits = [
        _clear_op(1, pathological_lines[0]),
        _clear_op(2, pathological_lines[1]),
        _clear_op(3, pathological_lines[2]),
        _del_op(4, pathological_lines[3], "C"),
    ]
    _write_book_artifacts(
        tmp_path,
        "huge_lines",
        pathological_lines,
        edits,
        write_ai=True,
        write_reader=True,
        reader_override=("正常" * 30_000) + "\n" + ("(" * 40_000) + "\n",
    )

    t0 = time.perf_counter()
    report = audit_edit_logs(tmp_path)
    elapsed = time.perf_counter() - t0

    assert elapsed < 2.0, f"Pathological long-line audit took too long: {elapsed:.3f}s"
    assert any(f.category == "lexicon_collision" and f.line == 4 for f in report.anomalies)
    assert all(len(f.sample) <= MAX_SAMPLE_CHARS for f in report.anomalies)


def test_top_deleted_tokens_and_batch_scale_determinism(tmp_path: Path) -> None:
    # 200 synthetic books with recurring deleted watermark tokens to verify scale & aggregation
    logs_dir = tmp_path / "edit_logs"
    logs_dir.mkdir(parents=True)
    for i in range(200):
        payload = {
            "source_file": f"book_{i:03d}.txt",
            "source_sha256": "0" * 64,
            "encoding": "utf-8",
            "line_count": 500,
            "proper_nouns": [],
            "stats": {
                "lines_total": 500,
                "total_approved_edits": 2,
                "total_review_edits": 0,
                "review_queue_count": 0,
                "llm_stats": {"clean_safe_mode": True, "incomplete": False},
            },
            "edits": [
                {
                    "line": 10,
                    "start": 4,
                    "end": 6,
                    "op": "del",
                    "before": "月漪",
                    "after": "",
                    "tier": "rule_sym",
                    "reason": "yueyi_brand",
                    "source": "rule",
                    "status": "approved",
                    "confidence": 1.0,
                },
                {
                    "line": 20,
                    "start": 2,
                    "end": 4,
                    "op": "del",
                    "before": "月漪" if i % 2 == 0 else "①②",
                    "after": "",
                    "tier": "rule_sym",
                    "reason": "yueyi_brand" if i % 2 == 0 else "circled_noise",
                    "source": "rule",
                    "status": "approved",
                    "confidence": 1.0,
                },
            ],
            "review_queue": [],
        }
        (logs_dir / f"book_{i:03d}.edit_log.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

    t0 = time.perf_counter()
    r1 = audit_edit_logs(tmp_path, scan_readers=False)
    elapsed = time.perf_counter() - t0
    r2 = audit_edit_logs(tmp_path, scan_readers=False)

    assert elapsed < 3.0, f"200-log batch audit took too long: {elapsed:.3f}s"
    assert r1 == r2
    assert r1.scanned_logs == 200
    assert r1.flagged_books == 0
    assert r1.top_deleted_tokens[0] == {"token": "月漪", "count": 300, "books": 200}
    assert r1.top_deleted_tokens[1] == {"token": "①②", "count": 100, "books": 100}


def test_aligned_reader_fallback_and_validation(tmp_path: Path) -> None:
    # Reader-only fallback (no ai.txt, no source_file, no headings/clears) reconstructs surrounding context
    lines = ["他熟练掌握C语言开发。", "另一行完全正常的句子。"]
    edits = [_del_op(1, lines[0], "C")]
    _write_book_artifacts(
        tmp_path,
        "reader_only",
        lines,
        edits,
        write_ai=False,
        write_reader=True,
        write_source=False,
    )
    # Empty reader file should not crash or falsely flag
    _write_book_artifacts(
        tmp_path,
        "empty_reader",
        [],
        [],
        write_ai=False,
        write_reader=True,
        reader_override="",
    )

    report = audit_edit_logs(tmp_path)
    by_slug = {b.book_slug: b for b in report.books}
    assert any(
        f.category == "lexicon_collision" and f.rule_id == "lexicon_modern_token"
        for f in by_slug["reader_only"].findings
    )
    assert by_slug["empty_reader"].findings == ()

    with pytest.raises(ValueError):
        AuditFinding("b", "s", "bad_cat", "high", "r", None, "x", "d")
    with pytest.raises(ValueError):
        AuditFinding("b", "s", "lexicon_collision", "critical", "r", None, "x", "d")
    with pytest.raises(ValueError):
        audit_edit_logs(tmp_path, max_findings_per_book=-1)
    with pytest.raises(FileNotFoundError):
        audit_edit_logs(tmp_path / "does_not_exist")
    with pytest.raises(ValueError):
        export_golden_fixtures(report, tmp_path / "out.json", max_cases=-5)


def test_max_findings_per_book_cap_preserves_high_severity_and_book_level(tmp_path: Path) -> None:
    lines = [f"第{i}行使用C语言编写程序。" for i in range(1, 31)]
    edits = [_del_op(i, lines[i - 1], "C") for i in range(1, 31)]
    _write_book_artifacts(
        tmp_path,
        "capped_book",
        lines,
        edits,
        write_ai=True,
        write_reader=True,
        llm_stats={"incomplete": True},
    )

    report = audit_edit_logs(tmp_path, max_findings_per_book=5)
    assert len(report.books[0].findings) == 5
    assert len(report.anomalies) == 5
    # Book-level incomplete_wash (density_outlier, priority 0) is preserved ahead of line-level lexicon collisions
    assert any(f.rule_id == "incomplete_wash" for f in report.books[0].findings)
    assert sum(report.findings_by_category.values()) == len(report.anomalies)
    assert sum(report.findings_by_severity.values()) == len(report.anomalies)


# ---- 8. Round 2 Regression Tests (P0-1..P2-3) ----


def test_p0_1_long_slug_no_enametoolong_and_hashed_report_discovery(tmp_path: Path) -> None:
    # 240-byte slug: `<slug>.edit_log.json` is 254B (valid), `<slug>.wash_report.json` would be 257B (>255B -> ENAMETOOLONG).
    long_slug = "a" * 240
    _write_book_artifacts(tmp_path, long_slug, ["第一章 开始", "正常正文。"], [], write_ai=False, write_reader=True)

    # Create hashed wash_report.json matching cli._report_path convention
    suffix = "_" + hashlib.sha256(long_slug.encode("utf-8")).hexdigest()[:16]
    max_rep_slug = 255 - len(".wash_report.json".encode("utf-8"))
    hashed_name = f"{long_slug[: max_rep_slug - len(suffix)]}{suffix}.wash_report.json"
    assert len(hashed_name.encode("utf-8")) <= 255
    rep_dir = tmp_path / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / hashed_name).write_text(
        json.dumps({"verdict": "fail", "reasons": ["increased_pua_count"], "incomplete": False}),
        encoding="utf-8",
    )

    report = audit_edit_logs(tmp_path)
    assert report.scanned_logs == 1
    book = report.books[0]
    assert book.book_slug == long_slug
    assert book.report_path == str(rep_dir / hashed_name)
    assert book.report_verdict == "fail"
    assert any(f.rule_id == "wash_report_fail" for f in book.findings)

    # Even a 250-byte stem on a non-standard filename must not crash with ENAMETOOLONG on reader/report probing.
    ultra_path = tmp_path / "flat" / ("b" * 250 + ".json")
    ultra_path.parent.mkdir(parents=True, exist_ok=True)
    ultra_path.write_text(
        json.dumps({"source_file": "x.txt", "line_count": 1, "edits": [], "stats": {}}),
        encoding="utf-8",
    )
    ultra_report = audit_edit_logs([ultra_path])
    assert ultra_report.scanned_logs == 1
    assert ultra_report.books[0].findings == ()


@pytest.mark.parametrize(
    "bad_report_text",
    [
        # profile.attacks is null -> previously triggered unhandled AttributeError inside WashReport.from_dict
        json.dumps(
            {
                "schema": "wash_report/2",
                "contract_version": 1,
                "verdict": "pass",
                "profile": {"attacks": None, "protections": [], "route": "safe", "features": {}},
                "pre": {},
                "post": {},
            }
        ),
        # profile is a list instead of object
        json.dumps(
            {
                "schema": "wash_report/2",
                "contract_version": 1,
                "verdict": "pass",
                "profile": [],
            }
        ),
        # NaN in features -> must be rejected as corrupt_wash_report, never silently degraded to pass
        '{"schema": "wash_report/2", "verdict": "pass", "pre": {"pua_count": NaN}, "post": {}}',
        # Incomplete structured report with verdict="pass" but broken structure
        json.dumps({"verdict": "pass", "pre": {"pua_count": 0.0}, "post": "broken"}),
    ],
)
def test_p0_2_malformed_structured_wash_report_flags_corrupt_instead_of_crash_or_pass(
    tmp_path: Path, bad_report_text: str
) -> None:
    _write_book_artifacts(tmp_path, "book_wr", ["正常一行。"], [], write_ai=False, write_reader=False)
    rep_dir = tmp_path / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "book_wr.wash_report.json").write_text(bad_report_text, encoding="utf-8")

    report = audit_edit_logs(tmp_path)
    book = report.books[0]
    assert book.report_verdict is None
    assert any(f.rule_id == "corrupt_wash_report" and f.category == "density_outlier" for f in book.findings)


def test_p1_1_batch_outlier_iqr_zero_rate_floor(tmp_path: Path) -> None:
    # 4 completely clean books (edit_rate=0.0) + 1 normal washed book (30 edits / 3000 lines = 0.01 < 0.03 floor)
    for i in range(4):
        _write_book_artifacts(
            tmp_path,
            f"zero_{i}",
            ["正文。"] * 1000,
            [],
            write_ai=False,
            write_reader=False,
            llm_stats={"clean_safe_mode": True},
        )
    _write_book_artifacts(
        tmp_path,
        "mild_washed",
        ["正文。"] * 3000,
        [],
        write_ai=False,
        write_reader=False,
        llm_stats={"clean_safe_mode": False},
        extra_stats={"total_approved_edits": 30},
    )

    rep_mild = audit_edit_logs(tmp_path)
    assert rep_mild.flagged_books == 0
    assert rep_mild.anomalies == ()

    # Now add a genuine 5% outlier book (50 edits / 1000 lines = 0.05 > 0.03 floor)
    _write_book_artifacts(
        tmp_path,
        "true_outlier",
        ["正文。"] * 1000,
        [],
        write_ai=False,
        write_reader=False,
        llm_stats={"clean_safe_mode": False},
        extra_stats={"total_approved_edits": 50},
    )
    rep_out = audit_edit_logs(tmp_path)
    by_slug = {b.book_slug: b for b in rep_out.books}
    assert by_slug["mild_washed"].findings == ()
    assert len(by_slug["true_outlier"].findings) == 1
    f = by_slug["true_outlier"].findings[0]
    assert f.rule_id == "batch_edit_rate_outlier"
    assert f.severity == "medium"


def test_p1_2_legitimate_ad_url_watermark_deletions_exempt_across_all_rules(tmp_path: Path) -> None:
    lines = [
        "他笑着说道（加QQ群123456789）随后转身离开。",
        "免费VIP章节请访问www.biquge.com获取更新。",
        "下载APP免费阅读，精彩不容错过。",
        "最新章节请看https://www.biquge.com/index.html马上阅读。",
        "加Q号123456789进外群，更多资源等你。",
        "零点看书首发，欢迎收藏本站。",
        "免费外群聊123456，进群领福利。",
        "手机阅读体验更佳。",
        "请收藏本书以防走丢。",
        "最新网址yeudusk.com永久有效。",
        "壹贰叁肆意气风发地走上擂台。",
        "加群¹²³⁴⁵⁶⁷⁸领取全本。",
        "点击查看https://www.biquge.com/book?id=1234&page=2详情。",
        "插图[img=100,200]https://a.com/x.jpg[/img]在这里。",
        "备用站点(www•biquge•com)随时访问。",
        "第13章 新的征程 壹贰叁肆伍",
        "第14章 新的征程 yeudusk.com",
        "第15章 新的征程 加群123456",
        "第16章 新的征程   ",
        "第17章 新的征程（月漪首发）",
    ]
    edits = [
        _del_op(1, lines[0], "（加QQ群123456789）"),
        _del_op(2, lines[1], "免费VIP章节请访问www.biquge.com"),
        _del_op(3, lines[2], "下载APP免费阅读，"),
        _del_op(4, lines[3], "https://www.biquge.com/index.html"),
        _del_op(5, lines[4], "加Q号123456789进外群，"),
        _del_op(6, lines[5], "零点看书首发，"),
        _del_op(7, lines[6], "免费外群聊123456，"),
        _del_op(8, lines[7], "手机阅读"),
        _del_op(9, lines[8], "请收藏"),
        _del_op(10, lines[9], "yeudusk.com"),
        _del_op(11, lines[10], "壹贰叁肆"),
        _del_op(12, lines[11], "¹²³⁴⁵⁶⁷⁸"),
        _del_op(13, lines[12], "https://www.biquge.com/book?id=1234&page=2"),
        _del_op(14, lines[13], "[img=100,200]https://a.com/x.jpg[/img]"),
        _del_op(15, lines[14], "(www•biquge•com)"),
        _del_op(16, lines[15], " 壹贰叁肆伍"),
        _del_op(17, lines[16], " yeudusk.com"),
        _del_op(18, lines[17], " 加群123456"),
        _del_op(19, lines[18], "   "),
        _del_op(20, lines[19], "月漪首发"),
    ]
    # Also test partial sub-span deletion inside a full URL (`index.html`) on line 21
    lines.append("请看https://www.biquge.com/book/999/index.html谢谢。")
    edits.append(_del_op(21, lines[20], "index.html"))
    # Also test clear_line on URL query / BBCode / superscript group / bullet domain lines
    lines.extend(
        [
            "https://www.biquge.com/book?id=1234&page=2",
            "[img=100,200]https://a.com/x.jpg[/img]",
            "加群¹²³⁴⁵⁶⁷⁸",
            "(www•biquge•com)",
        ]
    )
    edits.extend(
        [
            _clear_op(22, lines[21]),
            _clear_op(23, lines[22]),
            _clear_op(24, lines[23]),
            _clear_op(25, lines[24]),
        ]
    )

    # Pad with clean prose lines so 24 edits do not trigger book-level high_edit_rate (>=0.15)
    lines.extend([f"这是第{i}段干净的正文叙述。" for i in range(200)])

    _write_book_artifacts(
        tmp_path,
        "ads_only",
        lines,
        edits,
        proper_nouns=["手机阅读", "请收藏"],
        write_ai=True,
        write_reader=True,
        reader_override="第一章 正常\n\n干净正文。\n",
    )

    report = audit_edit_logs(tmp_path)
    assert report.anomalies == (), f"Unexpected false positives: {report.anomalies}"


def test_p1_2_heading_title_wipe_and_genuine_prose_still_flagged(tmp_path: Path) -> None:
    lines = [
        "第13章 新的征程 月漪首发",
        "他打开QQ聊天窗口，又记下好友的QQ号。",
        "他是酒店VIP客户，刚订阅了VIP章节。",
        "手机里装了个APP，钟声在零点敲响。",
        "他在班级群聊里打开index.html文件。",
        "他精通C语言月漪首发并写出内核。",
        "那年是壹玖玖捌年春天。",
        "房间面积足有20m²，算力达到10⁶次。",
        "她露出呆萌表情(•_•)看着对方。",
    ]
    edits = [
        _del_op(1, lines[0], "新的征程 月漪首发"),     # wiped title + ad -> MUST flag damage_chapter_heading!
        _del_op(2, lines[1], "QQ"),                    # prose QQ -> MUST flag lexicon_modern_token!
        _del_op(3, lines[2], "VIP"),                   # prose VIP -> MUST flag lexicon_modern_token!
        _del_op(4, lines[3], "零点"),                  # prose 零点 -> MUST flag lexicon_cjk_name_or_idiom!
        _del_op(5, lines[4], "index.html"),            # prose index.html -> MUST flag lexicon_modern_token!
        _del_op(6, lines[5], "C语言月漪首发"),         # over-greedy deletion swallowing C语言 -> MUST flag!
        _del_op(7, lines[6], "壹玖玖捌"),              # uppercase Chinese year -> MUST flag damage_chinese_year!
        _del_op(8, lines[7], "²"),                     # valid superscript m² -> MUST flag damage_math_science!
        _del_op(9, lines[8], "(•_•)"),                 # genuine kaomoji -> MUST flag damage_kaomoji!
    ]
    _write_book_artifacts(tmp_path, "true_damage", lines, edits, write_ai=True, write_reader=True)

    report = audit_edit_logs(tmp_path)
    by_line = {f.line: (f.category, f.rule_id) for f in report.anomalies}
    assert by_line[1] == ("name_or_panel_damage", "damage_chapter_heading")
    assert by_line[2] == ("lexicon_collision", "lexicon_modern_token")
    assert by_line[3] == ("lexicon_collision", "lexicon_modern_token")
    assert by_line[4] == ("lexicon_collision", "lexicon_cjk_name_or_idiom")
    assert by_line[5] == ("lexicon_collision", "lexicon_modern_token")
    assert by_line[6] == ("lexicon_collision", "lexicon_modern_token")
    assert by_line[7] == ("name_or_panel_damage", "damage_chinese_year")
    assert by_line[8] == ("name_or_panel_damage", "damage_math_science")
    assert by_line[9] == ("name_or_panel_damage", "damage_kaomoji")


def test_p1_3_zero_width_and_noop_edits_not_flagged(tmp_path: Path) -> None:
    lines = [
        "第12章 风云再起",
        "属性面板：Lv.5 HP 100/100",
        "二〇〇一年 ䷀ E = mc^2 (￣ω￣=)",
    ]
    edits = [
        EditOp(line=1, start=3, end=3, op="del", before="", after="", tier="rule_sym", reason="zero_w", source="test"),
        EditOp(line=2, start=5, end=5, op="ins", before="", after=" ", tier="rule_sym", reason="ins", source="test"),
        EditOp(
            line=3,
            start=1,
            end=3,
            op="sub",
            before="〇〇",
            after="〇〇",
            tier="harmony",
            reason="noop_sub",
            source="test",
        ),
    ]
    _write_book_artifacts(tmp_path, "zero_noop", lines, edits, write_ai=True, write_reader=True)

    report = audit_edit_logs(tmp_path)
    assert report.anomalies == ()


@pytest.mark.parametrize(
    "bad_payload_text",
    [
        json.dumps({"source_file": "a.txt", "line_count": 1, "edits": [], "stats": []}),
        json.dumps({"source_file": "a.txt", "line_count": 1, "edits": [{"line": 1, "op": 123, "before": "x"}], "stats": {}}),
        json.dumps({"source_file": "a.txt", "line_count": 1, "edits": [{"line": 1, "op": "del", "before": None}], "stats": {}}),
        json.dumps({"source_file": "a.txt", "line_count": 1, "edits": [{"line": 1, "op": "del", "before": "x", "status": None}], "stats": {}}),
        json.dumps({"source_file": "a.txt", "line_count": 1, "edits": [{"line": 1, "op": "del", "before": "x", "reason": 99}], "stats": {}}),
        json.dumps({"source_file": "a.txt", "line_count": 1, "edits": [{"line": 1, "op": "del", "before": "x", "tier": []}], "stats": {}}),
        json.dumps({"source_file": "a.txt", "line_count": 1, "edits": [{"line": 1, "op": "del", "before": "x", "confidence": True}], "stats": {}}),
        '{"source_file": "a.txt", "line_count": 1, "edits": [{"line": 1, "op": "del", "before": "x", "confidence": NaN}], "stats": {}}',
    ],
)
def test_p2_1_strict_edit_log_field_validation(tmp_path: Path, bad_payload_text: str) -> None:
    log_path = tmp_path / "edit_logs" / "malformed.edit_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(bad_payload_text, encoding="utf-8")

    report = audit_edit_logs(tmp_path)
    assert report.scanned_logs == 1
    assert len(report.anomalies) == 1
    assert report.anomalies[0].rule_id == "corrupt_edit_log"
    assert report.anomalies[0].severity == "high"


def test_p2_2_export_golden_fixtures_category_validation_and_detail_determinism(tmp_path: Path) -> None:
    f1 = AuditFinding("b", "b.txt", "lexicon_collision", "high", "lexicon_modern_token", 5, "C语言和U盘", "Deleted 'C'")
    f2 = AuditFinding("b", "b.txt", "lexicon_collision", "high", "lexicon_modern_token", 5, "C语言和U盘", "Deleted 'U'")
    r_fwd = BatchAuditReport(1, 1, {}, {}, [], (), (f1, f2))
    r_rev = BatchAuditReport(1, 1, {}, {}, [], (), (f2, f1))

    with pytest.raises(ValueError):
        export_golden_fixtures(r_fwd, tmp_path / "bad_str.json", categories="lexicon_collision")
    with pytest.raises(ValueError):
        export_golden_fixtures(r_fwd, tmp_path / "bad_cat.json", categories=["nonexistent_category"])

    p1 = tmp_path / "det1.json"
    p2 = tmp_path / "det2.json"
    assert export_golden_fixtures(r_fwd, p1) == 2
    assert export_golden_fixtures(r_rev, p2) == 2
    # Byte-for-byte identical regardless of input anomaly order
    assert p1.read_text(encoding="utf-8") == p2.read_text(encoding="utf-8")


def test_p2_3_unreadable_reader_and_explicit_dir_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_book_artifacts(
        tmp_path,
        "book_iso",
        ["正文。"],
        [],
        write_ai=False,
        write_reader=True,
        reader_override="残留私用区\ue001字符。\n",
    )
    rep_dir = tmp_path / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "book_iso.wash_report.json").write_text(
        json.dumps({"verdict": "fail", "reasons": ["increased_pua_count"]}), encoding="utf-8"
    )

    # Explicit empty reader_dir / report_dir MUST NOT fall back to tmp_path/reader or tmp_path/reports!
    empty_readers = tmp_path / "empty_readers"
    empty_reports = tmp_path / "empty_reports"
    empty_readers.mkdir()
    empty_reports.mkdir()
    iso_report = audit_edit_logs(tmp_path, reader_dir=empty_readers, report_dir=empty_reports)
    assert iso_report.books[0].reader_path is None
    assert iso_report.books[0].report_path is None
    assert iso_report.anomalies == ()

    # Oversized reader file (> _MAX_SOURCE_FILE_BYTES, while edit_log stays under cap) -> emits unreadable_reader_file
    reader_file = tmp_path / "reader" / "book_iso.reader.txt"
    reader_file.write_text("正常正文。" * 1000 + "\n", encoding="utf-8")
    monkeypatch.setattr(audit_logs_mod, "_MAX_SOURCE_FILE_BYTES", 4096)
    big_report = audit_edit_logs(tmp_path, report_dir=empty_reports)
    assert any(
        f.rule_id == "unreadable_reader_file" and f.severity == "medium" for f in big_report.books[0].findings
    )
    monkeypatch.undo()

    # PermissionError (chmod 000) on existing reader file -> emits unreadable_reader_file finding
    if os.geteuid() != 0:
        reader_file.chmod(0o000)
        try:
            perm_report = audit_edit_logs(tmp_path, report_dir=empty_reports)
            assert any(
                f.rule_id == "unreadable_reader_file" and f.severity == "medium"
                for f in perm_report.books[0].findings
            )
        finally:
            reader_file.chmod(0o644)


# ---- 9. Round 3 Regression Tests (R2-1, R2-2, R2-3) ----


def test_r2_1_aspnet_not_exempted_as_bare_ad_domain(tmp_path: Path) -> None:
    lines = [
        "后端采用asp.net开发接口。",
        "另一段代码同样基于asp.net构建。",
    ]
    edits = [
        _del_op(1, lines[0], "asp.net"),
        _del_op(2, lines[1], ".net"),
    ]
    _write_book_artifacts(tmp_path, "aspnet_book", lines, edits, write_ai=True, write_reader=True)

    report = audit_edit_logs(tmp_path)
    by_line = {f.line: (f.category, f.rule_id) for f in report.anomalies}
    assert by_line[1] == ("lexicon_collision", "lexicon_modern_token")
    assert by_line[2] == ("lexicon_collision", "lexicon_modern_token")


def test_r2_2_overlong_prefix_ad_deletion_not_falsely_exempted(tmp_path: Path) -> None:
    pad = " " * 515
    line_panel = "月漪首发" + pad + "【属性面板】Lv.5 HP 100/100"
    line_kaomoji = "月漪首发" + pad + "(￣ω￣=)"
    line_clang = "月漪首发" + pad + "C语言"
    lines = [line_panel, line_kaomoji, line_clang, "正常正文。"]
    edits = [
        _clear_op(1, line_panel),
        _del_op(2, line_kaomoji, line_kaomoji),
        _del_op(3, line_clang, line_clang),
    ]
    _write_book_artifacts(tmp_path, "overlong_ad", lines, edits, write_ai=True, write_reader=True)

    report = audit_edit_logs(tmp_path)
    by_line = {f.line: (f.category, f.rule_id) for f in report.anomalies}
    assert by_line[1] == ("name_or_panel_damage", "damage_litrpg_panel")
    assert by_line[2] == ("name_or_panel_damage", "damage_kaomoji")
    assert by_line[3] == ("lexicon_collision", "lexicon_modern_token")
    assert all(len(f.sample) <= MAX_SAMPLE_CHARS for f in report.anomalies)


def test_r2_3_mid_heading_pure_watermark_exempt_while_title_wipe_flagged(tmp_path: Path) -> None:
    lines = [
        "第13章\u200b 新的征程",
        "第14章 新的\u200b征程",
        "第15章 月漪 新的征程",
        "第16章 新的征程 月漪首发",
        "第17章 新的征程",
    ]
    edits = [
        _del_op(1, lines[0], "\u200b"),            # pure invisible watermark after prefix -> EXEMPT
        _del_op(2, lines[1], "\u200b"),            # pure invisible watermark mid-title -> EXEMPT
        _del_op(3, lines[2], " 月漪"),             # pure brand watermark mid-heading -> EXEMPT
        _del_op(4, lines[3], "新的征程 月漪首发"), # wiped title + ad -> MUST FLAG
        _del_op(5, lines[4], " "),                 # non-trailing pure space mid-heading -> MUST FLAG
    ]
    _write_book_artifacts(tmp_path, "mid_heading", lines, edits, write_ai=True, write_reader=True)

    report = audit_edit_logs(tmp_path)
    by_line = {f.line: (f.category, f.rule_id) for f in report.anomalies}
    assert 1 not in by_line
    assert 2 not in by_line
    assert 3 not in by_line
    assert by_line[4] == ("name_or_panel_damage", "damage_chapter_heading")
    assert by_line[5] == ("name_or_panel_damage", "damage_chapter_heading")


# ---- 10. CLI `novel-wash audit-logs` End-to-End Tests ----


def test_cli_audit_logs_json_markdown_out_and_overwrite_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "wash_out"
    lines = [
        "第一章 开始",
        "他用C语言\u2028编写程序\u2029很快。",
        "小猫眯眼(￣ω￣=)",
    ]
    edits = [
        _del_op(2, lines[1], "C"),
        _clear_op(3, lines[2]),
    ]
    artifacts = _write_book_artifacts(out_dir, "cli_book", lines, edits, write_ai=True, write_reader=True)

    # 1. Default JSON stdout round-trip + U+2028/U+2029 escaping
    rc = cli.main(["audit-logs", str(out_dir)])
    assert rc == 0
    captured = capsys.readouterr()
    assert "\u2028" not in captured.out
    assert "\u2029" not in captured.out
    parsed = json.loads(captured.out)
    assert parsed["scanned_logs"] == 1
    assert parsed["flagged_books"] == 1
    assert parsed["findings_by_category"]["lexicon_collision"] == 1
    assert parsed["findings_by_category"]["name_or_panel_damage"] == 1

    # 2. Markdown format + --out atomic write
    md_out = tmp_path / "reports_cli" / "summary.md"
    rc = cli.main(["audit-logs", str(out_dir), "--format", "markdown", "--out", str(md_out)])
    assert rc == 0
    captured = capsys.readouterr()
    assert "# Novel-Wash Edit Log Audit Summary" in captured.out
    assert md_out.read_text(encoding="utf-8") == captured.out
    assert not list(md_out.parent.glob(".nw_tmp_*"))

    # 3. Overwrite protection: --out matching input edit_log, sibling reader, or existing dir -> exit 2
    for forbidden in (artifacts["log"], artifacts["reader"], out_dir):
        rc = cli.main(["audit-logs", str(out_dir), "--out", str(forbidden)])
        assert rc == 2
        err = capsys.readouterr().err
        assert "Error:" in err


def test_cli_audit_logs_export_golden_categories_and_collisions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "wash_out"
    lines = [
        "第一章 序幕",
        "他在电脑上学C语言。",
        "小猫(￣ω￣=)",
    ]
    edits = [
        _del_op(2, lines[1], "C"),
        _clear_op(3, lines[2]),
    ]
    _write_book_artifacts(out_dir, "golden_cli", lines, edits, write_ai=True, write_reader=True)

    # Export JSON golden fixtures
    golden_json = tmp_path / "golden" / "cases.json"
    rc = cli.main(["audit-logs", str(out_dir), "--export-golden", str(golden_json), "--max-golden-cases", "10"])
    assert rc == 0
    capsys.readouterr()
    cases = json.loads(golden_json.read_text(encoding="utf-8"))
    assert len(cases) == 2

    # Export JSONL filtered by valid --categories
    golden_jsonl = tmp_path / "golden" / "panel_only.jsonl"
    rc = cli.main(
        [
            "audit-logs",
            str(out_dir),
            "--export-golden",
            str(golden_jsonl),
            "--categories",
            "name_or_panel_damage",
        ]
    )
    assert rc == 0
    capsys.readouterr()
    jlines = golden_jsonl.read_text(encoding="utf-8").splitlines()
    assert len(jlines) == 1
    assert json.loads(jlines[0])["category"] == "name_or_panel_damage"

    # Invalid --categories -> exit 2 + stderr message (no file written)
    bad_golden = tmp_path / "golden" / "never_created.json"
    rc = cli.main(
        [
            "audit-logs",
            str(out_dir),
            "--export-golden",
            str(bad_golden),
            "--categories",
            "not_a_real_category",
        ]
    )
    assert rc == 2
    assert "Error:" in capsys.readouterr().err
    assert not bad_golden.exists()

    # --out == --export-golden collision -> exit 2 (neither file written)
    same_path = tmp_path / "golden" / "collide.json"
    rc = cli.main(
        [
            "audit-logs",
            str(out_dir),
            "--out",
            str(same_path),
            "--export-golden",
            str(same_path),
        ]
    )
    assert rc == 2
    assert "Error:" in capsys.readouterr().err
    assert not same_path.exists()


def test_cli_audit_logs_fail_on_high_multi_paths_and_arg_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dir_clean = tmp_path / "batch_clean"
    dir_high = tmp_path / "batch_high"
    dir_med = tmp_path / "batch_med"

    _write_book_artifacts(dir_clean, "clean_a", ["第一章 晴空", "正常正文。"], [], write_ai=True, write_reader=True)
    _write_book_artifacts(
        dir_high,
        "high_b",
        ["第一章 故障", "他在学C语言。"],
        [_del_op(2, "他在学C语言。", "C")],
        write_ai=True,
        write_reader=True,
    )
    _write_book_artifacts(
        dir_med,
        "med_c",
        ["第一章 颜文字", "小猫(￣ω￣=)"],
        [_clear_op(2, "小猫(￣ω￣=)")],
        write_ai=True,
        write_reader=True,
    )

    # Clean batch with --fail-on-high -> exit 0
    assert cli.main(["audit-logs", str(dir_clean), "--fail-on-high"]) == 0
    capsys.readouterr()

    # Medium-only batch with --fail-on-high -> exit 0
    assert cli.main(["audit-logs", str(dir_med), "--fail-on-high"]) == 0
    capsys.readouterr()

    # High-severity batch with --fail-on-high -> exit 1
    assert cli.main(["audit-logs", str(dir_high), "--fail-on-high"]) == 1
    capsys.readouterr()

    # Multiple directories passed together -> expands & scans both cleanly
    rc = cli.main(["audit-logs", str(dir_clean), str(dir_high), "--no-scan-readers"])
    assert rc == 0
    merged = json.loads(capsys.readouterr().out)
    assert merged["scanned_logs"] == 2
    assert merged["flagged_books"] == 1

    # Invalid args / nonexistent path -> exit 2 with clean stderr error
    assert cli.main(["audit-logs", str(tmp_path / "missing_dir")]) == 2
    assert "Error:" in capsys.readouterr().err
    assert cli.main(["audit-logs", str(dir_clean), "--max-findings-per-book", "0"]) == 2
    assert "Error:" in capsys.readouterr().err
    assert cli.main(["audit-logs", str(dir_clean), "--max-golden-cases", "-1"]) == 2
    assert "Error:" in capsys.readouterr().err


def test_cli_wash_then_audit_logs_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    novel_path = tmp_path / "demo_novel.txt"
    novel_path.write_text(
        "\n".join(
            [
                "第一章 启程",
                "他拿起桌上的U盘，用C语言和socket.io写完了一个小程序。",
                "拜见伍大人，陆月怡与张肆早已等候多时，此事并非一蹴而就。",
                "记住网址：www.biquge.com 免费阅读",
                "这是二〇〇一年发生的故事，公式 E = mc^2 与 5μm 清晰可见。",
                "她眨了眨眼(￣ω￣=)，角色面板显示 HP 100/100 Lv.5。",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "washed_output"

    wash_rc = cli.main(
        [
            "wash",
            str(novel_path),
            "--out",
            str(out_dir),
            "--no-model",
            "--no-epub",
            "--project-root",
            str(tmp_path),
        ]
    )
    assert wash_rc == 0
    capsys.readouterr()

    audit_rc = cli.main(["audit-logs", str(out_dir), "--format", "json", "--fail-on-high"])
    assert audit_rc == 0
    audit_data = json.loads(capsys.readouterr().out)
    assert audit_data["scanned_logs"] == 1
    assert audit_data["flagged_books"] == 0
    assert audit_data["anomalies"] == []
    assert audit_data["books"][0]["report_verdict"] == "pass"


def test_cli_audit_logs_r2_oserror_file_parent_and_readonly_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "wash_out"
    _write_book_artifacts(
        out_dir,
        "b1",
        ["第一章", "他在学C语言。"],
        [_del_op(2, "他在学C语言。", "C")],
        write_ai=True,
        write_reader=True,
    )

    # Regular file as parent of --out and --export-golden -> exit 2, concise stderr, no traceback
    file_parent = tmp_path / "not_a_dir"
    file_parent.write_text("blocker", encoding="utf-8")

    rc_out = cli.main(["audit-logs", str(out_dir), "--out", str(file_parent / "report.json")])
    assert rc_out == 2
    assert "Error:" in capsys.readouterr().err

    rc_golden = cli.main(["audit-logs", str(out_dir), "--export-golden", str(file_parent / "golden.json")])
    assert rc_golden == 2
    assert "Error:" in capsys.readouterr().err

    # Read-only directory for --out and --export-golden -> exit 2, concise stderr, no traceback
    ro_dir = tmp_path / "readonly_out"
    ro_dir.mkdir()
    if os.geteuid() != 0:
        ro_dir.chmod(0o555)
        try:
            rc_ro_out = cli.main(["audit-logs", str(out_dir), "--out", str(ro_dir / "summary.json")])
            assert rc_ro_out == 2
            assert "Error:" in capsys.readouterr().err

            rc_ro_golden = cli.main(["audit-logs", str(out_dir), "--export-golden", str(ro_dir / "golden.json")])
            assert rc_ro_golden == 2
            assert "Error:" in capsys.readouterr().err
        finally:
            ro_dir.chmod(0o755)


def test_cli_audit_logs_r2_no_scan_readers_still_protects_siblings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "wash_root"
    long_slug = "x" * 240
    art_short = _write_book_artifacts(
        root,
        "b1",
        ["第一章 开始", "正文。"],
        [],
        write_ai=True,
        write_reader=True,
        reader_override="ORIGINAL_READER_TEXT\n",
    )
    _write_book_artifacts(root, long_slug, ["正文。"], [], write_ai=False, write_reader=False)

    rep_dir = root / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    short_report = rep_dir / "b1.wash_report.json"
    short_report.write_text('{"verdict": "pass"}\n', encoding="utf-8")

    suffix = "_" + hashlib.sha256(long_slug.encode("utf-8")).hexdigest()[:16]
    max_rep_slug = 255 - len(".wash_report.json".encode("utf-8"))
    hashed_report = rep_dir / f"{long_slug[: max_rep_slug - len(suffix)]}{suffix}.wash_report.json"
    hashed_report.write_text('{"verdict": "pass"}\n', encoding="utf-8")

    # --no-scan-readers MUST still refuse overwriting sibling reader, short report, hashed report, and ai.txt
    for protected_target in (art_short["reader"], short_report, hashed_report, art_short["ai"]):
        rc = cli.main(["audit-logs", str(root), "--no-scan-readers", "--out", str(protected_target)])
        assert rc == 2
        assert "Error:" in capsys.readouterr().err

    assert art_short["reader"].read_text(encoding="utf-8") == "ORIGINAL_READER_TEXT\n"
    assert short_report.read_text(encoding="utf-8") == '{"verdict": "pass"}\n'
    assert hashed_report.read_text(encoding="utf-8") == '{"verdict": "pass"}\n'

    # Also verify --export-golden refuses overwriting sibling reader even with --no-scan-readers
    rc_g = cli.main(["audit-logs", str(root), "--no-scan-readers", "--export-golden", str(art_short["reader"])])
    assert rc_g == 2
    assert "Error:" in capsys.readouterr().err
    assert art_short["reader"].read_text(encoding="utf-8") == "ORIGINAL_READER_TEXT\n"


def test_cli_audit_logs_r2_invalid_reader_or_report_dir_returns_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "wash_out"
    _write_book_artifacts(out_dir, "b1", ["正文。"], [], write_ai=False, write_reader=False)

    regular_file = tmp_path / "plain_file.txt"
    regular_file.write_text("hello", encoding="utf-8")
    missing_dir = tmp_path / "does_not_exist"

    for flag, bad_arg in (
        ("--reader-dir", missing_dir),
        ("--reader-dir", regular_file),
        ("--report-dir", missing_dir),
        ("--report-dir", regular_file),
    ):
        rc = cli.main(["audit-logs", str(out_dir), flag, str(bad_arg)])
        assert rc == 2
        assert "Error:" in capsys.readouterr().err


# ---- 11. Real-Corpus Regressions: group_soup Sample Locator & New Piracy Domains ----


def test_group_soup_sample_targets_real_soup_line_not_innocent_prose(tmp_path: Path) -> None:
    reader_lines = [
        "第一章 庭院深深",
        "丫鬟仆妇裙摆轻摇，穿廊而过。",
        "她换上一袭粉色衣裙，显得格外动人。",
        "“扣扣。”她伸手敲了敲门。",
        "一群人鸡飞狗跳地散开了。",
        "夜色渐深，院中恢复了宁静。",
        "PS：读者群号：二八一一二零六八二。",
    ]
    _write_book_artifacts(
        tmp_path,
        "soup_sample_book",
        ["占位"],
        [],
        write_ai=False,
        write_reader=True,
        reader_override="\n".join(reader_lines) + "\n",
    )

    report = audit_edit_logs(tmp_path)
    soup_findings = [f for f in report.anomalies if f.rule_id == "residual_attack_group_soup"]
    assert len(soup_findings) == 1
    finding = soup_findings[0]
    assert finding.category == "residual_toxicity"
    assert finding.line == 7
    assert "二八一一二零六八二" in finding.sample
    assert not any(tok in finding.sample for tok in ("裙摆", "衣裙", "扣扣", "一群人"))

    # Recurring numeric soup lines without group_kw also skip earlier innocent prose lines
    recurring_lines = [
        "第一章 启程",
        "她穿着粉色衣裙走来。",
        "“扣扣。”门外响起敲门声。",
        "①②③④⑤⑥⑦⑧⑨",
        "正文继续。",
        "①②③④⑤⑥⑦⑧⑨",
    ]
    _write_book_artifacts(
        tmp_path,
        "soup_recurring_book",
        ["占位"],
        [],
        write_ai=False,
        write_reader=True,
        reader_override="\n".join(recurring_lines) + "\n",
    )
    report_rec = audit_edit_logs(tmp_path / "edit_logs" / "soup_recurring_book.edit_log.json")
    rec_findings = [f for f in report_rec.anomalies if f.rule_id == "residual_attack_group_soup"]
    assert len(rec_findings) == 1
    assert rec_findings[0].line == 4
    assert "①②③④⑤⑥⑦⑧⑨" in rec_findings[0].sample

    # Tightened fallback regex never matches bare 裙/群, narrative 扣扣, or punctuation-only 扣扣：：：
    innocent_only = [
        "丫鬟仆妇裙摆轻摇。",
        "粉色衣裙。",
        "“扣扣。”她伸手敲了敲门。",
        "一群人鸡飞狗跳。",
        "扣扣：：：",
    ]
    assert audit_logs_mod._find_first_reader_sample(innocent_only, "group_soup") == (None, "")


def test_new_piracy_domains_recognized_in_filters_and_residual_sampling(tmp_path: Path) -> None:
    lines = [
        "最新资源请看pan58.com下载。",
        "搜索小说上repanso.com免广告。",
        "全本整理来自xiaoshuotxt.com欢迎收藏。",
        "备用频道kziwx每日更新。",
        "第12章 风云起 pan58.com",
        "第13章 风云起 repanso.com",
        "第14章 风云起 xiaoshuotxt.com",
        "第15章 风云起 kziwx",
        "站点(pan58•com)与(kziwx•com)随时可访。",
        "后端使用socket.io和asp.net开发。",
    ]
    edits = [
        _del_op(1, lines[0], "pan58.com"),
        _del_op(2, lines[1], "repanso.com"),
        _del_op(3, lines[2], "xiaoshuotxt.com"),
        _del_op(4, lines[3], "kziwx"),
        _del_op(5, lines[4], " pan58.com"),
        _del_op(6, lines[5], " repanso.com"),
        _del_op(7, lines[6], " xiaoshuotxt.com"),
        _del_op(8, lines[7], " kziwx"),
        _del_op(9, lines[8], "(pan58•com)"),
        _del_op(10, lines[9], "socket.io"),
    ]
    lines.extend([f"干净正文第{i}段。" for i in range(100)])
    _write_book_artifacts(
        tmp_path,
        "new_piracy_book",
        lines,
        edits,
        write_ai=True,
        write_reader=True,
        reader_override=(
            "第一章 正文\n"
            "正文开始。\n"
            "记住网址：pan58.com\n"
            "备用网址：repanso.com\n"
            "下载全本：xiaoshuotxt.com\n"
            "最新通道：kziwx\n"
        ),
    )

    report = audit_edit_logs(tmp_path)
    # Only line 10 (`socket.io`) should trigger lexicon_collision; all 9 piracy edits are cleanly exempted!
    lex_lines = [f.line for f in report.anomalies if f.category == "lexicon_collision"]
    assert lex_lines == [10]
    assert not any(f.category == "name_or_panel_damage" for f in report.anomalies)

    # Residual toxicity flags surviving URL lines and locates pan58.com cleanly
    url_findings = [f for f in report.anomalies if f.rule_id == "residual_url_lines"]
    assert len(url_findings) == 1
    assert url_findings[0].line == 3
    assert "pan58.com" in url_findings[0].sample

    # Direct verification of folded URL / alias matching for all 4 domains while preserving socket.io / asp.net
    for domain_line in ("pan58.com", "ｐａｎ５８．ｃｏｍ", "repanso.com", "xiaoshuotxt.com", "kziwx", "ｋｚｉｗｘ"):
        assert audit_logs_mod._line_has_folded_url(domain_line) is True
    assert audit_logs_mod._line_has_folded_url("他在学socket.io") is False
    assert audit_logs_mod._is_pure_ad_or_watermark_text("asp.net") is False
    assert audit_logs_mod._is_pure_ad_or_watermark_text("socket.io") is False


def test_wave2_round3_quark_footer_audit_zero_false_positives_and_residual_sampling(tmp_path: Path) -> None:
    from novel_wash import cli

    filler = "他沿着青石长街缓缓走去，晚风掠过屋檐下的灯笼，街角茶铺里飘来阵阵热气与低语。" * 5
    quark_footer = [
        "分享废卢，刺猬猫等全网小说，每个群的文件不一样（之前的群没了，以下是新群）",
        "（全网小说资源）网盘地址",
        "https://pan.quark.cn/s/69be9df384fa",
        "（小说交流一群：712576368）",
        "（ 备用2群893964460）",
        "以上群号搜不到可以加qq264235286",
        "【本作品来自互联网及出版图书，如侵犯作者合法权益，可私下联系处理，内容版权归作者所有】作品仅供读者预览,请在下载24小时内删除，不得用作商业用途，如果觉得本书不错，请购买正版书籍，感谢对作者的支持！】",
    ]
    book_lines = ["第1章 开篇", *[filler] * 60, "金发：“……”【http://www.pan58.com】盘58百度云搜索资源，搜小说，搜电影就是好用。"]
    for ch_i in range(2, 6):
        book_lines.extend([f"第{ch_i}章 后续", *[filler] * 60, *quark_footer])
    src = tmp_path / "quark_book.txt"
    src.write_text("\n".join(book_lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    cli.wash_book(src, project_root=tmp_path / "proj", out_dir=out_dir, use_model=False, render_epub=False)
    report = audit_edit_logs(out_dir)
    assert report.anomalies == (), f"Unexpected audit anomalies on cleanly washed quark book: {report.anomalies}"

    # Verify _AD_SAMPLE_RE and _STRONG_AD_WATERMARK_RE recognize pan.quark.cn/s/ and quark_1 footer samples
    for sample in (
        "https://pan.quark.cn/s/69be9df384fa",
        "（全网小说资源）网盘地址",
        "（小说交流一群：712576368）",
        "以上群号搜不到可以加qq264235286",
        "手打中！！！！请稍后刷新！！！",
    ):
        assert audit_logs_mod._AD_SAMPLE_RE.search(sample) is not None, sample
        assert audit_logs_mod._STRONG_AD_WATERMARK_RE.search(sample) is not None, sample

    # [P2-3] Bare netdisk-search terms are connectors only, never standalone strong watermarks
    assert audit_logs_mod._is_pure_ad_or_watermark_text("百度云搜索") is False
    assert audit_logs_mod._is_pure_ad_or_watermark_text("网盘搜索神器") is False
    assert audit_logs_mod._is_pure_ad_or_watermark_text("【http://www.pan58.com】网盘资源搜索，网盘搜索神器") is True
