"""End-to-end coverage of the M1 seams, with no live model requests."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from novel_wash import cli
from novel_wash.chapter_health import analyze_chapter_health
from novel_wash.contracts import ChapterHealthSummary, EXIT_INCOMPLETE, STAGE_TIMING_KEYS_V1
from novel_wash.edit_log import BookEditLog, EditOp, apply_and_verify, render_ai_edition, render_reader_edition
from novel_wash.encoding import read_novel_file, split_physical_lines
from novel_wash.harmony_restore import restore_known_slots
from novel_wash.inline_rules import cleanup_post_edit_artifacts
from novel_wash.llm_client import LLMRouter, RouterConfigError
from novel_wash.triage import triage_file


GOLDEN_CASES = [
    case for case in json.loads(
        (Path(__file__).parent / "fixtures/golden_v2/cases.json").read_text(encoding="utf-8")
    ) if case["target_milestone"] in {"WP-1", "M1"}
]
HEALTH_CASES = {
    "chapter_stub": ("stub_chapters", (0,)),
    "chapter_truncated": ("truncated_chapters", (0,)),
    "chapter_gap": ("missing_ordinal_ranges", ("11-12",)),
}


@pytest.fixture(autouse=True)
def no_ambient_strict_mode(monkeypatch):
    monkeypatch.delenv("NOVEL_WASH_V2_STRICT", raising=False)


def _write_book(tmp_path, text):
    src = tmp_path / "book.txt"
    src.write_text(text, encoding="utf-8")
    return src


def _wash(src, tmp_path, **kwargs):
    return cli.wash_book(src, project_root=tmp_path, out_dir=tmp_path / "out",
                         render_epub=False, **kwargs)


def _reader(result):
    return Path(result["reader_path"]).read_text(encoding="utf-8")


def _cli_args(src, tmp_path):
    return ["wash", str(src), "--project-root", str(tmp_path),
            "--out", str(tmp_path / "out"), "--no-epub"]


@pytest.mark.parametrize("case", GOLDEN_CASES, ids=lambda case: case["id"])
def test_golden_v2_m1_pipeline(tmp_path, case):
    raw = bytes.fromhex(case["input_hex"]) if "input_hex" in case else case["input_text"].encode("utf-8")
    src = tmp_path / "golden.txt"
    src.write_bytes(raw)
    decoded = read_novel_file(src)
    triage = triage_file(src)
    result = _wash(src, tmp_path, use_model=False)
    reader = _reader(result)
    log_path = Path(result["log_path"])
    log = BookEditLog.load(log_path)
    assert src.read_bytes() == raw
    assert triage.encoding == log.encoding == decoded.encoding
    assert triage.lines == log.line_count == len(decoded.lines)
    assert log.stats == result["stats"]
    assert log.stats["llm_stats"]["incomplete"] is False
    assert reader == render_reader_edition(decoded.lines, log.edits)
    assert Path(result["ai_path"]).read_text(encoding="utf-8") == render_ai_edition(decoded.lines, log.edits)
    health = analyze_chapter_health(split_physical_lines(reader), source_lines=decoded.lines)
    assert log.stats["chapter_health"] == health.to_dict()

    if case["target_milestone"] == "WP-1":
        assert decoded.text == case["expected_decoded_text"]
        assert decoded.lines == case["expected_lines"]
        assert triage.encoding == case["expected_encoding"]
        assert decoded.had_decode_errors is case["expected_decode_errors"]
        assert triage.is_mixed_encoding is case["expected_mixed"]
        assert decoded.had_trailing_newline is case["expected_trailing_newline"]
        if case["expected_no_pua"]:
            assert triage.pua_count == log.stats["pua_total"] == 0

    for text in case["expected_preserve"]:
        assert text in reader
    if case["id"] in HEALTH_CASES:
        # M3 removes placeholder/pagination boilerplate while preserving pre-wash health diagnostics.
        field, expected = HEALTH_CASES[case["id"]]
        assert getattr(health, field) == expected
        assert getattr(analyze_chapter_health(decoded.lines), field) == expected
        for text in case["expected_remove"]:
            assert text not in reader
    else:
        for text in case["expected_remove"]:
            assert text not in reader
        if not case["expected_remove"]:
            assert not log.edits
            assert not restore_known_slots(decoded.lines)


def test_clean_multi_feature_book(tmp_path):
    text = (
        "第一章 旧档案\n\n"
        "陆月怡请伍大人和江柒柒入席，事情一蹴而就。\n"
        "二〇〇一年，那是一九〇〇的冬天。\n"
        "䷀乾为天\n"
        "【境界：LV0（0/1000）】\n"
        "【HP: 1200/1200 MP: 800/800】\n"
        "日志：2025-12-05 14:30:00\n"
        "公式 E = mc^2，Ⅲ型机甲，厚度为5 μm，π≈3.14。\n"
        "他用C语言写程序，把U盘交给那个sāo包。\n"
        "她强调**重点词**。\n*****\n天亮了。\n"
    )
    src = _write_book(tmp_path, text)
    assert triage_file(src).grade == "clean"
    result = _wash(src, tmp_path, use_model=False)
    assert _reader(result) == text
    log = json.loads(Path(result["log_path"]).read_text(encoding="utf-8"))
    assert {
        "source_file", "source_sha256", "encoding", "line_count", "proper_nouns",
        "pua_map_info", "stats", "cost_summary", "edits", "review_queue",
    } <= log.keys()
    stats = log["stats"]
    assert {
        "encoding_detected", "is_mixed_encoding", "lines_total", "pua_total",
        "pua_unique", "pua_jieba_before", "pua_jieba_after", "soup_cleared_lines",
        "soup_clusters", "rule_pre_edits", "harmony_edits", "llm_tasks", "llm_stats",
        "total_approved_edits", "total_review_edits", "review_queue_count",
        "epub_chapters", "cost_cny", "policy_scan",
    } <= stats.keys()
    assert stats == result["stats"]
    assert stats["llm_stats"]["clean_safe_mode"] is True
    assert stats["llm_stats"]["incomplete"] is False
    assert stats["llm_stats"]["harmony_failed_batches"] == 0
    assert log["edits"] == []
    assert stats["chapter_health"] == ChapterHealthSummary(1).to_dict()
    assert set(stats["stage_timings_ms"]) == set(STAGE_TIMING_KEYS_V1)


@pytest.fixture
def router_stub(monkeypatch):
    def install(**methods):
        router = SimpleNamespace(
            config=methods.pop("config", {}), default_primary="test", default_secondary=None,
            ledger=SimpleNamespace(total_cost_cny=lambda: 0.0), close=lambda: None,
            **methods,
        )
        monkeypatch.setattr(cli, "LLMRouter", lambda *args, **kwargs: router)
        return router
    return install


@pytest.mark.parametrize("provider", ["stable", None])
def test_harmony_pooled_provider_override(tmp_path, router_stub, provider):
    calls = []

    def fill(pool, sys_prompt, usr_prompt, **kwargs):
        calls.append((pool, kwargs))
        assert "[L1]" in usr_prompt and "⟦SLOT1⟧" in usr_prompt
        return '{"L1":["淡然"]}', SimpleNamespace(finish_reason="stop")

    # A legacy duck-typed router accepts no group_override keyword at all.
    def legacy_fill(pool, sys_prompt, usr_prompt):
        return fill(pool, sys_prompt, usr_prompt)

    router_stub(config={"pools": {"primary": []}}, chat_pool=fill if provider else legacy_fill)
    src = _write_book(tmp_path, "他**地一笑。")
    result = _wash(src, tmp_path, use_model=True, use_pools=True,
                   group_override=provider, restore_harmony_with_llm=True)
    assert calls == [("primary", {"group_override": provider} if provider else {})]
    assert _reader(result) == "他淡然地一笑。\n"
    assert result["stats"]["llm_stats"]["incomplete"] is False


@pytest.mark.parametrize("strict", [False, True])
def test_harmony_missing_json_batch_exit(tmp_path, router_stub, capsys, strict):
    calls = []

    def chat(model, sys_prompt, usr_prompt, *, group):
        calls.append(usr_prompt)
        return "{}", SimpleNamespace(finish_reason="stop")

    router_stub(chat=chat)
    src = _write_book(tmp_path, "他**地一笑。")
    args = _cli_args(src, tmp_path) + ["--harmony-llm"]
    if strict:
        args.append("--strict-v2")
    assert cli.main(args) == (EXIT_INCOMPLETE if strict else 0)
    result, = json.loads(capsys.readouterr().out)
    assert len(calls) == 1 and "⟦SLOT1⟧" in calls[0]
    stats = result["stats"]["llm_stats"]
    assert stats["incomplete"] is True
    assert stats["harmony_failed_batches"] == 1
    assert stats["harmony_llm_failures"] == 0  # No router exception.
    assert BookEditLog.load(Path(result["log_path"])).stats == result["stats"]
    assert _reader(result) == "他**地一笑。\n"


@pytest.mark.parametrize("options", [
    [], ["--strict-v2"], ["--strict-v2", "--harmony"], ["--strict-v2", "--harmony-llm"],
])
def test_no_model_uncovered_harmony_slots(tmp_path, capsys, options):
    src = _write_book(tmp_path, "他**地一笑。")
    harmony_stats = {}
    assert restore_known_slots(read_novel_file(src).lines, stats_out=harmony_stats) == []
    assert harmony_stats["uncovered_slot_lines"] == 1 and harmony_stats["incomplete"] is True
    assert cli.main(_cli_args(src, tmp_path) + ["--no-model", *options]) == 0
    result, = json.loads(capsys.readouterr().out)
    assert result["stats"]["llm_stats"]["incomplete"] is False
    assert result["stats"]["llm_stats"]["harmony_failed_batches"] == 0
    assert _reader(result) == "他**地一笑。\n"


def test_model_enabled_but_harmony_llm_disabled(tmp_path, router_stub):
    router_stub()  # No chat methods: no LLM call should be needed.
    src = _write_book(tmp_path, "他**地一笑。")
    result = _wash(src, tmp_path, use_model=True, restore_harmony_with_llm=False)
    assert result["stats"]["llm_stats"]["incomplete"] is False
    assert _reader(result) == "他**地一笑。\n"


@pytest.mark.parametrize("text,expected,force_full_rules", [
    ("立于壹玖玖捌年秋。", "立于壹玖玖捌年秋。", True),
    ("他拿了100，壹贰叁肆走了。", "他拿了100，走了。", True),
    ("她把（[img]https://a.jpg[/img]）x代入公式。", "她把x代入公式。", False),
])
def test_wp3a_review_regressions(tmp_path, text, expected, force_full_rules):
    src = _write_book(tmp_path, text)
    result = _wash(src, tmp_path, use_model=False, force_full_rules=force_full_rules)
    assert _reader(result) == expected + "\n"
    assert result["stats"]["llm_stats"]["clean_safe_mode"] is (not force_full_rules)


def test_clean_long_book_harmony_unicode_emoji_and_tag_list_lossless(tmp_path):
    lines = (
        ["第一章 档案记录", ""]
        + ["*****"] * 20
        + ["她强调**重点词**。"] * 10
        + ["那是一九〇〇的冬天。"] * 20
        + ["二〇〇一年秋夜，案卷旁留着䷀ ** 符号。"] * 5
        + ["䷀ **"] * 5
        + ["她轻哼一声ḿ，随后又抄下Ḿ。"] * 5
        + ["古籍旁注着希腊词ἀρχή与Ὠ。"] * 5
        + ["全家合影👨‍👩‍👧旁边还贴着🤷‍♂️和❤️‍🔥。"] * 5
        + ["保护区|药桶|高速法力"] * 5
        + ["这幅画价值壹佰贰拾叁万元，立于壹玖玖陆年秋。"] * 10
    )
    text = "\n".join(lines) + "\n"
    src = _write_book(tmp_path, text)

    tri = triage_file(src)
    assert tri.grade == "clean"
    assert tri.harmony_slots == 0
    assert tri.yueyi_block_lines == 0
    assert tri.hard_cjk_lines == 0
    assert tri.latin_cjk_lines == 0

    result = _wash(src, tmp_path, use_model=False)
    assert result["stats"]["llm_stats"]["clean_safe_mode"] is True
    assert result["stats"]["total_approved_edits"] == 0
    assert _reader(result) == text
    assert BookEditLog.load(Path(result["log_path"])).edits == []

    # Even under --force-full-rules, every protected token/emoji/tag-list/year/divider stays 100% lossless
    full_res = cli.wash_book(
        src, project_root=tmp_path, out_dir=tmp_path / "out_full",
        use_model=False, force_full_rules=True, render_epub=False,
    )
    assert full_res["stats"]["llm_stats"]["clean_safe_mode"] is False
    assert full_res["stats"]["total_approved_edits"] == 0
    assert _reader(full_res) == text


def test_financial_numeral_watermark_auto_routing_without_force_full_rules(tmp_path):
    lines = (
        ["第一章 窗外", ""]
        + ["他看着窗外壹贰叁肆伍陆柒捌玖叹了口气。"] * 6
        + ["他看着窗外壹-贰-叁-肆叹了口气。"]
        + ["这幅画价值壹佰贰拾叁万元，立于壹玖玖陆年秋。"]
    )
    src = _write_book(tmp_path, "\n".join(lines) + "\n")

    tri = triage_file(src)
    assert tri.grade != "clean"
    assert tri.yueyi_block_lines >= 5

    # Auto-routing WITHOUT force_full_rules strips all financial numeral watermarks
    result = _wash(src, tmp_path, use_model=False)
    assert result["stats"]["llm_stats"]["clean_safe_mode"] is False
    reader = _reader(result)
    assert "壹贰叁肆伍陆柒捌玖" not in reader
    assert "壹-贰-叁-肆" not in reader
    assert reader.count("他看着窗外叹了口气。") == 7
    assert "这幅画价值壹佰贰拾叁万元，立于壹玖玖陆年秋。" in reader

    decoded = read_novel_file(src)
    log = BookEditLog.load(Path(result["log_path"]))
    assert render_reader_edition(decoded.lines, log.edits) == reader
    assert Path(result["ai_path"]).read_text(encoding="utf-8") == render_ai_edition(decoded.lines, log.edits)

    # Clean book with uppercase financial currency and years stays clean & lossless
    clean_src = tmp_path / "clean_fin.txt"
    clean_text = (
        "第一章 账本\n\n"
        + "这幅画价值壹佰贰拾叁万元。\n" * 10
        + "石碑立于壹玖玖陆年秋。\n" * 10
    )
    clean_src.write_text(clean_text, encoding="utf-8")
    assert triage_file(clean_src).grade == "clean"
    clean_res = cli.wash_book(
        clean_src, project_root=tmp_path, out_dir=tmp_path / "out_clean_fin",
        use_model=False, render_epub=False,
    )
    assert clean_res["stats"]["llm_stats"]["clean_safe_mode"] is True
    assert _reader(clean_res) == clean_text


@pytest.mark.parametrize("text,expected", [
    ("她把（[img]https://a.jpg[/img]）x代入公式，窗外壹贰叁肆伍陆柒捌玖下雨了。", "她把x代入公式，窗外下雨了。"),
    ("她把（[img]https://a.jpg[/img]）x代入公式，混入⑸陾|噪声。", "她把x代入公式，混入噪声。"),
    ("她把（https://m.lingdian.com）x代入公式，混入⑸陾|噪声。", "她把x代入公式，混入噪声。"),
    ("她把（[img]https://a.jpg[/img]）x代入公式，混入\u200b噪声。", "她把x代入公式，混入噪声。"),
    # Positive controls: watermark-derived emptied parens STILL clean adjacent stranded Yueyi stub
    ("只要拿（𝜐）1iNq到日记。", "只要拿到日记。"),
    ("只要拿（\u200b）1iNq到日记。", "只要拿到日记。"),
])
def test_mixed_ad_img_formula_variable_and_watermark_provenance_isolation(tmp_path, text, expected):
    src = _write_book(tmp_path, text + "\n")
    result = _wash(src, tmp_path, use_model=False, force_full_rules=True)
    assert _reader(result) == expected + "\n"
    decoded = read_novel_file(src)
    log = BookEditLog.load(Path(result["log_path"]))
    assert render_reader_edition(decoded.lines, log.edits) == expected + "\n"
    if "\u200b）1iNq" in text:
        assert any(e.reason == "post_edit_empty_parens" for e in log.edits)
        assert any(e.reason == "post_edit_stranded_yueyi_stub" and e.before == "1iNq" for e in log.edits)


def test_block5_post_cleanup_explicitly_emits_stranded_yueyi_stub_for_watermark_parens():
    line = "只要拿（𝜐）1iNq到日记。"
    wm_del = EditOp(
        line=1, start=4, end=5, op="del", before="𝜐", after="",
        tier="rule_sym", reason="yueyi_invisible_or_cyrillic_noise",
        source="rule:inline_pass1", status="approved",
    )
    post = cleanup_post_edit_artifacts([line], [wm_del])
    assert any(op.reason == "post_edit_empty_parens" and op.before in ("（", "）") for op in post)
    assert any(op.reason == "post_edit_stranded_yueyi_stub" and op.before == "1iNq" for op in post)
    assert apply_and_verify([line], [wm_del] + post) == (["只要拿到日记。"], set())


@pytest.mark.parametrize("text,expected", [
    ("立于壹玖玖陆年秋，混入⑸陾|噪声。", "立于壹玖玖陆年秋，混入噪声。"),
    ("立于壹玖玖捌年秋。", "立于壹玖玖捌年秋。"),
    ("石碑立于壹贰叁肆，壹玖玖陆年秋。", "石碑立于，壹玖玖陆年秋。"),
    ("石碑立于壹贰叁肆 壹玖玖陆年秋。", "石碑立于 壹玖玖陆年秋。"),
    ("石碑立于壹贰叁肆壹玖玖陆年秋。", "石碑立于壹玖玖陆年秋。"),
    ("（100）壹贰叁肆走了。", "（100）走了。"),
    ("他拿了100，壹贰叁肆走了。", "他拿了100，走了。"),
    ("他拿了100 ，壹贰叁肆走了。", "他拿了100 ，走了。"),
    ("他拿了100,壹贰叁肆走了。", "他拿了100,走了。"),
    ("他拿了100 壹贰叁肆走了。", "他拿了100 走了。"),
    ("他看着壹贰叁肆，100个人走了。", "他看着，100个人走了。"),
    ("他拿了（100）壹贰叁肆走了。", "他拿了（100）走了。"),
    ("他看着壹贰叁肆（100）个人走了。", "他看着（100）个人走了。"),
    ("他拿了１００，壹贰叁肆，２００走了。", "他拿了１００，，２００走了。"),
    ("他看着窗外壹贰叁肆伍陆柒捌玖叹了口气。", "他看着窗外叹了口气。"),
    ("他看着窗外壹-贰-叁-肆叹了口气。", "他看着窗外叹了口气。"),
])
def test_bidirectional_financial_numeral_boundaries_and_pretrim_year(tmp_path, text, expected):
    src = _write_book(tmp_path, text + "\n")
    result = _wash(src, tmp_path, use_model=False, force_full_rules=True)
    assert _reader(result) == expected + "\n"
    decoded = read_novel_file(src)
    log = BookEditLog.load(Path(result["log_path"]))
    assert render_reader_edition(decoded.lines, log.edits) == expected + "\n"


@pytest.mark.parametrize("soup_line", [
    "（100）壹贰叁肆伍陆柒捌玖洞拐。",
    "（100）壹贰叁肆伍陆洞拐。",
    "（100）壹贰叁肆伍陆柒捌玖加我。",
    "（100）壹贰叁肆加我。",
])
def test_group_soup_still_clears_full_encoded_financial_radio_and_cta_lines(tmp_path, soup_line):
    src = _write_book(tmp_path, f"第一章 群号汤\n{soup_line}\n他推门走了出去。\n")
    result = _wash(src, tmp_path, use_model=False, force_full_rules=True)
    log = BookEditLog.load(Path(result["log_path"]))
    assert any(e.line == 2 and e.op == "clear_line" and e.status == "approved" for e in log.edits)
    reader = _reader(result)
    assert soup_line not in reader
    assert "他推门走了出去。" in reader


def test_mixed_stage_harmony_composition_on_edited_lines(tmp_path, router_stub, capsys):
    # 1. Word-internal `^` + LLM harmony `**` under --strict-v2 --harmony-llm (success)
    seen_prompts = []

    def ok_chat(model, sys_prompt, usr_prompt, *, group):
        seen_prompts.append(usr_prompt)
        return '{"L1":["欢快"]}', SimpleNamespace(finish_reason="stop")

    router_stub(chat=ok_chat)
    src1 = tmp_path / "censor_harmony_ok.txt"
    src1.write_text("他抬^头**地笑了。", encoding="utf-8")
    assert cli.main(_cli_args(src1, tmp_path) + ["--strict-v2", "--harmony-llm"]) == 0
    res1, = json.loads(capsys.readouterr().out)
    assert len(seen_prompts) == 1 and "他抬头⟦SLOT1⟧地笑了。" in seen_prompts[0]
    assert _reader(res1) == "他抬头欢快地笑了。\n"
    assert res1["stats"]["harmony_edits"] == 1
    assert res1["stats"]["llm_stats"]["incomplete"] is False
    log1 = BookEditLog.load(Path(res1["log_path"]))
    assert [(e.start, e.end, e.op, e.before, e.after) for e in sorted(log1.edits, key=lambda x: x.start)] == [
        (2, 3, "del", "^", ""),
        (4, 6, "sub", "**", "欢快"),
    ]
    assert apply_and_verify(read_novel_file(src1).lines, log1.edits) == (["他抬头欢快地笑了。"], set())

    # 2. Word-internal `^` + LLM harmony `**` failure must report incomplete=True and EXIT_INCOMPLETE
    router_stub(chat=lambda model, sys_p, usr_p, *, group: ("{}", SimpleNamespace(finish_reason="stop")))
    src2 = tmp_path / "censor_harmony_fail.txt"
    src2.write_text("他抬^头**地笑了。", encoding="utf-8")
    assert cli.main(_cli_args(src2, tmp_path) + ["--strict-v2", "--harmony-llm"]) == EXIT_INCOMPLETE
    res2, = json.loads(capsys.readouterr().out)
    assert res2["stats"]["llm_stats"]["incomplete"] is True
    assert res2["stats"]["llm_stats"]["harmony_failed_batches"] == 1
    assert _reader(res2) == "他抬头**地笑了。\n"

    # 3. Deterministic known harmony slot on `^`-edited line under --no-model
    src3 = tmp_path / "censor_harmony_det.txt"
    src3.write_text("他抬^头遇到突**况。", encoding="utf-8")
    res3 = cli.wash_book(
        src3, project_root=tmp_path, out_dir=tmp_path / "out_det",
        use_model=False, render_epub=False,
    )
    assert _reader(res3) == "他抬头遇到突发状况。\n"
    assert res3["stats"]["harmony_edits"] == 1
    assert res3["stats"]["llm_stats"]["incomplete"] is False
    log3 = BookEditLog.load(Path(res3["log_path"]))
    assert apply_and_verify(read_novel_file(src3).lines, log3.edits) == (["他抬头遇到突发状况。"], set())

    # 4. PUA (`\ue000 -> 突`) + inline (`^`) + deterministic harmony (`突**况`) ALL on the SAME line!
    def pua_chat(model, sys_prompt, usr_prompt, *, group):
        return '{"P001":"突"}', SimpleNamespace(finish_reason="stop")

    router_stub(chat=pua_chat)
    src4 = tmp_path / "pua_inline_harmony.txt"
    src4.write_text("他\ue000然抬^头遇到\ue000**况。", encoding="utf-8")
    res4 = cli.wash_book(
        src4, project_root=tmp_path, out_dir=tmp_path / "out_pih",
        use_model=True, render_epub=False,
    )
    assert _reader(res4) == "他突然抬头遇到突发状况。\n"
    assert res4["stats"]["harmony_edits"] == 1
    assert res4["stats"]["llm_stats"]["incomplete"] is False
    log4 = BookEditLog.load(Path(res4["log_path"]))
    assert apply_and_verify(read_novel_file(src4).lines, log4.edits) == (["他突然抬头遇到突发状况。"], set())
    # Verify strictly non-overlapping original coordinates
    ordered4 = sorted(log4.edits, key=lambda e: (e.start, e.end))
    assert all(ordered4[i].end <= ordered4[i + 1].start for i in range(len(ordered4) - 1))

    # 5. Synthetic overlap (`*𝜐*` -> `**` after deleting `𝜐` inside slot) fails closed without corrupting offsets
    src5 = tmp_path / "synthetic_overlap.txt"
    src5.write_text("他突*𝜐*况。", encoding="utf-8")
    res5 = cli.wash_book(
        src5, project_root=tmp_path, out_dir=tmp_path / "out_overlap",
        use_model=False, force_full_rules=True, render_epub=False,
    )
    assert _reader(res5) == "他突**况。\n"
    assert res5["stats"]["harmony_edits"] == 0
    assert res5["stats"]["llm_stats"]["incomplete"] is False
    log5 = BookEditLog.load(Path(res5["log_path"]))
    assert any("deferred_for_edit_overlap" in r["reason"] for r in log5.review_queue)
    assert apply_and_verify(read_novel_file(src5).lines, log5.edits) == (["他突**况。"], set())


def _make_real_router(tmp_path: Path, handler, *, default_routing: dict | None = None) -> LLMRouter:
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    cfg = {
        "base_url": "https://mock.gateway.test/v1",
        "providers": {
            "stable": {
                "format": "openai",
                "base_url": "https://stable.mock.test/v1",
                "api_key": "sk-stable",
                "rpm_limit": 1000.0,
                "max_concurrency": 2,
                "models": ["minimax-m3.1-flash"],
            },
            "welfare": {
                "format": "openai",
                "base_url": "https://welfare.mock.test/v1",
                "api_key": "sk-welfare",
                "rpm_limit": 1000.0,
                "max_concurrency": 2,
                "models": ["glm-5.3-flash", "hy4-preview"],
            },
        },
        "models": {
            "minimax-m3.1-flash": {
                "enabled": True,
                "family": "minimax",
                "provider": "stable",
                "max_tokens": 4096,
                "temperature": 0,
            },
            "glm-5.3-flash": {
                "enabled": True,
                "family": "glm",
                "provider": "welfare",
                "max_tokens": 4096,
                "temperature": 0,
            },
            "hy4-preview": {
                "enabled": True,
                "family": "hunyuan",
                "provider": "welfare",
                "max_tokens": 4096,
                "temperature": 0,
            },
        },
        "pools": {
            "primary": ["stable/minimax-m3.1-flash", "welfare/glm-5.3-flash"],
            "secondary": ["stable/minimax-m3.1-flash", "welfare/hy4-preview"],
        },
        "default_routing": default_routing if default_routing is not None else {"primary": "glm-5.3-flash"},
    }
    (tmp_path / "config" / "models.json").write_text(json.dumps(cfg), encoding="utf-8")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return LLMRouter(tmp_path, http_client=client, sleep_fn=lambda _: None)


def test_real_llm_router_provider_isolation_pooled_secondary_and_strict_v2(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("NOVEL_WASH_PRIMARY_MODEL", raising=False)
    monkeypatch.delenv("NOVEL_WASH_SECONDARY_MODEL", raising=False)
    seen_requests: list[tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        host = req.url.host or ""
        model = body["model"]
        seen_requests.append((host, model))
        sys_p = body["messages"][0]["content"]
        usr_p = body["messages"][1]["content"]

        if "⟦SLOT" in usr_p:
            lns = [ln.split("]", 1)[0][1:] for ln in usr_p.splitlines() if ln.startswith("[L")]
            content = json.dumps({k: ["欢快"] for k in lns}, ensure_ascii=False)
        elif "反爬投毒清洗判定器" in sys_p:
            payload = {}
            for row in usr_p.splitlines():
                if not row.startswith("[L"):
                    continue
                tag, rest = row.split("]", 1)
                cids = [(int(cid), ch) for cid, ch in re.findall(r"⟦(\d+)(.)⟧", rest)]
                del_ids = [cid for cid, ch in cids if ch in ("靈", "夢", "霖", "咎", "衫")]
                keep_ids = [cid for cid, _ in cids if cid not in del_ids]
                payload[tag[1:]] = {"del": del_ids, "keep": keep_ids}
            content = json.dumps(payload, ensure_ascii=False)
        else:
            content = '{"P001":"习"}'
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {}},
        )

    router = _make_real_router(tmp_path, handler)
    try:
        # 1. Strict --provider isolation across PUA, inline, and harmony: ZERO leakage to welfare!
        pua_src = tmp_path / "pua.txt"
        pua_src.write_text("学\ue000。\n", encoding="utf-8")
        inline_src = tmp_path / "inline.txt"
        inline_src.write_text(
            "第一章 隔离\n"
            "青云城是一座古老边城，青云城有很多巡逻队。" * 10 + "\n"
            "所以三靈位夢守陾卫希霖望趁着巴最后⑸这段淋夜色咎，停衫留|在青云城中。\n"
            "他抬^头**地笑了。\n",
            encoding="utf-8",
        )
        harmony_src = tmp_path / "harmony.txt"
        harmony_src.write_text("他**地一笑。\n", encoding="utf-8")

        for bad_provider in ("does_not_exist", "stable"):
            seen_requests.clear()
            with pytest.raises(RouterConfigError):
                cli.wash_book(
                    pua_src, project_root=tmp_path, out_dir=tmp_path / f"out_pua_{bad_provider}",
                    use_model=True, group_override=bad_provider, render_epub=False, router=router,
                )
            assert seen_requests == [], f"PUA leaked to {seen_requests} under provider={bad_provider!r}"

            seen_requests.clear()
            with pytest.raises(RouterConfigError):
                cli.wash_book(
                    inline_src, project_root=tmp_path, out_dir=tmp_path / f"out_inl_{bad_provider}",
                    use_model=True, group_override=bad_provider, force_full_rules=True,
                    render_epub=False, router=router,
                )
            assert seen_requests == [], f"Inline leaked to {seen_requests} under provider={bad_provider!r}"

            seen_requests.clear()
            with pytest.raises(RouterConfigError):
                cli.wash_book(
                    harmony_src, project_root=tmp_path, out_dir=tmp_path / f"out_har_{bad_provider}",
                    use_model=True, group_override=bad_provider, restore_harmony_with_llm=True,
                    render_epub=False, router=router,
                )
            assert seen_requests == [], f"Harmony leaked to {seen_requests} under provider={bad_provider!r}"

        # Unknown provider under pooled mode also fails fast with ZERO HTTP traffic
        seen_requests.clear()
        with pytest.raises(RouterConfigError):
            cli.wash_book(
                inline_src, project_root=tmp_path, out_dir=tmp_path / "out_pool_unknown",
                use_model=True, use_pools=True, group_override="does_not_exist",
                force_full_rules=True, render_epub=False, router=router,
            )
        assert seen_requests == []

        # 2. Pooled config with pools.secondary and OMITTED default_routing.secondary runs Tier-C cross-verification!
        seen_requests.clear()
        pooled_res = cli.wash_book(
            inline_src, project_root=tmp_path, out_dir=tmp_path / "out_pooled_ok",
            use_model=True, use_pools=True, force_full_rules=True,
            restore_harmony_with_llm=True, strict_v2=True, render_epub=False, router=router,
        )
        assert ("stable.mock.test", "minimax-m3.1-flash") in seen_requests
        assert ("welfare.mock.test", "hy4-preview") in seen_requests
        lstats = pooled_res["stats"]["llm_stats"]
        assert lstats["secondary_disabled"] is False
        assert lstats["tier_c_crosscheck_tasks"] >= 1
        assert lstats["incomplete"] is False
        reader_pooled = _reader(pooled_res)
        assert "靈" not in reader_pooled and "夢" not in reader_pooled
        assert "他抬头欢快地笑了。" in reader_pooled
        decoded_inline = read_novel_file(inline_src)
        pooled_log = BookEditLog.load(Path(pooled_res["log_path"]))
        assert pooled_log.stats == pooled_res["stats"]
        assert render_reader_edition(decoded_inline.lines, pooled_log.edits) == reader_pooled
        assert Path(pooled_res["ai_path"]).read_text(encoding="utf-8") == render_ai_edition(decoded_inline.lines, pooled_log.edits)

        # 3. Explicit --secondary none / None still disables pooled secondary cleanly
        for idx_s, disabled_sec in enumerate(("none", None)):
            seen_requests.clear()
            nosec_res = cli.wash_book(
                inline_src, project_root=tmp_path, out_dir=tmp_path / f"out_pooled_nosec_{idx_s}",
                use_model=True, use_pools=True, secondary_model=disabled_sec,
                force_full_rules=True, render_epub=False, router=router,
            )
            assert all(host == "stable.mock.test" for host, _ in seen_requests)
            assert nosec_res["stats"]["llm_stats"]["secondary_disabled"] is True
            assert nosec_res["stats"]["llm_stats"]["incomplete"] is False

        # Explicit default_routing.secondary="none" is respected even under use_pools=True
        router_off = _make_real_router(
            tmp_path / "cfg_sec_off",
            handler,
            default_routing={"primary": "glm-5.3-flash", "secondary": "none"},
        )
        try:
            seen_requests.clear()
            off_res = cli.wash_book(
                inline_src, project_root=tmp_path / "cfg_sec_off", out_dir=tmp_path / "out_pooled_cfg_off",
                use_model=True, use_pools=True, force_full_rules=True, render_epub=False, router=router_off,
            )
            assert all(host == "stable.mock.test" for host, _ in seen_requests)
            assert off_res["stats"]["llm_stats"]["secondary_disabled"] is True
            assert off_res["stats"]["llm_stats"]["incomplete"] is False
        finally:
            router_off._client.close()
            router_off.close()

        # 4. Pooled --provider stable + --strict-v2 via CLI: zero leakage to welfare, secondary unresolved -> EXIT_INCOMPLETE
        seen_requests.clear()
        capsys.readouterr()
        monkeypatch.setattr(cli, "LLMRouter", lambda *args, **kwargs: router)
        rc = cli.main(
            _cli_args(inline_src, tmp_path / "cli_strict")
            + ["--use-pools", "--provider", "stable", "--force-full-rules", "--strict-v2"]
        )
        assert rc == EXIT_INCOMPLETE
        assert all(host == "stable.mock.test" for host, _ in seen_requests)
        raw_out = capsys.readouterr().out
        json_start = raw_out.index("\n[\n") + 1 if "\n[\n" in raw_out else raw_out.index("[\n")
        cli_res, = json.loads(raw_out[json_start:])
        assert cli_res["stats"]["llm_stats"]["secondary_disabled"] is False
        assert cli_res["stats"]["llm_stats"]["secondary_unresolved"] >= 1
        assert cli_res["stats"]["llm_stats"]["incomplete"] is True
        assert BookEditLog.load(Path(cli_res["log_path"])).stats == cli_res["stats"]
    finally:
        router._client.close()
        router.close()
