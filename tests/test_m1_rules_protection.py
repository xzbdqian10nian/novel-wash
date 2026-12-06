"""M1 WP-3a regression tests: stop destroying legitimate prose in group_soup & inline_rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from novel_wash.cli import wash_book
from novel_wash.edit_log import EditOp, apply_and_verify
from novel_wash.group_soup import (
    analyze_soup_line,
    detect_explicit_ads_only,
    detect_soup_and_ads,
    is_telegram_promo_block,
)
from novel_wash.inline_rules import (
    WORD_INTERNAL_CENSOR_RE,
    YUEYI_HARD_ANCHOR_RE,
    analyze_inline_pollution,
    cleanup_post_edit_artifacts,
)

GOLDEN_CASES_PATH = Path(__file__).resolve().parent / "fixtures" / "golden_v2" / "cases.json"
GOLDEN_CASES = json.loads(GOLDEN_CASES_PATH.read_text(encoding="utf-8"))
WP3A_CATEGORIES = {
    "protection_cjk_name",
    "protection_pinyin",
    "protection_technical",
    "protection_panel",
    "safe_path_bug",
    "clear_line_fp",
}
M1_WP3A_CASES = [
    c
    for c in GOLDEN_CASES
    if c.get("target_milestone") == "M1" and c.get("category") in WP3A_CATEGORIES
]
M1_EXTRA_PRESERVE_CASES = [
    c
    for c in GOLDEN_CASES
    if c.get("target_milestone") == "M1"
    and c.get("category") in {"protection_year_hexagram", "harmony_fp"}
]


def _run_full_rules(lines: list[str]) -> tuple[list[str], set[int], list[EditOp]]:
    soup_edits, _, _, soup_nums = detect_soup_and_ads(lines)
    inline_res = analyze_inline_pollution(lines, soup_edits, soup_nums)
    merged = soup_edits + inline_res.pre_edits
    post = cleanup_post_edit_artifacts(lines, merged)
    all_ops = merged + post
    out_lines, cleared = apply_and_verify(lines, all_ops)
    return out_lines, cleared, all_ops


def _run_safe_path(lines: list[str]) -> tuple[list[str], set[int], list[EditOp]]:
    ad_edits = detect_explicit_ads_only(lines)
    post = cleanup_post_edit_artifacts(lines, ad_edits)
    all_ops = ad_edits + post
    out_lines, cleared = apply_and_verify(lines, all_ops)
    return out_lines, cleared, all_ops


def test_golden_v2_m1_wp3a_inventory_not_empty():
    assert len(M1_WP3A_CASES) >= 18
    assert len(M1_EXTRA_PRESERVE_CASES) >= 3


@pytest.mark.parametrize("case", M1_WP3A_CASES, ids=lambda c: c["id"])
def test_golden_v2_m1_wp3a_cases_full_and_safe_paths(case: dict):
    lines = case["input_text"].split("\n")

    # Full path: detect_soup_and_ads + analyze_inline_pollution + cleanup_post_edit_artifacts
    full_lines, _, _ = _run_full_rules(lines)
    full_text = "\n".join(full_lines)
    for needle in case["expected_preserve"]:
        assert needle in full_text, f"[{case['id']}] full path lost {needle!r} -> {full_text!r}"
    for banned in case["expected_remove"]:
        assert banned not in full_text, f"[{case['id']}] full path kept {banned!r} -> {full_text!r}"

    # Safe path: detect_explicit_ads_only + cleanup_post_edit_artifacts
    safe_lines, _, safe_ops = _run_safe_path(lines)
    safe_text = "\n".join(safe_lines)
    if case["id"] == "adjacent_punctuation":
        # Direct safe-path assertion: explicit-ads pass must not delete any spaces or punctuation
        assert safe_ops == []
        assert safe_lines == lines
        # Clean-book WORD_INTERNAL_CENSOR_RE + cleanup_post_edit_artifacts removes ONLY `^`
        censor_ops = [
            EditOp(
                line=1,
                start=m.start(),
                end=m.end(),
                op="del",
                before=m.group(),
                after="",
                tier="rule_sym",
                reason="word_internal_censor_symbol",
                source="rule:clean_censor",
                status="approved",
            )
            for m in WORD_INTERNAL_CENSOR_RE.finditer(lines[0])
        ]
        censor_post = cleanup_post_edit_artifacts(lines, censor_ops)
        censor_out, _ = apply_and_verify(lines, censor_ops + censor_post)
        censor_text = "\n".join(censor_out)
        for needle in case["expected_preserve"]:
            assert needle in censor_text
        for banned in case["expected_remove"]:
            assert banned not in censor_text
    else:
        for needle in case["expected_preserve"]:
            assert needle in safe_text, f"[{case['id']}] safe path lost {needle!r} -> {safe_text!r}"
        for banned in case["expected_remove"]:
            assert banned not in safe_text, f"[{case['id']}] safe path kept {banned!r} -> {safe_text!r}"


@pytest.mark.parametrize("case", M1_EXTRA_PRESERVE_CASES, ids=lambda c: c["id"])
def test_golden_v2_m1_extra_year_hexagram_and_harmony_preserved(case: dict):
    lines = case["input_text"].split("\n")
    full_lines, full_cleared, full_ops = _run_full_rules(lines)
    safe_lines, safe_cleared, safe_ops = _run_safe_path(lines)
    assert full_ops == [] and full_cleared == set()
    assert safe_ops == [] and safe_cleared == set()
    for needle in case["expected_preserve"]:
        assert needle in "\n".join(full_lines)
        assert needle in "\n".join(safe_lines)


def test_img_tag_pair_preserves_intervening_prose_and_handles_attrs_nested_and_soup():
    lines = [
        "[img]https://a.example/1.jpg[/img]这是夹在两张图中间的正常剧情正文。[img]https://a.example/2.jpg[/img]",
        "[img]https://a.example/123456.jpg[/img]短正文[img]https://a.example/789012.jpg[/img]",
        "[img]https://a.example/only.jpg[/img]",
        "[img=120,80]https://a.example/1.jpg[/img]   [img width=300]https://a.example/2.jpg[/img]",
        "[img][img]https://a.example/nested.jpg[/img][/img]",
        "[img]未闭合前缀正常剧情[img]https://a.example/3.jpg[/img]",
        "[img]插图说明[/img]",
        "喂~[img]https://a.example/1.jpg[/img]别走",
    ]
    safe_out, safe_cleared, _ = _run_safe_path(lines)
    full_out, full_cleared, _ = _run_full_rules(lines)

    expected_out = [
        "这是夹在两张图中间的正常剧情正文。",
        "短正文",
        "",
        "",
        "",
        "[img]未闭合前缀正常剧情",
        "[img]插图说明[/img]",
        "喂~别走",
    ]
    assert safe_out == expected_out
    assert full_out == expected_out
    assert safe_cleared == {3, 4, 5}
    assert full_cleared == {3, 4, 5}

    # Mixed [img] + group soup lines must STILL be scored/detected as soup!
    soup_img_lines = [
        "[img]a.jpg[/img]群123456789",
        "[img]x.jpg[/img]二三四五六七八九一",
        "群234567891",
        "群234567891",
        "群234567891",
    ]
    an1 = analyze_soup_line(1, soup_img_lines[0])
    assert not an1.is_hard_protected and an1.is_high_conf
    an2 = analyze_soup_line(2, soup_img_lines[1])
    assert not an2.is_hard_protected and an2.decoded_digits == "234567891"
    _, soup_clr, _ = _run_full_rules(soup_img_lines)
    assert 1 in soup_clr and 2 in soup_clr


def test_telegram_promo_block_never_deletes_chapter_heading_and_channel_heading_ad():
    block_with_heading = [
        "━━━━━━━━━━━━━━━",
        "📚 测试向小说频道",
        "https://t.me/example_promo_chan",
        "第10章 秘密",
        "⚠️ 免责声明：本书收集自互联网，仅供学习交流使用",
        "━━━━━━━━━━━━━━━",
    ]
    assert is_telegram_promo_block(block_with_heading[1:-1]) is False

    # Emoji-prefixed chapter heading inside promo block is also protected
    block_with_emoji_heading = [
        "━━━━━━━━━━━━━━━",
        "📚 测试向小说频道",
        "https://t.me/example_promo_chan",
        "📖 第10章 秘密",
        "⚠️ 免责声明：本书收集自互联网，仅供学习交流使用",
        "━━━━━━━━━━━━━━━",
    ]
    assert is_telegram_promo_block(block_with_emoji_heading[1:-1]) is False

    safe_edits = detect_explicit_ads_only(block_with_heading)
    full_edits, _, _, _ = detect_soup_and_ads(block_with_heading)
    assert not any(e.op == "clear_line" and e.line == 4 for e in safe_edits)
    assert not any(e.op == "clear_line" and e.line == 4 for e in full_edits)

    # Without a chapter heading, genuine Telegram promo block still clears cleanly
    valid_promo = [
        "━━━━━━━━━━━━━━━",
        "📚 测试向小说频道",
        "https://t.me/example_promo_chan",
        "⚠️ 免责声明：本书收集自互联网，仅供学习交流使用",
        "━━━━━━━━━━━━━━━",
    ]
    assert is_telegram_promo_block(valid_promo[1:-1]) is True
    assert {e.line for e in detect_explicit_ads_only(valid_promo) if e.op == "clear_line"} == {1, 2, 3, 4, 5}

    # Standalone Telegram channel heading ad (with or without space) clears while ordinary prose survives
    tg_lines = [
        "Telegram频道：@novel_updates",
        "Telegram 频道：@novel_updates",
        "电报群：https://t.me/demo_books_group",
        "他打开Telegram给朋友发了条消息。",
    ]
    safe_out, safe_clr, _ = _run_safe_path(tg_lines)
    full_out, full_clr, _ = _run_full_rules(tg_lines)
    assert safe_out == ["", "", "", "他打开Telegram给朋友发了条消息。"]
    assert full_out == ["", "", "", "他打开Telegram给朋友发了条消息。"]
    assert safe_clr == {1, 2, 3}
    assert full_clr == {1, 2, 3}


def test_scene_dividers_parity_between_safe_and_full_paths():
    lines = [
        "他推门离去。",
        "*****",
        "-----",
        "=====",
        "***",
        "*",
        "天已经亮了。",
    ]
    safe_out, safe_clr, safe_ops = _run_safe_path(lines)
    full_out, full_clr, full_ops = _run_full_rules(lines)
    assert safe_ops == [] and full_ops == []
    assert safe_clr == set() and full_clr == set()
    assert safe_out == lines and full_out == lines


def test_analyze_soup_line_hard_protects_structured_and_blocks_ad_bypasses():
    protected_lines = [
        "LV0（0/1000）",
        "【境界：LV0（0/1000）】",
        "Lv.12",
        "HP: 1200/1200 MP: 800/800",
        "【HP: 1200/1200 MP: 800/800】",
        "[属性面板]",
        "经验值：500/1000",
        "力量：18 敏捷：15",
        "2025-12-05 14:30:00",
        "日志：2025-12-05 14:30:00",
        "00:12:34",
        "1998.07.15",
        "档案日期：1998.07.15",
        "2024/03/01",
        "E = mc^2",
        "F = ma",
        "a^2 + b^2 = c^2",
        "x + y = 10",
        "silk12345",
        "ID: 12345",
        "A-012345",
        "屏幕显示 E = mc^2，编号 silk12345，倒计时00:12:34。",
    ]
    for idx, ln in enumerate(protected_lines, start=1):
        an = analyze_soup_line(idx, ln)
        assert an.is_hard_protected, f"Expected hard protection for {ln!r}"
        assert not an.is_high_conf, f"Unexpected high_conf soup for {ln!r}"

    # Full book run alongside genuine recurring group soup keeps all protected lines intact
    mixed = protected_lines + ["群234567891", "群234567891", "群234567891", "234567891"]
    out_lines, cleared, _ = _run_full_rules(mixed)
    for i, ln in enumerate(protected_lines):
        assert (i + 1) not in cleared, f"Protected line cleared: {ln!r}"
        assert out_lines[i] == ln

    # Real pirate group-number ads & obfuscated contact lines must NEVER bypass soup scoring
    ad_bypass_attempts = [
        "群123456",
        "qq123456789",
        "q=123456789",
        "q=123-456-789",
        "qq=123-456789",
        "q=san456789",
        "vx=abc123456",
        "san=si-wu-liu-qi-ba-jiu",
        "q+q=123456789",
        "Q-1=234567891",
        "san456789",
        "san 456789",
        "san:456789",
        "san=456789",
        "扣扣 ID: 123456789",
        "V-abc12345",
        "1:23:45:67:89",
        "2024-03-01-567",
        "外12:34:56七八九",
        "2025-12-05 987654321",
        "进度：123456789",
        "积分：123456789",
        "lin1234567",
        "shan456789",
        "shi456789",
        "qqqun12345678",
        "waiqun12345678",
        "yueyi12345678",
        "壹饵衫④-捂 硫琦岜 氿|君羊",
    ]
    for soup_ln in ad_bypass_attempts:
        an = analyze_soup_line(1, soup_ln)
        assert not an.is_hard_protected, f"Ad/soup line falsely hard-protected: {soup_ln!r}"


def test_real_dirty_lines_preserve_names_tech_terms_pinyin_greek_roman_and_exponents():
    # Real confirmed-dirty lines with Yueyi hard anchors (`𝞺`, `\u200b`, `⑸陾|`) directly adjacent to protected tokens
    lines = [
        "第一章 真实脏行保护",
        "青云城是一座古老边城，青云城有很多巡逻队。" * 12,
        "他用𝞺U盘拷走𝞺C语言程序，查看𝞺B超报告，接下𝞺A级任务调查𝞺T病毒，穿𝞺T恤看𝞺X光，走𝞺S形，令𝞺san值狂掉。",
        "他吃维他命C𝞺和水果，还有维生素B𝞺片。",
        "张肆𝞺入席，江柒柒𝞺走了，伍𝞺冷哼一声，阿澪𝞺回头，靈𝞺与夢𝞺浮现。",
        "“这个\u200bsāo包，\u200btā妈的！”他端起\u200b步qiāng望向\u200b千jǐng，骂道：“cào！”",
        "Ⅲ型机甲与Ⅰ代参数：5 μm，π≈3.14，α射线、β测试、θ角，还有2^n、(a+b)^2与10^-6，混入⑸陾|噪声。",
        "胡诌、逡巡、麇集、镏金均保留，混入⑸陾|噪声。",
    ]
    se, _, _, sn = detect_soup_and_ads(lines)
    res = analyze_inline_pollution(lines, se, sn)
    merged = se + res.pre_edits
    post = cleanup_post_edit_artifacts(lines, merged)
    out, _ = apply_and_verify(lines, merged + post)

    # Every watermark anchor/noise MUST be stripped
    assert "𝞺" not in out[2] and "𝞺" not in out[3] and "𝞺" not in out[4]
    assert "\u200b" not in out[5]
    assert "⑸" not in out[6] and "陾" not in out[6] and "|" not in out[6]
    assert "⑸" not in out[7] and "陾" not in out[7] and "|" not in out[7]

    # 100% of every protected technical term, name, pinyin, Roman/Greek, math exponent, and lexical word survives
    assert out[2] == "他用U盘拷走C语言程序，查看B超报告，接下A级任务调查T病毒，穿T恤看X光，走S形，令san值狂掉。"
    assert out[3] == "他吃维他命C和水果，还有维生素B片。"
    assert out[4] == "张肆入席，江柒柒走了，伍冷哼一声，阿澪回头，靈与夢浮现。"
    assert out[5] == "“这个sāo包，tā妈的！”他端起步qiāng望向千jǐng，骂道：“cào！”"
    for token in ("Ⅲ型机甲", "Ⅰ代", "5 μm", "π≈3.14", "α射线", "β测试", "θ角", "2^n", "(a+b)^2", "10^-6"):
        assert token in out[6], f"Missing {token!r} in {out[6]!r}"
    for word in ("胡诌", "逡巡", "麇集", "镏金"):
        assert word in out[7], f"Missing {word!r} in {out[7]!r}"

    # Ambiguous CJK adjacent to `𝞺` on line 5 are routed as Tier-C LLM candidates (never Tier-N or rule-deleted)
    t5 = next(t for t in res.tasks if t.line_num == 5)
    t5_by_char = {c.char: (c.tier, c.reason) for c in t5.candidates}
    for ch in ("肆", "柒", "伍", "澪", "靈", "夢"):
        assert t5_by_char[ch] == ("C", "ambiguous_tier_r_candidate")


def test_clean_names_emit_zero_tasks_and_force_full_rules_preserves_all(tmp_path: Path):
    lines = [
        "第一章 宴席",
        "伍大人请江柒柒和张肆入席。",
        "陆月怡回头，侍女喊道：“月怡姑娘！”",
        "悦怡、玥漪与越漪微微颔首，轻声道：“别急。”",
        "伍长说不能肆意妄为，柒号的任务也不可能一蹴而就。",
    ]
    se, _, _, sn = detect_soup_and_ads(lines)
    res = analyze_inline_pollution(lines, se, sn)
    assert se == []
    assert res.pre_edits == []
    assert res.tasks == []
    assert res.eligible_cjk == set()

    # Single dirty line in a book must NOT unlock 102 core_watermarks book-wide
    single_dirty = lines + ["这里只有一个^符号和⑸水印。"]
    se1, _, _, sn1 = detect_soup_and_ads(single_dirty)
    res1 = analyze_inline_pollution(single_dirty, se1, sn1)
    assert len(res1.dirty_line_nums) == 1
    assert res1.eligible_cjk == set()
    assert all(t.line_num == 6 for t in res1.tasks)

    # End-to-end wash_book under --force-full-rules (--no-model) preserves all names/idioms 100%
    book = tmp_path / "m1_force_full.txt"
    book.write_text("\n".join(lines) + "\n", encoding="utf-8")
    project_root = Path(__file__).resolve().parents[1]
    wres = wash_book(
        book,
        project_root=project_root,
        out_dir=tmp_path / "out",
        use_model=False,
        force_full_rules=True,
        render_epub=False,
    )
    assert wres["stats"]["total_approved_edits"] == 0
    assert Path(wres["ai_path"]).read_text(encoding="utf-8") == "\n".join(lines) + "\n"


def test_traditional_and_lexicon_ambiguous_chars_never_fall_through_to_tier_n():
    lines = [
        "第一章 繁簡與詞表",
        "正常简体正文段落，没有任何防盗水印或乱码，大家安心阅读。" * 8,
        "第一條髒行混入⑸陾|水印噪聲。",
        "第二條髒行混入⑸陾|水印噪聲。",
        "處大陸北境之時，精靈與隊伍在肆意狂風中見到伍大人與柒號，混入⑸陾|噪聲。",
        "她的队伍在肆意狂风中一蹴而就，胡诌与逡巡不停，混入⑸陾|噪声。",
    ]
    se, _, _, sn = detect_soup_and_ads(lines)
    res = analyze_inline_pollution(lines, se, sn)
    assert len(res.dirty_line_nums) >= 3
    assert "伍" in res.eligible_cjk and "肆" in res.eligible_cjk and "柒" in res.eligible_cjk

    # Traditional dirty line (L5): 伍/肆/柒/陸/靈 must NEVER be assigned Tier-N (or even Tier-C)
    for t in res.tasks:
        if t.line_num == 5:
            for c in t.candidates:
                if c.char in {"伍", "肆", "柒", "陸", "靈"}:
                    pytest.fail(f"Traditional prose char {c.char!r} leaked into task as tier={c.tier}")
        if t.line_num == 6:
            for c in t.candidates:
                if c.char in {"伍", "肆", "蹴", "诌", "逡"}:
                    pytest.fail(f"Simplified lexicon char {c.char!r} leaked into task as tier={c.tier}")


def test_yueyi_brand_ad_recall_and_word_internal_censor_on_human_name():
    lines = [
        "陆月怡和月怡姑娘还有悦怡、玥漪、越漪在花园散步。",
        "陆月^怡回头，陆月`怡微笑。",
        "“别急-月!@漪#$首%^发&，前辈。”",
        "这里混着月·漪、月-怡、月椅以及月漪水印。",
    ]
    out, _, _ = _run_full_rules(lines)
    assert out[0] == lines[0]
    assert out[1] == "陆月怡回头，陆月怡微笑。"
    assert out[2] == "“别急，前辈。”"
    assert out[3] == "这里混着、、以及水印。"


def test_financial_numeral_run_latin_lookalikes_and_lowercase_stray_recall():
    lines = [
        "第一章 召回验证",
        "青云城是一座古老边城，青云城有很多巡逻队。" * 12,
        "他看着窗外壹贰叁肆伍陆柒捌玖叹了口气。",
        "这幅画价值壹佰贰拾叁万元，江柒柒和伍大人点头。",
        "正文混入ƧƽƼƷȜȢƄǝƒı水印，但保留sāo包和tā妈的和ḿ。",
        "他说id话，他走pk路，她开h口，他穿xt恤，混入⑸陾|噪声。",
        "他用ID查PK记录，开A口穿T恤，混入⑸陾|噪声。",
    ]
    # Verify targeted Latin Extended-A/B lookalikes still match YUEYI_HARD_ANCHOR_RE while pinyin tones do not
    for lookalike in "ƧƽƼƷȜȢƄǝƒı":
        assert YUEYI_HARD_ANCHOR_RE.search(lookalike), f"Lookalike {lookalike!r} should be anchored"
    for py_ch in "āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜüńňǹḿɑɡ":
        assert not YUEYI_HARD_ANCHOR_RE.search(py_ch), f"Pinyin char {py_ch!r} must NOT be anchored"

    out, _, _ = _run_full_rules(lines)
    assert out[2] == "他看着窗外叹了口气。"
    assert out[3] == lines[3]
    for lookalike in "ƧƽƼƷȜȢƄǝƒı":
        assert lookalike not in out[4]
    for keep in ("sāo包", "tā妈的", "ḿ"):
        assert keep in out[4]
    # Lowercase id, pk, h, xt peeled on dirty line while uppercase ID, PK, A口, T恤 survive
    assert out[5] == "他说话，他走路，她开口，他穿恤，混入噪声。"
    assert out[6] == "他用ID查PK记录，开A口穿T恤，混入噪声。"


def test_pass2_only_deletes_strict_soup_and_routes_ambiguous_chars_to_llm():
    lines = [
        "第一章 混合测试",
        "青云城是一座古老边城，青云城有很多巡逻队。" * 12,
        "所以三靈位夢守陾卫希霖望趁着巴最后⑸这段淋夜色咎,停衫留|在青云;城中V,好好I的揪查探,",
        "她把x和y代入方程，又画了个z轴。",
    ]
    se, _, _, sn = detect_soup_and_ads(lines)
    res = analyze_inline_pollution(lines, se, sn)
    peeled, _ = apply_and_verify(lines, se + res.pre_edits)

    assert "陾" not in peeled[2]
    assert "⑸" not in peeled[2]
    assert "|" not in peeled[2] and ";" not in peeled[2]
    assert "V" not in peeled[2] and "I" not in peeled[2]
    assert "靈" in peeled[2] and "夢" in peeled[2]
    t3 = next(t for t in res.tasks if t.line_num == 3)
    cand_map = {c.char: (c.tier, c.reason) for c in t3.candidates}
    assert cand_map["靈"] == ("C", "ambiguous_tier_r_candidate")
    assert cand_map["夢"] == ("C", "ambiguous_tier_r_candidate")
    assert peeled[3] == lines[3]


def test_technical_acronyms_and_single_letter_compounds_protected_on_dirty_lines():
    lines = [
        "第一章 技术词保护",
        "他用U盘拷走C语言程序，看B超、查T病毒、测DNA和RNA，戴X光片，穿T恤走S形，A级B型C区D罩杯E股F轮G站H座I栋J班K组L队M类N款O版P面Q端R口S线T片U药V剂W针X菌Y毒Z星，还有LV12、HP、MP、EXP、CPU、GPU、USB、WiFi、5G、4G、3D、2D、KTV、ATM、ICU、CEO、HR、OK、ID、IP、TV、APP、AI、BGM、CG、PV、MV、NPC、VIP、BOSS、MVP、PK、QQ，混入⑸陾|噪声。",
    ]
    out, _, _ = _run_full_rules(lines)
    assert "⑸" not in out[1] and "陾" not in out[1] and "|" not in out[1]
    for token in (
        "U盘", "C语言", "B超", "T病毒", "DNA", "RNA", "X光", "T恤", "S形",
        "A级", "B型", "C区", "D罩杯", "E股", "F轮", "G站", "H座", "I栋",
        "LV12", "HP", "MP", "EXP", "CPU", "GPU", "USB", "WiFi", "5G", "4G",
        "3D", "2D", "KTV", "ATM", "ICU", "CEO", "HR", "OK", "ID", "IP",
        "TV", "APP", "AI", "BGM", "CG", "PV", "MV", "NPC", "VIP", "BOSS",
        "MVP", "PK", "QQ",
    ):
        assert token in out[1], f"Technical token {token!r} was corrupted in {out[1]!r}"


def test_cleanup_post_edit_artifacts_strict_bracket_space_and_censor_scope():
    lines = [
        "正文（）[ad]继续。",
        "正文[ad]（）继续。",
        "正文()[ad]继续。",
        "正文（[ad]）继续。",
        "正文（ [ad] ）继续。",
        "他说：“你  好，世^界！”  转身离开。",
        "他说：“你  ^好！”",
        "世 [ad] 界",
        "1)和^谐",
    ]
    edits = [
        EditOp(line=1, start=4, end=8, op="del", before="[ad]", after="", tier="ad", reason="test_ad", source="test", status="approved"),
        EditOp(line=2, start=2, end=6, op="del", before="[ad]", after="", tier="ad", reason="test_ad", source="test", status="approved"),
        EditOp(line=3, start=4, end=8, op="del", before="[ad]", after="", tier="ad", reason="test_ad", source="test", status="approved"),
        EditOp(line=4, start=3, end=7, op="del", before="[ad]", after="", tier="ad", reason="test_ad", source="test", status="approved"),
        EditOp(line=5, start=4, end=8, op="del", before="[ad]", after="", tier="ad", reason="test_ad", source="test", status="approved"),
        EditOp(line=6, start=10, end=11, op="del", before="^", after="", tier="rule_sym", reason="word_internal_censor_symbol", source="test", status="approved"),
        EditOp(line=7, start=7, end=8, op="del", before="^", after="", tier="rule_sym", reason="word_internal_censor_symbol", source="test", status="approved"),
        EditOp(line=8, start=2, end=6, op="del", before="[ad]", after="", tier="ad", reason="test_ad", source="test", status="approved"),
        EditOp(line=9, start=3, end=4, op="del", before="^", after="", tier="rule_sym", reason="word_internal_censor_symbol", source="test", status="approved"),
    ]
    post = cleanup_post_edit_artifacts(lines, edits)
    out, _ = apply_and_verify(lines, edits + post)

    assert out[0] == "正文（）继续。"
    assert out[1] == "正文（）继续。"
    assert out[2] == "正文()继续。"
    assert out[3] == "正文继续。"
    assert out[4] == "正文继续。"
    assert out[5] == "他说：“你  好，世界！”  转身离开。"
    assert out[6] == "他说：“你  好！”"
    assert out[7] == "世界"
    # Unbalanced list paren `1)` next to word-internal `^` is NOT stripped by Block 4
    assert out[8] == "1)和谐"
