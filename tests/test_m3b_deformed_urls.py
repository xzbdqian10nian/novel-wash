"""M3b tests: NFKC/math-alnum/Cyrillic/zero-width/spaced deformed URLs, interstitials, ReDoS & P2-37."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from novel_wash.edit_log import apply_and_verify
from novel_wash.group_soup import (
    FULL_LINE_AD_PATTERNS,
    INLINE_AD_PATTERNS,
    _build_url_fold_view,
    _non_lingdian_enclosing_url_spans,
    analyze_soup_line,
    detect_explicit_ads_only,
    detect_soup_and_ads,
    find_inline_ad_spans,
)
from novel_wash.inline_rules import analyze_inline_pollution

GOLDEN_CASES_PATH = Path(__file__).resolve().parent / "fixtures" / "golden_v2" / "cases.json"
GOLDEN_CASES = json.loads(GOLDEN_CASES_PATH.read_text(encoding="utf-8"))


def _assert_fold_invariants(line: str, folded: str, spans: list[tuple[int, int]]) -> None:
    assert len(folded) == len(spans), f"Length mismatch for {line!r}: {len(folded)} vs {len(spans)}"
    prev_end = 0
    for st, en in spans:
        assert 0 <= st < en <= len(line), f"Invalid span {(st, en)} for len {len(line)} ({line!r})"
        assert st >= prev_end, f"Non-monotonic spans in {line!r}: {prev_end} > {st}"
        prev_end = en


def test_url_fold_view_core_transforms_and_span_invariants():
    # Clean Chinese line fast-path preserves text and 1:1 spans
    clean = "他走进了房间，望着窗外的风景，轻轻叹了口气。"
    folded_clean, spans_clean = _build_url_fold_view(clean)
    assert folded_clean == clean
    _assert_fold_invariants(clean, folded_clean, spans_clean)

    # Fullwidth, math-alnum, Cyrillic (domain-hinted), zero-width, CJK-dot, spaced
    cases = [
        ("ｈｔｔｐｓ：//ｗｗｗ.１０１ｋｋｓ.ｃｏｍ", "https://www.101kks.com"),
        ("𝟏𝟎𝟏𝐤𝐤𝐬.𝐜𝐨𝐦", "101kks.com"),
        ("𝒘𝒘𝒘.𝒚𝒆𝒖𝒅𝒖𝒔𝒌.𝒄𝒐𝒎", "www.yeudusk.com"),
        ("𝐮𝐣𝐱𝐬𝐰.𝐨𝐫𝐠", "ujxsw.org"),
        ("ℎ𝑡𝑡𝑝𝑠://𝑦𝑒𝑢𝑑𝑢𝑠𝑘.𝑐𝑜𝑚", "https://yeudusk.com"),
        ("suimеng.lа", "suimeng.la"),
        ("www.ujхsw.org", "www.ujxsw.org"),
        ("suimеng", "suimeng"),
        ("w\u200bw\u200bw.101kks.com", "www.101kks.com"),
        ("www.\u200c101\u2060kks.\u00adcom", "www.101kks.com"),
        ("w\u200dw\u200dw.101kks.com", "www.101kks.com"),
        ("www。yeudusk。com", "www.yeudusk.com"),
        ("101kks．com", "101kks.com"),
        ("w w w . 1 0 1 k k s . c o m", "www.101kks.com"),
        ("h t t p s : / / y e u d u s k . c o m", "https://yeudusk.com"),
        ("s u i m e n g . l a", "suimeng.la"),
        ("s u i m е n g . l а", "suimeng.la"),
        ("www . yeudusk . com", "www.yeudusk.com"),
        ("https : // www . 101kks . com", "https://www.101kks.com"),
        ("https: / / www.yeudusk.com", "https://www.yeudusk.com"),
        ("（w w w . 1 0 1 k k s . c o m）", "（www.101kks.com）"),
    ]
    for raw, expected in cases:
        folded, spans = _build_url_fold_view(raw)
        assert folded == expected, f"Fold mismatch for {raw!r}: got {folded!r}, expected {expected!r}"
        _assert_fold_invariants(raw, folded, spans)

    # Guardrails: CJK sentence period, pure Cyrillic, kaomoji, emoji ZWJ must NOT be mangled
    unchanged_dot = [
        "他走进了房间。VIP室就在对面。",
        "他写完了代码．NET是开发平台。",
        "他打开了电视。TV上正在播报新闻。",
        "他在写代码。IO操作非常慢。",
    ]
    for raw in unchanged_dot:
        folded, spans = _build_url_fold_view(raw)
        assert "." not in folded, f"Sentence period turned into dot for {raw!r}: {folded!r}"
        _assert_fold_invariants(raw, folded, spans)

    for raw in ("Привет，同志。", "аеорсх", "Σ(ŎдŎ|||)ﾉﾉ", "👩\u200d💻"):
        folded, spans = _build_url_fold_view(raw)
        assert folded == raw, f"Non-domain text unexpectedly altered: {raw!r} -> {folded!r}"
        _assert_fold_invariants(raw, folded, spans)

    # Normal prose spacing must remain intact
    for raw in ("HP: 1200/1200 MP: 800/800", "Mr. Smith", "Lv. 12", "see biquge.com", "a biquge.com"):
        folded, spans = _build_url_fold_view(raw)
        assert folded == raw.lower(), f"Normal prose spacing altered: {raw!r} -> {folded!r}"
        _assert_fold_invariants(raw, folded, spans)


@pytest.mark.parametrize(
    "ad_token",
    [
        "ｈｔｔｐｓ://ｗｗｗ.101kks.ｃｏｍ",
        "ｈｔｔｐｓ：//ｗｗｗ.１０１ｋｋｓ.ｃｏｍ",
        "𝟏𝟎𝟏𝐤𝐤𝐬.𝐜𝐨𝐦",
        "𝒘𝒘𝒘.𝒚𝒆𝒖𝒅𝒖𝒔𝒌.𝒄𝒐𝒎",
        "𝐮𝐣𝐱𝐬𝐰.𝐨𝐫𝐠",
        "ℎ𝑡𝑡𝑝𝑠://𝑦𝑒𝑢𝑑𝑢𝑠𝑘.𝑐𝑜𝑚",
        "suimеng.lа",
        "www.ujхsw.org",
        "w\u200bw\u200bw.101kks.com",
        "www.\u200c101\u2060kks.\u00adcom",
        "w\u200dw\u200dw.101kks.com",
        "w w w . 1 0 1 k k s . c o m",
        "h t t p s : / / y e u d u s k . c o m",
        "s u i m e n g . l a",
        "s u i m е n g . l а",
        "www。yeudusk。com",
        "101kks．com",
        "（ｈｔｔｐｓ://ｗｗｗ.ｙｅｕｄｕｓｋ.ｃｏｍ）",
        "（www.yeudusk.com）",
        "【ｈｔｔｐｓ://ｗｗｗ.101kks.ｃｏｍ】",
        "（首发网址：www.yeudusk.com）",
        "www.biquge5200.com",
        "m.xbiquge.cc/book/123.html",
        "www.bqg99.cc",
        "www.piaotian.com",
        "www.69shuba.com",
        "www.uukanshu.net",
        "www.shuquge.com",
        "www.paoshu8.info",
        "www.quanben.io",
        "www.ptwxz.com",
        "www.lewen.tw",
        "www.1qxs.com",
        "www.beqege.com",
        "www.lingdiankanshu.com",
    ],
)
def test_deformed_scraper_urls_full_line_and_inline_both_paths(ad_token: str):
    # 1. Standalone full line -> cleared in both explicit-ad and full soup paths
    standalone = ["他合上书。", ad_token, "夜色渐深。"]
    c_ops = detect_explicit_ads_only(standalone)
    c_out, c_clr = apply_and_verify(standalone, c_ops)
    assert c_out == ["他合上书。", "", "夜色渐深。"]
    assert 2 in c_clr

    f_ops, _, _, soup_nums = detect_soup_and_ads(standalone)
    f_out, f_clr = apply_and_verify(standalone, f_ops)
    assert f_out == ["他合上书。", "", "夜色渐深。"]
    assert 2 in f_clr
    assert 2 not in soup_nums

    # 2. Inline embedded in prose -> stripped cleanly, surrounding prose intact in both paths
    inline_lines = [f"他合上书，{ad_token}走出房间。"]
    ci_ops = detect_explicit_ads_only(inline_lines)
    ci_out, ci_clr = apply_and_verify(inline_lines, ci_ops)
    assert ci_out == ["他合上书，走出房间。"]
    assert ci_clr == set()

    fi_ops, _, _, _ = detect_soup_and_ads(inline_lines)
    fi_out, fi_clr = apply_and_verify(inline_lines, fi_ops)
    assert fi_out == ["他合上书，走出房间。"]
    assert fi_clr == set()


def test_enclosing_brackets_only_stripped_when_purely_ad():
    lines = [
        "正文（www.yeudusk.com）继续。",
        "正文【ｈｔｔｐｓ://ｗｗｗ.101kks.ｃｏｍ】继续。",
        "正文（首发网址：www.yeudusk.com）继续。",
        "正文（详见www.yeudusk.com说明）继续。",
        "正文（原本说明）www.yeudusk.com继续。",
    ]
    expected = [
        "正文继续。",
        "正文继续。",
        "正文继续。",
        "正文（详见说明）继续。",
        "正文（原本说明）继续。",
    ]
    c_out, _ = apply_and_verify(lines, detect_explicit_ads_only(lines))
    assert c_out == expected
    f_ops, _, _, _ = detect_soup_and_ads(lines)
    f_out, _ = apply_and_verify(lines, f_ops)
    assert f_out == expected


@pytest.mark.parametrize(
    "case_id",
    [
        "ad_yeudusk",
        "ad_fullwidth_url",
        "ad_cyrillic",
        "ad_spaced_domain",
        "ad_next_page",
        "ad_manual_typing",
        "chapter_stub",
        "chapter_truncated",
    ],
)
def test_golden_v2_m3_deformed_ad_and_stub_truncated_cases(case_id: str):
    case = next(c for c in GOLDEN_CASES if c["id"] == case_id)
    lines = case["input_text"].split("\n")

    for mode, ops in (
        ("explicit", detect_explicit_ads_only(lines)),
        ("soup", detect_soup_and_ads(lines)[0]),
    ):
        out_lines, _ = apply_and_verify(lines, ops)
        out_text = "\n".join(out_lines)
        for keep in case["expected_preserve"]:
            assert keep in out_text, f"[{case_id}/{mode}] lost {keep!r} in {out_text!r}"
        for banned in case["expected_remove"]:
            assert banned not in out_text, f"[{case_id}/{mode}] kept {banned!r} in {out_text!r}"


@pytest.mark.parametrize(
    "banner",
    [
        "正在手打中，请稍等片刻，内容更新后，请重新刷新页面，即可获取最新更新！",
        "章节内容正在手打中，请稍等片刻，内容更新后，请重新刷新页面，即可获取最新更新！",
        "章节内容正在手打中，请稍等片刻...",
        "内容更新后，请重新刷新页面，即可获取最新更新！",
        "内容更新后，请重新刷新页面...",
        "正在手打中，请稍后刷新",
        "正在手打中，請稍後刷新",
        "天才一秒记住本站地址：www.biquge.com。笔趣阁手机版阅读网址：m.biquge.com",
        "天才一秒记住本站地址：[笔趣阁] https://www.biquge.com/最快更新！无广告！",
        "天才一秒记住本站地址：ｈｔｔｐｓ://ｗｗｗ.101kks.ｃｏｍ",
        "一秒记住【笔趣阁 www.biquge.com】，精彩小说无弹窗免费阅读！",
        "一秒记住【笔趣阁】，精彩小说无弹窗免费阅读！",
        "一秒记住【１０１ｋｋｓ.ｃｏｍ】，精彩小说无弹窗免费阅读！",
        "请记住本书首发域名：www.101kks.com。",
        "请记住本书首发域名：𝟏𝟎𝟏𝐤𝐤𝐬.𝐜𝐨𝐦",
        "手机版阅读网址：m.yeudusk.com",
        "笔趣阁手机版阅读网址：ｍ.ｂｉｑｕｇｅ.ｃｏｍ",
        "最新网址：ｈｔｔｐｓ://ｗｗｗ.101kks.ｃｏｍ",
        "永久地址：w w w . u j x s w . o r g",
        "本章未完，请点击下一页继续阅读",
        "本章未完，請點擊下一頁繼續閱讀",
        "小主，这个章节后面还有哦，请点击下一页继续阅读，后面更精彩！",
        "（本章未完，请翻页）",
        "请点击下一页继续阅读",
    ],
)
def test_interstitial_and_promo_banners_full_line_and_inline(banner: str):
    # Full line clear
    full_lines = ["他推开木门。", banner, "走廊里一片寂静。"]
    c_out, c_clr = apply_and_verify(full_lines, detect_explicit_ads_only(full_lines))
    assert c_out == ["他推开木门。", "", "走廊里一片寂静。"]
    assert 2 in c_clr

    f_ops, _, _, soup_nums = detect_soup_and_ads(full_lines)
    f_out, f_clr = apply_and_verify(full_lines, f_ops)
    assert f_out == ["他推开木门。", "", "走廊里一片寂静。"]
    assert 2 in f_clr
    assert 2 not in soup_nums

    # Inline glued to prose
    inline_lines = [f"他推开木门。{banner}"]
    ci_out, ci_clr = apply_and_verify(inline_lines, detect_explicit_ads_only(inline_lines))
    assert ci_out == ["他推开木门。"]
    assert ci_clr == set()

    fi_ops, _, _, _ = detect_soup_and_ads(inline_lines)
    fi_out, fi_clr = apply_and_verify(inline_lines, fi_ops)
    assert fi_out == ["他推开木门。"]
    assert fi_clr == set()


@pytest.mark.parametrize(
    "safe_line",
    [
        "他走进了房间。VIP室就在对面。",
        "他打开了电视。TV上正在播报新闻。",
        "他在写代码。IO操作非常慢。",
        "他写完了代码．NET是开发平台。",
        "他使用socket.io通信",
        "他使用node.js、vue.js和next.js。",
        "他学习C++.com语法",
        "a市",
        "a大",
        "https://rss.sfacg.com/img/cover.jpg",
        "https://github.com/org/repo",
        "https://example.com/docs",
        "https://evil.com/m.lingdian.com",
        "https://evil.com/www.yeudusk.com",
        "ｈｔｔｐｓ://ｅｖｉｌ.ｃｏｍ/ｍ.ｌｉｎｇｄｉａｎ.ｃｏｍ",
        "https://user@www.yeudusk.com/book",
        "https://www.yeudusk.com:8443/book",
        "https://www.yeudusk.com@docs.example.org/book",
        "他访问https://docs.example.org/?next='https://101kks.com'，然后离开。",
        "他访问https://docs.example.org/#https://suimeng.la，然后离开。",
        "<灾厄级>",
        "[img]正文[img]",
        "Σ(ŎдŎ|||)ﾉﾉ",
        "(￣ω￣=)",
        "第10章 笔趣阁的秘密",
        "第42章 正在手打中",
        "第42章 正在手打中，请稍后刷新",
        "“本章未完”",
        "“正在手打中”",
        "“手打中？”",
        "“记住网址什么的别提了”",
        "“本章未完，请点击下一页继续阅读”",
        "他轻声说：“Привет，同志。”",
        "他在看lewen笔记，实验编号qb5和b5200已归档。",
        "屏幕上写着yeudusk几个陌生字母。",
    ],
)
def test_hard_false_positive_guardrails_untouched(safe_line: str):
    assert find_inline_ad_spans(safe_line) == [], f"Inline false positive on {safe_line!r}"
    assert detect_explicit_ads_only([safe_line]) == [], f"Explicit-ads false positive on {safe_line!r}"
    soup_ops, _, _, _ = detect_soup_and_ads([safe_line])
    assert soup_ops == [], f"Soup/ad false positive on {safe_line!r}: {soup_ops!r}"


def test_ad_banner_does_not_pollute_soup_line_nums_while_real_soup_does():
    lines = [
        "第1章 开始",
        "一秒记住【笔趣阁 www.biquge.com】，精彩小说无弹窗免费阅读！",
        "天才一秒记住本站地址：www.101kks.com",
        "正在手打中，请稍等片刻，内容更新后，请重新刷新页面，即可获取最新更新！",
        "ｈｔｔｐｓ://ｗｗｗ.101kks.ｃｏｍ",
        "[img]https://a.example/123456.jpg[/img]",
        "壹饵衫④-捂 硫琦岜 氿|君羊",
        "群887766551",
        "群887766551",
        "群887766551",
        "887766551",
        "他只有一个苹果。",
    ]
    edits, _, clusters, soup_line_nums = detect_soup_and_ads(lines)
    by_line = {e.line: e for e in edits if e.op == "clear_line"}

    # Pure ad banners cleared with tier="ad", NEVER added to soup_line_nums
    for ad_ln in (2, 3, 4, 5, 6):
        assert ad_ln in by_line
        assert by_line[ad_ln].tier == "ad"
        assert ad_ln not in soup_line_nums
        an = analyze_soup_line(ad_ln, lines[ad_ln - 1])
        assert "ad_banner" in an.signals

    # Real group soup lines (high-conf + cluster-rescued) cleared with tier="soup" AND added to soup_line_nums
    assert "887766551" in clusters
    for soup_ln in (7, 8, 9, 10, 11):
        assert soup_ln in by_line
        assert by_line[soup_ln].tier == "soup"
        assert soup_ln in soup_line_nums

    assert 1 not in by_line and 12 not in by_line

    # A book with ONLY site-ad banners must never seed `一` into inline homophone self-learner
    ad_only_book = [
        "第1章 清爽",
        "一秒记住【笔趣阁 www.biquge.com】，精彩小说无弹窗免费阅读！",
        "一秒记住【笔趣阁 www.biquge.com】，精彩小说无弹窗免费阅读！",
        "一秒记住【笔趣阁 www.biquge.com】，精彩小说无弹窗免费阅读！",
        "他只有一个苹果，一个梨子，一本书。",
    ]
    se_ad, _, _, sn_ad = detect_soup_and_ads(ad_only_book)
    assert sn_ad == set()
    inline_res = analyze_inline_pollution(ad_only_book, se_ad, sn_ad)
    assert "一" not in inline_res.eligible_cjk
    assert inline_res.tasks == []


@pytest.mark.parametrize(
    "payload",
    [
        "首发" + " " * 1990 + "b",
        "http" + "\u3000" * 1990 + "b",
        "w " * 2000,
        "a" * 10000 + ".com",
        "t" * 10000 + ".com",
        "[img]" + "/a" * 2000,
        "正在手打中" + "，" * 5000 + "b",
        "（" * 2000 + "www.101kks.com" + "）" * 2000,
    ],
)
def test_redos_timing_bounds(payload: str):
    t0 = time.perf_counter()
    find_inline_ad_spans(payload)
    t_inline = time.perf_counter() - t0
    assert t_inline < 0.05, f"find_inline_ad_spans too slow ({t_inline:.4f}s) on len={len(payload)}"

    t1 = time.perf_counter()
    detect_explicit_ads_only([payload])
    t_explicit = time.perf_counter() - t1
    assert t_explicit < 0.05, f"detect_explicit_ads_only too slow ({t_explicit:.4f}s) on len={len(payload)}"

    # Direct regex safety on pattern 11 (formerly O(N^3) ReDoS)
    t2 = time.perf_counter()
    INLINE_AD_PATTERNS[11].findall(payload)
    t_pat11 = time.perf_counter() - t2
    assert t_pat11 < 0.05, f"INLINE_AD_PATTERNS[11] too slow ({t_pat11:.4f}s) on len={len(payload)}"


def test_500kb_clean_book_budget():
    lines = ["他走进了房间，望着窗外的风景，轻轻叹了口气。夜色渐深，街道上空无一人。"] * 5000
    byte_size = len("\n".join(lines).encode("utf-8"))
    assert 490_000 <= byte_size <= 560_000

    t0 = time.perf_counter()
    edits = detect_explicit_ads_only(lines)
    elapsed = time.perf_counter() - t0
    assert edits == []
    assert elapsed < 0.15, f"500KB clean book detect_explicit_ads_only took {elapsed:.4f}s"


@pytest.mark.parametrize(
    "payload",
    [
        "笔趣阁" + ":http://a" * 40 + "中",
        "笔趣阁" + " http://a" * 40 + "中",
        "笔趣阁" + " 发布页" * 40 + "中",
        "[img]abc" * 40 + "x",
        "[img]a/b.jpg[/img]" * 30 + "x",
        "[img]a/中.jpg[/img]" * 30 + "x",
        "[img]中/a.jpg[/img]" * 30 + "x",
        "[img]" + "/中" * 2000,
        "[img]" + "中/" * 2000,
    ],
)
def test_round2_p0_3_full_line_and_img_redos_linear(payload: str):
    t0 = time.perf_counter()
    for pat in FULL_LINE_AD_PATTERNS:
        pat.match(payload)
    assert time.perf_counter() - t0 < 0.01

    t1 = time.perf_counter()
    find_inline_ad_spans(payload)
    assert time.perf_counter() - t1 < 0.01

    t2 = time.perf_counter()
    detect_explicit_ads_only([payload])
    assert time.perf_counter() - t2 < 0.01


def test_round2_img_mutually_exclusive_branches_preserve_semantics():
    lines = [
        "[img]https://a.example/1.jpg[/img]",
        "[img]https://a.example/中文/1.jpg[/img]",
        "[img]中文/a.jpg[/img]",
        "[img][img]https://a.example/nested.jpg[/img][/img]",
        "[img]插图说明[/img]",
        "正文[img]中文/a.jpg[/img]继续",
    ]
    out, clr = apply_and_verify(lines, detect_explicit_ads_only(lines))
    assert out == ["", "", "", "", "[img]插图说明[/img]", "正文继续"]
    assert clr == {1, 2, 3, 4}


def test_round2_scraper_whitelist_digits_only_mirror_suffix():
    safe_urls = [
        "证据保存在 https://lewenlab.org/paper。",
        "参考 https://bqglab.com/docs 说明。",
        "项目托管于 https://ddxs-studio.org/index。",
        "文档在 https://qb5tech.io 与 https://23usnews.com。",
    ]
    for ln in safe_urls:
        assert find_inline_ad_spans(ln) == [], f"False positive on {ln!r}"
        assert detect_explicit_ads_only([ln]) == []
        assert detect_soup_and_ads([ln])[0] == []

    # Digits-only mirror suffixes still strip cleanly
    mirrors = [
        "正文 www.biquge5200.com 继续",
        "正文 www.xbiquge2.com 继续",
        "正文 www.bqg123.cc 继续",
        "正文 www.lewen123.com 继续",
    ]
    out, _ = apply_and_verify(mirrors, detect_explicit_ads_only(mirrors))
    assert out == ["正文  继续"] * len(mirrors)


def test_round2_enclosing_url_ipv6_and_cjk_path_boundary():
    # IPv6 bracketed authority protects scraper domain embedded in path
    ipv6_lines = [
        "参考 https://[::1]/a/(www.yeudusk.com) 的日志。",
        "参考 https://[2001:db8::1]:8080/a/www.yeudusk.com 的日志。",
    ]
    for ln in ipv6_lines:
        assert find_inline_ad_spans(ln) == []
        assert detect_explicit_ads_only([ln]) == []
        assert detect_soup_and_ads([ln])[0] == []

    # CJK prose glued after ASCII path ends the URL cleanly at `/repo`
    gh_soup = "https://github.com/org/repo后发现\u200b⑸陾|噪声。"
    spans = _non_lingdian_enclosing_url_spans(gh_soup)
    assert spans == [(0, 27)]
    assert gh_soup[spans[0][0] : spans[0][1]] == "https://github.com/org/repo"

    # CJK prose glued after github URL does NOT swallow a following scraper ad
    gh_then_ad = ["https://github.com/org/repo后来去了www.yeudusk.com。"]
    out_exp, _ = apply_and_verify(gh_then_ad, detect_explicit_ads_only(gh_then_ad))
    out_soup, _ = apply_and_verify(gh_then_ad, detect_soup_and_ads(gh_then_ad)[0])
    assert out_exp == ["https://github.com/org/repo后来去了。"]
    assert out_soup == ["https://github.com/org/repo后来去了。"]

    # Delimited IRI CJK path segments (`/路径/`) still keep enclosing URL isolation
    iri_line = "他访问https://example.com/路径/m.lingdian.com，然后离开。"
    assert find_inline_ad_spans(iri_line) == []
    assert detect_explicit_ads_only([iri_line]) == []


def test_round2_full_query_and_fragment_capture_no_dangling_tail():
    cases = [
        ("广告 www.yeudusk.com?ch=2 正文", "广告  正文"),
        ("广告 www.yeudusk.com？ch=2 正文", "广告  正文"),
        ("广告 www.yeudusk.com#sec1 正文", "广告  正文"),
        ("广告 https://www.yeudusk.com/book/1?ch=2&p=3#top，正文", "广告 ，正文"),
        ("广告（www.yeudusk.com?ch=2）正文", "广告正文"),
        ("广告 www.yeudusk.com?ch=2。", "广告 。"),
        ("你去过www.yeudusk.com?", "你去过?"),
    ]
    for raw, want in cases:
        out_exp, _ = apply_and_verify([raw], detect_explicit_ads_only([raw]))
        out_soup, _ = apply_and_verify([raw], detect_soup_and_ads([raw])[0])
        assert out_exp == [want], f"explicit mismatch on {raw!r}: {out_exp!r}"
        assert out_soup == [want], f"soup mismatch on {raw!r}: {out_soup!r}"


def test_round2_paired_dialogue_quote_protection_for_inline_ads():
    protected_dialogue = [
        "她说：“证据在 www.yeudusk.com，别改。”",
        "她说：「证据在 www.yeudusk.com，别改。」",
        "她说：『证据在 www.yeudusk.com，别改。』",
        "她说：“记住网址：https://github.com/org/repo。”",
        "她说：“记住网址https://abc.com 就行。”",
        "她说：“最新网址：https://github.com/org/repo。”",
        "她说：“首发网址：https://github.com/org/repo。”",
        "她说：“快看 m.lingdian.com 吧。”",
        "她说：“请记住本书首发域名：www.101kks.com。”",
        "她说：“天才一秒记住本站地址：www.biquge.com。”",
        "她说：“正在手打中，请稍后刷新。”",
    ]
    for ln in protected_dialogue:
        assert find_inline_ad_spans(ln) == [], f"Dialogue quote corrupted on {ln!r}"
        assert detect_explicit_ads_only([ln]) == []
        assert detect_soup_and_ads([ln])[0] == []

    # Ads OUTSIDE dialogue quotes on the same line still strip cleanly
    outside = [
        "来源：https://example.com。她说：“这是假的。”",
        "记住网址：https://abc.com 她说：“就行。”",
        "记住网址https://abc.com 她说：“就行。”",
    ]
    out, _ = apply_and_verify(outside, detect_explicit_ads_only(outside))
    assert out == ["她说：“这是假的。”", "她说：“就行。”", " 她说：“就行。”"]


def test_round2_linear_span_deduplication_on_1400_disjoint_domains():
    line = " ".join(["101kks.com"] * 1400)
    # Warm up regex/caches once before measuring
    find_inline_ad_spans("101kks.com 101kks.com")
    t0 = time.perf_counter()
    spans = find_inline_ad_spans(line)
    elapsed = time.perf_counter() - t0
    assert len(spans) == 1400
    assert elapsed < 0.02, f"1400 disjoint domains took {elapsed:.4f}s (expected <0.02s)"


def test_real_book_audit_ads_cleaned_and_reconciled():
    from novel_wash.protections import extract_protection_spans, reconcile_edit_ops

    # 1. Full-line real-book ads (clear_line, tier="ad", zero vetoes, never pollute soup_line_nums)
    full_ads = [
        "http://www.pan58.com",
        "盘58免费电子书下载 http://www.pan58.com",
        "热盘搜：http://www.repanso.com",
        "TXT小说天堂 http://www.xiaoshuotxt.com",
        "～小  说t  xt 天,堂",
        "小＿说txt天'堂",
        "www.zongheng.com",
        "本书首发来自纵横中文网 http://www.zongheng.com，第一时间看正版内容！",
        "<a href=http://www.qidian.com>起点中文网 www.qidian.com 欢迎广大书友光临阅读</a>",
        "<a href=http://www.qidian.com>起点中文网 www.qidian.com 欢迎广大书友光临阅读",
        "<a href=http://www.qidian.com>",
        "更多小说加群 712273271",
    ]
    prot = extract_protection_spans(full_ads)
    assert prot == []
    exp_ops = detect_explicit_ads_only(full_ads)
    kept_exp, _, veto_exp = reconcile_edit_ops(full_ads, exp_ops, prot)
    out_exp, clr_exp = apply_and_verify(full_ads, kept_exp)
    assert veto_exp == [] and out_exp == [""] * len(full_ads) and clr_exp == set(range(1, len(full_ads) + 1))

    soup_ops, _, _, soup_nums = detect_soup_and_ads(full_ads)
    kept_soup, _, veto_soup = reconcile_edit_ops(full_ads, soup_ops, prot)
    out_soup, clr_soup = apply_and_verify(full_ads, kept_soup)
    assert veto_soup == [] and out_soup == [""] * len(full_ads) and clr_soup == set(range(1, len(full_ads) + 1))
    assert soup_nums == set()

    # 2. Inline variants preserve surrounding prose and are never vetoed by protections
    inline_cases = [
        ("他推开门。http://www.pan58.com继续前行。", "他推开门。继续前行。"),
        ("他推开门（www.repanso.com）继续前行。", "他推开门继续前行。"),
        ("他推开门。TXT小说天堂 http://www.xiaoshuotxt.com继续前行。", "他推开门。继续前行。"),
        ("他推开门。～小  说t  xt 天,堂继续前行。", "他推开门。继续前行。"),
        ("他推开门，小＿说txt天'堂，继续前行。", "他推开门，，继续前行。"),
        ("他推开门。纵横中文网首发 http://www.zongheng.com", "他推开门。"),
        ("他推开门。（www.zongheng.com）继续前行。", "他推开门。继续前行。"),
        ("他推开门。<a href=http://www.qidian.com>起点中文网欢迎阅读</a>继续前行。", "他推开门。继续前行。"),
        ("他推开门。<a href=http://www.qidian.com>继续前行。", "他推开门。继续前行。"),
        ("他推开门。更多小说加群 712273271", "他推开门。"),
        ("他推开门（更多小说加群 712273271）", "他推开门"),
        ("广告 www.yeudusk.com?ch=2 正文", "广告  正文"),
    ]
    for raw, want in inline_cases:
        sp = extract_protection_spans([raw])
        k1, _, v1 = reconcile_edit_ops([raw], detect_explicit_ads_only([raw]), sp)
        o1, _ = apply_and_verify([raw], k1)
        k2, _, v2 = reconcile_edit_ops([raw], detect_soup_and_ads([raw])[0], sp)
        o2, _ = apply_and_verify([raw], k2)
        assert o1 == [want] and o2 == [want] and v1 == [] and v2 == [], f"Mismatch on {raw!r}: {o1!r}, {o2!r}"

    # 3. Dialogue quotes, non-promo narrative URLs, and non-ad HTML links stay untouched
    safe_cases = [
        "他打开 https://www.zongheng.com/book/123.html 查资料。",
        "他打开 <a href=https://github.com/org/repo>文档</a> 查看源码。",
        "她说：“本书首发来自纵横中文网 http://www.zongheng.com。”",
        "她说：“更多小说加群 712273271 是假的。”",
        "她说：“别去 pan58.com 或 repanso.com 下载。”",
        "她说：“～小  说t  xt 天,堂 到底是什么？”",
        "她说：“<a href=http://www.qidian.com>起点中文网</a>”",
    ]
    for ln in safe_cases:
        assert find_inline_ad_spans(ln) == [], f"Inline FP on {ln!r}"
        assert detect_explicit_ads_only([ln]) == [], f"Explicit FP on {ln!r}"
        assert detect_soup_and_ads([ln])[0] == [], f"Soup FP on {ln!r}"

    # 4. Bounded linear timing on adversarial payloads for all new patterns
    for payload in (
        "小" + " " * 3000 + "堂",
        "<a href=http://www.qidian.com>x</a>" * 40 + "中",
        "<a href=" + "a" * 3000 + ">",
        "纵横中文网" + "a" * 3000 + "www.zongheng.com" + "b" * 3000,
        "更多" + " " * 3000 + "123456789",
        "体：" + "1" * 3000 + "+" + "2" * 3000,
    ):
        t0 = time.perf_counter()
        find_inline_ad_spans(payload)
        detect_explicit_ads_only([payload])
        analyze_soup_line(1, payload)
        assert time.perf_counter() - t0 < 0.05


def test_real_book_group_soup_fp_protections_and_qq_soup_guardrails():
    protected_lines = [
        "005、出气",
        "006、五哥",
        "016、期待",
        "021、生气",
        "031、留一笔",
        "049、巫教",
        "体：4560+2700",
        "法：8268+7500",
        "力：13896",
        "敏：13820",
        "2017/8/14 宋玖槿",
        "2017.08.24 宋玖槿",
    ]
    for idx, ln in enumerate(protected_lines, 1):
        an = analyze_soup_line(idx, ln)
        assert an.is_hard_protected, f"Expected hard protection on {ln!r}: {an}"
        assert not an.is_high_conf and not an.is_borderline

    # Even alongside recurring group soup, none of these lines are cleared or flagged borderline
    mixed = protected_lines + ["群234567891", "群234567891", "群234567891", "234567891"]
    edits, review_rows, _, soup_nums = detect_soup_and_ads(mixed)
    cleared = {e.line for e in edits if e.op == "clear_line"}
    reviewed = {r["line"] for r in review_rows}
    for idx in range(1, len(protected_lines) + 1):
        assert idx not in cleared and idx not in reviewed and idx not in soup_nums

    # Real 7-11 digit QQ group ads & disguised digit soup MUST NOT be hard-protected
    real_soup = [
        "PS：读者群号：二八一一二零六八二。",
        "005、群12345678",
        "005、一二三四五六七八",
        "005、饵衫丝捂",
        "力：123456789",
        "2017/8/14 读者群号：二八一一二零六八二",
        "2017/8/14 壹贰叁肆伍陆",
    ]
    for ln in real_soup:
        an = analyze_soup_line(1, ln)
        assert not an.is_hard_protected, f"Real soup falsely protected: {ln!r}"


def test_baf67384_review_closures_p0_p1_p2():
    from novel_wash.group_soup import _LITRPG_SINGLE_CJK_STAT_LINE_RE, _is_hard_protected_structured_line
    from novel_wash.protections import extract_protection_spans, reconcile_edit_ops

    # [P0-1] Non-site <a href=...> path/query/subdomain URLs stay untouched
    safe_a_lines = [
        "<a href=https://github.com/user/qidian.txt>笔记</a>",
        "<a href=https://example.com/blog/biquge.html>博客</a>",
        "<a href=https://github.com/user/qidian.com>归档</a>",
        "<a href=https://example.com?ref=biquge.com>引用</a>",
        "<a href=https://notqidian.com>官网</a>",
        "<a href=https://qidian.co.evil.com>镜像</a>",
    ]
    for ln in safe_a_lines:
        assert find_inline_ad_spans(ln) == [], f"P0-1 inline FP: {ln!r}"
        assert detect_explicit_ads_only([ln]) == [], f"P0-1 explicit FP: {ln!r}"
        assert detect_soup_and_ads([ln])[0] == [], f"P0-1 soup FP: {ln!r}"

    # [P0-1] Unclosed <a href=...> and adjacent legitimate <a> never swallow prose or non-ad links
    a_cases = [
        ("<a href=http://www.qidian.com>他猛地拔出长剑，斩向黑影。", "他猛地拔出长剑，斩向黑影。"),
        ("<a href=http://www.qidian.com>起点中文网首发。他猛地拔出长剑", "他猛地拔出长剑"),
        (
            "<a href=http://www.qidian.com>起点中文网</a><a href=https://github.com/org/repo>我的项目</a>",
            "<a href=https://github.com/org/repo>我的项目</a>",
        ),
        (
            "<a href=http://www.qidian.com>起点中文网 www.qidian.com 欢迎广大书友光临阅读，最新、最快、最火的连载作品尽在起点原创！</a>"
            "<a>手机用户请到m.qidian.com阅读。</a>",
            "",
        ),
    ]
    for raw, want in a_cases:
        sp = extract_protection_spans([raw])
        for ops in (detect_explicit_ads_only([raw]), detect_soup_and_ads([raw])[0]):
            kept, _, vetoed = reconcile_edit_ops([raw], ops, sp)
            out, _ = apply_and_verify([raw], kept)
            assert vetoed == [] and out == [want], f"P0-1 mismatch on {raw!r}: out={out!r}, vetoed={vetoed}"

    # [P0-2] Zongheng narrative sentences untouched; promo banners stripped without prose swallow or dangling tail
    zh_cases = [
        (
            "纵横中文网的编辑发来 https://www.zongheng.com/book/123.html，他点开一看竟是旧稿。",
            "纵横中文网的编辑发来 https://www.zongheng.com/book/123.html，他点开一看竟是旧稿。",
        ),
        (
            "他在纵横中文网 https://www.zongheng.com/book/123.html 看到旧稿。",
            "他在纵横中文网 https://www.zongheng.com/book/123.html 看到旧稿。",
        ),
        ("本书首发来自纵横中文网 http://www.zongheng.com。他推开门走了进来。", "他推开门走了进来。"),
        ("本书首发来自纵横中文网 http://www.zongheng.com，第一时间看正版内容！他推开门走了进来。", "他推开门走了进来。"),
        ("他推开门。本书首发来自纵横中文网 http://www.zongheng.com，第一时间看正版内容！", "他推开门。"),
        ("本书首发来自纵横中文网（http://www.zongheng.com），第一时间看正版内容！", ""),
        ("本书首发来自纵横中文网（http://www.zongheng.com）！", ""),
    ]
    for raw, want in zh_cases:
        sp = extract_protection_spans([raw])
        for ops in (detect_explicit_ads_only([raw]), detect_soup_and_ads([raw])[0]):
            kept, _, vetoed = reconcile_edit_ops([raw], ops, sp)
            out, _ = apply_and_verify([raw], kept)
            assert vetoed == [] and out == [want], f"P0-2 mismatch on {raw!r}: out={out!r}, vetoed={vetoed}"

    # [P1-1] Structured-line protection rejects disguised soup in panel headers, dates, and numbered headings
    bypass_soup = [
        "【壹贰叁肆伍陆柒捌系统】",
        "【壹贰叁肆伍陆属性】",
        "【123456789系统】",
        "【234567891面板】",
        "2017/8/14 壹贰 4567",
        "2017/8/14 12 34 5 壹贰三",
        "2017/8/14 饵衫丝捂溜奇",
        "1234、5678天",
        "1234、5678（九）",
    ]
    for ln in bypass_soup:
        assert not _is_hard_protected_structured_line(ln, ln.strip()), f"P1-1 bypass leaked: {ln!r}"
        an = analyze_soup_line(1, ln)
        assert not an.is_hard_protected, f"P1-1 analyze_soup_line falsely protected: {ln!r}"

    # Clean LitRPG panel headers, dates, and year-containing numbered headings remain hard-protected
    for legit in ("【最强神豪系统】", "【个人属性面板】", "2017/8/14 日记开始", "1234、2025年回首"):
        assert _is_hard_protected_structured_line(legit, legit.strip()), f"P1-1 broke legit line: {legit!r}"

    # [P2-1] Bounded linear time on adversarial single-CJK-stat ReDoS payload
    evil_stat = "体：1" + " " * 10000 + "x"
    t0 = time.perf_counter()
    assert _LITRPG_SINGLE_CJK_STAT_LINE_RE.match(evil_stat) is None
    assert not _is_hard_protected_structured_line(evil_stat, evil_stat)
    assert time.perf_counter() - t0 < 0.02


def test_wave2_round3_pan58_quark_footer_and_interstitials():
    from novel_wash.contracts import ProtectionKind
    from novel_wash.group_soup import is_full_line_ad_line
    from novel_wash.protections import extract_protection_spans, reconcile_edit_ops

    # 1. pan58 / repanso prefix & suffix promo wrappers (preserve preceding prose / author note)
    pan_cases = [
        (
            "何止智能机里就这些，他眼下的全部家当恐怕也就是这些了。【http://www.pan58.com】网盘资源搜索，网盘搜索神器（小说，电影，电视剧）",
            "何止智能机里就这些，他眼下的全部家当恐怕也就是这些了。",
        ),
        (
            "金发：“……”【http://www.pan58.com】盘58百度云搜索资源，搜小说，搜电影就是好用。",
            "金发：“……”",
        ),
        (
            "作者有话要说：百度云搜索,搜小说就是方便  http://www.pan58.com",
            "作者有话要说：",
        ),
        ("百度云搜索,搜小说就是方便  http://www.pan58.com", ""),
        ("【http://www.pan58.com】网盘资源搜索，网盘搜索神器（小说，电影，电视剧）", ""),
        ("【http://www.repanso.com】网盘资源搜索，网盘搜索神器（小说，电影，电视剧）", ""),
        ("热盘搜百度云搜索资源，搜小说，搜电影就是好用。http://www.repanso.com", ""),
        ("更多免费电子书下载 http://www.pan58.com", ""),
        # [P0-1] Adjacent normal prose must NEVER be swallowed by pan58/repanso promo prefix/suffix
        ("这把刀就是好用。http://www.pan58.com", "这把刀就是好用。"),
        ("这把剑就是快！www.repanso.com", "这把剑就是快！"),
        ("他想看更多小说。www.pan58.com", "他想看更多小说。"),
        ("他想找免费下载。http://www.pan58.com", "他想找免费下载。"),
        ("他买完东西，http://www.pan58.com，就是快！", "他买完东西，，就是快！"),
    ]
    for raw, want in pan_cases:
        sp = extract_protection_spans([raw])
        for ops in (detect_explicit_ads_only([raw]), detect_soup_and_ads([raw])[0]):
            kept, _, vetoed = reconcile_edit_ops([raw], ops, sp)
            out, _ = apply_and_verify([raw], kept)
            assert vetoed == [] and out == [want], f"pan mismatch on {raw!r}: out={out!r}, vetoed={vetoed}"

    for safe_pan in (
        "他打开百度云搜索了一份公开课件，又聊起网盘搜索神器的话题。",
        "他说：“【http://www.pan58.com】网盘资源搜索，网盘搜索神器（小说，电影，电视剧）”",
        "他查看了 https://github.com/org/pan58.com 网盘资源搜索的源码。",
    ):
        assert find_inline_ad_spans(safe_pan) == []
        assert detect_explicit_ads_only([safe_pan]) == []
        assert detect_soup_and_ads([safe_pan])[0] == []

    # 2. quark_1 packager fixed footer / resource group block (strictly standalone full-line only)
    quark_lines = [
        "分享废卢，刺猬猫等全网小说，每个群的文件不一样（之前的群没了，以下是新群）",
        "分享废卢、刺猬猫等全网小说",
        "分享废卢 刺猬猫等全网小说",
        "分享废卢，刺猬猫等全网小说（2024-05-01更新）",
        "（全网小说资源）网盘地址",
        "https://pan.quark.cn/s/69be9df384fa",
        "https://pan.quark.cn/s/415bac079a64",
        "（小说交流一群：712576368）",
        "（小说交流二群：811737666）",
        "（ 备用2群893964460）",
        "以上群号搜不到可以加qq264235286",
        "以上群号搜不到可以加QQ：264235286",
        "【本作品来自互联网及出版图书，如侵犯作者合法权益，可私下联系处理，内容版权归作者所有】作品仅供读者预览,请在下载24小时内删除，不得用作商业用途，如果觉得本书不错，请购买正版书籍，感谢对作者的支持！】",
        "【本作品来自互联网及出版图书！如侵犯作者合法权益；内容版权归作者所有！请购买正版书籍！】",
        "本作品来自互联网及出版图书，2024年1月1日整理，内容版权归作者所有。",
    ]
    q_spans = extract_protection_spans(quark_lines)
    assert q_spans == []
    for ln in quark_lines:
        assert is_full_line_ad_line(ln)
    exp_q = detect_explicit_ads_only(quark_lines)
    kept_qe, _, vet_qe = reconcile_edit_ops(quark_lines, exp_q, q_spans)
    out_qe, clr_qe = apply_and_verify(quark_lines, kept_qe)
    assert vet_qe == [] and out_qe == [""] * len(quark_lines) and clr_qe == set(range(1, len(quark_lines) + 1))

    soup_q, _, _, soup_q_nums = detect_soup_and_ads(quark_lines)
    kept_qs, _, vet_qs = reconcile_edit_ops(quark_lines, soup_q, q_spans)
    out_qs, clr_qs = apply_and_verify(quark_lines, kept_qs)
    assert vet_qs == [] and out_qs == [""] * len(quark_lines) and clr_qs == set(range(1, len(quark_lines) + 1))
    assert soup_q_nums == set()

    # Inline netdisk URL / dialogue quotes MUST remain untouched (and inline quark URL keeps URL_LEGIT)
    quark_safe = [
        "他发来一条 https://pan.quark.cn/s/abc12345 链接。",
        "“https://pan.quark.cn/s/69be9df384fa”",
        "“加qq264235286吧”",
        "“以上群号搜不到可以加qq264235286”",
        "他在纸条上写下（小说交流一群：712576368）交给对方。",
        "他说他把资源放到（全网小说资源）网盘地址里了。",
        # [P1-1] Narrative prose embedded between disclaimer words must NEVER be full-line cleared
        "本作品来自互联网，第一章开始了。他猛地拔出长剑。版权归原作者所有！",
        "本作品来自互联网及出版图书，他推开门走了进来，内容版权归作者所有。",
    ]
    for ln in quark_safe:
        assert not is_full_line_ad_line(ln), f"quark FP full-line: {ln!r}"
        assert detect_explicit_ads_only([ln]) == []
        assert detect_soup_and_ads([ln])[0] == []
    inline_q_spans = extract_protection_spans([quark_safe[0]])
    assert any(sp.kind == ProtectionKind.URL_LEGIT for sp in inline_q_spans)

    # 3. Handtype / next-page interstitials (full-line + inline tail) with prose guardrails
    inter_cases = [
        ("手打中！！！！请稍后刷新！！！", ""),
        ("正在手打中，客官请稍等片刻，，才能获取最新更新！", ""),
        ("本章未完，点击[下一页]继续阅读-->>", ""),
        ("(本章未完！)", ""),
        ("（本章未完！）", ""),
        ("刚才苏元下令，并没(本章未完！)", "刚才苏元下令，并没"),
        ("刚才苏元下令，并没（本章未完！）", "刚才苏元下令，并没"),
    ]
    for raw, want in inter_cases:
        sp = extract_protection_spans([raw])
        for ops in (detect_explicit_ads_only([raw]), detect_soup_and_ads([raw])[0]):
            kept, _, vetoed = reconcile_edit_ops([raw], ops, sp)
            out, _ = apply_and_verify([raw], kept)
            assert vetoed == [] and out == [want], f"inter mismatch on {raw!r}: out={out!r}, vetoed={vetoed}"

    for safe_inter in (
        "交易所里的东西还在不断刷新，成功交易的商品就会消失。",
        "营寨此时还未完全建好，但大概的框架已经完成。",
        "逝者已逝，活着的人还要把未完成的事做下去。",
        "“本章未完”四个字印在报尾。",
        "他说：“刚才苏元下令，并没(本章未完！)”",
    ):
        assert find_inline_ad_spans(safe_inter) == []
        assert detect_explicit_ads_only([safe_inter]) == []
        assert detect_soup_and_ads([safe_inter])[0] == []

    # 4. Pathological ReDoS linear timing bounds across all new Round-3 patterns
    for payload in (
        "百度云搜索" * 500 + "http://www.pan58.com",
        "【http://www.pan58.com】" + "网盘搜索" * 500 + "x",
        "手打中" + "！" * 5000 + "x",
        "正在手打中" + "，" * 5000 + "x",
        "本章未完" + "，" * 5000 + "x",
        "【本作品来自互联网及出版图书，内容版权归作者所有" + "，" * 5000 + "x",
        "（" + " " * 5000 + "小说交流一群：123456789）",
        "https://pan.quark.cn/s/" + "a" * 5000 + "!",
    ):
        t0 = time.perf_counter()
        is_full_line_ad_line(payload)
        find_inline_ad_spans(payload)
        assert time.perf_counter() - t0 < 0.05
