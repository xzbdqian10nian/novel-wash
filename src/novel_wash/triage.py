"""Fast novel corpus health triage (encoding, PUA, group soup, inline noise, yueyi blocks, harmony slots)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .encoding import DecodedFile, read_novel_file
from .harmony_restore import CHINESE_YEAR_RE, leftover_count as _harmony_leftover_count
from .inline_rules import (
    TAG_LIST_LINE_RE,
    YUEYI_INVISIBLE_RE,
    _EXOTIC_LATIN_EXT_ADDL,
    _STRICT_FIN_NUMERALS,
    _find_financial_numeral_runs,
)

CJK_CLASS = r"\u4e00-\u9fff\u3400-\u4dbf"
CIRCLED_RE = re.compile(r"[①-⓿㈠-㈩㊀-㊰⑴-⒇⒜-ⓩ❶-❿⒈-⒛➀-➓]")
HARD_BETWEEN_CJK_RE = re.compile(rf"(?<=[{CJK_CLASS}])[\^\]\}}\{{\[|\\<>`$#]+(?=[{CJK_CLASS}])")
LATIN_BETWEEN_CJK_RE = re.compile(rf"(?<=[{CJK_CLASS}])[a-z](?=[{CJK_CLASS}])")
PUA_RE = re.compile(r"[\ue000-\uf8ff]")
HARMONY_RE = re.compile(r"\*{2,}|[〇○]{2}")
_XSTXT_SEP = r"[^\u4e00-\u9fffA-Za-z0-9ａ-ｚＡ-Ｚ０-９。！？\r\n]"
_HTML_SITE_TLD = r"(?:com\.cn|net\.cn|org\.cn|info|com|org|net|vip|xyz|top|cc|la|cn|io|me|tv|tw|co)"
AD_RE = re.compile(
    r"笔趣阁|搜书吧|顶点小说|飘天文学|尚香书院|记住网址|发布页[:：]|m\.lingdian"
    r"|(?<![a-z0-9\-])(?:pan58|repanso|xiaoshuotxt)\.(?:com|net|org|cn|cc)(?![a-z0-9.\-_@])"
    r"|(?<![a-z0-9\-])(?:www|m|book)\.zongheng\.com(?![a-z0-9.\-_@])"
    r"|(?<![a-z0-9])(?:yeudusk|101kks|ujxsw|suim[eе]ng|kziwx)(?![a-z0-9])"
    rf"|<a\s+href\s*=\s*[\"']?(?:https?://)?(?:[a-z0-9\-]{{1,24}}\.){{0,2}}(?<![a-z0-9\-])(?:qidian|zongheng|jjwxc|biquge)\d{{0,6}}\.{_HTML_SITE_TLD}(?![a-z0-9.\-_@])"
    r"|更多(?:免费|精彩|完结|全本|好看)?(?:TXT|txt)?小说(?:资源)?(?:请)?(?:加群|进群|群号?)[:：\s]{0,6}\d{6,11}"
    r"|(?<![a-z0-9.\-_/@])(?:https?://)?pan\.(?:quark\.cn|baidu\.(?:com|cn))/s/[a-z0-9_\-]{6,40}(?![a-z0-9.\-_@])"
    r"|以上群号搜不到可以加\s*(?:qq|vx|wx|微信)"
    r"|[（(]\s*(?:小说交流[一二三四五六七八九十\d]{0,4}群|备用[一二三四五六七八九十\d]{0,3}群)[：:\s]{0,4}\d{6,11}\s*[）)]"
    r"|本作品来自互联网及出版图书"
    r"|全网小说资源[）)]?\s*网盘地址"
    r"|分享(?:废卢|飞卢)[，,、\s]{0,3}刺猬猫等全网小说"
    r"|正在手打中|手打中[!！]{2,}|本章未完(?=[，,！!）)\]】\s]|$)|点击\[?下[一1]页\]?继续阅读"
    rf"|小{_XSTXT_SEP}{{0,3}}说{_XSTXT_SEP}{{0,3}}[tｔ]{_XSTXT_SEP}{{0,2}}[xｘ]{_XSTXT_SEP}{{0,2}}[tｔ]{_XSTXT_SEP}{{0,3}}天{_XSTXT_SEP}{{0,3}}堂"
    rf"|[tｔ]{_XSTXT_SEP}{{0,2}}[xｘ]{_XSTXT_SEP}{{0,2}}[tｔ]{_XSTXT_SEP}{{0,3}}小{_XSTXT_SEP}{{0,3}}说{_XSTXT_SEP}{{0,3}}天{_XSTXT_SEP}{{0,3}}堂",
    re.I,
)
# Greek (basic & extended), Roman numerals, Latin extended (pinyin incl. Ḿ/ḿ), and Emoji ZWJ are normal prose.
YUEYI_ANCHOR_RE = re.compile(
    rf"(?:{YUEYI_INVISIBLE_RE.pattern}|"
    rf"[\u0488\u0489\u0500-\u05ff\u10a0-\u10ff\u1200-\u16ff\u19d0-\u19df"
    rf"{_EXOTIC_LATIN_EXT_ADDL}\u2113\u212f"
    r"\u2205\u2206\u2373\u2474-\u24ff\u2776-\u2793\u3021-\u302f\u3036\u303b\ua720-\uabbf"
    r"\U00010280-\U0001034f\U0001d400-\U0001d7ff]|"
    r"(?<![\u0400-\u04ff])[\u0400-\u04ff]{1,2}(?![\u0400-\u04ff]))"
)
SAFE_LATIN_PATTERNS = re.compile(
    r"(?:C语言|U盘|T病毒|T恤|S形|X光|[sS][aA][nN]值|维他命[A-Za-z]|[A-Z][级超型]"
    r"|(?<![A-Za-z0-9])(?:DNA|RNA|CPU|GPU|VIP|NPC|HP|MP|LV|EXP|PK|BOSS|APP|AI|QQ|BGM|CG|PV|MV"
    r"|ID|IP|TV|USB|WiFi|5G|4G|3D|2D|KTV|ATM|ICU|CEO|CFO|HR|PR|OK)(?![A-Za-z0-9]))"
)


def _has_financial_watermark_run(s: str) -> bool:
    return any(c in _STRICT_FIN_NUMERALS for c in s) and any(
        cnt >= 4 for _, _, cnt in _find_financial_numeral_runs(s, 0, len(s))
    )


@dataclass(frozen=True)
class TriageResult:
    file: str
    mb: float
    encoding: str
    is_mixed_encoding: bool
    lines: int
    pua_count: int
    pua_unique: int
    repl_count: int
    circled_lines: int
    hard_cjk_lines: int
    latin_cjk_lines: int
    yueyi_block_lines: int
    harmony_slots: int
    ad_lines: int
    grade: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def triage_decoded(decoded: DecodedFile, *, file_label: str = "", raw_size: int = 0) -> TriageResult:
    text = decoded.text
    pua_matches = PUA_RE.findall(text)
    pua_count = len(pua_matches)
    pua_unique = len(set(pua_matches))
    repl_count = text.count("\ufffd")
    harmony_slots = 0

    circled_lines = 0
    hard_cjk_lines = 0
    latin_cjk_lines = 0
    yueyi_block_lines = 0
    ad_lines = 0

    for line in decoded.lines:
        s = line.strip()
        if not s:
            continue
        is_tag_list = bool(TAG_LIST_LINE_RE.match(s))
        if HARMONY_RE.search(s):
            harmony_slots += _harmony_leftover_count(s)
        if CIRCLED_RE.search(s):
            circled_lines += 1
        if YUEYI_ANCHOR_RE.search(s) or (not is_tag_list and _has_financial_watermark_run(s)):
            yueyi_block_lines += 1
        if HARD_BETWEEN_CJK_RE.search(s) and not is_tag_list:
            # Ignore innocent [正常标签/弹幕/打赏] bracket spans when no other noise exists
            cleaned_brackets = re.sub(r"\[[^\[\]\r\n]{1,20}\]", "", s)
            if HARD_BETWEEN_CJK_RE.search(cleaned_brackets):
                hard_cjk_lines += 1
        safe_spans = [(m.start(), m.end()) for m in SAFE_LATIN_PATTERNS.finditer(s)]
        if any(not any(start <= m.start() and m.end() <= end for start, end in safe_spans)
               for m in LATIN_BETWEEN_CJK_RE.finditer(s)):
            latin_cjk_lines += 1
        if AD_RE.search(s):
            ad_lines += 1

    if pua_count > 50:
        grade = "pua_cipher"
    elif yueyi_block_lines >= 5 or circled_lines >= 30 and hard_cjk_lines >= 15:
        grade = "heavy_soup_block"
    elif hard_cjk_lines >= 50 or latin_cjk_lines >= 100:
        grade = "heavy_inline"
    elif circled_lines >= 30:
        grade = "heavy_soup"
    elif hard_cjk_lines >= 5 or circled_lines >= 5 or ad_lines >= 5 or harmony_slots >= 20:
        grade = "moderate"
    elif decoded.encoding not in ("utf-8", "utf-8-sig"):
        grade = "encoding_only"
    else:
        grade = "clean"

    return TriageResult(
        file=file_label,
        mb=round(raw_size / (1024 * 1024), 2),
        encoding=decoded.encoding,
        is_mixed_encoding=decoded.is_mixed,
        lines=len(decoded.lines),
        pua_count=pua_count,
        pua_unique=pua_unique,
        repl_count=repl_count,
        circled_lines=circled_lines,
        hard_cjk_lines=hard_cjk_lines,
        latin_cjk_lines=latin_cjk_lines,
        yueyi_block_lines=yueyi_block_lines,
        harmony_slots=harmony_slots,
        ad_lines=ad_lines,
        grade=grade,
    )


def triage_file(path: Path) -> TriageResult:
    raw_size = path.stat().st_size
    decoded = read_novel_file(path)
    return triage_decoded(decoded, file_label=str(path), raw_size=raw_size)


def triage_paths(paths: list[Path]) -> list[TriageResult]:
    return [triage_file(p) for p in paths]
