"""Layer 2: Standalone encoded group-number soup & site-banner cleaning.

Replaces rigid AND-conjunctions and narrow manual character lists with:
1. Shadow-string pinyin + numeral equivalence decoding (without altering original output).
2. Weighted multi-signal scoring (preserving normal sentences, dialogue, and headings).
3. Book-level group-number clustering: recurring 6-11 digit numbers across chapters rescue
   borderline/variant soup lines with near-zero false positives.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlsplit

import jieba
from pypinyin import Style, pinyin

from .edit_log import EditOp, chapter_heading_prefix_end, is_chapter_heading
from .shadow import ShadowLine, build_shadow

# Keep jieba quiet during imports/runs if needed
jieba.setLogLevel(60)

CIRCLED_MAP: dict[str, str] = {
    "⓪": "0",
    **{chr(0x2460 + i): str(i + 1) for i in range(20)},  # ①..⑳ -> 1..20
    **{chr(0x2474 + i): str(i + 1) for i in range(20)},  # ⑴..⒇ -> 1..20
    **{chr(0x2488 + i): str(i + 1) for i in range(20)},  # ⒈..⒛ -> 1..20
    **{chr(0x24EB + i): str(i + 11) for i in range(10)},  # ⓫..⓴ -> 11..20
    **{chr(0x24F5 + i): str(i + 1) for i in range(10)},  # ⓵..⓾ -> 1..10
    **{chr(0x2776 + i): str(i + 1) for i in range(10)},  # ❶..❿ -> 1..10
    **{chr(0x2780 + i): str(i + 1) for i in range(10)},  # ➀..➉ -> 1..10
    **{chr(0x278A + i): str(i + 1) for i in range(10)},  # ➊..➓ -> 1..10
    **{chr(0x3021 + i): str(i + 1) for i in range(9)},   # 〡..〩 -> 1..9
}

DIRECT_CJK_DIGIT: dict[str, str] = {
    "零": "0", "〇": "0", "○": "0",
    "一": "1", "壹": "1", "幺": "1", "弌": "1",
    "二": "2", "贰": "2", "弍": "2", "两": "2", "俩": "2",
    "三": "3", "叁": "3", "叄": "3", "参": "3",
    "四": "4", "肆": "4",
    "五": "5", "伍": "5",
    "六": "6", "陆": "6",
    "七": "7", "柒": "7",
    "八": "8", "捌": "8",
    "九": "9", "玖": "9",
}

RADICAL_CJK_DIGIT: dict[str, str] = {
    "氵": "3",
    "彡": "3",
}

PY_STRICT_DIGIT: dict[str, str] = {
    "ling": "0", "lin": "0",
    "yi": "1", "yao": "1",
    "er": "2", "liang": "2",
    "san": "3", "shan": "3",
    "si": "4",
    "wu": "5",
    "liu": "6",
    "qi": "7",
    "ba": "8",
    "jiu": "9",
}

# Broader dialect/homophone pinyins seen in watermark soup (e.g., 是/师/十-ish -> shi, 气->qi)
PY_BROAD_DIGIT: dict[str, str] = {
    **PY_STRICT_DIGIT,
    "shi": "4",
}

# Explicit character overrides for heteronyms / dialect variants in watermark soup
CHAR_DIGIT_OVERRIDE: dict[str, str] = {
    "奇": "7",
    "陆": "6",
    "参": "3",
    "玐": "8",
    "镹": "9",
    "岜": "8",
    "锍": "6",
    "硫": "6",
    "氿": "9",
    "阾": "0",
    "澪": "0",
    "〇": "0",
    "陾": "0",
    "镏": "6",
    "蹴": "7",
    "企": "7",
}

GROUP_KEYWORDS = set("群裙峮裠箘撩聊灵梦猛鹅扣外")
RARE_SOUP_SIGNALS = set(
    "氿紦帬羣裠澪厁阾镹陾宭踆玐儛叄罒倭俬熘峮氵彡児侕箘囷鸸岜麇邬轳鹨衤弌弍覇锍诌"
    "壹贰叄肆伍陸柒捌玖靈夢镏蹴"
)
_FINANCIAL_RARE_CJK = set("壹貳贰叁叄肆伍陸柒捌玖")
_NON_FINANCIAL_RARE_SOUP = RARE_SOUP_SIGNALS - _FINANCIAL_RARE_CJK
_LONG_CJK_NUM_RUN_RE = re.compile(r"[壹貳贰叁叄肆伍陸陆柒捌玖零〇○一二三四五六七八九]{6,}")
_SOUP_CTA_OR_RADIO_RE = re.compile(
    r"加我|加群|进群|外群|私聊|私信|联系|搜我|找我|群号|[洞幺拐勾]{2}"
)

LATIN_PINYIN_RE = re.compile(r"(?:ling|liang|jiu|san|liu|yao|er|yi|si|wu|qi|ba)", re.I)
ROMAN_TOKEN_RE = re.compile(r"(?<![A-Za-z])(?:VIII|VII|III|VI|IV|IX|II|V|I|X)(?![A-Za-z])")
KEEP_ENGLISH_WORDS = {
    "vip", "bug", "buff", "play", "npc", "dps", "mvp", "xp", "ex", "max",
    "hp", "mp", "lv", "pk", "aoe", "cc", "cg", "gank", "ot", "ok", "skip",
    "boss", "pua", "man", "app", "ps", "cd", "rpg", "up", "qq", "gm", "ai",
}

HARD_NOISE_SYM_CHARS = set("#@!?:;/&|+^`$%\\<>{}[]〃⊙")
NOISE_PUNCTS = set("#@!?:;/&|*+^`$%\\<>[]{}()（）【】·.-～~_=\"'‘’“”〔〕〃⊙…")
SENTENCE_END_PUNCTS = set("。！？")
CHAPTER_SPLIT_MARKER_RE = re.compile(r"^[（(]\s*\d+\s*/\s*\d+\s*更?\s*[）)]$")

PAIRED_DIALOGUE_QUOTE_RE = re.compile(
    r"“[^”\r\n]{1,120}”|「[^」\r\n]{1,120}」|『[^』\r\n]{1,120}』|‘[^’\r\n]{1,120}’"
)
_DIALOGUE_QUOTE_OPEN_TO_CLOSE: dict[str, str] = {"“": "”", "「": "」", "『": "』", "‘": "’"}
_DIALOGUE_QUOTE_CLOSE_TO_OPEN: dict[str, str] = {v: k for k, v in _DIALOGUE_QUOTE_OPEN_TO_CLOSE.items()}


def find_paired_dialogue_spans(line: str) -> list[tuple[int, int]]:
    """Return sorted non-overlapping paired Chinese dialogue spans in strict O(N) time (no 120-char cap)."""
    if not any(q in line for q in _DIALOGUE_QUOTE_OPEN_TO_CLOSE):
        return []
    open_pos: dict[str, int] = {}
    spans: list[tuple[int, int]] = []
    for idx, ch in enumerate(line):
        if ch in "\r\n":
            open_pos.clear()
        elif ch in _DIALOGUE_QUOTE_OPEN_TO_CLOSE:
            if ch not in open_pos:
                open_pos[ch] = idx
        elif ch in _DIALOGUE_QUOTE_CLOSE_TO_OPEN:
            opener = _DIALOGUE_QUOTE_CLOSE_TO_OPEN[ch]
            start = open_pos.pop(opener, None)
            if start is not None and idx > start + 1:
                spans.append((start, idx + 1))
    if len(spans) <= 1:
        return spans
    merged: list[tuple[int, int]] = []
    for st, en in sorted(spans):
        if merged and st <= merged[-1][1]:
            if en > merged[-1][1]:
                merged[-1] = (merged[-1][0], en)
        else:
            merged.append((st, en))
    return merged
MID_INDENT_PROSE_RE = re.compile(r"\S\u3000+[\u4e00-\u9fff]{2,}[。！？]")

_URL_BODY = (
    r"(?:https?://|www\.|[a-z0-9\-]+\.(?:com|net|org|cc|cn|vip|xyz|top|io|me|la|tv))"
    r"(?:[a-z0-9\-._~:/?#\[\]@!$&'*+=%]*[a-z0-9/])?"
)
_CLOSED_AD_TAIL = r"(?:永久地址|防走丢|请收藏|请记住|手机版|无弹窗|免费阅读|最新地址|备用地址|最新网址|官网)"
_CLOSED_PROVENANCE_TAIL = r"(?:整理|制作|分享|收集|校对|下载|免费分享|仅供试读|版权归原作者所有)"
_KNOWN_SITE_NAMES = (
    r"(?:搜书吧|尚香书院|笔趣阁|顶点小说|飘天文学|全本小说网|盘58|热盘搜|TXT小说天堂|小说天堂|"
    r"起点中文网|纵横中文网|晋江文学城|刺猬猫|菠萝包|飞卢小说网|月漪|番茄小说|七猫小说)"
)

_IMG_OPEN = r"\[img(?:[=\s][^\]]{0,120})?\]"
# Strictly mutually exclusive branches (1: pure ASCII; 2: [/.] before non-ASCII; 3: non-ASCII before [/.])
# so repeated [img]...[/img] lines have exactly one parse tree and zero exponential backtracking.
_IMG_BODY = (
    r"(?:"
    r"(?:(?!\[/?img)[\x00-\x09\x0b\x0c\x0e-\x7f]){0,500}"
    r"|(?:(?!\[/?img)[\x00-\x09\x0b\x0c\x0e-\x2d\x30-\x7f]){0,500}[/.]"
    r"(?:(?!\[/?img)[\x00-\x09\x0b\x0c\x0e-\x7f]){0,500}[^\x00-\x7f。！？\r\n]"
    r"(?:(?!\[/?img)[^。！？\r\n]){0,500}"
    r"|(?:(?!\[/?img)[\x00-\x09\x0b\x0c\x0e-\x2d\x30-\x7f]){0,500}[^\x00-\x7f。！？\r\n]"
    r"(?:(?!\[/?img)[^。！？\r\n/.]){0,500}[/.]"
    r"(?:(?!\[/?img)[^。！？\r\n]){0,500}"
    r")"
)
_INLINE_IMG_TAG_RE = re.compile(
    rf"(?:{_IMG_OPEN}{_IMG_OPEN}{_IMG_BODY}\[/img\]\[/img\]|{_IMG_OPEN}{_IMG_BODY}\[/img\])",
    re.I,
)

# Known webnovel scraper domains (strict allowlist; digits-only mirror suffix prevents matching e.g. lewenlab.org)
_SCRAPER_DOMAINS: tuple[str, ...] = (
    "lingdiankanshu", "xiaoshuotxt", "xsbiquge", "uukanshu", "piaotian",
    "biqiuge", "xbiquge", "yeudusk", "suimeng", "69shuba", "shubaow",
    "shuquge", "paoshu8", "quanben", "piaotia", "biqukan", "repanso",
    "biquge", "biquzw", "101kks", "siluke", "ranwen", "beqege", "biqug",
    "ujxsw", "69shu", "qbxsw", "dydxs", "ptwxz", "b5200", "lewen", "pan58",
    "kziwx", "ddxs", "23us", "23wx", "dybz", "1qxs", "bqg", "qb5",
)
_SCRAPER_TLD = (
    r"(?:com\.cn|net\.cn|org\.cn|info|com|org|net|vip|xyz|top|cc|la|cn|io|me|tv|tw|co)"
)
_SCRAPER_TLD_SET = frozenset({
    "com", "org", "net", "cc", "la", "cn", "vip", "xyz", "top", "io",
    "me", "tv", "tw", "co", "info",
})
_SCRAPER_HOST_CORE = (
    rf"(?:m\.lingdian(?:zww?|kanshu|xs|wx|txt)?\d{{0,6}}"
    rf"|(?:(?:www|m|wap)\.)?(?:{'|'.join(_SCRAPER_DOMAINS)})\d{{0,6}})"
    rf"\.{_SCRAPER_TLD}"
)
_IS_SCRAPER_HOST_RE = re.compile(rf"^{_SCRAPER_HOST_CORE}$")
_SCRAPER_URL_TAIL_CHAR = r"[^\s\u3400-\u9fff\u200b-\u200f\u2060\ufeff。，、；：！？“”‘’「」『』（）【】《》<>,;'\")\]}]"
_SCRAPER_URL_PATH = (
    rf"(?:/(?:{_SCRAPER_URL_TAIL_CHAR}{{0,159}}[a-z0-9/_~?=#&%\-])?"
    rf"|[?#]{_SCRAPER_URL_TAIL_CHAR}{{0,159}}[a-z0-9/_~?=#&%\-])?"
)
_GLUED_SCRAPER_STEM = rf"(?:{'|'.join(_SCRAPER_DOMAINS)})"
_FOLDED_SCRAPER_DOMAIN_RE = re.compile(
    rf"(?<![a-z0-9.\-_/@?=&%#+~])(?<![a-z0-9]:)"
    rf"(?:阅读库[ \t]{{0,2}}(?=(?:https?://)?(?:(?:www|m|wap)\.)?yeudusk))?"
    rf"(?:https?://)?{_SCRAPER_HOST_CORE}"
    rf"(?:{_GLUED_SCRAPER_STEM}(?![a-z0-9.\-_@]|:\d)|(?![a-z0-9.\-_@]|:\d){_SCRAPER_URL_PATH})"
)
_FOLDED_URL_BODY = (
    r"(?:https?://[a-z0-9\-]{1,40}(?:\.[a-z0-9\-]{1,40})+"
    r"|www\.[a-z0-9\-]{1,40}(?:\.[a-z0-9\-]{1,20})+"
    r"|[a-z0-9\-]{1,40}(?:\.[a-z0-9\-]{1,40}){0,2}\." + _SCRAPER_TLD + r"(?![a-z0-9\-]))"
    + _SCRAPER_URL_PATH
)
_PROMO_SITE_OPT = r"(?:(?:搜书吧|笔趣阁|顶点小说|飘天文学|尚香书院|全本小说网|盘58|热盘搜)[ \t]{0,4})?"
_PROMO_MOBILE_CHAIN = (
    rf"(?:{_PROMO_SITE_OPT}手机版(?:阅读)?网址[:：]?\s*{_FOLDED_URL_BODY}"
    rf"|最快更新|无广告|无弹窗|免费阅读|精彩小说(?:无弹窗)?(?:免费阅读)?|为您提供精彩小说阅读|{_CLOSED_AD_TAIL})"
)
_FOLDED_PROMO_BANNER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"(?:天才)?一秒记住(?:本站)?(?:地址|网址|域名)?[:：]?\s*"
        rf"(?:[【\[（(][^】\]）)\r\n]{{1,32}}[】\]）)]\s*)?{_FOLDED_URL_BODY}"
        rf"(?:[，,。！!\s]{{0,4}}{_PROMO_MOBILE_CHAIN}){{0,4}}[！!。]{{0,3}}"
    ),
    re.compile(
        r"(?:天才)?一秒记住[【\[（(][^】\]）)\r\n]{1,48}[】\]）)]"
        r"[，,。！!\s]{0,4}(?:(?:精彩小说)?(?:无弹窗)?免费阅读|为您提供精彩小说(?:免费)?阅读"
        r"|最快更新[！!，,\s]{0,3}无广告|无弹窗小说阅读)[！!。]{0,3}"
    ),
    re.compile(
        rf"(?:天才)?一秒记住[【\[（(][^】\]）)\r\n]{{0,24}}{_FOLDED_URL_BODY}[^】\]）)\r\n]{{0,12}}[】\]）)]"
        r"(?:[，,。！!\s]{0,4}(?:精彩小说|无弹窗|免费阅读|最快更新|无广告|为您提供精彩小说阅读)){0,4}[！!。]{0,3}"
    ),
    re.compile(
        rf"请?记住本书首发(?:域名|网址|地址)[:：]?\s*{_FOLDED_URL_BODY}"
        rf"(?:[，,。！!\s]{{0,4}}{_PROMO_MOBILE_CHAIN}){{0,3}}[！!。]{{0,3}}"
    ),
    re.compile(
        rf"{_PROMO_SITE_OPT}"
        rf"(?:(?:手机版(?:阅读)?网址|最新网址|永久地址|备用地址|首发网址|首发域名|本站地址|发布页)[:：]\s*"
        rf"|请?记住网址[:：\s]{{0,4}})"
        rf"{_FOLDED_URL_BODY}(?:[ \t]{{0,4}}{_CLOSED_AD_TAIL}){{0,3}}"
    ),
    re.compile(
        rf"(?:^|(?<=[ \t\u3000])){_PROMO_SITE_OPT}来源[:：]\s*{_FOLDED_URL_BODY}"
        rf"(?:[ \t]{{0,4}}{_CLOSED_AD_TAIL}){{0,3}}"
    ),
    re.compile(
        r"(?:天才)?一秒记住(?:本站)?(?:地址|网址|域名)?[:：\s]{0,4}"
        r"https?://(?:[a-z0-9\-]{1,24}[.．]){0,2}[a-z0-9\-]{0,24}(?=[ \t\u3000]*$)"
    ),
)
_INTERSTITIAL_HANDTYPE_RE = re.compile(
    r"(?:(?:本?章节?|正文)?内容?)?(?:正在)?手打中[，,、！!。\s]{1,6}"
    r"(?:(?:客官|书友|读者)?请?稍[等后候](?:片刻|刷新|再试)|内容更新后[，,、\s]{0,3}(?:请|需要)?重新?刷新(?:本?页面?)?)"
    r"(?:[，,、！!。\s]{0,4}(?:(?:客官|书友|读者)?请?稍[等后候](?:片刻|刷新)|内容更新后|请?重新?刷新(?:本?页面?)?"
    r"|需要重新?刷新(?:本?页面?)?|(?:即可|才能)(?:获取|查看|阅读)最新(?:更新|章节|内容)|之后刷新(?:本?页面?)?)){0,6}"
    r"[！!。…\.]{0,6}"
    r"|"
    r"内容更新后[，,、\s]{0,3}(?:请|需要)?重新?刷新(?:本?页面?)?"
    r"(?:[，,、！!。\s]{0,4}(?:即可|才能)(?:获取|查看|阅读)最新(?:更新|章节|内容))?"
    r"[！!。…\.]{0,6}"
)
_INTERSTITIAL_NEXTPAGE_RE = re.compile(
    r"(?:小主[，,、\s]{0,2}这个章节后面还有哦[，,、！!\s]{0,3})?"
    r"(?:本章未完[，,、！!\s]{0,3})?"
    r"请?(?:点击[\[【（(]?下[一1]页[\]】）)]?继续阅读|翻页继续阅读)"
    r"(?:[，,、！!。\s]{0,3}后面更精彩)?[！!。…\.\-=—>》]{0,8}"
    r"|"
    r"[（(【\[]\s*本章未完(?:[，,、\s]{0,3}(?:请翻页|请?点击[\[【（(]?下[一1]页[\]】）)]?(?:继续阅读)?|未完待续))?[！!。…\.]{0,4}\s*[）)】\]]"
    r"|"
    r"本章未完[，,、\s]{1,3}(?:请翻页|请?点击[\[【（(]?下[一1]页[\]】）)]?(?:继续阅读)?)[！!。…\.\-=—>》]{0,8}"
)
_FOLDED_FULL_LINE_SCRAPER_URL_RE = re.compile(
    rf"(?:https?://)?{_SCRAPER_HOST_CORE}{_SCRAPER_URL_PATH}"
    rf"(?:[ \t]{{0,4}}{_CLOSED_AD_TAIL}){{0,3}}[。！!？\?]{{0,3}}"
)
_FOLDED_STANDALONE_SCRAPER_ALIAS_RE = re.compile(
    r"(?:yeudusk|101kks|ujxsw|suimeng)[。！!]{0,2}"
)
_FOLDED_FULL_LINE_PROMO_ITEM = (
    "(?:"
    + "|".join(p.pattern for p in _FOLDED_PROMO_BANNER_PATTERNS)
    + ")"
)
_FOLDED_FULL_LINE_PROMO_RE = re.compile(
    rf"{_FOLDED_FULL_LINE_PROMO_ITEM}(?:[。！!，,\s]{{0,4}}{_FOLDED_FULL_LINE_PROMO_ITEM}){{0,2}}[。！!]{{0,3}}"
)

_XSTXT_SEP = r"[^\u4e00-\u9fffA-Za-z0-9ａ-ｚＡ-Ｚ０-９。！？\r\n]"
_XIAOSHUOTXT_WATERMARK_RE = re.compile(
    rf"[～~·]{{0,2}}"
    rf"(?:小{_XSTXT_SEP}{{0,3}}说{_XSTXT_SEP}{{0,3}}[tｔ]{_XSTXT_SEP}{{0,2}}[xｘ]{_XSTXT_SEP}{{0,2}}[tｔ]{_XSTXT_SEP}{{0,3}}天{_XSTXT_SEP}{{0,3}}堂"
    rf"|[tｔ]{_XSTXT_SEP}{{0,2}}[xｘ]{_XSTXT_SEP}{{0,2}}[tｔ]{_XSTXT_SEP}{{0,3}}小{_XSTXT_SEP}{{0,3}}说{_XSTXT_SEP}{{0,3}}天{_XSTXT_SEP}{{0,3}}堂)"
    rf"(?:[ \t\u3000:：]{{0,4}}(?:https?://)?(?:(?:www|m)\.)?xiaoshuotxt\.(?:com|net|org|cn){_SCRAPER_URL_PATH})?",
    re.I,
)
_ZONGHENG_HOME_URL = (
    r"(?:https?://)?(?:www|m|book)\.zongheng\.com"
    r"/?(?![a-z0-9.\-_@/?#]|:\d)"
)
_ZONGHENG_URL = rf"(?:https?://)?(?:www|m|book)\.zongheng\.com(?![a-z0-9.\-_@]|:\d){_SCRAPER_URL_PATH}"
_ZONGHENG_HOME_OPT_BRACKET = rf"(?:[（(【\[]\s*{_ZONGHENG_HOME_URL}\s*[）)】\]]|{_ZONGHENG_HOME_URL})"
_ZONGHENG_URL_OPT_BRACKET = rf"(?:[（(【\[]\s*{_ZONGHENG_URL}\s*[）)】\]]|{_ZONGHENG_URL})"
_ZONGHENG_PROMO_PREFIX = (
    r"(?:"
    r"(?:(?:本书|本文|本作品)?(?:首发(?:来自|于)?|独家首发(?:于)?|正版(?:阅读|首发|连载)?|请?支持正版|看正版(?:小说)?|"
    r"最新章节(?:请到|尽在)?|欢迎(?:光临|来到|访问)?|免费阅读(?:请到)?|更多(?:精彩)?小说(?:请到)?|抢先看)"
    r"(?:[，,、:：\s]{0,3}(?:请上|请到|尽在|来自|由|纵横中文网|纵横小说网?|首发|正版(?:阅读|内容)?)){0,3}"
    r"|(?:纵横中文网|纵横小说网?)[，,、:：\s]{0,3}(?:首发|独家首发|正版(?:阅读|首发)?|官方(?:网址|网站)|最新网址|免费阅读|手机阅读))"
    r"[，,:：\s]{0,3})"
)
_ZONGHENG_BRAND_PREFIX = r"(?:纵横中文网|纵横小说网?)[，,:：\s]{0,3}"
_ZONGHENG_SUFFIX_CLAUSE = (
    r"(?:[，,、:：\s]{0,3}"
    r"(?:第一时间(?:看|阅读|获取|更新)?(?:正版(?:内容|章节)?|最新(?:章节|更新))?"
    r"|看正版(?:内容|小说|章节)?|正版(?:阅读|内容|订阅|首发)"
    r"|支持正版|独家首发|首发(?:于纵横中文网|来自纵横中文网)?"
    r"|纵横中文网(?:首发)?|纵横小说网?|最新章节|免费阅读|无弹窗|无广告|抢先看|手机阅读|请收藏|官方网址|本站地址|记住网址))"
)
_ZONGHENG_FULL_LINE_RE = re.compile(
    rf"^(?:"
    rf"{_ZONGHENG_HOME_OPT_BRACKET}{_ZONGHENG_SUFFIX_CLAUSE}{{0,4}}[。！!]?"
    rf"|{_ZONGHENG_BRAND_PREFIX}{_ZONGHENG_HOME_OPT_BRACKET}{_ZONGHENG_SUFFIX_CLAUSE}{{0,4}}[。！!]?"
    rf"|{_ZONGHENG_URL_OPT_BRACKET}{_ZONGHENG_SUFFIX_CLAUSE}{{1,4}}[。！!]?"
    rf"|{_ZONGHENG_PROMO_PREFIX}{_ZONGHENG_URL_OPT_BRACKET}{_ZONGHENG_SUFFIX_CLAUSE}{{0,4}}[。！!]?"
    rf")$",
    re.I,
)
_ZONGHENG_INLINE_RE = re.compile(
    rf"(?:"
    rf"{_ZONGHENG_PROMO_PREFIX}{_ZONGHENG_URL_OPT_BRACKET}{_ZONGHENG_SUFFIX_CLAUSE}{{0,4}}[！!。]?"
    rf"|{_ZONGHENG_BRAND_PREFIX}{_ZONGHENG_HOME_OPT_BRACKET}{_ZONGHENG_SUFFIX_CLAUSE}{{0,4}}[！!。]?"
    rf"|(?<![a-z0-9.\-_/@?=&%#+~])(?<![a-z0-9]:){_ZONGHENG_URL_OPT_BRACKET}{_ZONGHENG_SUFFIX_CLAUSE}{{1,4}}[！!。]?"
    rf"|[（(【\[]\s*{_ZONGHENG_HOME_URL}\s*[）)】\]]"
    rf")",
    re.I,
)
_HTML_SITE_A_OPEN = (
    r"<a\s+href\s*=\s*[\"']?(?:https?://)?(?:[a-z0-9\-]{1,24}\.){0,2}"
    rf"(?<![a-z0-9\-])(?:qidian|zongheng|jjwxc|biquge)\d{{0,6}}\.{_SCRAPER_TLD}"
    r"(?![a-z0-9.\-_@])(?:/[^\"'\s>]{0,80})?[\"']?(?:\s+[^>\r\n]{0,60})?>"
)
_HTML_SITE_A_SECOND = (
    rf"(?:{_HTML_SITE_A_OPEN}[^<\r\n]{{0,160}}</a>"
    r"|<a>[^<\r\n]{0,24}(?:手机用户|请到|m\.qidian|m\.zongheng|m\.jjwxc|m\.biquge|"
    r"起点中文网|纵横中文网|晋江文学城|笔趣阁|免费阅读|光临阅读)[^<\r\n]{0,60}</a>)"
)
_HTML_PROMO_SITE = r"(?:起点中文网|纵横中文网|晋江文学城|笔趣阁|手机用户)"
_HTML_PROMO_ACTION = (
    r"(?:欢迎(?:广大)?书友|光临阅读|首发|正版|原创|免费阅读|无弹窗|请到|"
    r"最新、最快|连载作品|www\.(?:qidian|zongheng|jjwxc|biquge)\.|m\.(?:qidian|zongheng|jjwxc|biquge)\.)"
)
_HTML_UNCLOSED_PROMO_TAIL = (
    rf"[ \t\u3000]{{0,4}}(?:{_HTML_PROMO_SITE}[^<。！？!\r\n]{{0,40}}{_HTML_PROMO_ACTION}[^<。！？!\r\n]{{0,60}}[。！!]?"
    rf"|{_HTML_PROMO_SITE}[。！!]?(?=[ \t\u3000]*$))"
)
_HTML_SITE_A_FULL_LINE_RE = re.compile(
    rf"^(?:{_HTML_SITE_A_OPEN}"
    rf"(?:[^<\r\n]{{0,160}}</a>(?:[ \t\u3000]{{0,4}}{_HTML_SITE_A_SECOND})?"
    rf"|{_HTML_UNCLOSED_PROMO_TAIL}?)"
    rf"[ \t\u3000]*){{1,4}}$",
    re.I,
)
_HTML_SITE_A_INLINE_RE = re.compile(
    rf"{_HTML_SITE_A_OPEN}"
    rf"(?:[^<\r\n]{{0,160}}</a>(?:[ \t\u3000]{{0,4}}{_HTML_SITE_A_SECOND})?"
    rf"|{_HTML_UNCLOSED_PROMO_TAIL}?)",
    re.I,
)
_MORE_NOVEL_GROUP_AD_RE = re.compile(
    r"更多(?:免费|精彩|完结|全本|好看)?(?:txt)?小说(?:资源)?(?:请)?(?:加群|进群|群号?)[:：\s]{0,6}\d{6,11}"
    r"(?:[（(][^）)\r\n]{1,20}[）)])?[！!。]{0,2}",
    re.I,
)
_PAN_DOMAIN_URL = (
    r"(?<![a-z0-9.\-_/@?=&%#+~])(?<![a-z0-9]:)"
    rf"(?:https?://)?(?:(?:www|m)\.)?(?:pan58|repanso)\.(?:com|net|org|cn|cc)"
    rf"(?![a-z0-9.\-_@]|:\d){_SCRAPER_URL_PATH}"
)
_PAN_DOMAIN_OPT_BRACKET = rf"(?:[【\[（(][ \t]{{0,2}}{_PAN_DOMAIN_URL}[ \t]{{0,2}}[】\]）)]|{_PAN_DOMAIN_URL})"
_PAN_STRONG_ANCHOR_ATOM = (
    r"(?:"
    r"(?:盘58|热盘搜)(?:百度云|网盘)?(?:资源)?(?:搜索(?:资源|神器)?|免费(?:电子书|小说)?下载|电子书下载|最新地址|永久地址|地址|网址)?"
    r"|(?:百度云|网盘)(?:资源)?搜索(?:资源|神器)?"
    r")"
)
_PAN_SECONDARY_ATOM = (
    r"(?:"
    r"更多(?:免费)?(?:电子书|txt|小说)(?:下载|资源|搜索)"
    r"|搜(?:小说|电影|电视剧|影视|资源|电子书)(?:就是(?:好用|方便|快))?"
    r"|免费(?:电子书|小说)下载"
    r"|[（(](?:小说|电影|电视剧|影视|资源|动漫)(?:[，,、 \t]{1,2}(?:小说|电影|电视剧|影视|资源|动漫)){1,5}[）)]"
    r")"
)
_PAN_PROMO_ATOM = rf"(?:{_PAN_STRONG_ANCHOR_ATOM}|{_PAN_SECONDARY_ATOM})"
_PAN_STRONG_PREFIX = (
    rf"(?:{_PAN_SECONDARY_ATOM}[，,、 \t\u3000]{{0,3}})?"
    rf"{_PAN_STRONG_ANCHOR_ATOM}(?:[，,、 \t\u3000]{{0,3}}{_PAN_PROMO_ATOM}){{0,4}}"
    rf"[：:，,。！! \t\u3000]{{0,6}}"
)
_PAN_SECONDARY_PREFIX = (
    rf"{_PAN_SECONDARY_ATOM}(?:[，,、 \t\u3000]{{0,3}}{_PAN_SECONDARY_ATOM}){{0,2}}"
    rf"[：: \t\u3000]{{0,6}}"
)
_PAN_PROMO_SUFFIX = rf"(?:[，,、:： \t\u3000]{{0,4}}{_PAN_PROMO_ATOM}){{1,6}}[。！!]?"
_PAN_PROMO_AD_RE = re.compile(
    rf"(?:(?:{_PAN_STRONG_PREFIX}|{_PAN_SECONDARY_PREFIX}){_PAN_DOMAIN_OPT_BRACKET}(?:{_PAN_PROMO_SUFFIX})?"
    rf"|{_PAN_DOMAIN_OPT_BRACKET}{_PAN_PROMO_SUFFIX})",
    re.I,
)
_DISCLAIMER_CLAUSE = (
    r"(?:"
    r"(?:如|若)?侵犯(?:作者|您的)?(?:合法)?权益"
    r"|(?:请|可)?(?:私下)?联系(?:我们|管理员)?(?:处理|删除)"
    r"|内容版权归(?:原)?作者所有|版权归(?:原)?作者所有"
    r"|作品仅供(?:读者)?(?:预览|试读|学习交流)|仅供(?:读者)?(?:预览|试读|学习交流)|仅限学习交流"
    r"|请(?:于|在)?下载(?:后)?(?:24|二十四)小时内删除"
    r"|不得用作商业用途|严禁用于商业用途"
    r"|如果觉得本书不错|请购买正版(?:书籍|图书)?|请支持正版|感谢对作者的支持"
    r"|免责声明|不承担(?:任何)?(?:法律)?责任|本站不负责"
    r"|(?:由)?(?:(?:19|20)\d{2}(?:年\d{1,2}月\d{1,2}[日号]|[-/.]\d{1,2}[-/.]\d{1,2}))?(?:收集|整理|制作|校对|分享|上传)"
    r")"
)

_AD_BANNER_KW = rf"(?:发布页|最新网址|最新地址|记住网址|首发网址|官方网址|下载|{_CLOSED_AD_TAIL})"

FULL_LINE_AD_PATTERNS = [
    re.compile(
        rf"^(?:(?:{_IMG_OPEN}{_IMG_OPEN}{_IMG_BODY}\[/img\]\[/img\]|{_IMG_OPEN}{_IMG_BODY}\[/img\])[ \t\u3000]*)+$",
        re.I,
    ),
    re.compile(
        rf"^本文件来自[ \t]*(?:{_URL_BODY}|{_KNOWN_SITE_NAMES})(?:[，,\s]*{_CLOSED_PROVENANCE_TAIL}){{0,6}}[。！!]?$",
        re.I,
    ),
    re.compile(
        rf"^(?:(?:搜书吧|笔趣阁|顶点小说|飘天文学|尚香书院|全本小说网|盘58|热盘搜)[ \t]*)?(?:发布页|来源|最新网址|记住网址|首发网址)[:：]\s*{_URL_BODY}(?:\s*{_CLOSED_AD_TAIL}){{0,6}}[。！!]?$",
        re.I,
    ),
    re.compile(
        rf"^(?:(?:搜书吧|笔趣阁|顶点小说|飘天文学|尚香书院|全本小说网|盘58|热盘搜)[ \t]*)?(?:发布页|来源|最新网址|记住网址|首发网址)[:：]\s*(?:搜书吧|笔趣阁|顶点|飘天|尚香|全本小说|小说网|书院|文学网|盘58|热盘搜)(?:\s*{_CLOSED_AD_TAIL}){{0,6}}[。！!]?$",
        re.I,
    ),
    re.compile(
        rf"^(?:搜书吧|笔趣阁|顶点小说|飘天文学|尚香书院|全本小说网|盘58|热盘搜)"
        rf"(?:"
        rf"(?:[:：\s]+{_AD_BANNER_KW}){{1,6}}"
        rf"(?:[:：\s]+{_URL_BODY}(?:[ \t\u3000]+(?:{_URL_BODY}|{_AD_BANNER_KW})){{0,4}})?"
        rf"|"
        rf"[:：\s]+{_URL_BODY}(?:[ \t\u3000]+(?:{_URL_BODY}|{_AD_BANNER_KW})){{0,4}}"
        rf")[。！!]?$",
        re.I,
    ),
    re.compile(
        r"^(?:Telegram|电报)[ \t]*(?:频道|群|交流群|资源群|推书频道|小说频道|通知频道|官方频道|机器人)[:：]\s*"
        r"(?:@[a-z0-9_]{3,}|(?:https?://)?t\.me/[a-z0-9_/+]{3,})[。！!]?$",
        re.I,
    ),
    re.compile(r"^[（(]月[（(]?费[#＃]?群\d{3,8}[)）]?\d{0,8}[)）]?\"?\d{0,6}[)）]?$"),
    re.compile(rf"^(?:记住网址|首发网址|手机阅读)[:：]?\s*{_URL_BODY}[。！!]?$", re.I),
    re.compile(r"^本书由[【\[]月漪[】\]]整理.*(?:版权|试读|删除|正版|盗版|权益).*$"),
    re.compile(r"^[【\[]月漪[】\]]提醒您[：:].*(?:阅读时间|沉迷|免费外群|月漪).*$"),
    re.compile(r"^[【\[]月漪(?:免费外群|中转群|内部群|书友群|外群)\d*号?[】\]][—\-－–_=:：\s]{0,16}\d{5,12}$"),
    re.compile(r"^本群免费提取全网平台已购vip章节.*$", re.I),
    re.compile(r"^[【\[][^】\]]{1,24}[群裙羣][】\]][—\-－–_=:：\s]{0,16}[\d\W_+`'\"]{6,}$"),
    re.compile(rf"^(?:{_INTERSTITIAL_HANDTYPE_RE.pattern})$"),
    re.compile(rf"^(?:{_INTERSTITIAL_NEXTPAGE_RE.pattern})$"),
    re.compile(rf"^(?:{_FOLDED_FULL_LINE_PROMO_RE.pattern})$", re.I),
    _HTML_SITE_A_FULL_LINE_RE,
    re.compile(rf"^{_MORE_NOVEL_GROUP_AD_RE.pattern}$", re.I),
    re.compile(rf"^{_XIAOSHUOTXT_WATERMARK_RE.pattern}(?:[ \t\u3000]*{_CLOSED_AD_TAIL}){{0,2}}[。！!]?$", re.I),
    re.compile(rf"^{_PAN_PROMO_AD_RE.pattern}$", re.I),
    # Standalone packager footer / netdisk resource group block (strictly full-line only)
    re.compile(
        r"^分享(?:废卢|飞卢)[，,、\s]{0,3}刺猬猫等全网小说"
        r"(?:[，,、\s]{0,3}每个群的文件不一样)?(?:[（(][^）)\r\n]{0,40}[）)])?[。！!]?$"
    ),
    re.compile(r"^[（(\[【][ \t\u3000]{0,4}全网小说资源[ \t\u3000]{0,4}[）)\]】][ \t\u3000]{0,4}网盘地址[：:！!。]?$"),
    re.compile(
        r"^(?:https?://)?pan\.(?:quark\.cn|baidu\.(?:com|cn))/s/[a-z0-9_\-]{6,40}"
        r"(?:\?[a-z0-9_=&%\-]{1,60})?[。！!]?$",
        re.I,
    ),
    re.compile(
        r"^[（(\[【][ \t\u3000]{0,4}(?:小说交流[一二三四五六七八九十\d]{0,4}群|备用[一二三四五六七八九十\d]{0,3}群)"
        r"[：:\s]{0,4}\d{6,11}[ \t\u3000]{0,4}[）)\]】][。！!]?$"
    ),
    re.compile(
        r"^以上群号搜不到可以加[ \t\u3000]{0,4}(?:qq|vx|wx|微信|扣扣|企鹅)"
        r"[：:\s]{0,4}[a-z0-9_\-]{5,20}[。！!]?$",
        re.I,
    ),
    re.compile(
        rf"^[【\[（(]?本作品来自互联网(?:及出版图书)?"
        rf"(?:[】\]）)，,;；:：!！\s]{{0,4}}{_DISCLAIMER_CLAUSE}){{0,4}}"
        rf"[】\]）)，,;；:：!！\s]{{0,4}}"
        rf"(?:内容版权归(?:原)?作者所有|版权归(?:原)?作者所有|请(?:于|在)?下载(?:后)?(?:24|二十四)小时内删除|不得用作商业用途)"
        rf"(?:[】\]）)。，,;；:：!！\s]{{0,4}}{_DISCLAIMER_CLAUSE}){{0,8}}"
        rf"[】\]）)！!。]{{0,3}}$"
    ),
]

_LINGDIAN_TLD = r"(?:com|net|org|cc|cn|vip|xyz|top|io|me|la|tv|ｃｏｍ)"
_LINGDIAN_SUFFIX = r"(?:[zｚ][wｗ]{1,2}|kanshu|xs|wx|txt)?\d{0,6}"
_LINGDIAN_HOST_TAIL = (
    rf"(?:{_LINGDIAN_SUFFIX}\.{_LINGDIAN_TLD}(?![A-Za-z0-9.\-_@])"
    rf"(?:/[a-z0-9.\-_/:?=#&]{{0,30}})?|(?![A-Za-z0-9.\-_@]))"
)
_URL_LEFT_BOUNDARY = r"(?<![A-Za-z0-9.\-_/:?=&%#+~])"
_OBF_LINGDIAN_PATTERN = (
    r"(?<![./:?=&%#+~])"
    r"(?:"
    r"(?:思址|捌h群)(?:https?://|ttps?://)m\."
    r"|"
    r"(?=t)(?![a-zA-Z:/\.]{1,20}lingdian)"
    r"t[^\s。，,！？\"”’」『』/:?=&]{0,2}p[^\s。，,！？\"”’」『』/:?=&]{0,4}:/"
    r"[^\s。，,！？\"”’」『』a-zA-Z0-9]{0,2}/[^\s。，,！？\"”’」『』a-zA-Z0-9]{0,2}m\.[^\x00-\x7f]?"
    r")"
    rf"lingdian{_LINGDIAN_HOST_TAIL}"
)

INLINE_AD_PATTERNS = [
    re.compile(
        rf"(?:^|(?<=[ \t\u3000]))(?:(?:搜书吧|笔趣阁|顶点小说|飘天文学|尚香书院|全本小说网)[ \t]*)?(?:来源|发布页|最新网址|首发网址|记住网址)[:：]\s*{_URL_BODY}(?:[。，,][ \t]*|[ \t]+)?",
        re.I,
    ),
    re.compile(
        rf"记住网址[:：\s]*(?:{_URL_BODY}|m\.lingdian{_LINGDIAN_HOST_TAIL})",
        re.I,
    ),
    re.compile(
        rf"首发[^\s。，,！？\"”’」『』]{{0,8}}网址[:：\s]*(?:{_URL_BODY}|https?://m\.lingdian{_LINGDIAN_HOST_TAIL}|m\.lingdian{_LINGDIAN_HOST_TAIL})",
        re.I,
    ),
    re.compile(_OBF_LINGDIAN_PATTERN, re.I),
    re.compile(rf"{_URL_LEFT_BOUNDARY}https?://m\.lingdian{_LINGDIAN_HOST_TAIL}", re.I),
    re.compile(rf"{_URL_LEFT_BOUNDARY}m\.lingdian{_LINGDIAN_HOST_TAIL}", re.I),
    _INLINE_IMG_TAG_RE,
    re.compile(r"[（(]月[（(]?费[#＃]?群\d{3,8}[)）]?\d{0,8}[)）]?\"?\d{0,6}[)）]?"),
    re.compile(r"[（(]看暴爽小说[，,]就上飞卢小说网[！!][）)]"),
    re.compile(r"[（(]飞卢小说网独家签约小说[：:][^）)]{0,80}[）)]"),
    re.compile(r"飞卢小说网提醒您[：:]本小说及人物纯属虚构[，,]如有雷同[，,]纯属巧合[，,]切勿模仿[。！!]?"),
    re.compile(
        r"(?:(?<![ \t\u3000])[ \t\u3000]*(?:\.[ \t\u3000]*)?)?首发[^\s。，,！？\"”’」『』]{0,8}网址[:：\s]{0,8}"
        r"[hｈ](?:[tｔ](?:[tｔ](?:[pｐ][sｓ]?)?)?)?(?::/?/?[^\s\u4e00-\u9fff。，,！？\"”’」『』]{0,45})?(?=[ \t\u3000]*$)",
        re.I,
    ),
]

_UNPREFIXED_LINGDIAN_INDICES = {3, 4, 5}
_URL_PATH_ASCII = r"[^\s\u3400-\u9fff\u200b-\u200f\u2060\ufeff\u2460-\u24ff。，、；：！？“”‘’「」『』（）【】《》<>]"
_ENCLOSING_URL_RE = re.compile(
    r"(?:(?<![A-Za-z0-9+.\-])[a-z][a-z0-9+.\-]{0,15}://|(?<![A-Za-z0-9:/])//)"
    r"(?:[^\s\u3400-\u9fff。，、；：！？“”‘’「」『』（）【】《》<>,;'\")\]}/?#@]+@)?"
    r"(?:\[[0-9a-fA-F:.]{2,45}\](?::\d{1,5})?|[^\s\u3400-\u9fff。，、；：！？“”‘’「」『』（）【】《》<>,;'\")\]}/?#]+)"
    rf"(?:[/\?#]{_URL_PATH_ASCII}*(?:(?<=[/\?&#=])[\u4e00-\u9fff]{{1,24}}[/\?&#=]{_URL_PATH_ASCII}*)+(?:(?<=/)(?:[\u4e00-\u9fff]{{1,24}})(?=$|[\s,;!?.'\"()\[\]{{}}。，、；：！？“”‘’「」『』（）【】《》<>]))?"
    rf"|[/\?#]{_URL_PATH_ASCII}*)?",
    re.I,
)
_IS_LINGDIAN_HOST_RE = re.compile(
    rf"^m\.lingdian(?:{_LINGDIAN_SUFFIX}\.{_LINGDIAN_TLD})?$",
    re.I,
)

# --- Fast O(N) URL fold view for deformed/obfuscated URL & ad detection ---
_CYR_CONFUSABLES: dict[str, str] = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x",
    "і": "i", "ѕ": "s", "һ": "h", "ј": "j", "ӏ": "l", "ѵ": "v",
    "у": "y",
    "А": "a", "В": "b", "Е": "e", "К": "k", "М": "m", "Н": "h",
    "О": "o", "Р": "p", "С": "c", "Т": "t", "Х": "x",
    "І": "i", "Ѕ": "s", "Ј": "j", "Ү": "y",
}
_FULLWIDTH_URL_PUNCT: dict[str, str] = {
    "：": ":", "／": "/", "－": "-", "＿": "_", "？": "?",
    "＝": "=", "＆": "&", "％": "%", "＠": "@", "＃": "#",
    "＋": "+", "～": "~",
}
_INVISIBLE_DROP_CHARS = frozenset("\u200b\u200c\ufeff\u2060\u00ad")
_ALL_INVISIBLE_CHARS = _INVISIBLE_DROP_CHARS | {"\u200d"}
_URL_PUNCT_SET = frozenset(":/-_?=&%@#+.~")


def _build_math_alnum_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    # Include the 25 Letterlike Symbols that fill Unicode Mathematical Alphanumeric holes (e.g. ℎ, ℯ, ℊ, ℴ, ℓ)
    hole_cps = (
        0x2102, 0x210A, 0x210B, 0x210C, 0x210D, 0x210E, 0x2110, 0x2111,
        0x2112, 0x2113, 0x2115, 0x2119, 0x211A, 0x211B, 0x211C, 0x211D,
        0x2124, 0x2128, 0x212C, 0x212D, 0x212F, 0x2130, 0x2131, 0x2133,
        0x2134,
    )
    for cp in (*range(0x1D400, 0x1D800), *hole_cps):
        ch = chr(cp)
        norm = unicodedata.normalize("NFKC", ch)
        if len(norm) == 1 and norm.isascii() and norm.isalnum():
            mapping[ch] = norm.lower()
        elif norm == "ı":
            mapping[ch] = "i"
        elif norm == "ȷ":
            mapping[ch] = "j"
    return mapping


_MATH_ALNUM_MAP: dict[str, str] = _build_math_alnum_map()
_MATH_HOLE_CLASS = "".join(
    chr(cp)
    for cp in (
        0x2102, 0x210A, 0x210B, 0x210C, 0x210D, 0x210E, 0x2110, 0x2111,
        0x2112, 0x2113, 0x2115, 0x2119, 0x211A, 0x211B, 0x211C, 0x211D,
        0x2124, 0x2128, 0x212C, 0x212D, 0x212F, 0x2130, 0x2131, 0x2133,
        0x2134,
    )
)
_CYR_CONF_CLASS = "".join(_CYR_CONFUSABLES.keys())
_URL_FOLD_HINT_RE = re.compile(
    rf"[A-Za-z0-9\uff10-\uff19\uff21-\uff3a\uff41-\uff5a\uff0e\uff0f\uff1a"
    rf"\U0001d400-\U0001d7ff{_MATH_HOLE_CLASS}{_CYR_CONF_CLASS}"
    rf"\u200b\u200c\u200d\ufeff\u2060\u00ad]"
)
_INTERSTITIAL_HINT_RE = re.compile(
    r"手打|刷新|下一[页頁]|翻[页頁]|未完|一秒[记記]住|本站地址|首[发發]域名|[阅閱][读讀][网網]址|最新[网網]址|永久地址|[备備]用地址"
)
_INLINE_AD_FAST_HINT_RE = re.compile(
    rf"[A-Za-z0-9\uff01-\uff5e\U0001d400-\U0001d7ff{_MATH_HOLE_CLASS}{_CYR_CONF_CLASS}"
    rf"\u200b\u200c\u200d\ufeff\u2060\u00ad]|"
    r"手打|刷新|下一[页頁]|翻[页頁]|未完|[记記]住|地址|[网網]址|域名|[发發]布|[来來]源|[飞飛][卢盧]|首[发發]|思址|捌"
)
_FULL_LINE_AD_FAST_HINT_RE = re.compile(
    rf"{_INLINE_AD_FAST_HINT_RE.pattern}|本文件[来來]自|本作品[来來]自互[联聯][网網]|全[网網]小[说說](?:[资資]源)?|"
    r"废[卢盧]|刺[猬蝟]猫|手[机機][阅閱][读讀]|"
    r"搜[书書]吧|[笔筆]趣[阁閣]|[顶頂]点小[说說]|[飘飄]天文[学學]|尚香[书書]院|全本小[说說]|"
    r"月漪|本群|[电電][报報]|[群裙羣]|[\[\【]"
)
_TRAD_AD_HINT_RE = re.compile(r"[請頁記發網來飛盧筆備閱後內獲點續]")
_NON_ASCII_CJK_RE = re.compile(r"[\u3400-\u9fff]")

_K_OTHER = 0
_K_ALNUM = 1
_K_CYR = 2
_K_PUNCT = 3
_K_DOT_CAND = 4
_K_SPACE = 5

_SEG_OTHER = 0
_SEG_DOM = 1
_SEG_SPACE = 2


def _build_url_fold_view(line: str) -> tuple[str, list[tuple[int, int]]]:
    """Build an O(N) folded view of `line` for deformed URL / ad detection with exact orig spans.

    Fast-gated: clean Chinese lines with no ASCII/fullwidth/math-alnum/Cyrillic/invisible hints
    return immediately without folding work.
    """
    if not line:
        return "", []
    if not _URL_FOLD_HINT_RE.search(line):
        return line, [(i, i + 1) for i in range(len(line))]

    chars: list[str] = []
    kinds: list[int] = []
    spans: list[tuple[int, int]] = []
    has_cyr = False
    has_dot_cand = False
    has_space = False

    # Pass 1: single-char normalization + invisible omission with span expansion
    for i, ch in enumerate(line):
        if ch in _INVISIBLE_DROP_CHARS:
            if spans:
                st, _ = spans[-1]
                spans[-1] = (st, i + 1)
            continue
        if ch == "\u200d":
            if kinds and kinds[-1] in (_K_ALNUM, _K_CYR, _K_PUNCT, _K_DOT_CAND):
                st, _ = spans[-1]
                spans[-1] = (st, i + 1)
                continue
            chars.append(ch)
            kinds.append(_K_OTHER)
            spans.append((i, i + 1))
            continue

        code = ord(ch)
        if 0x30 <= code <= 0x39 or 0x61 <= code <= 0x7A:
            chars.append(ch)
            kinds.append(_K_ALNUM)
            spans.append((i, i + 1))
        elif 0x41 <= code <= 0x5A:
            chars.append(chr(code + 32))
            kinds.append(_K_ALNUM)
            spans.append((i, i + 1))
        elif 0xFF10 <= code <= 0xFF19:
            chars.append(chr(code - 0xFEE0))
            kinds.append(_K_ALNUM)
            spans.append((i, i + 1))
        elif 0xFF21 <= code <= 0xFF3A:
            chars.append(chr(code - 0xFEE0 + 32))
            kinds.append(_K_ALNUM)
            spans.append((i, i + 1))
        elif 0xFF41 <= code <= 0xFF5A:
            chars.append(chr(code - 0xFEE0))
            kinds.append(_K_ALNUM)
            spans.append((i, i + 1))
        elif ch in _MATH_ALNUM_MAP:
            chars.append(_MATH_ALNUM_MAP[ch])
            kinds.append(_K_ALNUM)
            spans.append((i, i + 1))
        elif ch in _CYR_CONFUSABLES:
            chars.append(ch)
            kinds.append(_K_CYR)
            spans.append((i, i + 1))
            has_cyr = True
        elif ch in _URL_PUNCT_SET:
            chars.append(ch)
            kinds.append(_K_PUNCT)
            spans.append((i, i + 1))
        elif ch in _FULLWIDTH_URL_PUNCT:
            chars.append(_FULLWIDTH_URL_PUNCT[ch])
            kinds.append(_K_PUNCT)
            spans.append((i, i + 1))
        elif ch == "．" or ch == "。":
            chars.append(ch)
            kinds.append(_K_DOT_CAND)
            spans.append((i, i + 1))
            has_dot_cand = True
        elif ch == " " or ch == "\t" or ch == "\u3000":
            chars.append(" ")
            kinds.append(_K_SPACE)
            spans.append((i, i + 1))
            has_space = True
        else:
            chars.append(ch)
            kinds.append(_K_OTHER)
            spans.append((i, i + 1))

    n = len(chars)
    if n == 0:
        return "", []

    # Pass 2: Fold Cyrillic confusables ONLY inside ASCII/domain-hinted spans
    if has_cyr:
        # 2a. Contiguous domain-like runs (alnum/cyr bridged by ./-/_/:/ or domain-flanked dot-cand)
        idx = 0
        while idx < n:
            if kinds[idx] in (_K_ALNUM, _K_CYR):
                run_start = idx
                has_alnum = False
                run_cyr_indices: list[int] = []
                while idx < n:
                    k = kinds[idx]
                    if k == _K_ALNUM:
                        has_alnum = True
                        idx += 1
                    elif k == _K_CYR:
                        run_cyr_indices.append(idx)
                        idx += 1
                    elif k == _K_PUNCT and chars[idx] in ".-_:/":
                        idx += 1
                    elif (
                        k == _K_DOT_CAND
                        and idx > run_start
                        and idx + 1 < n
                        and kinds[idx - 1] in (_K_ALNUM, _K_CYR)
                        and kinds[idx + 1] in (_K_ALNUM, _K_CYR)
                    ):
                        idx += 1
                    else:
                        break
                if has_alnum and run_cyr_indices:
                    for ci in run_cyr_indices:
                        chars[ci] = _CYR_CONFUSABLES[chars[ci]]
                        kinds[ci] = _K_ALNUM
            else:
                idx += 1

        # 2b. Single-char spaced runs mixing ASCII domain tokens and isolated Cyrillic confusables (e.g. `s u i m е n g . l а`)
        if has_space:
            idx = 0
            while idx < n:
                is_single = (
                    (kinds[idx] in (_K_ALNUM, _K_CYR) or (kinds[idx] == _K_PUNCT and chars[idx] in ".:/-"))
                    and (idx == 0 or kinds[idx - 1] not in (_K_ALNUM, _K_CYR))
                    and (idx + 1 == n or kinds[idx + 1] not in (_K_ALNUM, _K_CYR))
                )
                if not is_single:
                    idx += 1
                    continue
                alnum_cnt = 1 if kinds[idx] == _K_ALNUM else 0
                cyr_indices: list[int] = [idx] if kinds[idx] == _K_CYR else []
                j = idx
                while (
                    j + 2 < n
                    and kinds[j + 1] == _K_SPACE
                    and (
                        kinds[j + 2] in (_K_ALNUM, _K_CYR)
                        or (kinds[j + 2] == _K_PUNCT and chars[j + 2] in ".:/-")
                        or kinds[j + 2] == _K_DOT_CAND
                    )
                    and (j + 3 == n or kinds[j + 3] not in (_K_ALNUM, _K_CYR))
                ):
                    j += 2
                    if kinds[j] == _K_ALNUM:
                        alnum_cnt += 1
                    elif kinds[j] == _K_CYR:
                        cyr_indices.append(j)
                if alnum_cnt >= 2 and cyr_indices:
                    for ci in cyr_indices:
                        chars[ci] = _CYR_CONFUSABLES[chars[ci]]
                        kinds[ci] = _K_ALNUM
                idx = j + 1

    # Pass 3: Convert `．` and `。` -> `.` ONLY when strictly flanked by domain-label alnums
    if has_dot_cand:
        for k in range(n):
            if kinds[k] != _K_DOT_CAND:
                continue
            if k > 0 and k + 1 < n and kinds[k - 1] == _K_ALNUM and kinds[k + 1] == _K_ALNUM:
                chars[k] = "."
                kinds[k] = _K_PUNCT
            elif (
                has_space
                and k >= 2
                and k + 2 < n
                and kinds[k - 1] == _K_SPACE
                and kinds[k + 1] == _K_SPACE
                and kinds[k - 2] == _K_ALNUM
                and kinds[k + 2] == _K_ALNUM
                and (k == 2 or kinds[k - 3] != _K_ALNUM)
                and (k + 3 == n or kinds[k + 3] != _K_ALNUM)
            ):
                chars[k] = "."
                kinds[k] = _K_PUNCT

    if not has_space:
        return "".join(chars), spans

    # Pass 4: O(N) single-pass collapse of spaced-out domains/schemes
    # Partition into segments: SEG_SPACE, SEG_DOM (alnum or domain punct .:/-), SEG_OTHER
    segs: list[tuple[int, int, int]] = []  # (seg_type, start, end)
    i = 0
    while i < n:
        k = kinds[i]
        if k == _K_SPACE:
            st = i
            while i < n and kinds[i] == _K_SPACE:
                i += 1
            segs.append((_SEG_SPACE, st, i))
            continue

        # Check if char is domain-segment eligible
        def _is_dom_char(pos: int) -> bool:
            kp = kinds[pos]
            if kp == _K_ALNUM:
                return True
            if kp == _K_PUNCT:
                cp = chars[pos]
                if cp in ".-/":
                    return True
                if cp == ":":
                    # Only treat `:` as domain punct if part of a scheme (preceded by alnum or space+p/s, followed by / or space+/)
                    prev_ok = (
                        (pos > 0 and kinds[pos - 1] == _K_ALNUM)
                        or (pos >= 2 and kinds[pos - 1] == _K_SPACE and chars[pos - 2] in ("p", "s"))
                    )
                    next_ok = (
                        (pos + 1 < n and chars[pos + 1] == "/")
                        or (pos + 2 < n and kinds[pos + 1] == _K_SPACE and chars[pos + 2] == "/")
                    )
                    return prev_ok and next_ok
            return False

        if _is_dom_char(i):
            st = i
            while i < n and _is_dom_char(i):
                i += 1
            segs.append((_SEG_DOM, st, i))
        else:
            st = i
            while i < n and kinds[i] != _K_SPACE and not _is_dom_char(i):
                i += 1
            segs.append((_SEG_OTHER, st, i))

    m = len(segs)
    drop_space_seg: list[bool] = [False] * m
    in_single_chain: list[bool] = [False] * m

    # Rule 1: Any alternating chain of >= 3 single-char SEG_DOM separated by single SEG_SPACE
    s_idx = 0
    while s_idx < m:
        st_type, st_a, st_b = segs[s_idx]
        if st_type == _SEG_DOM and st_b - st_a == 1:
            chain_end = s_idx
            dom_cnt = 1
            while (
                chain_end + 2 < m
                and segs[chain_end + 1][0] == _SEG_SPACE
                and segs[chain_end + 1][2] - segs[chain_end + 1][1] == 1
                and segs[chain_end + 2][0] == _SEG_DOM
                and segs[chain_end + 2][2] - segs[chain_end + 2][1] == 1
            ):
                chain_end += 2
                dom_cnt += 1
            if dom_cnt >= 3:
                for t in range(s_idx, chain_end + 1, 2):
                    in_single_chain[t] = True
                for t in range(s_idx + 1, chain_end, 2):
                    drop_space_seg[t] = True
            s_idx = chain_end + 1
        else:
            s_idx += 1

    # Rule 2: Single space immediately adjacent to `.` or `http(s)? : / /` between two SEG_DOM segments
    for t in range(1, m - 1):
        if drop_space_seg[t]:
            continue
        if segs[t][0] != _SEG_SPACE or segs[t][2] - segs[t][1] != 1:
            continue
        if segs[t - 1][0] != _SEG_DOM or segs[t + 1][0] != _SEG_DOM:
            continue
        l_st, l_en = segs[t - 1][1], segs[t - 1][2]
        r_st, r_en = segs[t + 1][1], segs[t + 1][2]
        l_last = chars[l_en - 1]
        r_first = chars[r_st]

        # Space right before `.` (e.g. `www .yeudusk`, `www . 101kks`)
        if r_first == "." and kinds[l_en - 1] == _K_ALNUM:
            drop_space_seg[t] = True
            continue
        # Space right after `.` (e.g. `www . yeudusk`, `101kks. c o m`, `www. yeudusk`)
        if l_last == "." and kinds[r_st] == _K_ALNUM:
            l_had_dropped_before = t >= 2 and drop_space_seg[t - 2]
            l_str = "".join(chars[l_st:l_en])
            r_str = "".join(chars[r_st:r_en])
            if (
                l_had_dropped_before
                or in_single_chain[t + 1]
                or l_str in ("www.", "m.", "wap.")
                or r_str in _SCRAPER_TLD_SET
            ):
                drop_space_seg[t] = True
                continue
        # Scheme punctuation spaces: `https : //`, `https: / /`, `https:// www`
        if r_first == ":" and (l_en - l_st >= 4 and "".join(chars[l_en - 4 : l_en]) in ("http", "ttps")):
            drop_space_seg[t] = True
            continue
        if l_last == ":" and r_first == "/":
            drop_space_seg[t] = True
            continue
        if l_last == "/" and (
            r_first == "/"
            or (l_en - l_st >= 2 and chars[l_en - 2] in (":", "/"))
            or (
                t >= 3
                and drop_space_seg[t - 2]
                and segs[t - 3][0] == _SEG_DOM
                and chars[segs[t - 3][2] - 1] in (":", "/")
            )
        ):
            drop_space_seg[t] = True
            continue

    out_chars: list[str] = []
    out_spans: list[tuple[int, int]] = []
    for t, (_, seg_st, seg_en) in enumerate(segs):
        if drop_space_seg[t]:
            continue
        out_chars.extend(chars[seg_st:seg_en])
        out_spans.extend(spans[seg_st:seg_en])
    return "".join(out_chars), out_spans


_ENCLOSING_BRACKET_PAIRS: dict[str, str] = {
    "（": "）",
    "(": ")",
    "【": "】",
    "[": "]",
    "〔": "〕",
}
_BRACKET_INNER_PROMO_PREFIX_RE = re.compile(
    r"^(?:(?:(?:搜书吧|笔趣阁|顶点小说|飘天文学|尚香书院|全本小说网)\s*)?"
    r"(?:(?:首发|最新|记住|本站|手机版?|永久|官方|阅读|备用){0,2}(?:网址|域名|地址|发布页|来源)\s*[:：]?"
    r"|笔趣阁|搜书吧|顶点小说|飘天文学))?\s*$"
)
_BRACKET_INNER_PROMO_SUFFIX_RE = re.compile(
    rf"^(?:[，,。\s]*{_CLOSED_AD_TAIL})*[！!。…\.\s]*$"
)


def _strip_matching_outer_brackets(text: str) -> str:
    s = text.strip()
    if len(s) >= 2 and s[0] in _ENCLOSING_BRACKET_PAIRS:
        open_b = s[0]
        close_b = _ENCLOSING_BRACKET_PAIRS[open_b]
        if s[-1] == close_b:
            depth = 0
            for idx, ch in enumerate(s):
                if ch == open_b:
                    depth += 1
                elif ch == close_b:
                    depth -= 1
                    if depth == 0 and idx != len(s) - 1:
                        return s
            if depth == 0:
                return s[1:-1].strip()
    return s


def _expand_enclosing_ad_brackets(orig_line: str, st: int, en: int) -> tuple[int, int]:
    """Expand `(st, en)` to include one immediately-enclosing bracket pair if it holds only the ad."""
    n = len(orig_line)
    # Walk left past whitespace / invisible chars (bounded)
    l = st
    while l > 0 and l > st - 8 and (orig_line[l - 1].isspace() or orig_line[l - 1] in _ALL_INVISIBLE_CHARS):
        l -= 1
    r = en
    while r < n and r < en + 8 and (orig_line[r].isspace() or orig_line[r] in _ALL_INVISIBLE_CHARS):
        r += 1
    if l > 0 and r < n and orig_line[l - 1] in _ENCLOSING_BRACKET_PAIRS:
        if orig_line[r] == _ENCLOSING_BRACKET_PAIRS[orig_line[l - 1]]:
            return l - 1, r + 1

    # Also check brackets wrapping a short promo label + matched URL (bounded O(1) window)
    left_limit = max(0, st - 24)
    open_pos = -1
    for pos in range(st - 1, left_limit - 1, -1):
        ch = orig_line[pos]
        if ch in _ENCLOSING_BRACKET_PAIRS.values():
            break
        if ch in _ENCLOSING_BRACKET_PAIRS:
            open_pos = pos
            break
    if open_pos < 0:
        return st, en
    close_b = _ENCLOSING_BRACKET_PAIRS[orig_line[open_pos]]
    right_limit = min(n, en + 20)
    close_pos = -1
    for pos in range(en, right_limit):
        ch = orig_line[pos]
        if ch == close_b:
            close_pos = pos
            break
        if ch in _ENCLOSING_BRACKET_PAIRS:
            break
    if close_pos < 0:
        return st, en
    prefix = orig_line[open_pos + 1 : st].strip()
    suffix = orig_line[en : close_pos].strip()
    if _BRACKET_INNER_PROMO_PREFIX_RE.match(prefix) and _BRACKET_INNER_PROMO_SUFFIX_RE.match(suffix):
        return open_pos, close_pos + 1
    return st, en


def _non_lingdian_enclosing_url_spans(line: str) -> list[tuple[int, int]]:
    if "//" not in line:
        return []
    spans: list[tuple[int, int]] = []
    for um in _ENCLOSING_URL_RE.finditer(line):
        raw_u = um.group().rstrip(".,;!?'\")]}")
        parse_u = f"http:{raw_u}" if raw_u.startswith("//") else raw_u
        try:
            parts = urlsplit(parse_u)
            host = (parts.hostname or "").lower()
            netloc = parts.netloc or ""
            has_userinfo = "@" in netloc
            has_port = parts.port is not None or (":" in netloc and not netloc.endswith("]"))
        except ValueError:
            spans.append((um.start(), um.end()))
            continue
        if has_userinfo or has_port or not _IS_LINGDIAN_HOST_RE.fullmatch(host):
            spans.append((um.start(), um.end()))
    return spans


def _non_scraper_enclosing_url_spans(folded_line: str) -> list[tuple[int, int]]:
    if "//" not in folded_line:
        return []
    spans: list[tuple[int, int]] = []
    for um in _ENCLOSING_URL_RE.finditer(folded_line):
        raw_u = um.group().rstrip(".,;!?'\")]}")
        parse_u = f"http:{raw_u}" if raw_u.startswith("//") else raw_u
        try:
            parts = urlsplit(parse_u)
            host = (parts.hostname or "").lower()
            netloc = parts.netloc or ""
            has_userinfo = "@" in netloc
            has_port = parts.port is not None or (":" in netloc and not netloc.endswith("]"))
        except ValueError:
            spans.append((um.start(), um.end()))
            continue
        if has_userinfo or has_port or not _IS_SCRAPER_HOST_RE.fullmatch(host):
            spans.append((um.start(), um.end()))
    return spans


def _matches_folded_full_line_ad(folded_s: str) -> bool:
    if not folded_s:
        return False
    unwrapped = _strip_matching_outer_brackets(folded_s)
    has_img_close = "[/img]" in folded_s
    for p_idx, pat in enumerate(FULL_LINE_AD_PATTERNS):
        if p_idx == 0 and not has_img_close:
            continue
        if pat.match(folded_s) or (unwrapped != folded_s and pat.match(unwrapped)):
            return True
    if _FOLDED_FULL_LINE_SCRAPER_URL_RE.fullmatch(unwrapped):
        return True
    if _FOLDED_STANDALONE_SCRAPER_ALIAS_RE.fullmatch(unwrapped):
        return True
    if "zongheng.com" in unwrapped and _ZONGHENG_FULL_LINE_RE.fullmatch(unwrapped):
        return True
    if "<a" in unwrapped and "href" in unwrapped and _HTML_SITE_A_FULL_LINE_RE.fullmatch(unwrapped):
        return True
    if "堂" in unwrapped and _XIAOSHUOTXT_WATERMARK_RE.fullmatch(unwrapped):
        return True
    if "更多" in unwrapped and _MORE_NOVEL_GROUP_AD_RE.fullmatch(unwrapped):
        return True
    if ("pan58" in unwrapped or "repanso" in unwrapped) and _PAN_PROMO_AD_RE.fullmatch(unwrapped):
        return True
    if _FOLDED_FULL_LINE_PROMO_RE.fullmatch(unwrapped):
        return True
    if _INTERSTITIAL_HANDTYPE_RE.fullmatch(unwrapped) or _INTERSTITIAL_NEXTPAGE_RE.fullmatch(unwrapped):
        return True
    if unwrapped != folded_s and (
        _INTERSTITIAL_HANDTYPE_RE.fullmatch(folded_s) or _INTERSTITIAL_NEXTPAGE_RE.fullmatch(folded_s)
    ):
        return True
    return False


def _is_full_line_ad(orig_line: str, s_check: str) -> bool:
    """Return True if a standalone non-heading, non-dialogue line is a pure ad/interstitial banner."""
    if not s_check:
        return False
    if not _FULL_LINE_AD_FAST_HINT_RE.search(orig_line) and (
        s_check == orig_line or not _FULL_LINE_AD_FAST_HINT_RE.search(s_check)
    ):
        return False
    s_norm = s_check.strip("\"'“”‘’「」 ")
    if not s_norm:
        return False
    has_img_close = "[/img]" in s_norm.lower()
    for p_idx, pat in enumerate(FULL_LINE_AD_PATTERNS):
        if p_idx == 0 and not has_img_close:
            continue
        if pat.match(s_norm):
            return True
    orig_s = orig_line.strip().strip("\"'“”‘’「」 ")
    if len(orig_s) <= 512 and (_URL_FOLD_HINT_RE.search(orig_s) or _INTERSTITIAL_HINT_RE.search(orig_s)):
        folded, _ = _build_url_fold_view(orig_s)
        if _matches_folded_full_line_ad(folded.strip()):
            return True
    if s_norm != orig_s:
        if len(s_norm) <= 512 and (_URL_FOLD_HINT_RE.search(s_norm) or _INTERSTITIAL_HINT_RE.search(s_norm)):
            folded_s, _ = _build_url_fold_view(s_norm)
            if _matches_folded_full_line_ad(folded_s.strip()):
                return True
    elif len(orig_s) <= 512 and _TRAD_AD_HINT_RE.search(orig_s):
        sh_s = build_shadow(orig_s).text.strip()
        if sh_s != orig_s:
            folded_sh, _ = _build_url_fold_view(sh_s)
            if _matches_folded_full_line_ad(folded_sh.strip()):
                return True
    return False


def is_full_line_ad_line(orig_line: str, shadow_s: str | None = None) -> bool:
    """Authoritative full-line ad check shared by soup, explicit-ad, and protection layers."""
    orig_s = orig_line.strip()
    s = shadow_s if shadow_s is not None else orig_s
    if not s or find_paired_dialogue_spans(orig_line):
        return False
    if is_chapter_heading(orig_s) or is_chapter_heading(s):
        return False
    if "第" in orig_s and shadow_s is None and is_chapter_heading(build_shadow(orig_s).text.strip()):
        return False
    return _is_full_line_ad(orig_line, s.strip("\"'“”‘’「」 "))


def _overlaps_sorted_spans(st: int, en: int, spans: list[tuple[int, int]]) -> bool:
    """Return True if `[st, en)` overlaps any interval in sorted, non-overlapping `spans` (O(log N))."""
    if not spans:
        return False
    idx = bisect_left(spans, (en, -1))
    return idx > 0 and spans[idx - 1][1] > st


def _collect_folded_inline_ad_spans(
    src_text: str,
    orig_line: str,
    *,
    is_heading: bool,
    dialogue_spans: list[tuple[int, int]],
    to_orig: ShadowLine | None = None,
) -> list[tuple[int, int]]:
    """Collect inline ad spans from the URL-folded view of `src_text`, projected back to `orig_line`."""
    has_url_hint = bool(_URL_FOLD_HINT_RE.search(src_text))
    has_inter_hint = bool(_INTERSTITIAL_HINT_RE.search(src_text))
    if not has_url_hint and not has_inter_hint:
        return []

    folded, f_spans = _build_url_fold_view(src_text)
    if not folded or not f_spans:
        return []

    def _project(f_st: int, f_en: int) -> tuple[int, int]:
        src_st = f_spans[f_st][0]
        src_en = f_spans[f_en - 1][1]
        if to_orig is not None:
            return to_orig.to_orig_span(src_st, src_en)
        return src_st, src_en

    has_brackets = any(b in orig_line for b in _ENCLOSING_BRACKET_PAIRS)
    out: list[tuple[int, int]] = []
    if has_url_hint:
        blocked_scraper = _non_scraper_enclosing_url_spans(folded)
        for m in _FOLDED_SCRAPER_DOMAIN_RE.finditer(folded):
            f_st, f_en = m.start(), m.end()
            if f_en - f_st < 4:
                continue
            if _overlaps_sorted_spans(f_st, f_en, blocked_scraper):
                continue
            o_st, o_en = _project(f_st, f_en)
            if o_en - o_st < 4:
                continue
            if _overlaps_sorted_spans(o_st, o_en, dialogue_spans):
                continue
            out.append(_expand_enclosing_ad_brackets(orig_line, o_st, o_en) if has_brackets else (o_st, o_en))

        if "zongheng.com" in folded and not is_heading:
            for m in _ZONGHENG_INLINE_RE.finditer(folded):
                f_st, f_en = m.start(), m.end()
                if f_en - f_st < 4:
                    continue
                o_st, o_en = _project(f_st, f_en)
                if o_en - o_st < 4 or _overlaps_sorted_spans(o_st, o_en, dialogue_spans):
                    continue
                out.append(_expand_enclosing_ad_brackets(orig_line, o_st, o_en) if has_brackets else (o_st, o_en))

        if "<a" in folded and "href" in folded:
            for m in _HTML_SITE_A_INLINE_RE.finditer(folded):
                f_st, f_en = m.start(), m.end()
                if f_en - f_st < 4:
                    continue
                o_st, o_en = _project(f_st, f_en)
                if o_en - o_st < 4 or _overlaps_sorted_spans(o_st, o_en, dialogue_spans):
                    continue
                out.append((o_st, o_en))

        if "堂" in folded and not is_heading:
            for m in _XIAOSHUOTXT_WATERMARK_RE.finditer(folded):
                f_st, f_en = m.start(), m.end()
                if f_en - f_st < 4:
                    continue
                o_st, o_en = _project(f_st, f_en)
                if o_en - o_st < 4 or _overlaps_sorted_spans(o_st, o_en, dialogue_spans):
                    continue
                out.append(_expand_enclosing_ad_brackets(orig_line, o_st, o_en) if has_brackets else (o_st, o_en))

        if "更多" in folded and not is_heading:
            for m in _MORE_NOVEL_GROUP_AD_RE.finditer(folded):
                f_st, f_en = m.start(), m.end()
                if f_en - f_st < 4:
                    continue
                o_st, o_en = _project(f_st, f_en)
                if o_en - o_st < 4 or _overlaps_sorted_spans(o_st, o_en, dialogue_spans):
                    continue
                out.append(_expand_enclosing_ad_brackets(orig_line, o_st, o_en) if has_brackets else (o_st, o_en))

        if ("pan58" in folded or "repanso" in folded) and not is_heading:
            for m in _PAN_PROMO_AD_RE.finditer(folded):
                f_st, f_en = m.start(), m.end()
                if f_en - f_st < 4 or _overlaps_sorted_spans(f_st, f_en, blocked_scraper):
                    continue
                o_st, o_en = _project(f_st, f_en)
                if o_en - o_st < 4 or _overlaps_sorted_spans(o_st, o_en, dialogue_spans):
                    continue
                out.append(_expand_enclosing_ad_brackets(orig_line, o_st, o_en) if has_brackets else (o_st, o_en))

    for p_idx, pat in enumerate(_FOLDED_PROMO_BANNER_PATTERNS):
        if p_idx != 1 and not has_url_hint:
            continue
        if p_idx == 1 and is_heading:
            continue
        for m in pat.finditer(folded):
            f_st, f_en = m.start(), m.end()
            if f_en - f_st < 4:
                continue
            o_st, o_en = _project(f_st, f_en)
            if o_en - o_st < 4:
                continue
            if _overlaps_sorted_spans(o_st, o_en, dialogue_spans):
                continue
            out.append(_expand_enclosing_ad_brackets(orig_line, o_st, o_en) if has_brackets else (o_st, o_en))

    if not is_heading and (has_inter_hint or _INTERSTITIAL_HINT_RE.search(folded)):
        for pat in (_INTERSTITIAL_HANDTYPE_RE, _INTERSTITIAL_NEXTPAGE_RE):
            for m in pat.finditer(folded):
                f_st, f_en = m.start(), m.end()
                if f_en - f_st < 4:
                    continue
                o_st, o_en = _project(f_st, f_en)
                if o_en - o_st < 4:
                    continue
                if _overlaps_sorted_spans(o_st, o_en, dialogue_spans):
                    continue
                out.append(_expand_enclosing_ad_brackets(orig_line, o_st, o_en) if has_brackets else (o_st, o_en))
    return out


def find_inline_ad_spans(line: str) -> list[tuple[int, int]]:
    """Find non-overlapping inline ad spans with RFC-3986 enclosing-URL host isolation."""
    if not line or not _INLINE_AD_FAST_HINT_RE.search(line):
        return []

    low_line = line.lower()
    has_img_close = "[/img]" in low_line
    has_shoufa = "首发" in line or "首發" in line
    has_lingdian = "lingdian" in low_line
    blocked_url_spans = _non_lingdian_enclosing_url_spans(line)
    sh = None if line.isascii() else build_shadow(line)
    sh_diff = sh is not None and sh.text != line
    sh_low = sh.text.lower() if sh_diff and sh is not None else ""
    sh_blocked_url_spans = _non_lingdian_enclosing_url_spans(sh.text) if sh_diff and sh is not None else []
    sh_has_img_close = ("[/img]" in sh_low) if sh_diff else False
    sh_has_shoufa = ("首发" in sh.text) if sh_diff and sh is not None else False
    sh_has_lingdian = ("lingdian" in sh_low) if sh_diff else False
    dialogue_spans = find_paired_dialogue_spans(line)

    cand_spans: list[tuple[int, int]] = []
    for p_idx, pat in enumerate(INLINE_AD_PATTERNS):
        is_unprefixed_lingdian = p_idx in _UNPREFIXED_LINGDIAN_INDICES
        if is_unprefixed_lingdian and not has_lingdian and not sh_has_lingdian:
            continue
        if p_idx == 6 and not has_img_close and not sh_has_img_close:
            continue
        if p_idx == 11 and not has_shoufa and not sh_has_shoufa:
            continue
        if (
            not (is_unprefixed_lingdian and not has_lingdian)
            and not (p_idx == 6 and not has_img_close)
            and not (p_idx == 11 and not has_shoufa)
        ):
            for m in pat.finditer(line):
                st_c, en_c = m.start(), m.end()
                if en_c - st_c < 4:
                    continue
                if is_unprefixed_lingdian and _overlaps_sorted_spans(st_c, en_c, blocked_url_spans):
                    continue
                if _overlaps_sorted_spans(st_c, en_c, dialogue_spans):
                    continue
                cand_spans.append((st_c, en_c))
        if sh_diff and sh is not None:
            if (
                (is_unprefixed_lingdian and not sh_has_lingdian)
                or (p_idx == 6 and not sh_has_img_close)
                or (p_idx == 11 and not sh_has_shoufa)
            ):
                continue
            for m in pat.finditer(sh.text):
                st_s, en_s = m.start(), m.end()
                if en_s - st_s < 4:
                    continue
                if is_unprefixed_lingdian and _overlaps_sorted_spans(st_s, en_s, sh_blocked_url_spans):
                    continue
                o_st, o_en = sh.to_orig_span(st_s, en_s)
                if o_en - o_st < 4:
                    continue
                if _overlaps_sorted_spans(o_st, o_en, dialogue_spans):
                    continue
                cand_spans.append((o_st, o_en))

    # Folded-view detection for deformed scraper URLs, promo banners, and interstitial boilerplate
    s_strip = line.strip()
    is_heading = is_chapter_heading(s_strip) or (
        sh_diff and sh is not None and is_chapter_heading(sh.text.strip())
    )
    cand_spans.extend(
        _collect_folded_inline_ad_spans(
            line,
            line,
            is_heading=is_heading,
            dialogue_spans=dialogue_spans,
            to_orig=None,
        )
    )
    if sh_diff and sh is not None and _NON_ASCII_CJK_RE.search(line):
        cand_spans.extend(
            _collect_folded_inline_ad_spans(
                sh.text,
                line,
                is_heading=is_heading,
                dialogue_spans=dialogue_spans,
                to_orig=sh,
            )
        )

    chosen: list[tuple[int, int]] = []
    last_end = -1
    for st_c, en_c in sorted(cand_spans, key=lambda x: (x[0], -x[1])):
        if st_c < last_end:
            continue
        chosen.append((st_c, en_c))
        last_end = en_c
    return chosen


@lru_cache(maxsize=8192)
def char_digit_info(shadow_ch: str) -> tuple[str | None, bool]:
    """Return (digit_char_or_none, is_strict) for a simplified shadow CJK char."""
    if shadow_ch in CHAR_DIGIT_OVERRIDE:
        return CHAR_DIGIT_OVERRIDE[shadow_ch], True
    if shadow_ch in DIRECT_CJK_DIGIT:
        return DIRECT_CJK_DIGIT[shadow_ch], True
    if shadow_ch in RADICAL_CJK_DIGIT:
        return RADICAL_CJK_DIGIT[shadow_ch], True
    if not ("\u4e00" <= shadow_ch <= "\u9fff" or "\u3400" <= shadow_ch <= "\u4dbf"):
        return None, False
    py_list = pinyin(shadow_ch, style=Style.NORMAL, heteronym=False, errors="ignore")
    if not py_list or not py_list[0]:
        return None, False
    py = py_list[0][0].lower()
    if py in PY_STRICT_DIGIT:
        return PY_STRICT_DIGIT[py], True
    if py in PY_BROAD_DIGIT:
        return PY_BROAD_DIGIT[py], False
    return None, False


def _roman_to_digits(token: str) -> str:
    table = {
        "I": "1", "II": "2", "III": "3", "IV": "4", "V": "5",
        "VI": "6", "VII": "7", "VIII": "8", "IX": "9", "X": "10",
    }
    return table.get(token, "")


_HARD_PROTECT_ANCHOR_RE = re.compile(
    r"[群裙羣峮裠\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\U0001d400-\U0001d7ff]|"
    r"月漪|君羊|扣扣|企鹅|微信|威信|加群|进群|外群|"
    r"(?<![A-Za-z])(?:vx|wx|qq|qun|wechat)(?![A-Za-z])",
    re.I,
)
_LITRPG_LEVEL_RE = re.compile(
    r"(?<![A-Za-z])(?:lv\.?\s*\d{1,4}|level\s*\d{1,4})(?!\d)"
    r"(?:\s*[（(]\s*\d{1,6}\s*/\s*\d{1,6}\s*[）)])?(?![A-Za-z])",
    re.I,
)
_LITRPG_STAT_BAR_RE = re.compile(
    r"(?<![A-Za-z])"
    r"(?P<key>(?:(?i:HP|MP|SP|AP|EP|XP|EXP|ATK|DEF|STR|AGI|INT|VIT|DEX|LUK|CON|CHA|WIS))|(?-i:SAN)|(?i:SAN值))"
    r"(?:(?:\s*[:：=]\s*|\s+)\d{1,6}(?:\.\d+)?(?:\s*/\s*\d{1,6}(?:\.\d+)?)?|\d{1,6}(?:\.\d+)?\s*/\s*\d{1,6}(?:\.\d+)?)"
    r"(?!\d)",
)
_LITRPG_PANEL_HEADER_RE = re.compile(
    r"^[\[\【《<][^\]\】》>\r\n]{1,24}(?:面板|属性|状态|系统|信息|技能|背包|任务|境界|天赋|装备)[\]\】》>]$"
)
_LITRPG_CJK_STAT_RE = re.compile(
    r"(?:经验值?|生命值?|血量|法力值?|蓝量|魔力值?|灵力值?|体力值?|耐力|精力|精神力?|"
    r"力量|敏捷|体质|智力|智慧|魅力|幸运|悟性|根骨|气血|真气|内力|防御力?|攻击力?|速度|暴击|"
    r"战力|战斗力|等级|境界|修为|熟练度|好感度|进度|积分|金币|银币|铜币|技能点|属性点)"
    r"\s*[:：]\s*(?:\d{1,6}(?:\.\d+)?(?:\s*[+\-/]\s*\d{1,6}(?:\.\d+)?)?(?!\d)|[A-Za-z]{1,4}\d{1,4}(?!\d))"
)
_LITRPG_SINGLE_STAT_ITEM = (
    r"[体法力敏智精耐防攻血蓝运魅][ \t\u3000]{0,4}[:：][ \t\u3000]{0,4}"
    r"\d{1,6}(?:\.\d+)?(?:[ \t\u3000]{0,4}[+\-/][ \t\u3000]{0,4}\d{1,6}(?:\.\d+)?)?(?!\d)"
)
_LITRPG_SINGLE_CJK_STAT_LINE_RE = re.compile(
    rf"^[\[\【（(]{{0,2}}[ \t\u3000]{{0,4}}"
    rf"{_LITRPG_SINGLE_STAT_ITEM}"
    rf"(?:[ \t\u3000,，、/|;；]{{1,6}}{_LITRPG_SINGLE_STAT_ITEM}){{0,12}}"
    rf"[ \t\u3000]{{0,4}}[\]\】）)]{{0,2}}$"
)
_NUMBERED_CHAPTER_TITLE_RE = re.compile(
    r"^(?P<num>\d{1,4})[、.．][ \t\u3000]*(?P<title>[\u4e00-\u9fffA-Za-z0-9]{1,20}(?:[（(][^）)\r\n]{1,12}[）)])?)[！!？?]?$"
)
_ISO_DATE_RE = re.compile(
    r"(?<!\d)(?<!\d[-/.])(?:1\d{3}|20\d{2}|21\d{2})([-/.])(?:0?[1-9]|1[0-2])\1(?:0?[1-9]|[12]\d|3[01])"
    r"(?!\1\d)(?:\s*[T ]?(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?!:\d))?(?!\d)"
)
_CJK_DATE_RE = re.compile(
    r"(?<!\d)(?:19|20)\d{2}年(?:0?[1-9]|1[0-2])月(?:0?[1-9]|[12]\d|3[01])[日号](?!\d)"
)
_CLOCK_TIME_RE = re.compile(r"(?<!\d)(?<!\d:)(?:[01]?\d|2[0-3]):[0-5]\d:[0-5]\d(?!:\d)(?!\d)")
_EQUATION_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-zπθΩαβγμ][A-Za-z0-9_]*(?:\s*[\^+\-*/]\s*[A-Za-z0-9_.()]+)*)"
    r"\s*(=|≈|≠|≤|≥)\s*"
    r"([A-Za-z0-9_.\-+*/^()]+(?:\s*[+\-*/^]\s*[A-Za-z0-9_.()]+)*)(?![A-Za-z0-9_])"
)
_ALNUM_CODE_LINE_RE = re.compile(
    r"^(?:(?P<cjk_pre>[\u4e00-\u9fff]{1,6})[:：\s]+)?"
    r"(?:"
    r"(?:ID|UID|NO\.?|SN|CODE|REF|KEY|NUM)\s*[:：.#\-]?\s*[A-Za-z0-9][A-Za-z0-9\-_]{2,20}"
    r"|(?P<dash_pre>[A-Za-z]{1,8})-[A-Za-z0-9]{3,16}"
    r"|(?P<alnum_pre>[A-Za-z]{2,12})\d{3,10}"
    r")[。！!]?$",
    re.I,
)
_ALNUM_CODE_SPAN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"(?:ID|UID|NO\.?|SN|CODE|REF|KEY|NUM)\s*[:：.#\-]?\s*[A-Za-z0-9][A-Za-z0-9\-_]{2,20}"
    r"|(?P<dash_pre>[A-Za-z]{1,8})-[A-Za-z0-9]{3,16}"
    r"|(?P<alnum_pre>[A-Za-z]{2,12})\d{3,10}"
    r")(?![A-Za-z0-9])",
    re.I,
)
_BLOCKED_CODE_PREFIXES = {
    "q", "qq", "qun", "v", "vx", "wx", "vxin", "weixin", "wechat", "tg",
    "kk", "kou", "qqqun", "waiqun", "qunhao", "yueyi",
}
_BLOCKED_CJK_CODE_PREFIX_RE = re.compile(r"扣扣|企鹅|微信|威信|外群|群号|加群|进群|[群裙羣扣鹅微威]")
_PURE_PINYIN_DIGIT_WORD_RE = re.compile(
    r"^(?:ling|liang|lin|jiu|san|shan|shi|liu|yao|er|yi|si|wu|qi|ba|bai|qian|wan|qun)+$",
    re.I,
)
_RESIDUAL_GROUP_HINT_CHARS = set("外扣鹅聊撩群裙羣")
_RESIDUAL_CJK_NUM_CHARS = set(DIRECT_CJK_DIGIT.keys())


def _is_blocked_code_prefix(prefix: str | None) -> bool:
    if not prefix:
        return False
    low = prefix.lower()
    return (
        low in _BLOCKED_CODE_PREFIXES
        or low.endswith("qun")
        or bool(_PURE_PINYIN_DIGIT_WORD_RE.fullmatch(low))
    )


_NON_EQUATION_ATTR_LHS = frozenset({
    "href", "src", "url", "target", "rel", "class", "style", "width", "height", "border", "align",
})


def _is_url_query_equation_context(text: str, start: int, end: int) -> bool:
    """Return True if `[start, end)` sits inside a URL query (`?k=v`, `&k=v`, `url？k=v`) or scheme (`=http://`)."""
    if text.startswith("://", end):
        return True
    if start > 0:
        prev = text[start - 1]
        if prev in ("?", "&"):
            return True
        if prev == "？" and start >= 2:
            p2 = text[start - 2]
            if p2.isascii() and (p2.isalnum() or p2 in "/._-"):
                return True
    return False


def _is_valid_equation_match(em: re.Match[str]) -> bool:
    lhs = em.group(1).strip()
    rhs = em.group(3).strip()
    lhs_low = lhs.lower()
    rhs_low = rhs.lower()
    if lhs_low in _NON_EQUATION_ATTR_LHS or rhs_low in ("http", "https", "ftp"):
        return False
    if _is_url_query_equation_context(em.string, em.start(), em.end()):
        return False
    if lhs_low in _BLOCKED_CODE_PREFIXES or lhs_low.endswith("qun") or _PURE_PINYIN_DIGIT_WORD_RE.fullmatch(lhs_low):
        return False
    lhs_tokens = re.findall(r"[A-Za-z]+", lhs)
    if lhs_tokens and (
        all(t.lower() in _BLOCKED_CODE_PREFIXES or t.lower().endswith("qun") for t in lhs_tokens)
        or all(_PURE_PINYIN_DIGIT_WORD_RE.fullmatch(t) for t in lhs_tokens)
    ):
        return False
    rhs_compact = re.sub(r"[-._/\s]+", "", rhs)
    if rhs_compact.isdigit() and len(rhs_compact) >= 6:
        return False
    if rhs_compact.isalpha() and _PURE_PINYIN_DIGIT_WORD_RE.fullmatch(rhs_compact):
        return False
    rhs_alpha = re.sub(r"[-._/\s0-9]+", "", rhs)
    rhs_digits = sum(1 for c in rhs if c.isdigit())
    if rhs_alpha and _PURE_PINYIN_DIGIT_WORD_RE.fullmatch(rhs_alpha) and rhs_digits >= 4:
        return False
    return True


def _residual_has_soup_digits(residual: str) -> bool:
    """Return True if text remaining outside matched structured spans still carries soup/group signals."""
    if not residual.strip():
        return False
    if _SOUP_CTA_OR_RADIO_RE.search(residual) or _LONG_CJK_NUM_RUN_RE.search(residual):
        return True
    if re.search(r"\d{5,}", residual):
        return True
    res_digits = sum(1 for c in residual if c.isdigit())
    if res_digits >= 6:
        return True
    fin_rare = sum(1 for c in residual if c in _FINANCIAL_RARE_CJK)
    if fin_rare >= 3:
        return True
    cjk_nums = sum(1 for c in residual if c in _RESIDUAL_CJK_NUM_CHARS)
    if cjk_nums >= 4:
        return True
    if res_digits + cjk_nums >= 6:
        return True
    if any(ch in _RESIDUAL_GROUP_HINT_CHARS for ch in residual) and (cjk_nums + res_digits) >= 3:
        return True
    res_cjk = [ch for ch in residual if "\u4e00" <= ch <= "\u9fff"]
    if len(res_cjk) >= 4:
        strict_h = sum(1 for ch in res_cjk if char_digit_info(ch)[1])
        any_h = sum(1 for ch in res_cjk if char_digit_info(ch)[0] is not None)
        non_h = len(res_cjk) - any_h
        if strict_h >= 4 and (non_h <= 1 or strict_h * 2 >= len(res_cjk)):
            if non_h == 0 or (
                sum(len(w) for w in jieba.cut("".join(res_cjk)) if len(w) >= 2) / len(res_cjk) < 0.70
            ):
                return True
        if res_digits + strict_h >= 6 and (non_h <= 1 or strict_h >= 4):
            return True
    py_words = [
        w
        for w in re.findall(r"[A-Za-z]+", residual)
        if w.lower() not in KEEP_ENGLISH_WORDS and _PURE_PINYIN_DIGIT_WORD_RE.fullmatch(w)
    ]
    if any(len(w) >= 4 for w in py_words) or len(py_words) >= 2 or (py_words and (res_digits + cjk_nums) >= 3):
        return True
    return False


def is_numbered_chapter_title_line(orig_line: str, s: str | None = None) -> bool:
    """Return True for short numbered chapter titles like `005、出气` while rejecting digit/group soup & inline ads."""
    chk = s if s is not None else orig_line.strip()
    if not chk or len(chk) > 40:
        return False
    m = _NUMBERED_CHAPTER_TITLE_RE.match(chk)
    if not m:
        return False
    head_num = m.group("num")
    title = m.group("title")
    title_cjk = [ch for ch in title if "\u4e00" <= ch <= "\u9fff"]
    if not title_cjk:
        return False
    if _HARD_PROTECT_ANCHOR_RE.search(orig_line) or _HARD_PROTECT_ANCHOR_RE.search(chk):
        return False
    if _SOUP_CTA_OR_RADIO_RE.search(orig_line) or _SOUP_CTA_OR_RADIO_RE.search(chk):
        return False
    if any(ch in CIRCLED_MAP or ch in _NON_FINANCIAL_RARE_SOUP for ch in orig_line):
        return False
    if re.search(r"\d{4,}(?!年)", title):
        return False
    title_digits = sum(1 for ch in title if ch.isdigit())
    title_cjk_nums = sum(1 for ch in title if ch in _RESIDUAL_CJK_NUM_CHARS)
    if len(head_num) + title_digits + title_cjk_nums >= 7 and not re.search(r"(?:19|20)\d{2}年", title):
        return False
    if _residual_has_soup_digits(title):
        return False
    if len(title_cjk) >= 4 and sum(1 for ch in title_cjk if char_digit_info(ch)[0] is not None) >= 4:
        return False
    if _INLINE_AD_FAST_HINT_RE.search(orig_line) and find_inline_ad_spans(orig_line):
        return False
    return True


def numbered_chapter_title_without_ads(orig_line: str) -> list[tuple[int, int]]:
    """Return non-ad protection spans if `orig_line` (after stripping any inline ads) is a numbered chapter title."""
    s = orig_line.strip()
    if not s or len(s) > 64:
        return []
    ad_spans = find_inline_ad_spans(orig_line) if _INLINE_AD_FAST_HINT_RE.search(orig_line) else []
    if not ad_spans:
        return [(0, len(orig_line))] if is_numbered_chapter_title_line(orig_line, s) else []
    keep_parts: list[str] = []
    keep_spans: list[tuple[int, int]] = []
    cursor = 0
    for st, en in ad_spans:
        if cursor < st:
            seg = orig_line[cursor:st]
            keep_parts.append(seg)
            if seg.strip():
                keep_spans.append((cursor, st))
        cursor = en
    if cursor < len(orig_line):
        seg = orig_line[cursor:]
        keep_parts.append(seg)
        if seg.strip():
            keep_spans.append((cursor, len(orig_line)))
    rem = "".join(keep_parts).strip()
    if rem and is_numbered_chapter_title_line(rem, rem):
        return keep_spans
    return []


def _is_hard_protected_structured_line(orig_line: str, s: str) -> bool:
    """Protect legitimate LitRPG panels, timestamps/dates, equations, numbered headings, and alphanumeric IDs."""
    if _HARD_PROTECT_ANCHOR_RE.search(orig_line) or _HARD_PROTECT_ANCHOR_RE.search(s):
        return False
    if _SOUP_CTA_OR_RADIO_RE.search(orig_line) or _SOUP_CTA_OR_RADIO_RE.search(s):
        return False
    if any(ch in CIRCLED_MAP or ch in _NON_FINANCIAL_RARE_SOUP for ch in orig_line):
        return False
    if is_numbered_chapter_title_line(orig_line, s):
        return True

    matched_spans: list[tuple[int, int]] = []

    if _LITRPG_PANEL_HEADER_RE.match(s):
        if not _residual_has_soup_digits(s[1:-1]):
            return True
        return False

    if _LITRPG_SINGLE_CJK_STAT_LINE_RE.match(s):
        return True

    for m in _LITRPG_LEVEL_RE.finditer(s):
        matched_spans.append((m.start(), m.end()))

    stat_matches = list(_LITRPG_STAT_BAR_RE.finditer(s))
    if stat_matches:
        distinct_keys = {m.group("key").upper() for m in stat_matches}
        has_ratio_or_san_val = any("/" in m.group(0) or "值" in m.group("key") for m in stat_matches)
        if has_ratio_or_san_val or len(distinct_keys) >= 2:
            for m in stat_matches:
                matched_spans.append((m.start(), m.end()))

    for m in _LITRPG_CJK_STAT_RE.finditer(s):
        matched_spans.append((m.start(), m.end()))

    for m in _ISO_DATE_RE.finditer(s):
        matched_spans.append((m.start(), m.end()))

    for m in _CJK_DATE_RE.finditer(s):
        matched_spans.append((m.start(), m.end()))

    for m in _CLOCK_TIME_RE.finditer(s):
        matched_spans.append((m.start(), m.end()))

    for em in _EQUATION_RE.finditer(s):
        if _is_valid_equation_match(em):
            matched_spans.append((em.start(), em.end()))

    cm = _ALNUM_CODE_LINE_RE.match(s)
    if cm:
        cjk_pre = cm.group("cjk_pre")
        prefix = cm.group("dash_pre") or cm.group("alnum_pre")
        if (not cjk_pre or not _BLOCKED_CJK_CODE_PREFIX_RE.search(cjk_pre)) and not _is_blocked_code_prefix(prefix):
            matched_spans.append((cm.start(), cm.end()))
    elif matched_spans:
        # Also strip valid inline alphanumeric codes (e.g. `silk12345` alongside equations/timestamps) before residual check
        for sm in _ALNUM_CODE_SPAN_RE.finditer(s):
            prefix = sm.group("dash_pre") or sm.group("alnum_pre")
            if not _is_blocked_code_prefix(prefix):
                matched_spans.append((sm.start(), sm.end()))

    if not matched_spans:
        return False

    # Mask matched structured spans and reject protection if residual still contains group-number soup
    keep_chars = list(s)
    for st, en in matched_spans:
        for k in range(st, en):
            keep_chars[k] = " "
    residual = "".join(keep_chars)
    if _residual_has_soup_digits(residual):
        return False
    return True


@dataclass(frozen=True)
class SoupAnalysis:
    line_num: int
    shadow_text: str
    decoded_digits: str
    score: float
    signals: tuple[str, ...]
    other_cjk: int
    strict_digits: int
    is_hard_protected: bool
    is_high_conf: bool
    is_borderline: bool


def analyze_soup_line(line_num: int, orig_line: str, shadow: ShadowLine | None = None) -> SoupAnalysis:
    """Score whether a standalone line is an encoded group-number soup line."""
    sh = shadow or build_shadow(orig_line)
    s = sh.text.strip()
    if not s:
        return SoupAnalysis(line_num, s, "", 0.0, (), 0, 0, True, False, False)

    if (
        is_chapter_heading(orig_line.strip())
        or is_chapter_heading(s)
        or is_numbered_chapter_title_line(orig_line, s)
        or (len(s) <= 64 and bool(numbered_chapter_title_without_ads(orig_line)))
    ):
        return SoupAnalysis(line_num, s, "", 0.0, (), 0, 0, True, False, False)
    if CHAPTER_SPLIT_MARKER_RE.match(s):
        return SoupAnalysis(line_num, s, "", 0.0, (), 0, 0, True, False, False)
    # Protect legitimate scene dividers (*, ***, *****, ---, -----, ===, =====)
    if re.fullmatch(r"[\*\s·~—…]+", s) or re.fullmatch(r"(?:[-=]\s*){3,}", s):
        return SoupAnalysis(line_num, s, "", 0.0, (), 0, 0, True, False, False)

    # Protect normal long prose, paired dialogue quotes, ellipsis/dash prose, multi-percentage/list lines
    if find_paired_dialogue_spans(orig_line):
        return SoupAnalysis(line_num, s, "", 0.0, (), 99, 0, True, False, False)

    # Known pure banner/ad lines get immediate high-conf score BEFORE length/dash prose guards
    if is_full_line_ad_line(orig_line, s):
        return SoupAnalysis(line_num, s, "", 1.0, ("ad_banner",), 0, 0, False, True, False)

    # Mixed [img] + remainder: strip [img] tags and score the remaining text normally
    if "[/img]" in s.lower() and _INLINE_IMG_TAG_RE.search(s):
        rem_orig = _INLINE_IMG_TAG_RE.sub("", orig_line).strip()
        if rem_orig != orig_line.strip():
            if not rem_orig:
                return SoupAnalysis(line_num, s, "", 1.0, ("ad_banner",), 0, 0, False, True, False)
            return analyze_soup_line(line_num, rem_orig)
        rem_s = _INLINE_IMG_TAG_RE.sub("", s).strip()
        if rem_s != s:
            if not rem_s:
                return SoupAnalysis(line_num, s, "", 1.0, ("ad_banner",), 0, 0, False, True, False)
            return analyze_soup_line(line_num, rem_s)

    if len(s) > 78:
        return SoupAnalysis(line_num, s, "", 0.0, (), 99, 0, True, False, False)

    # Positive protection for LitRPG panels, ISO timestamps/dates, math equations, and benign alphanumeric IDs
    if _is_hard_protected_structured_line(orig_line, s):
        return SoupAnalysis(line_num, s, "", 0.0, (), 99, 0, True, False, False)
    if "……" in orig_line or "——" in orig_line:
        return SoupAnalysis(line_num, s, "", 0.0, (), 99, 0, True, False, False)
    if len(re.findall(r"\d+(?:\.\d+)?%", s)) >= 2:
        return SoupAnalysis(line_num, s, "", 0.0, (), 99, 0, True, False, False)
    if MID_INDENT_PROSE_RE.search(orig_line):
        return SoupAnalysis(line_num, s, "", 0.0, (), 99, 0, True, False, False)
    if (s.count("、") >= 2 or ("、" in s and "…" in s)) and not any(
        ch in RARE_SOUP_SIGNALS or ch in CIRCLED_MAP or ch in HARD_NOISE_SYM_CHARS for ch in orig_line
    ):
        return SoupAnalysis(line_num, s, "", 0.0, (), 99, 0, True, False, False)

    # Tokenize left to right on shadow text
    digits: list[str] = []
    signals: set[str] = set()
    strict_digits = 0
    broad_digits = 0
    cjk_digit_cnt = 0
    group_kw_cnt = 0
    other_cjk_chars: list[str] = []
    cur_other_cjk_run = 0
    max_other_cjk_run = 0
    noise_cnt = 0
    rare_cnt = 0
    non_fin_rare_cnt = 0
    sent_punct_cnt = 0

    i = 0
    n = len(s)
    orig_stripped = orig_line.strip()
    while i < n:
        ch = s[i]
        orig_ch = orig_stripped[i] if i < len(orig_stripped) else ch
        if orig_ch in RARE_SOUP_SIGNALS or ch in RARE_SOUP_SIGNALS:
            rare_cnt += 1
            signals.add("rare_cjk")
            if orig_ch in _NON_FINANCIAL_RARE_SOUP or ch in _NON_FINANCIAL_RARE_SOUP:
                non_fin_rare_cnt += 1
        if ch.isspace():
            cur_other_cjk_run = 0
            i += 1
            continue
        if ch in CIRCLED_MAP:
            cur_other_cjk_run = 0
            digits.append(CIRCLED_MAP[ch])
            strict_digits += 1
            signals.add("circled")
            i += 1
            continue
        if "0" <= ch <= "9":
            cur_other_cjk_run = 0
            digits.append(ch)
            strict_digits += 1
            signals.add("ascii_digit")
            i += 1
            continue
        # Roman numerals (only if bounded away from normal lowercase letters)
        rm = ROMAN_TOKEN_RE.match(s, i)
        if rm:
            rval = _roman_to_digits(rm.group())
            if rval:
                cur_other_cjk_run = 0
                digits.append(rval)
                strict_digits += 1
                signals.add("roman")
                i = rm.end()
                continue
        # English words vs pinyin digit sequences
        if ch.isascii() and ch.isalpha():
            cur_other_cjk_run = 0
            wm = re.match(r"[A-Za-z]+", s[i:])
            assert wm is not None
            word = wm.group()
            if word.lower() in KEEP_ENGLISH_WORDS:
                i += len(word)
                continue
            # Try greedy pinyin digit segmentation (commit only when the entire token decodes cleanly)
            pos = 0
            word_digits: list[str] = []
            while pos < len(word):
                pm = LATIN_PINYIN_RE.match(word, pos)
                if pm:
                    d = PY_STRICT_DIGIT.get(pm.group().lower())
                    if d is not None:
                        word_digits.append(d)
                        pos = pm.end()
                        continue
                break
            if word_digits and pos == len(word):
                digits.extend(word_digits)
                strict_digits += len(word_digits)
                signals.add("latin_pinyin")
                i += len(word)
                continue
            # Single stray Latin letter in noisy short line ('O' often stands for 0)
            if len(word) == 1:
                if word in ("O", "o"):
                    digits.append("0")
                signals.add("stray_latin")
                i += 1
                continue
            i += len(word)
            continue

        if ch in SENTENCE_END_PUNCTS:
            cur_other_cjk_run = 0
            sent_punct_cnt += 1
            i += 1
            continue
        if ch in NOISE_PUNCTS or ch in ",;":
            cur_other_cjk_run = 0
            noise_cnt += 1
            if ch in HARD_NOISE_SYM_CHARS:
                signals.add("hard_sym")
            i += 1
            continue

        # Handle split-character 君...羊 = 群
        if ch == "君" and i + 1 < n and s[i + 1] == "羊":
            cur_other_cjk_run = 0
            group_kw_cnt += 1
            signals.add("group_kw")
            i += 2
            continue
        if ch in GROUP_KEYWORDS:
            cur_other_cjk_run = 0
            group_kw_cnt += 1
            signals.add("group_kw")
            i += 1
            continue

        d, is_strict = char_digit_info(ch)
        if d is not None:
            cur_other_cjk_run = 0
            digits.append(d)
            cjk_digit_cnt += 1
            if is_strict:
                strict_digits += 1
                signals.add("cjk_homophone")
            else:
                broad_digits += 1
                signals.add("cjk_broad")
            i += 1
            continue

        if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf":
            other_cjk_chars.append(ch)
            cur_other_cjk_run += 1
            if cur_other_cjk_run > max_other_cjk_run:
                max_other_cjk_run = cur_other_cjk_run
            i += 1
            continue

        cur_other_cjk_run = 0
        i += 1

    decoded = "".join(digits)
    total_cjk = strict_digits + broad_digits + group_kw_cnt + len(other_cjk_chars)
    other_cjk = len(other_cjk_chars)

    # Short pure-symbol/rare-char junk check (never clear percentages, dialogue quotes, kaomoji, short ASCII like 1!, or speaker:emote)
    is_pct = bool(re.fullmatch(r"\d+(?:\.\d+)?%", s))
    is_quoted = s.startswith(("“", "\"", "「"))
    is_kaomoji = bool(re.search(r"[\^>_T=][-_][\^<_T=]", s))
    has_standalone_sym = any(c in "^`{}[]|\\<>$#@&〃⊙" for c in s)
    if (
        (len(s) <= 3 and has_standalone_sym and other_cjk == 0 and sent_punct_cnt == 0 and not is_pct and not is_quoted and not is_kaomoji)
        or (
            len(s) <= 8
            and other_cjk <= 1
            and sent_punct_cnt == 0
            and not is_pct
            and not is_quoted
            and not is_kaomoji
            and (rare_cnt >= 1 or group_kw_cnt >= 1 or "circled" in signals)
            and ("hard_sym" in signals or rare_cnt >= 1)
        )
        or (s in {"群", "裙", "羣", "峮", "裠"})
    ):
        return SoupAnalysis(line_num, s, decoded, 0.95, tuple(sorted(signals)), other_cjk, strict_digits, False, True, False)

    # Standalone number/watermark soup scoring
    digit_len = len(decoded)
    if digit_len < 4 and rare_cnt == 0 and group_kw_cnt == 0:
        return SoupAnalysis(line_num, s, decoded, 0.0, tuple(sorted(signals)), other_cjk, strict_digits, False, False, False)

    # Only run jieba segmentation on lines that actually have enough digit/soup signals to be candidates
    cjk_only = "".join(re.findall(r"[\u4e00-\u9fff]+", s))
    if len(cjk_only) >= 4 and other_cjk <= 8:
        multi_word_chars = sum(len(w) for w in jieba.cut(cjk_only) if len(w) >= 2)
        lexicon_ratio = multi_word_chars / len(cjk_only)
    else:
        lexicon_ratio = 0.0

    score = 0.0
    if 6 <= digit_len <= 13:
        score += 0.35
    elif 4 <= digit_len <= 16:
        score += 0.20

    if strict_digits >= 5:
        score += 0.20
    elif strict_digits >= 3:
        score += 0.12

    score += min(0.24, 0.06 * len(signals))
    if rare_cnt >= 1:
        score += min(0.20, 0.08 * rare_cnt)
    if group_kw_cnt >= 1:
        score += 0.12
    if noise_cnt >= 2:
        score += min(0.15, 0.04 * noise_cnt)
    if sent_punct_cnt == 0:
        score += 0.08
    elif len(signals) >= 3 or "circled" in signals or rare_cnt >= 1:
        # Stray sentence punctuation injected into watermark soup (e.g. 斯氿棋！ / 淋私？)
        score -= 0.05 * sent_punct_cnt
    else:
        score -= 0.25 * sent_punct_cnt

    if other_cjk == 0 and (strict_digits + broad_digits + group_kw_cnt) >= 4:
        score += 0.12
    else:
        score -= 0.14 * other_cjk

    # Heavy penalty when line parses as fluent multi-char Chinese prose without strong signals
    if lexicon_ratio >= 0.70 and rare_cnt == 0 and "circled" not in signals and "hard_sym" not in signals:
        score -= 0.45

    score = max(0.0, min(1.0, round(score, 4)))

    # Protect paragraph-indented lines containing genuine non-digit prose + sentence punctuation
    if orig_line.startswith("\u3000\u3000") and other_cjk >= 1 and sent_punct_cnt >= 1:
        return SoupAnalysis(
            line_num=line_num,
            shadow_text=s,
            decoded_digits=decoded,
            score=score,
            signals=tuple(sorted(signals)),
            other_cjk=other_cjk,
            strict_digits=strict_digits,
            is_hard_protected=True,
            is_high_conf=False,
            is_borderline=False,
        )

    # Protect unindented short prose sentences carrying ordinary numbers + short (<6) inline financial numerals
    # only when the line lacks standalone >=6-digit encoding (raw or CJK/financial), group/CTA/radio cues,
    # circled numerals, hard symbols, Latin/pinyin soup, or non-financial rare soup glyphs;
    # hand them to inline_rules instead of clearing the whole line.
    fin_rare_cnt = rare_cnt - non_fin_rare_cnt
    if (
        max_other_cjk_run >= 2
        and sent_punct_cnt >= 1
        and s[-1] in SENTENCE_END_PUNCTS
        and group_kw_cnt == 0
        and non_fin_rare_cnt == 0
        and fin_rare_cnt < 6
        and cjk_digit_cnt < 6
        and not (signals & {"circled", "hard_sym", "latin_pinyin", "stray_latin", "ad_banner"})
        and not _HARD_PROTECT_ANCHOR_RE.search(orig_line)
        and not _SOUP_CTA_OR_RADIO_RE.search(orig_line)
        and not _SOUP_CTA_OR_RADIO_RE.search(s)
        and not _LONG_CJK_NUM_RUN_RE.search(orig_line)
        and not _LONG_CJK_NUM_RUN_RE.search(s)
        and not re.search(r"\d{6,}", s)
    ):
        return SoupAnalysis(
            line_num=line_num,
            shadow_text=s,
            decoded_digits=decoded,
            score=score,
            signals=tuple(sorted(signals)),
            other_cjk=other_cjk,
            strict_digits=strict_digits,
            is_hard_protected=True,
            is_high_conf=False,
            is_borderline=False,
        )

    # Hard guard: never auto-clear a line with too much non-digit prose or high lexicon coherence w/o mixed signals
    is_high_conf = (
        score >= 0.65
        and other_cjk <= 2
        and len(signals) >= 2
        and (digit_len >= 6 or rare_cnt >= 2 or "ad_banner" in signals or (rare_cnt >= 1 and digit_len >= 4))
    )
    is_borderline = (not is_high_conf) and (
        score >= 0.35 or (digit_len >= 6 and other_cjk <= 3 and len(signals) >= 2)
    )
    return SoupAnalysis(
        line_num=line_num,
        shadow_text=s,
        decoded_digits=decoded,
        score=score,
        signals=tuple(sorted(signals)),
        other_cjk=other_cjk,
        strict_digits=strict_digits,
        is_hard_protected=False,
        is_high_conf=is_high_conf,
        is_borderline=is_borderline,
    )


def _edit_dist_le1(a: str, b: str) -> bool:
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(x != y for x, y in zip(a, b)) <= 1
    if la < lb:
        a, b = b, a
    # la == lb + 1
    i = j = diffs = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            i += 1
    return True


def _matches_cluster(decoded: str, clusters: list[str]) -> str | None:
    if len(decoded) < 5 or not clusters:
        return None
    for center in clusters:
        if center in decoded or decoded in center:
            if min(len(decoded), len(center)) >= 6:
                return center
        if len(decoded) == len(center) and _edit_dist_le1(decoded, center):
            return center
        # Sliding substring window of len(center) inside decoded
        if len(decoded) > len(center):
            w = len(center)
            for k in range(len(decoded) - w + 1):
                if _edit_dist_le1(decoded[k : k + w], center):
                    return center
    return None


_TG_RULE_RE = re.compile(r"^━{6,}$")
_TG_SIGNAL_URL_RE = re.compile(r"t\.me/[a-z0-9_]{5,}", re.I)
_TG_SIGNAL_DISC_RE = re.compile(r"免责声明|版权.{0,8}删除|仅供.{0,12}(?:交流|试读|学习)|24小时内(?:删除|自觉删除)")
_TG_SIGNAL_CHAN_RE = re.compile(
    r"交流群|搜书机器人|搜索机器人|防失联|菠萝包|刺猬猫|电报群|电报频道|telegram|资源群|整理分享|小说频道|推书频道|群号[:：\s]*\d",
    re.I,
)
_TG_LINE_KW_RE = re.compile(
    r"t\.me/|https?://|免责声明|版权.{0,8}删除|24小时|仅供.{0,12}(?:交流|试读|学习)|交流群|搜书|菠萝包|刺猬猫|轻小说(?:资源|整理)|整理分享|防失联|telegram|电报(?:群|频道)|书友群|资源群|小说频道|推书频道|群号|公众号|@",
    re.I,
)


_LEADING_DECOR_RE = re.compile(r"^[\s\W_]+", re.UNICODE)


def _line_has_chapter_heading(raw: str) -> bool:
    s = raw.strip()
    if not s:
        return False
    sh_s = build_shadow(s).text.strip()
    stripped_decor = _LEADING_DECOR_RE.sub("", s)
    sh_stripped = _LEADING_DECOR_RE.sub("", sh_s)
    for cand in (s, sh_s, stripped_decor, sh_stripped):
        if cand and (is_chapter_heading(cand) or chapter_heading_prefix_end(cand, allow_long_dirty=True) > 0):
            return True
    return False


def is_telegram_promo_block(inner_lines: list[str]) -> bool:
    """Return True only if lines between divider bars structurally form a Telegram promo/disclaimer banner."""
    cleaned = [ln.strip() for ln in inner_lines if ln.strip() and not _TG_RULE_RE.match(ln.strip())]
    if not cleaned:
        return False
    if any(_line_has_chapter_heading(s) for s in cleaned):
        return False
    block_txt = "\n".join(cleaned)
    if find_paired_dialogue_spans(block_txt):
        return False
    sig_count = sum(
        bool(rx.search(block_txt))
        for rx in (_TG_SIGNAL_URL_RE, _TG_SIGNAL_DISC_RE, _TG_SIGNAL_CHAN_RE)
    )
    if sig_count < 2:
        return False
    for s in cleaned:
        if _TG_LINE_KW_RE.search(s):
            continue
        if len(s) <= 36 and not s.endswith(("。", "！", "？", "”", "」")):
            continue
        return False
    return True


def _detect_telegram_promo_block_lines(lines: list[str]) -> set[int]:
    """Detect Telegram channel disclaimer blocks bounded by `━━━━━━` matching structural promo criteria."""
    rule_indices = [idx for idx, ln in enumerate(lines) if _TG_RULE_RE.match(ln.strip())]
    to_clear: set[int] = set()
    i = 0
    while i < len(rule_indices) - 1:
        start_idx = rule_indices[i]
        end_idx = rule_indices[i + 1]
        if 2 <= end_idx - start_idx <= 24:
            if is_telegram_promo_block(lines[start_idx + 1 : end_idx]):
                for pos in range(start_idx, end_idx + 1):
                    if lines[pos].strip() and not _line_has_chapter_heading(lines[pos]):
                        to_clear.add(pos + 1)  # 1-based line num
                i += 2
                continue
        i += 1
    return to_clear


def detect_soup_and_ads(lines: list[str]) -> tuple[list[EditOp], list[dict], list[str], set[int]]:
    """Run two-pass group-soup + banner detection across a book.

    Returns:
      edits: approved EditOps (`clear_line` and inline `del` for known banner strings)
      review_rows: borderline soup rows that did not meet auto-clear threshold
      clusters: discovered recurring group-number cluster centers for this book
      soup_line_nums: 1-based line numbers classified as group soup (for book-level enrichment)
    """
    tg_clear_lines = _detect_telegram_promo_block_lines(lines)
    analyses: list[SoupAnalysis] = []
    inline_ad_edits: list[EditOp] = []
    soup_line_nums: set[int] = set()

    for idx, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        if idx in tg_clear_lines:
            continue
        sh = build_shadow(line)
        an = analyze_soup_line(idx, line, shadow=sh)
        analyses.append(an)

        # Check explicit inline ad substrings on non-clear-line candidates (safe even on prose because URL/domain is required)
        if not an.is_high_conf:
            for st_c, en_c in find_inline_ad_spans(line):
                inline_ad_edits.append(
                    EditOp(
                        line=idx,
                        start=st_c,
                        end=en_c,
                        op="del",
                        before=line[st_c:en_c],
                        after="",
                        tier="ad",
                        reason="inline_site_ad_pattern",
                        source="rule:group_soup",
                        status="approved",
                    )
                )

    # Stage 2: Extract recurring group-number clusters from high-confidence soup lines
    seed_counts: Counter[str] = Counter()
    for an in analyses:
        if an.is_high_conf and 6 <= len(an.decoded_digits) <= 12:
            seed_counts[an.decoded_digits] += 1

    # Extract 6-11 char n-grams from high-confidence decoded strings to cluster noisy variants & 6-digit seeds
    ngram_counts: Counter[str] = Counter()
    for an in analyses:
        d = an.decoded_digits
        if an.is_high_conf and len(d) >= 6:
            if 6 <= len(d) <= 11:
                ngram_counts[d] += 1
            for length in (8, 9, 10):
                if len(d) > length:
                    for k in range(len(d) - length + 1):
                        ngram_counts[d[k : k + length]] += 1

    clusters: list[str] = [
        num
        for num, cnt in ngram_counts.most_common(30)
        if (cnt >= 3 and 6 <= len(num) <= 11) or (cnt >= 2 and 8 <= len(num) <= 11)
    ]
    # Deduplicate overlapping substrings keeping highest count
    filtered_clusters: list[str] = []
    for c in clusters:
        if not any(c in existing or existing in c for existing in filtered_clusters):
            filtered_clusters.append(c)

    edits: list[EditOp] = [
        EditOp(
            line=ln,
            start=0,
            end=len(lines[ln - 1]),
            op="clear_line",
            before=lines[ln - 1],
            after="",
            tier="ad",
            reason="telegram_promo_banner",
            source="rule:group_soup",
            status="approved",
        )
        for ln in sorted(tg_clear_lines)
    ]
    review_rows: list[dict] = []
    cleared_lines: set[int] = set(tg_clear_lines)

    for an in analyses:
        if an.is_hard_protected:
            continue
        orig_line = lines[an.line_num - 1]
        if an.is_high_conf:
            cleared_lines.add(an.line_num)
            if "ad_banner" not in an.signals:
                soup_line_nums.add(an.line_num)
            edits.append(
                EditOp(
                    line=an.line_num,
                    start=0,
                    end=len(orig_line),
                    op="clear_line",
                    before=orig_line,
                    after="",
                    tier="soup" if "ad_banner" not in an.signals else "ad",
                    reason="group_soup_high_conf:" + "+".join(an.signals),
                    source="rule:group_soup",
                    status="approved",
                    confidence=an.score,
                )
            )
            continue

        matched_cluster = _matches_cluster(an.decoded_digits, filtered_clusters)
        exact_bare_cluster = bool(
            matched_cluster
            and an.other_cjk == 0
            and (
                (matched_cluster == an.decoded_digits and len(an.decoded_digits) >= 6)
                or (len(an.decoded_digits) >= 8 and matched_cluster in an.decoded_digits)
            )
        )
        if matched_cluster and (
            exact_bare_cluster
            or (an.other_cjk <= 3 and len(an.signals) >= 2 and an.score >= 0.25)
        ):
            cleared_lines.add(an.line_num)
            soup_line_nums.add(an.line_num)
            edits.append(
                EditOp(
                    line=an.line_num,
                    start=0,
                    end=len(orig_line),
                    op="clear_line",
                    before=orig_line,
                    after="",
                    tier="soup",
                    reason=f"group_soup_cluster_match:{matched_cluster}",
                    source="rule:group_soup_cluster",
                    status="approved",
                    confidence=max(an.score, 0.85),
                )
            )
            continue

        if an.is_borderline:
            soup_line_nums.add(an.line_num)
            review_rows.append(
                {
                    "line": an.line_num,
                    "reason": "borderline_soup_line",
                    "score": an.score,
                    "decoded": an.decoded_digits,
                    "signals": list(an.signals),
                    "original": orig_line,
                }
            )

    # Keep only non-overlapping inline ad edits on lines that weren't cleared (O(N log N))
    last_end_by_line: dict[int, int] = {}
    for e in sorted(inline_ad_edits, key=lambda x: (x.line, x.start, -x.end)):
        if e.line in cleared_lines:
            continue
        if e.start < last_end_by_line.get(e.line, -1):
            continue
        last_end_by_line[e.line] = e.end
        edits.append(e)

    return edits, review_rows, filtered_clusters, soup_line_nums


def detect_explicit_ads_only(lines: list[str]) -> list[EditOp]:
    """Conservative pass for clean-graded books: remove only explicit site ad lines/banners."""
    tg_clear_lines = _detect_telegram_promo_block_lines(lines)
    edits: list[EditOp] = []
    for idx, line in enumerate(lines, start=1):
        s = line.strip()
        if not s:
            continue
        if idx in tg_clear_lines:
            edits.append(
                EditOp(
                    line=idx,
                    start=0,
                    end=len(line),
                    op="clear_line",
                    before=line,
                    after="",
                    tier="ad",
                    reason="telegram_promo_banner",
                    source="rule:clean_ads",
                    status="approved",
                )
            )
            continue
        if is_full_line_ad_line(line):
            edits.append(
                EditOp(
                    line=idx,
                    start=0,
                    end=len(line),
                    op="clear_line",
                    before=line,
                    after="",
                    tier="ad",
                    reason="explicit_site_ad_line",
                    source="rule:clean_ads",
                    status="approved",
                )
            )
            continue
        for st_c, en_c in find_inline_ad_spans(line):
            edits.append(
                EditOp(
                    line=idx,
                    start=st_c,
                    end=en_c,
                    op="del",
                    before=line[st_c:en_c],
                    after="",
                    tier="ad",
                    reason="explicit_inline_ad",
                    source="rule:clean_ads",
                    status="approved",
                )
            )
    return edits
