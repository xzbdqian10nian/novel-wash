"""Observe-only book profiling and reader-edition verification.

The scanner shares M1's detectors (including their protection exceptions).
Evidence is advisory: neither the recommended route nor the report verdict
controls the edit pipeline.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Sequence

from . import group_soup as soup, harmony_restore as harmony, inline_rules as inline, triage
from .contracts import (
    BookProfile, ChapterHealthSummary, Evidence, FEATURE_KEYS_V1,
    ReportVerdict, WashReport, WashRoute,
)
from .encoding import DecodedFile
from .triage import TriageResult

# URL telemetry, not an edit rule. Fold width/confusables only on hinted
# lines; never turn a Chinese sentence boundary into a domain separator.
_SITE_RE = re.compile(r"yeudusk|101kks|ujxsw|suimeng|m\.lingdian", re.I)
_URL_RE = re.compile(
    r"https?://|(?<![a-z0-9.-])t\.me/|(?<![a-z0-9+-])[a-z0-9-]{2,}\.(?:com|org|net|cc|la|cn|vip|xyz|top|io|me|tv)(?![a-z0-9])",
    re.I,
)
_TECH_DOMAIN_RE = re.compile(r"(?<![a-z0-9.-])socket\.io(?![a-z0-9])", re.I)
_DOMAIN_DOT_RE = re.compile(r"(?<=[A-Za-z0-9ａ-ｚＡ-Ｚ０-９])[。．](?=[A-Za-z0-9ａ-ｚＡ-Ｚ０-９])")
_CONFUSABLES = str.maketrans("аеорсхіѕһ", "aeopcxish")
_URL_HINT_RE = re.compile(r"[a-zA-Zａ-ｚＡ-Ｚ.．аеорсхіѕһ]")
_SPACED_URL_RE = re.compile(r"(?:[a-z]\s+){2,}[a-z]|https?\s*:\s*/\s*/", re.I)
_WS_RE = re.compile(r"\s+")
_CONTROL_CHAR_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u0600-\u0605\u061c\u06dd\u070f"
    r"\u0890-\u0891\u08e2\u180e\u200b-\u200c\u200e-\u200f\u202a-\u202e"
    r"\u2060-\u2064\u2066-\u206f\ufeff\ufff9-\ufffb\U000110bd\U000110cd"
    r"\U00013430-\U0001343f\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0001]"
    rf"|(?<![{inline._EMOJI_ZWJ_NEIGHBOR}])\u200d|\u200d(?![{inline._EMOJI_ZWJ_NEIGHBOR}])"
)
_FIN_HINT_RE = re.compile('[' + ''.join(sorted(inline._STRICT_FIN_NUMERALS)) + ']')
_PROMO_RE = re.compile(r"记住网址|发布页|首发网址|最新网址|永久地址|请收藏|免费阅读|手机阅读|防走丢|下一页继续阅读|手打中")
_AD_KEYWORD_RE = re.compile(r"笔趣阁|搜书吧|顶点小说|飘天文学|尚香书院|飞卢小说网|全本小说网|(?:Telegram|电报)\s*(?:频道|群)|\[img[^\]\r\n]{0,80}\]", re.I)
_AD_HINT_RE = re.compile(r"\[img|http|www\.|t\.me|Telegram|电报|首发|笔趣阁|搜书吧|顶点|飘天|尚香|飞卢|发布页|lingdian|yeudusk|101kks|ujxsw|suimeng|\.(?:com|org|net|cc|la|cn|vip|xyz|top|io|me|tv)|ｈｔｔｐ|ｗｗｗ|记住网址|费群|全本小说网", re.I)
_AD_DETAIL_RE = re.compile(r"纯属虚构|@[a-z0-9_]{3,}|\[/img\]|请稍后刷新|本章未完|请点击|独家签约小说|看暴爽小说", re.I)
_PINYIN_RE = re.compile(r"[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜüńňǹḿĀÁǍÀĒÉĚÈĪÍǏÌŌÓǑÒŪÚǓÙǕǗǙǛÜŃŇǸḾɑɡ]")
_MATH_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]|[²³¹\u2070\u2074-\u2079]")
_EQUATION_HINT_RE = re.compile(r"[=≈≠≤≥]")
_NAME_RE = re.compile(r"[张王李赵刘陈杨黄周吴徐孙胡朱高林何郭马罗梁宋郑谢韩唐冯于董萧程曹袁邓许傅沈曾彭吕苏卢蒋蔡贾丁魏薛叶阎余潘杜戴夏钟汪田任姜范方石姚谭廖邹熊金陆郝孔白崔康毛邱秦江史顾侯邵孟龙万段雷钱汤尹黎易常武乔贺赖龚文][伍肆柒陸]|(?:伍|肆|柒)(?:大人|先生|小姐|少爷|长|号|爷|哥|姐)|[一-龥]月怡|月怡姑娘|一蹴而就")
_LATIN_RE = re.compile(r"(?<![A-Za-z0-9])(?:DNA|RNA|CPU|GPU|WiFi|USB|5G|4G|3D|2D|KTV|ATM|ICU|CEO|VIP|NPC|BOSS|MVP|PK|QQ|AI|BGM|CG|PV|MV)(?![A-Za-z0-9])|C语言|U盘|T病毒|B超|[A-Z][级型]")
_YEAR_RE = re.compile(r"(?<![〇○零一二三四五六七八九])(?:一[八九]|二[〇○零])[〇○零一二三四五六七八九]{2}(?:年|(?![〇○零一二三四五六七八九]))")
_SOUP_HINT_RE = re.compile(
    r"[\d" + ''.join(sorted(set(soup.DIRECT_CJK_DIGIT) | soup.GROUP_KEYWORDS | soup.RARE_SOUP_SIGNALS | set(soup.CHAR_DIGIT_OVERRIDE))) + r"]|" + triage.CIRCLED_RE.pattern
)
_SOUP_EXTRA_HINT_RE = re.compile(
    r"[群裙峮裠箘" + ''.join(sorted(soup._NON_FINANCIAL_RARE_SOUP)) + r"]|[\^#|`]|[a-zA-Zａ-ｚＡ-Ｚ]"
)
_BRACKET_RE = re.compile(r"\[[^\[\]\r\n]{1,20}\]")
_MOJIBAKE_RE = re.compile(r"Ã[¤¥¦§¨©ª«¬®¯°±²³´µ¶·¸¹º»¼½¾¿]")


def _url_tokens(s: str) -> set[str]:
    # A protocol supplies URL context even for a normally protected tech name.
    if '://' not in s:
        s = _TECH_DOMAIN_RE.sub('', s)
    return {m.group().casefold() for m in _URL_RE.finditer(s)}


def _fold_urls(s: str) -> tuple[bool, bool, bool, bool]:
    """URL, alias, deformation, and independent URL/alias corroboration."""
    # Preserve non-domain fullwidth periods across NFKC.
    folded = unicodedata.normalize('NFKC', _DOMAIN_DOT_RE.sub('.', s).replace('．', '。')).casefold().translate(_CONFUSABLES)
    compact = inline.YUEYI_INVISIBLE_RE.sub('', folded)
    if _SPACED_URL_RE.search(compact):
        compact = _WS_RE.sub('', compact)
    tokens = _url_tokens(folded) | _url_tokens(compact)
    aliases = bool(_SITE_RE.search(compact))
    deformed = bool(tokens - _url_tokens(s) or (aliases and not _SITE_RE.search(s)))
    corroborated = bool(tokens and aliases) or ('www.' in compact and bool(tokens))
    return bool(tokens), aliases, deformed, corroborated


def _panel(s: str) -> bool:
    if soup._LITRPG_PANEL_HEADER_RE.match(s) or '属性面板' in s:
        return True
    if not _DIGIT_RE.search(s):
        return False
    if soup._LITRPG_LEVEL_RE.search(s) or soup._LITRPG_CJK_STAT_RE.search(s):
        return True
    stats = list(soup._LITRPG_STAT_BAR_RE.finditer(s))
    return any('/' in m.group() or '值' in m['key'] for m in stats) or len({m['key'].upper() for m in stats}) >= 2


_DIGIT_RE = re.compile(r'\d')


def _scan(lines: Sequence[str], *, collect_evidence: bool = False
          ) -> tuple[dict[str, float], Counter[str], frozenset[str]]:
    """Single traversal; expensive M1 helpers are gated by cheap hints."""
    f = dict.fromkeys(FEATURE_KEYS_V1, 0.0)
    counts: Counter[str] = Counter()
    protections: set[str] = set()
    pua: set[str] = set()
    numbers: Counter[str] = Counter()
    financial_runs: Counter[str] = Counter()
    nonspace = noise = 0
    for idx, line in enumerate(lines, 1):
        f['lines_total'] += 1
        f['chars_total'] += len(line)
        s = line.strip()
        tag_list = '|' in s and bool(inline.TAG_LIST_LINE_RE.match(s))
        runs = ([(st, en) for st, en, cnt in inline._find_financial_numeral_runs(s, 0, len(s)) if cnt >= 4]
                if not tag_list and _FIN_HINT_RE.search(s) else [])
        circled = bool(triage.CIRCLED_RE.search(s))
        ad = bool(triage.AD_RE.search(s))
        f['circled_lines'] += circled
        f['ad_lines'] += ad
        f['yueyi_block_lines'] += bool(triage.YUEYI_ANCHOR_RE.search(s) or runs)
        slots = harmony.leftover_count(s) if triage.HARMONY_RE.search(s) else 0
        f['harmony_slots'] += slots
        url_pattern, site_alias, deformed, url_context = _fold_urls(s) if _URL_HINT_RE.search(s) else (False, False, False, False)
        f['url_lines'] += bool(url_pattern or site_alias)

        pua_hits = triage.PUA_RE.findall(s)
        if pua_hits:
            f['pua_count'] += len(pua_hits)
            pua.update(pua_hits)
        repl = s.count('\ufffd')
        f['repl_count'] += repl
        nonspace += len(''.join(line.split()))
        controls = {m.start() for m in _CONTROL_CHAR_RE.finditer(line)}
        invisible = {m.start() for m in inline.YUEYI_INVISIBLE_RE.finditer(line) if m.group() != '\u00ad'}
        if idx == 1 and line.startswith('\ufeff'):
            controls.discard(0)
            invisible.discard(0)
        f['control_char_count'] += len(controls)
        anchors = set()
        if inline.YUEYI_HARD_ANCHOR_RE.search(line):
            # Bound the inherited protection matcher; anchors on very long
            # lines remain advisory rather than invoking unbounded regexes.
            mask = inline._protected_cluster_mask(line, inline._heading_protect_end(line)) if len(line) <= 2000 else None
            for m in inline.YUEYI_HARD_ANCHOR_RE.finditer(line):
                anchors.update(i for i in range(m.start(), m.end()) if (mask is None or not mask[i]) and not triage.CIRCLED_RE.fullmatch(line[i]))
        hard = anchors | invisible
        noise += repl + sum(not line[i].isspace() for i in hard | controls)
        if not collect_evidence or not s:
            continue
        if tag_list:
            protections.add('tag_lists')
        if len(s) <= 78 and _panel(s):
            protections.add('litrpg_panels')
        if (_MATH_RE.search(s) or (len(s) <= 78 and '^' in s and inline._MATH_EXPONENT_SPAN_RE.search(s))
                or (len(s) <= 78 and _EQUATION_HINT_RE.search(s) and any(soup._is_valid_equation_match(m) for m in soup._EQUATION_RE.finditer(s)))):
            protections.add('math_science')
        if _PINYIN_RE.search(s):
            protections.add('pinyin_euphemism')
        if _LATIN_RE.search(s):
            protections.add('latin_modern')
        if _NAME_RE.search(s) and not runs:
            protections.add('name_numerals')
        if _YEAR_RE.search(s):
            protections.add('chinese_years')
        if harmony.ICHING_HEXAGRAM_RE.search(s):
            protections.add('hexagrams')

        if hard:
            counts['hard_anchors'] += 1
            for pat in (inline.YUEYI_BRAND_AD_RE, inline.YUEYI_DIRTY_BRAND_RE, triage.CIRCLED_RE):
                if any(not any(i in hard for i in range(m.start(), m.end())) for m in pat.finditer(line)):
                    counts['brand_or_circled'] += 1
                    break
        if not tag_list and triage.HARD_BETWEEN_CJK_RE.search(line):
            cleaned = _BRACKET_RE.sub(lambda m: ' ' * len(m.group()), line)
            glue = list(triage.HARD_BETWEEN_CJK_RE.finditer(cleaned))
            if glue:
                counts['inline_glue'] += 1
                counts['corroborated_glue'] += bool(hard and any(not any(i in hard for i in range(m.start(), m.end())) for m in glue))
        if runs:
            financial_runs.update(s[st:en] for st, en in runs)
            counts['financial_runs'] += len(runs)
        if slots:
            counts['known_slots'] += bool(set(harmony._unprotected_placeholder_spans(s)).intersection(harmony._known_pattern_slot_spans(s, [])))
        if _MOJIBAKE_RE.search(s):
            counts['mojibake'] += 1

        ad_hint = bool(_AD_HINT_RE.search(s)) if len(s) <= 2000 else False
        keyword = bool(_AD_KEYWORD_RE.search(s)) if ad_hint else False
        promo = bool(_PROMO_RE.search(s))
        explicit = False
        if ad_hint and ('[img' not in s.lower() or '[/img]' in s.lower()):
            explicit = bool(soup.find_inline_ad_spans(_WS_RE.sub(' ', s)))
            if not explicit and len(s) <= 78:
                explicit = any(p.match(s) for p in soup.FULL_LINE_AD_PATTERNS)
        if keyword or promo or site_alias or ad:
            counts['ad_keywords'] += 1
        # Require a different kind of signal on this very line.
        if (((keyword or promo) and (url_pattern or site_alias))
                or (keyword and promo)
                or (site_alias and url_pattern and explicit and '://' in s)
                or ((keyword or promo) and _AD_DETAIL_RE.search(s)
                    and (explicit or promo or '飞卢小说网提醒您' in s))):
            counts['url_or_promo_pattern'] += 1
        if deformed:
            counts['deformed_pattern'] += 1
            counts['deformed_keywords'] += bool(keyword or promo or site_alias or url_context)

        if not tag_list and len(s) <= 78 and _SOUP_HINT_RE.search(s) and (
                circled or _DIGIT_RE.search(s) or len(_SOUP_HINT_RE.findall(s)) >= 4
                or (len(s) <= 20 and _SOUP_EXTRA_HINT_RE.search(s))):
            candidate = soup.analyze_soup_line(idx, _YEAR_RE.sub(' ', line))
            if (not candidate.is_hard_protected and 'ad_banner' not in candidate.signals
                    and (candidate.is_high_conf or candidate.is_borderline)
                    and len(candidate.decoded_digits) >= 4):
                counts['soup_candidates'] += 1
                numbers[candidate.decoded_digits] += 1
                counts['soup_keywords'] += ('group_kw' in candidate.signals or bool(soup._SOUP_CTA_OR_RADIO_RE.search(s)))
    f['gibberish_ratio'] = noise / nonspace if nonspace else 0.0
    counts['nonspace'] = nonspace
    counts['pua_unique'] = len(pua)
    counts['recurring_number'] = max(numbers.values(), default=0)
    counts['recurring_financial_run'] = max(financial_runs.values(), default=0)
    return f, counts, frozenset(protections)


def extract_features(lines: Sequence[str], *, decoded: DecodedFile | None = None,
                     triage_res: TriageResult | None = None) -> dict[str, float]:
    """Return all frozen V1 features, computed from the supplied lines.

    Decode/triage metadata is accepted for API symmetry with profile_book;
    it must not override measurements of the actual supplied text.
    """
    return _scan(lines)[0]


def profile_book(lines: Sequence[str], *, decoded: DecodedFile | None = None,
                 triage_res: TriageResult | None = None) -> BookProfile:
    features, c, protections = _scan(lines, collect_evidence=True)
    f = features
    attacks: dict[str, tuple[Evidence, ...]] = {}

    def add(attack: str, *signals: tuple[str, float | int | bool]) -> None:
        evidence = tuple(Evidence(key=source, value=value, source=source)
                         for source, value in signals if value)
        if evidence:
            attacks[attack] = evidence

    add('pua_cipher', ('pua_chars', f['pua_count']),
        ('pua_unique', c['pua_unique'] if c['pua_unique'] >= 3 else 0))
    add('yueyi_watermark', ('hard_anchors', c['hard_anchors']),
        ('brand_or_circled', c['brand_or_circled']), ('inline_glue', c['corroborated_glue']))
    add('group_soup', ('soup_candidates', c['soup_candidates']),
        ('recurring_number_or_keywords', c['recurring_number'] >= 2 or bool(c['soup_keywords'])))
    add('site_ads', ('ad_keywords', c['ad_keywords']), ('url_or_promo_pattern', c['url_or_promo_pattern']))
    add('deformed_url', ('deformed_keywords', c['deformed_keywords']), ('deformed_pattern', c['deformed_pattern']))
    add('financial_watermark', ('financial_runs', c['financial_runs']),
        ('recurring_financial_run', c['recurring_financial_run'] >= 2))
    add('harmony_censored', ('harmony_slots', f['harmony_slots']), ('known_pattern_slots', c['known_slots']))
    if f['repl_count']:
        add('encoding_corruption', ('repl_chars', f['repl_count']),
            ('decode_errors', bool(decoded and decoded.had_decode_errors)),
            ('mixed_encoding', bool(decoded and decoded.is_mixed)), ('mojibake', c['mojibake']))
    confirmed = {key for key, evidence in attacks.items() if len({e.source for e in evidence}) >= 2}
    if f['repl_count'] >= 50 or (c['nonspace'] and f['repl_count'] / c['nonspace'] >= .05):
        route = WashRoute.QUARANTINE
    elif confirmed & {'pua_cipher', 'yueyi_watermark', 'group_soup', 'financial_watermark'}:
        route = WashRoute.AGGRESSIVE
    elif (confirmed or attacks or c['inline_glue'] >= 5 or f['control_char_count']
          or f['gibberish_ratio'] or f['url_lines'] > 5 or f['circled_lines'] >= 30):
        route = WashRoute.STANDARD
    else:
        route = WashRoute.SAFE
    return BookProfile(attacks, protections, route, features)


def evaluate_wash_report(*, input_sha256: str, output_sha256: str, encoding: str,
                         profile: BookProfile, pre: dict[str, float], post: dict[str, float],
                         decision_counts: dict[str, int], incomplete: bool,
                         stage_timings_ms: dict[str, float], chapter_health: ChapterHealthSummary | None,
                         tool_version: str, post_lines: Sequence[str] | None = None,
                         use_model: bool = True) -> WashReport:
    """Classify residuals without changing output or the caller's exit status."""
    if chapter_health is None and post_lines is not None:
        from .chapter_health import analyze_chapter_health
        chapter_health = analyze_chapter_health(post_lines)
    findings: list[tuple[ReportVerdict, str]] = []

    def flag(condition: bool, verdict: ReportVerdict, reason: str) -> None:
        if condition:
            findings.append((verdict, reason))

    Q, F, D = ReportVerdict.QUARANTINE, ReportVerdict.FAIL, ReportVerdict.DEGRADED
    flag(profile.route == WashRoute.QUARANTINE, Q, 'profile_quarantine')
    flag(post['repl_count'] >= 50, Q, 'severe_replacement_residual')
    flag(not use_model and post['pua_count'] >= 20, Q, 'heavy_pua_without_model')
    for key in ('repl_count', 'pua_count', 'yueyi_block_lines', 'harmony_slots', 'ad_lines', 'control_char_count', 'circled_lines'):
        flag(post[key] > pre[key], F, f'increased_{key}')
    critical = any(post[k] > 0 for k in ('pua_count', 'repl_count', 'yueyi_block_lines', 'harmony_slots'))
    flag(incomplete and critical and (profile.route == WashRoute.AGGRESSIVE or pre['pua_count'] > 0),
         F, 'incomplete_critical_edits')
    flag(incomplete, D, 'incomplete')
    for key in ('pua_count', 'repl_count', 'ad_lines', 'yueyi_block_lines', 'harmony_slots', 'control_char_count', 'gibberish_ratio'):
        flag(post[key] > 0, D, f'residual_{key}')
    flag(post['url_lines'] > 5, D, 'residual_url_lines')
    if chapter_health is not None:
        h = chapter_health
        # One short or suspect chapter is advisory. A widespread stub pattern
        # or repeated splice alerts warrants quarantine, not automatic deletion.
        severe = (len(h.splice_suspect_chapters) >= 2 or
                  (len(h.stub_chapters) >= 3 and len(h.stub_chapters) * 2 >= h.chapters_scanned))
        flag(severe, Q, 'severe_chapter_health')
        for field in ('stub_chapters', 'truncated_chapters', 'splice_suspect_chapters',
                      'missing_ordinal_ranges', 'giant_chapters'):
            flag(bool(getattr(h, field)), D, field)
    verdict = next((v for v in (F, Q, D) if any(level == v for level, _ in findings)), ReportVerdict.PASS)
    return WashReport(tool_version=tool_version, input_sha256=input_sha256,
                      output_sha256=output_sha256, encoding=encoding, profile=profile,
                      pre=dict(pre), post=dict(post), verdict=verdict,
                      reasons=tuple(reason for _, reason in findings),
                      decision_counts=dict(decision_counts), incomplete=incomplete,
                      stage_timings_ms=dict(stage_timings_ms), chapter_health=chapter_health)
