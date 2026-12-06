"""Original-coordinate prose protections and final edit reconciliation."""
from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import replace
from heapq import merge
from typing import Any, Sequence

from .contracts import (
    STAGE_ORDER, DecisionVerdict, EditDecision, EditOpKind, EditProposal,
    ProtectionKind, ProtectionSpan, ProtectionStrength, reconcile_proposals,
)
from .edit_log import EditOp, chapter_heading_prefix_end, is_chapter_heading

# Bounded faces, including the gestures immediately around a face. Do not
# allow arbitrary CJK prose, temperatures, or URLs/domains inside the
# parentheses: a face needs a distinctive eye, mouth or decorative symbol,
# or one of the conventional bounded ASCII eye patterns.
_FACE_RE = re.compile(
    r"[ΣoO凸╮╭ヽヾ乁]{0,3}[（(][^()（）\r\n\u4e00-\u9fff]{1,28}[)）]"
    r"[ﾉノブ╯╰╭╮ヽヾ︵┻━┬┼\s]{0,12}"
)
_FACE_HINT_RE = re.compile(
    r"[Ŏ°ω∀•ᴗ▽ʖ￣╰╯┬╥┗┛∧╭╮﹏︵▂□´･・дДᗜᵕ֊ˬ]|(?<![A-Za-z0-9])[TtQqOoXx^][_.-][TtQqOoXx^](?![A-Za-z0-9])"
)
_FACE_URL_RE = re.compile(
    r"://|\bwww\.|\.(?:com|org|net|cc|cn|la|vip|xyz|top|io|me|tv)(?![A-Za-z0-9])",
    re.I,
)
_FACE_DEGREE_RE = re.compile(r"\d+(?:\.\d+)?°[CFcf]?")
_TEXT_FACE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:QAQ|Orz|T_T|=ω=)(?![A-Za-z0-9])|ᗜ[^()\r\n\u4e00-\u9fff]{1,6}ᗜ",
    re.I,
)
_FACE_GATE_RE = re.compile(r"[（(QqOoTt=ᗜ]")


def find_kaomoji_spans(line: str) -> list[tuple[int, int]]:
    """Return half-open spans of conventional light-novel emoticons."""
    if not _FACE_GATE_RE.search(line):
        return []
    spans = []
    for m in _FACE_RE.finditer(line):
        face = m.group()
        body = re.split(r"[)）]", face, maxsplit=1)[0]
        if _FACE_URL_RE.search(body):
            continue
        body_check = _FACE_DEGREE_RE.sub("", body)
        if _FACE_HINT_RE.search(body_check):
            spans.append((m.start(), m.start() + len(face.rstrip())))
    text_faces = []
    i = 0
    for m in _TEXT_FACE_RE.finditer(line):
        while i < len(spans) and spans[i][1] <= m.start():
            i += 1
        if i == len(spans) or m.end() <= spans[i][0]:
            text_faces.append(m.span())
    # Keep scanning linear even when a line consists entirely of emoticons.
    return list(merge(spans, text_faces))


_HEX_RE = re.compile(r"[\u4dc0-\u4dff]+")
_MATH_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff²³¹\u2070\u2074-\u2079\u2160-\u217f]+")
_TECH_RE = re.compile(r"(?<![A-Za-z0-9])(?:socket\.io|node\.js|vue\.js|next\.js|C\+\+|\.NET)(?![A-Za-z0-9])", re.I)
_HEADING_HINT_RE = re.compile(r"^(?:\d|第|序章|楔子|尾声|番外|后记|完结感言|上架感言)")
_PANEL_HINT_RE = re.compile(r"[0-9０-９=≈≠≤≥\[【《<（(:：]")
_LATIN_GATE_RE = re.compile(r"[A-Za-z]")
_EQUATION_HINT_RE = re.compile(r"[=≈≠≤≥]")
# The inherited equation regex can retry every suffix of a long malformed
# expression. Only try within a contiguous math region containing an operator.
_MATH_REGION_RE = re.compile(r"[A-Za-z0-9_.()πθΩαβγμ^+*/=≈≠≤≥\s-]+")
_URL_HINT_RE = re.compile(r"(?://)[^\s\u4e00-\u9fff。，、；：！？“”‘’「」『』（）【】《》<>,;\'\")\]}/?#]")
_URL_START_RE = re.compile(r"(?<![a-z0-9+.\-])[a-z][a-z0-9+.\-]*://|(?<![A-Za-z0-9:/])//", re.I)
_AD_HINT_RE = re.compile(
    r"来源|來源|发布页|發布頁|网址|網址|记住|記住|域名|地址|首发|首發|一秒|"
    r"手机版|手機版|笔趣阁|筆趣閣|搜书吧|搜書吧|飘天|飄天|顶点|頂點|尚香|全本小说|全本小說|盘58|热盘搜|"
    r"yeudusk|101kks|ujxsw|suimeng|lingdian|biquge|69shuba|piaotian|uukanshu|"
    r"pan58|repanso|xiaoshuotxt|kziwx|zongheng|<a\s+href\s*=|加群|天堂|"
    r"思址|捌[hｈ]群|m[.．][^\x00-\x7f]?[ｌl][ｉi][ｎn][ｇg][ｄd][ｉi][ａa][ｎn]|"
    r"\[img|月[（(]?费|月[（(]?費|飞卢|飛盧|[ａ-ｚＡ-Ｚ]",
    re.I,
)
_LITERAL_MARKER_RE = re.compile(r"⟦(?:[0-9]+[^⟦⟧\r\n]|SLOT[0-9]+|\?)⟧")
_UPPER_YEAR_RE = re.compile(r"(?:壹[捌玖]|[贰貳][零〇])[壹贰貳叁叄肆伍陸陆柒捌玖零〇]{2}年")
_SCRAPER_HINT_CACHE: tuple[tuple[str, ...], re.Pattern[str]] | None = None


def _scraper_domain_hint_re(soup) -> re.Pattern[str] | None:
    global _SCRAPER_HINT_CACHE
    domains = tuple(getattr(soup, "_SCRAPER_DOMAINS", ()))
    if not domains:
        return None
    if _SCRAPER_HINT_CACHE is None or _SCRAPER_HINT_CACHE[0] != domains:
        _SCRAPER_HINT_CACHE = (
            domains,
            re.compile("|".join(re.escape(d) for d in domains), re.I),
        )
    return _SCRAPER_HINT_CACHE[1]


_LHS_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-zπθΩαβγμ][A-Za-z0-9_]*"
    r"(?:\s*[\^+\-*/]\s*[A-Za-z0-9_.()]+)*\s*"
)


def _equation_matches(soup, region: str):
    if len(region) <= 256:
        yield from soup._EQUATION_RE.finditer(region)
        return
    # Greedily consume each potential left operand once, rather than retrying
    # every suffix of a malformed expression. The existing validator remains
    # authoritative for the actual equation match.
    cursor = 0
    for lhs in _LHS_RE.finditer(region):
        if lhs.start() < cursor or not _EQUATION_HINT_RE.match(region, lhs.end()):
            continue
        match = soup._EQUATION_RE.match(region, lhs.start())
        if match:
            yield match
            cursor = match.end()


# On long lines the generic inline ad finder retries its unanchored URL
# lookahead at every Latin character. Restrict matching to the known literal
# starts of its patterns, preserving the shared patterns and shadow offsets.
_LONG_AD_STARTS = (
    r"搜书吧|笔趣阁|顶点小说|飘天文学|尚香书院|全本小说网|来源|发布页|最新网址|首发网址|记住网址",
    r"记住网址", r"首发", r"思址|捌h群|t", r"http", r"m\.",
    r"\[img", r"[（(]月", r"[（(]看暴爽小说", r"[（(]飞卢小说网",
    r"飞卢小说网提醒您", r"首发",
)
_LONG_AD_START_RE = tuple(re.compile(p, re.I) for p in _LONG_AD_STARTS)


def _long_url_ad_spans(soup, line: str) -> list[tuple[int, int]]:
    from .shadow import build_shadow

    scraper_re = _scraper_domain_hint_re(soup)
    if not _AD_HINT_RE.search(line) and (scraper_re is None or not scraper_re.search(line)):
        return []
    shadow = build_shadow(line)
    find_dialogue = getattr(soup, "find_paired_dialogue_spans", None)
    dialogue = (
        find_dialogue(line)
        if find_dialogue is not None
        else [m.span() for m in soup.PAIRED_DIALOGUE_QUOTE_RE.finditer(line)]
    )
    overlaps_sorted = getattr(soup, "_overlaps_sorted_spans", None)
    candidates = []
    for text, project in ((line, None), (shadow.text, shadow.to_orig_span)):
        if project is not None and text == line:
            continue
        for idx, (pattern, starts) in enumerate(zip(soup.INLINE_AD_PATTERNS, _LONG_AD_START_RE)):
            # Host-only rules cannot overlap an enclosing non-lingdian URL
            # (including after shadow normalization).
            if idx in soup._UNPREFIXED_LINGDIAN_INDICES:
                continue
            if idx == 6 and "[/img]" not in text.lower():
                continue
            for start in starts.finditer(text):
                m = pattern.match(text, start.start())
                if m and m.end() - m.start() >= 4:
                    o_st, o_en = project(*m.span()) if project else m.span()
                    if dialogue and (
                        overlaps_sorted(o_st, o_en, dialogue)
                        if overlaps_sorted is not None
                        else any(_overlap(o_st, o_en, ds, de) for ds, de in dialogue)
                    ):
                        continue
                    candidates.append((o_st, o_en))
    folded_collector = getattr(soup, "_collect_folded_inline_ad_spans", None)
    if folded_collector is not None:
        for text, mapping in ((line, None), (shadow.text, shadow)):
            if mapping is not None and text == line:
                continue
            candidates.extend(folded_collector(
                text, line, is_heading=is_chapter_heading(line.strip()),
                dialogue_spans=dialogue, to_orig=mapping,
            ))
    # Keep the same first-start / longest-first precedence as the shared finder.
    merged: list[tuple[int, int]] = []
    for st, en in sorted(candidates, key=lambda span: (span[0], -span[1])):
        if not merged or st >= merged[-1][1]:
            merged.append((st, en))
    return merged


class _NounMatcher:
    """Aho–Corasick matcher: one scan, including overlapping exact names."""

    def __init__(self, nouns: set[str]):
        self.edges: list[dict[str, int]] = [{}]
        self.fail = [0]
        self.ends: list[list[int]] = [[]]
        for noun in sorted(nouns):
            if not noun:
                continue
            node = 0
            for ch in noun:
                if ch not in self.edges[node]:
                    self.edges[node][ch] = len(self.edges)
                    self.edges.append({})
                    self.fail.append(0)
                    self.ends.append([])
                node = self.edges[node][ch]
            self.ends[node].append(len(noun))
        queue = deque(self.edges[0].values())
        while queue:
            parent = queue.popleft()
            for ch, node in self.edges[parent].items():
                fallback = self.fail[parent]
                while fallback and ch not in self.edges[fallback]:
                    fallback = self.fail[fallback]
                self.fail[node] = self.edges[fallback].get(ch, 0)
                self.ends[node].extend(self.ends[self.fail[node]])
                queue.append(node)

    def spans(self, line: str):
        node = 0
        for end, ch in enumerate(line, 1):
            while node and ch not in self.edges[node]:
                node = self.fail[node]
            node = self.edges[node].get(ch, 0)
            for length in self.ends[node]:
                yield end - length, end


def _overlap(start: int, end: int, other_start: int, other_end: int) -> bool:
    return start < other_end and other_start < end


def extract_protection_spans(
    lines: Sequence[str], *, proper_nouns: set[str] | None = None,
) -> list[ProtectionSpan]:
    """Extract hard protections on the unmodified physical source lines."""
    # Local imports avoid an import cycle with inline pre-peeling.
    from . import group_soup as soup, inline_rules as inline, profile

    result: list[ProtectionSpan] = []
    nouns = _NounMatcher(proper_nouns) if proper_nouns else None
    # Explicit boundaries avoid repeatedly scanning suffixes of long Latin runs.
    pinyin_re = re.compile(r"[A-Za-z" + profile._PINYIN_RE.pattern[1:-1] + r"]+")
    financial_hint = profile._FIN_HINT_RE
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue

        def add(st: int, en: int, kind: ProtectionKind, rule: str) -> None:
            result.append(ProtectionSpan(i, st, en, kind, rule, ProtectionStrength.HARD))

        is_numbered_heading = False
        if _HEADING_HINT_RE.match(s):
            prefix = chapter_heading_prefix_end(line, allow_long_dirty=True)
            if prefix or is_chapter_heading(s):
                add(0, prefix or len(line), ProtectionKind.OTHER, "heading_prefix")
            elif len(s) <= 64:
                title_spans = soup.numbered_chapter_title_without_ads(line)
                if title_spans:
                    for st_t, en_t in title_spans:
                        add(st_t, en_t, ProtectionKind.OTHER, "numbered_chapter_title")
                    is_numbered_heading = True
        for m in profile._YEAR_RE.finditer(line):
            add(*m.span(), ProtectionKind.YEAR, "chinese_year")
        if "年" in line and financial_hint.search(line):
            for m in _UPPER_YEAR_RE.finditer(line):
                add(*m.span(), ProtectionKind.YEAR, "chinese_year")
        for m in _HEX_RE.finditer(line):
            add(*m.span(), ProtectionKind.HEXAGRAM, "iching_hexagram")

        names = [(m.start(), m.end(), "name_or_idiom") for m in profile._NAME_RE.finditer(line)]
        if "月怡姑娘" in line:
            known = set(names)
            names.extend((m.start(), m.end(), "name_or_idiom") for m in re.finditer("月怡姑娘", line)
                         if (m.start(), m.end(), "name_or_idiom") not in known)
        if nouns:
            names.extend((st, en, "proper_noun") for st, en in nouns.spans(line))
        if names:
            runs = [(st, en) for st, en, count in inline._find_financial_numeral_runs(line, 0, len(line))
                    if count >= 4] if financial_hint.search(line) else []
            # Index the disjoint financial runs with a monotone sweep.
            ri = 0
            for st, en, rule in sorted(names):
                while ri < len(runs) and runs[ri][1] <= st:
                    ri += 1
                if ri < len(runs) and _overlap(st, en, *runs[ri]):
                    continue
                kind = ProtectionKind.IDIOM if line[st:en] == "一蹴而就" else ProtectionKind.NAME
                add(st, en, kind, rule)

        full_line_ad: bool | None = None

        def _is_full_ad() -> bool:
            nonlocal full_line_ad
            if full_line_ad is None:
                full_line_ad = soup.is_full_line_ad_line(line)
            return full_line_ad

        if (
            not is_numbered_heading
            and len(s) <= 78
            and _PANEL_HINT_RE.search(s)
            and not _is_full_ad()
            and soup._is_hard_protected_structured_line(line, s)
        ):
            add(0, len(line), ProtectionKind.PANEL, "structured_line")
        for m in _MATH_RE.finditer(line):
            add(*m.span(), ProtectionKind.EQUATION, "math_symbol")
        if _LATIN_GATE_RE.search(line) and not _is_full_ad():
            for pat in (profile._LATIN_RE, _TECH_RE):
                for m in pat.finditer(line):
                    add(*m.span(), ProtectionKind.EQUATION, "technical_token")
        if "^" in line:
            for m in inline._MATH_EXPONENT_SPAN_RE.finditer(line):
                add(*m.span(), ProtectionKind.EQUATION, "math_exponent")
        if _EQUATION_HINT_RE.search(line):
            for region in _MATH_REGION_RE.finditer(line):
                # Long math regions use a linear pre-scan to avoid quadratic
                # retries after malformed operators.
                if not _EQUATION_HINT_RE.search(region.group()):
                    continue
                for m in _equation_matches(soup, region.group()):
                    if soup._is_valid_equation_match(m):
                        abs_st = region.start() + m.start()
                        abs_en = region.start() + m.end()
                        if soup._is_url_query_equation_context(line, abs_st, abs_en):
                            continue
                        add(abs_st, abs_en, ProtectionKind.EQUATION, "equation")
        if profile._PINYIN_RE.search(line):
            for m in pinyin_re.finditer(line):
                if profile._PINYIN_RE.search(m.group()):
                    add(*m.span(), ProtectionKind.PINYIN, "pinyin")
        if "//" in line and _URL_HINT_RE.search(line):
            non_ad_urls = getattr(
                soup, "_non_scraper_enclosing_url_spans", soup._non_lingdian_enclosing_url_spans
            )
            urls = []
            # Start the shared detector at plausible scheme boundaries rather
            # than repeatedly retrying each suffix of an unrelated Latin run.
            cursor = 0
            if len(line) <= 256:
                urls = non_ad_urls(line)
            for candidate in _URL_START_RE.finditer(line) if len(line) > 256 else ():
                if candidate.start() < cursor:
                    continue
                match = soup._ENCLOSING_URL_RE.match(line, candidate.start())
                if match is None:
                    continue
                cursor = match.end()
                if non_ad_urls(match.group()):
                    urls.append(match.span())
            if urls and not _is_full_ad():
                ads = soup.find_inline_ad_spans(line) if len(line) <= 256 else _long_url_ad_spans(soup, line)
                ai = 0
                for st, en in urls:
                    while ai < len(ads) and ads[ai][1] <= st:
                        ai += 1
                    if ai == len(ads) or not _overlap(st, en, *ads[ai]):
                        add(st, en, ProtectionKind.URL_LEGIT, "legitimate_url")
        for st, en in find_kaomoji_spans(line):
            add(st, en, ProtectionKind.OTHER, "kaomoji")
        if "⟦" in line:
            for m in _LITERAL_MARKER_RE.finditer(line):
                add(*m.span(), ProtectionKind.OTHER, "literal_prompt_marker")
    return result


def _is_authoritative_pua_op(op: EditOp, lines: Sequence[str]) -> bool:
    if not (op.tier == "pua" or op.source.startswith("pua")):
        return False
    if op.op not in ("sub", "replace"):
        return False
    if op.end - op.start != 1 or len(op.before) != 1:
        return False
    if not (0xE000 <= ord(op.before) <= 0xF8FF):
        return False
    line_idx = op.line - 1
    if not (0 <= line_idx < len(lines)):
        return False
    return lines[line_idx][op.start : op.end] == op.before


def _span_applies_to_op(op: EditOp, span: ProtectionSpan) -> bool:
    # Explicit inline ad deletions (`tier="ad"`, `op="del"`) may strip an ad
    # appended to a line-wide structured panel line, but must still obey all
    # specific HARD protections (headings, prompt markers, legit URLs, years,
    # names, idioms, equations, pinyin, hexagrams, kaomoji) and never clear a
    # structured line outright.
    if (
        op.tier == "ad"
        and op.op == "del"
        and span.kind == ProtectionKind.PANEL
        and span.rule_id == "structured_line"
    ):
        return False
    return True


def _proposals_conflict(a: EditProposal, b: EditProposal) -> bool:
    if a.line != b.line:
        return False
    if a.op == EditOpKind.CLEAR_LINE or b.op == EditOpKind.CLEAR_LINE:
        return True
    return _overlap(a.start, a.end, b.start, b.end)


def _proposal(op: EditOp, *, authoritative_pua: bool = False) -> EditProposal:
    if authoritative_pua:
        stage = "pua"
    elif op.tier == "soup" or (op.tier == "ad" and not op.source.startswith("rule:inline")):
        stage = "soup"
    elif op.source == "rule:post_cleanup" or op.tier == "post_cleanup":
        stage = "post_cleanup"
    elif op.tier == "harmony":
        stage = "harmony"
    elif op.tier.startswith("llm") or op.source.startswith("llm"):
        stage = "llm_verify"
    else:
        stage = "inline_rules"
    kind = {"del": EditOpKind.DELETE, "clear_line": EditOpKind.CLEAR_LINE,
            "sub": EditOpKind.REPLACE, "replace": EditOpKind.REPLACE, "ins": EditOpKind.REPLACE}[op.op]
    return EditProposal.create(op.line - 1, op.start, op.end, op.before, op.after,
                               kind, stage, op.reason, op.confidence)


def reconcile_edit_ops(
    lines: Sequence[str], edits: Sequence[EditOp], protections: Sequence[ProtectionSpan],
    *, soft_threshold: float = 0.85,
) -> tuple[list[EditOp], list[EditDecision], list[dict[str, Any]]]:
    """Veto on original spans, then arbitrate surviving proposals together.

    Only verified single-codepoint PUA substitutions bypass prose protections
    (while still participating in replay-safe overlap arbitration). Explicit
    inline ad deletions may bypass line-wide `structured_line` spans only; all
    other HARD protections apply unconditionally, including to `status="review"`
    edits so `apply_and_verify(..., include_review=True)` never violates them.
    """
    # Validate soft_threshold through the canonical contract validator.
    reconcile_proposals([], [], [], soft_threshold=soft_threshold)
    by_line: dict[int, list[ProtectionSpan]] = defaultdict(list)
    for span in protections:
        if not (0 <= span.line < len(lines) and 0 <= span.start <= span.end <= len(lines[span.line])):
            raise ValueError(f"protection span out of bounds: {span}")
        by_line[span.line].append(span)

    approved = [
        (op, _proposal(op, authoritative_pua=_is_authoritative_pua_op(op, lines)))
        for op in edits
        if op.status == "approved"
    ]
    decisions: dict[int, EditDecision] = {}
    pending: list[int] = []
    seen_ids: set[str] = set()
    for idx, (op, p) in enumerate(approved):
        if p.id in seen_ids:
            decisions[idx] = EditDecision(p.id, DecisionVerdict.REJECTED, "reconciler", "duplicate_proposal_id")
            continue
        seen_ids.add(p.id)
        if not 0 <= p.line < len(lines):
            decisions[idx] = EditDecision(p.id, DecisionVerdict.REJECTED, "reconciler", "line_out_of_range")
            continue
        original = lines[p.line]
        if (
            p.end > len(original)
            or original[p.start : p.end] != p.expected
            or (p.op == EditOpKind.CLEAR_LINE and (p.start, p.end) != (0, len(original)))
        ):
            decisions[idx] = EditDecision(p.id, DecisionVerdict.REJECTED, "reconciler", "expected_mismatch")
            continue
        if p.stage != "pua":
            relevant = [
                s for s in by_line[p.line]
                if _span_applies_to_op(op, s) and _overlap(p.start, p.end, s.start, s.end)
            ]
            if relevant:
                if any(s.strength == ProtectionStrength.HARD for s in relevant):
                    decisions[idx] = EditDecision(
                        p.id, DecisionVerdict.VETOED, "reconciler", "hard_protection_overlap",
                    )
                    continue
                if p.confidence < soft_threshold and any(s.strength == ProtectionStrength.SOFT for s in relevant):
                    decisions[idx] = EditDecision(
                        p.id, DecisionVerdict.VETOED, "reconciler", "soft_protection_below_threshold",
                    )
                    continue
        pending.append(idx)

    # Verified PUA decoding is authoritative, independent of its confidence score.
    pua_indices = [i for i in pending if approved[i][1].stage == "pua"]
    pua_claims: dict[int, list[EditProposal]] = defaultdict(list)
    if pua_indices:
        for i in sorted(
            pua_indices,
            key=lambda k: (
                -approved[k][1].confidence,
                STAGE_ORDER.index(approved[k][1].stage),
                approved[k][1].start,
                approved[k][1].end,
                approved[k][1].id,
            ),
        ):
            p = approved[i][1]
            if any(_proposals_conflict(p, q) for q in pua_claims[p.line]):
                decisions[i] = EditDecision(p.id, DecisionVerdict.REJECTED, "reconciler", "overlap_lost")
            else:
                pua_claims[p.line].append(p)
                decisions[i] = EditDecision(p.id, DecisionVerdict.APPLIED, "reconciler", "applied")

    remaining: list[int] = []
    for i in pending:
        if i in decisions:
            continue
        p = approved[i][1]
        if any(_proposals_conflict(p, q) for q in pua_claims[p.line]):
            decisions[i] = EditDecision(p.id, DecisionVerdict.REJECTED, "reconciler", "overlap_lost")
        else:
            remaining.append(i)

    accepted_non_pua: dict[int, list[EditProposal]] = defaultdict(list)
    for i in sorted(
        remaining,
        key=lambda k: (
            -approved[k][1].confidence,
            STAGE_ORDER.index(approved[k][1].stage),
            approved[k][1].start,
            approved[k][1].end,
            approved[k][1].id,
        ),
    ):
        p = approved[i][1]
        winners = accepted_non_pua[p.line]
        if any(_proposals_conflict(p, w) for w in winners):
            decisions[i] = EditDecision(p.id, DecisionVerdict.REJECTED, "reconciler", "overlap_lost")
        else:
            winners.append(p)
            decisions[i] = EditDecision(p.id, DecisionVerdict.APPLIED, "reconciler", "applied")

    kept: list[EditOp] = []
    rows: list[dict[str, Any]] = []
    claimed: dict[int, list[EditOp]] = defaultdict(list)
    for idx, (op, _) in enumerate(approved):
        decision = decisions[idx]
        if decision.verdict == DecisionVerdict.APPLIED:
            op = replace(op, op="sub") if op.op == "replace" else op
            kept.append(op)
            claimed[op.line].append(op)
        elif decision.verdict == DecisionVerdict.VETOED:
            rows.append({"line": op.line, "start": op.start, "end": op.end, "before": op.before,
                         "reason": f"vetoed_by_protection:{decision.reason_code}", "rule": op.reason,
                         "original": lines[op.line - 1]})

    for op in edits:
        if op.status != "review":
            continue
        line_idx = op.line - 1
        if not (0 <= line_idx < len(lines)):
            continue
        original = lines[line_idx]
        if (
            op.start < 0
            or op.end > len(original)
            or original[op.start : op.end] != op.before
            or (op.op == "clear_line" and (op.start, op.end) != (0, len(original)))
        ):
            continue
        if not _is_authoritative_pua_op(op, lines):
            if any(
                s.strength == ProtectionStrength.HARD
                and _span_applies_to_op(op, s)
                and _overlap(op.start, op.end, s.start, s.end)
                for s in by_line[line_idx]
            ):
                rows.append({"line": op.line, "start": op.start, "end": op.end, "before": op.before,
                             "reason": "vetoed_by_protection:hard_protection_overlap", "rule": op.reason,
                             "original": original})
                continue
        if any(
            _overlap(op.start, op.end, other.start, other.end)
            or op.op == "clear_line" or other.op == "clear_line"
            for other in claimed[op.line]
        ):
            continue
        op = replace(op, op="sub") if op.op == "replace" else op
        kept.append(op)
        claimed[op.line].append(op)
    return sorted(kept, key=lambda op: (op.line, op.start, op.end)), [decisions[i] for i in range(len(approved))], rows
