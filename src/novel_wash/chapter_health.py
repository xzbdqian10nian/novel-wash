"""Read-only structural and conservative vocabulary diagnostics for reader editions."""

from __future__ import annotations

import re
from collections import Counter, deque
from dataclasses import dataclass
from statistics import median
from typing import Sequence

from .contracts import ChapterHealthSummary
from .edit_log import chapter_heading_prefix_end, detect_numbered_scheme, is_chapter_heading

_ORDINAL_RE = re.compile(r"^(?:\d{1,5}[.．、]\s*)?第\s*([零〇一二三四五六七八九十百千万两\d]+)\s*([章节回卷集部篇])")
_NUMBERED_RE = re.compile(r"^(\d{1,4})\s*[.．、]")
_NUMBERED_TITLE_RE = re.compile(r"^(\d{1,4})\s*([.．、])\s*(?![\d％%])(\S[^\r\n]{0,48})$")
_INTERLUDE_RE = re.compile(r"番外|外传|间章|间幕|楔子|序章|序幕|尾声|后记|引子|感言")
_EXTRA_HEADING_RE = re.compile(r"^(?:外传|间章|间幕|序幕|引子|感言)(?:$|[：:\s·\-—][^\r\n]{0,40}$)")
_TOC_RE = re.compile(r"^目\s*录[：:]?$")
_VOLUME_UNITS = "卷部篇"
_DIGITS = dict(zip("零〇一二三四五六七八九两", (0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 2)))
_UNITS = {"十": 10, "百": 100, "千": 1000}
_STUB_RE = re.compile(
    r"正在手打中|请稍[后候]刷新|請稍[後候]刷新|"
    r"内容更新后[，,]?(?:需要|请)?重新?刷新|內容更新後[，,]?(?:需要|請)?重新?刷新|"
    r"本章内容正在手打|本章內容正在手打|请刷新页面|請刷新頁面"
)
_TRUNCATED_RE = re.compile(
    r"本章未完|点击[\[【（(]?下[一1]页[\]】）)]?|點擊[\[【（(]?下[一1]頁[\]】）)]?|"
    r"未完待续[，,。！!]?请翻页|未完待續[，,。！!]?請翻頁|"
    r"请点击[\[【（(]?下[一1]页[\]】）)]?继续阅读|請點擊[\[【（(]?下[一1]頁[\]】）)]?繼續閱讀|"
    r"请翻页(?:继续阅读)?|請翻頁(?:繼續閱讀)?|"
    r"这个章节后面还有哦|這個章節後面還有哦"
)
_TRUNC_TAIL_BOILERPLATE_RE = re.compile(
    r"https?://[^\s\u4e00-\u9fff]+|www\.[^\s\u4e00-\u9fff]+|"
    r"继续阅读|繼續閱讀|后面更精彩|後面更精彩|精彩继续|精彩繼續|敬请期待|敬請期待|"
    r"未完待续|未完待續|请翻页|請翻頁|点击[\[【（(]?下[一1]页[\]】）)]?|點擊[\[【（(]?下[一1]頁[\]】）)]?|"
    r"记住网址|記住網址|永久地址|免费阅读|免費閱讀|无弹窗|無彈窗",
    re.I,
)
_PROSE_CHAR_RE = re.compile(r"[\u3400-\u9fffA-Za-z0-9]")
_CJK_ONLY_RE = re.compile(r"[\u3400-\u9fff]+")
_DIRTY_HEADING_PREFIX_RE = re.compile(
    r"^(?:\d{1,5}[.．、]|第|序章|楔子|尾声|番外|后记|完结感言|上架感言|外传|间章|间幕|序幕|引子|感言)"
)
_DIRTY_HEADING_TAIL_RE = re.compile(
    r"(?<![ \t\u3000])[ \t\u3000]*(?:"
    r"(?:[hｈ][tｔ][tｔ][pｐ][sｓ]?[：:][／/]{2}|[wｗ]{3}[.．])\S{1,200}"
    r"|(?:记住网址|最新网址|首发网址|永久地址|发布页|来源)[：:\s]{0,6}\S{1,200}"
    r"|\[img[^\]\r\n]{0,80}\](?:(?!\[/?img)[^\r\n]){0,200}\[/img\]"
    r"|(?<![a-z0-9\-])[a-z0-9\-]{1,63}\.(?:com|org|net|cc|cn|la|vip|xyz|top|me|tv|tw|co|info)(?:/[^\s\u4e00-\u9fff]{0,160})?"
    r")(?:[ \t\u3000]+(?:永久地址|防走丢|无弹窗|免费阅读|最新网址|请收藏)){0,4}[ \t\u3000]*$",
    re.I,
)
_WORD_RE = re.compile(r"[\u3400-\u9fff]+|[A-Za-z]{2,}")

# Domain terms are corroborating evidence, never sufficient on their own.
_DOMAINS = tuple(re.compile(pattern) for pattern in (
    r"宗门|师门|师父|同门|掌门|修行|灵脉|灵草|灵力|灵石|剑诀|御剑|飞剑|剑法|剑阵|妖兽|魔修|古阵|阵图|秘境|炼化|金丹|雷劫|山门|闭关|法阵",
    r"三分球|罚球|篮板|球场|第四节|禁区|控球|前锋|教练|决赛|世界杯|比分|进球|篮球|足球",
    r"机甲|星舰|宇宙飞船|量子|引擎|跃迁|光年|外星|星际|反应堆|太空|人工智能",
    r"公司|董事会|总裁|股东|股票|财报|并购|合同|投标|银行|交易所|基金|季度营收",
    r"医院|急诊|手术室|病房|医生|护士|诊断|处方|患者|心电图|麻醉|住院",
    r"皇帝|朝廷|皇宫|太子|王爷|大臣|圣旨|御史|后宫|科举|丞相|登基",
    r"副本|经验值|属性点|技能树|玩家|公会|装备栏|游戏系统|等级|血条|任务奖励",
))
_HISTORY_SIZE = 20
_MIN_HISTORY = 10


def _parse_ordinal(value: str) -> int | None:
    """Handle Arabic, digit-by-digit Chinese, and multiplicative Chinese numerals."""
    if value.isdecimal():
        return int(value)
    if all(ch in _DIGITS for ch in value):
        return int("".join(str(_DIGITS[ch]) for ch in value))
    total = section = number = 0
    for ch in value:
        if ch in _DIGITS:
            number = _DIGITS[ch]
        elif ch in _UNITS:
            section += (number or 1) * _UNITS[ch]
            number = 0
        elif ch == "万":
            total += (section + number or 1) * 10000
            section = number = 0
        else:
            return None
    return total + section + number


@dataclass(frozen=True)
class _Chapter:
    ordinal: int | None
    sequence: tuple[int, str] | None
    start: int
    end: int


_Heading = tuple[int, int | None, tuple[int, str] | None]


def _is_tail_truncated(body: str) -> bool:
    if not body:
        return False
    window = body[-200:]
    last_match: re.Match[str] | None = None
    for m in _TRUNCATED_RE.finditer(window):
        last_match = m
    if last_match is None:
        return False
    after = _TRUNC_TAIL_BOILERPLATE_RE.sub("", window[last_match.end():])
    return len(_PROSE_CHAR_RE.findall(after)) <= 40


def _strip_dirty_heading_tail(title: str) -> str:
    s = title.strip()
    if len(s) > 300:
        return s
    for _ in range(8):
        cleaned = _DIRTY_HEADING_TAIL_RE.sub("", s).strip()
        if cleaned == s:
            return cleaned
        s = cleaned
    return s


def _normalize_heading_for_align(title: str) -> str:
    return re.sub(r"\s+", " ", _strip_dirty_heading_tail(title)).strip()


def _is_heading_candidate(title: str, *, allow_long_dirty: bool) -> bool:
    if is_chapter_heading(title) or _EXTRA_HEADING_RE.match(title):
        return True
    if not allow_long_dirty:
        return False
    if chapter_heading_prefix_end(title, allow_long_dirty=True) > 0:
        return True
    if len(title) > 300 or not _DIRTY_HEADING_PREFIX_RE.match(title):
        return False
    stripped = _strip_dirty_heading_tail(title)
    if stripped and stripped != title:
        return bool(
            is_chapter_heading(stripped)
            or _EXTRA_HEADING_RE.match(stripped)
            or chapter_heading_prefix_end(stripped, allow_long_dirty=True) > 0
        )
    return False


def _collect_headings(
    lines: Sequence[str],
    numbered_indices: set[int],
    *,
    allow_long_dirty: bool = False,
) -> list[_Heading]:
    headings: list[_Heading] = []
    volume = 0
    active_volume: tuple[str, str] | None = None
    for i, line in enumerate(lines):
        title = line.strip()
        match = _ORDINAL_RE.match(title)
        if match and match.group(2) in _VOLUME_UNITS:
            # A compound heading is a chapter, not a volume divider. Repeated
            # volume prefixes must not reset the ordinal sequence each time.
            tail = title[match.end():].lstrip(" \t\u3000：:·-—")
            chapter_match = _ORDINAL_RE.match(tail)
            compound = (
                chapter_match is not None
                and chapter_match.group(2) not in _VOLUME_UNITS
                and _is_heading_candidate(tail, allow_long_dirty=allow_long_dirty)
            )
            if not compound and not _is_heading_candidate(title, allow_long_dirty=allow_long_dirty):
                continue
            marker = match.groups()
            if marker != active_volume or not compound:
                volume += 1
                active_volume = marker
            if not compound:
                headings.append((i, None, (volume, "volume")))
                continue
            match = chapter_match
        elif i not in numbered_indices and not _is_heading_candidate(title, allow_long_dirty=allow_long_dirty):
            continue
        if match:
            value, unit = match.groups()
            headings.append((i, _parse_ordinal(value), (volume, unit)))
        elif i in numbered_indices:
            number = _NUMBERED_RE.match(title)
            assert number is not None
            headings.append((i, int(number.group(1)), (volume, "numbered")))
        else:
            headings.append((i, None, None))

    return headings


def _toc_end(lines: Sequence[str], headings: Sequence[_Heading]) -> int:
    """Return the first real heading's position, retaining empty chapters after a restart."""
    first = next((j for j, (_, _, seq) in enumerate(headings)
                  if seq is None or seq[1] != "volume"), len(headings))
    if first == len(headings):
        return 0
    explicit = any(_TOC_RE.fullmatch(line.strip()) for line in lines[:headings[first][0]])
    empty_entries = 0
    restart = 0
    previous_ord: dict[str, int] = {}
    titles: set[str] = set()
    for j in range(first, len(headings)):
        idx, ordinal, seq = headings[j]
        title = lines[idx].strip()
        unit = seq[1] if seq is not None else ""
        if empty_entries >= (1 if explicit else 3):
            restart_is_chapter = bool(
                restart and (headings[restart][2] is None or headings[restart][2][1] != "volume")
            )
            if ((unit == "volume" and not restart_is_chapter)
                    or (ordinal is None and title in titles and not restart)
                    or (ordinal is not None and unit in previous_ord
                        and ordinal <= previous_ord[unit])):
                restart = j
        next_idx = headings[j + 1][0] if j + 1 < len(headings) else len(lines)
        if any(line.strip() for line in lines[idx + 1:next_idx]):
            # A later volume/restart may follow earlier volume divisions within
            # the TOC. Without a restart, only an explicit TOC justifies trimming.
            return restart or (j if explicit and empty_entries else 0)
        if unit != "volume":
            empty_entries += 1
            titles.add(title)
            if ordinal is not None:
                previous_ord[unit] = ordinal
    return 0


def _numbered_candidates(lines: Sequence[str]) -> set[int]:
    """Provisional short numbered titles, not yet evidence of a numbered book."""
    candidates = set()
    for i, line in enumerate(lines):
        title = line.strip()
        match = _NUMBERED_TITLE_RE.fullmatch(title)
        if not match or len(title) > 48:
            continue
        number, separator, tail = match.groups()
        if (1 <= int(number) <= 5000 and not re.match(r"^\d+\s*[、.．]", tail)
                and not (len(title) > 24 and "，" in tail and tail.endswith("。"))
                and not re.match(r"^第[一二三四五六七八九十]+[点条项]", tail)
                and not (separator == "." and re.match(r"^(?:首先|其次|最后|第一|第二|第三)[：:，,、\s]", tail))):
            candidates.add(i)
    return candidates


def _empty_numbered_prefix(lines: Sequence[str], headings: Sequence[_Heading]) -> set[int]:
    """Validate a consecutive numbered run with one or two empty opening chapters.

    Require at least four substantial chapter bodies, including the final body
    (which the renderer's inter-heading detector cannot use as evidence).
    """
    chapters = [(j, idx, ordinal) for j, (idx, ordinal, seq) in enumerate(headings)
                if seq is not None and seq[1] == "numbered"]
    if len(chapters) < 5 or chapters[0][2] not in (1, 2, 3, 4, 5):
        return set()
    separators = set()
    sizes = []
    for k, (j, idx, ordinal) in enumerate(chapters):
        if k and ordinal != chapters[k - 1][2] + 1:
            return set()
        match = _NUMBERED_TITLE_RE.fullmatch(lines[idx].strip())
        assert match is not None
        separators.add(match.group(2))
        end = headings[j + 1][0] if j + 1 < len(headings) else len(lines)
        sizes.append(sum(len(line.strip()) for line in lines[idx + 1:end]))
    empty = next((i for i, size in enumerate(sizes) if size), len(sizes))
    if (len(separators) == 1 and 1 <= empty <= 2 and len(sizes) - empty >= 4
            and all(size >= 150 for size in sizes[empty:])):
        return {idx for _, idx, _ in chapters}
    return set()


def _chapters(lines: Sequence[str], *, allow_long_dirty: bool = False) -> list[_Chapter]:
    headings = _collect_headings(lines, set(), allow_long_dirty=allow_long_dirty)
    # Explicit chapter ordinals take precedence over numbered lists in prose.
    if not any(ordinal is not None for _, ordinal, _ in headings):
        candidates = _numbered_candidates(lines)
        provisional = _collect_headings(lines, candidates, allow_long_dirty=allow_long_dirty)
        toc_end = _toc_end(lines, provisional)
        offset = provisional[toc_end][0] if toc_end else 0
        # Validate after TOC exclusion, without changing the renderer detector.
        numbered = {i + offset for i in (detect_numbered_scheme(list(lines[offset:])) or set())}
        if not numbered <= candidates:
            numbered = set()
        numbered |= _empty_numbered_prefix(lines, provisional[toc_end:])
        headings = _collect_headings(lines, numbered, allow_long_dirty=allow_long_dirty)
        if numbered and toc_end:
            headings = [heading for heading in headings if heading[0] >= offset]
        else:
            headings = headings[_toc_end(lines, headings):]
    else:
        headings = headings[_toc_end(lines, headings):]

    return [
        _Chapter(ordinal, seq, idx + 1, headings[j + 1][0] if j + 1 < len(headings) else len(lines))
        for j, (idx, ordinal, seq) in enumerate(headings)
        if seq is None or seq[1] != "volume"
    ]


def _missing_ranges(chapters: Sequence[_Chapter]) -> tuple[str, ...]:
    ranges: list[str] = []
    numbered = [chapter for chapter in chapters if chapter.ordinal is not None]
    prev: int | None = None
    sequence = None
    for i, chapter in enumerate(numbered):
        ordinal = chapter.ordinal
        assert ordinal is not None
        if chapter.sequence != sequence:
            prev = None
            sequence = chapter.sequence
        if prev is not None and ordinal != prev + 1:
            # A lone outlier may occupy a real chapter slot. If the next
            # heading resumes the old progression, don't invent a gap for it.
            nxt = numbered[i + 1] if i + 1 < len(numbered) else None
            next_ord = nxt.ordinal if nxt is not None and nxt.sequence == sequence else None
            if (next_ord is not None and prev < next_ord <= prev + 3
                    and not prev < ordinal < next_ord):
                prev = next_ord - 1
                continue
            jump = ordinal - prev
            after = numbered[i + 2] if i + 2 < len(numbered) else None
            sustained = (next_ord in (ordinal + 1, ordinal + 2)
                         or (next_ord is not None and next_ord > ordinal
                             and after is not None and after.sequence == sequence
                             and after.ordinal > next_ord))
            if jump > 1 and (jump <= 50 or sustained):
                ranges.append(f"{prev + 1}-{ordinal - 1}" if jump > 2 else str(prev + 1))
        prev = ordinal
    return tuple(ranges)


def _vocabulary(text: str) -> set[str]:
    terms: set[str] = set()
    for match in _WORD_RE.finditer(text):
        word = match.group()
        if word.isascii():
            terms.add(word.lower())
        else:
            terms.update(word[i:i + 2] for i in range(len(word) - 1))
    return terms


@dataclass(frozen=True)
class _Fingerprint:
    terms: set[str]
    domains: tuple[int, ...]
    length: int

    @classmethod
    def from_text(cls, text: str) -> _Fingerprint:
        return cls(_vocabulary(text), tuple(len(set(p.findall(text))) for p in _DOMAINS), len(text))


def _is_splice(current: _Fingerprint, history: Sequence[_Fingerprint], vocab: Counter[str],
               *, min_history: int = _MIN_HISTORY) -> bool:
    if len(history) < min_history or len(current.terms) < 8:
        return False
    # Compare to the entire recent vocabulary, not just the preceding chapter.
    # Ordinary scene changes should usually share some of these bigrams.
    if sum(term in vocab for term in current.terms) / len(current.terms) > 0.08:
        return False
    domain_counts = [sum(ch.domains[i] > 0 for ch in history) for i in range(len(_DOMAINS))]
    stable_domain = max(domain_counts) >= 0.6 * len(history)
    foreign_domain = any(hits >= 2 and count <= 0.1 * len(history)
                         for hits, count in zip(current.domains, domain_counts))
    if stable_domain and foreign_domain:
        return True

    # Domain-independent fallback for a radically different chapter length,
    # but only where recent chapters have demonstrably recurring vocabulary.
    typical_length = median(ch.length for ch in history)
    if typical_length < 100 or current.length < 100:
        return False
    if not (current.length > 4 * typical_length or current.length < typical_length / 5):
        return False
    coherent = sum(
        bool(ch.terms) and sum(vocab[t] >= 2 for t in ch.terms) / len(ch.terms) >= 0.2
        for ch in history
    ) >= 0.8 * len(history)
    return coherent


def _chapter_unit(ch: _Chapter) -> str | None:
    return ch.sequence[1] if ch.sequence is not None else None


def _heading_prefix_key(norm_title: str) -> str:
    end = chapter_heading_prefix_end(norm_title, allow_long_dirty=True)
    return norm_title[:end].strip() if end > 0 else ""


def _heading_compat(
    ch: _Chapter,
    ch_norm: str,
    ch_prefix: str,
    pre: _Chapter,
    pre_norm: str,
    pre_prefix: str,
) -> int:
    if ch.ordinal is not None or pre.ordinal is not None:
        if ch.ordinal == pre.ordinal and _chapter_unit(ch) == _chapter_unit(pre):
            return 3 if ch_norm == pre_norm else 2
        return 0
    if ch_norm == pre_norm:
        return 3
    if ch_prefix and pre_prefix and ch_prefix == pre_prefix:
        return 1
    return 0


def _align_source_chapters(
    chapters: Sequence[_Chapter],
    lines: Sequence[str],
    pre_chapters: Sequence[_Chapter],
    source_lines: Sequence[str],
) -> list[tuple[int, _Chapter]]:
    if not chapters or not pre_chapters:
        return []
    ch_norms = [_normalize_heading_for_align(lines[ch.start - 1]) for ch in chapters]
    ch_prefixes = [_heading_prefix_key(t) for t in ch_norms]
    pre_norms = [_normalize_heading_for_align(source_lines[pre.start - 1]) for pre in pre_chapters]
    pre_prefixes = [_heading_prefix_key(t) for t in pre_norms]

    if len(pre_chapters) == len(chapters) and all(
        _heading_compat(chapters[i], ch_norms[i], ch_prefixes[i], pre_chapters[i], pre_norms[i], pre_prefixes[i]) > 0
        for i in range(len(chapters))
    ):
        return list(enumerate(pre_chapters))

    # Index pre-wash chapters by ordinal or normalized heading for O((N+M) log M)
    # global monotonic alignment that prefers body-matching / substantial real
    # chapters over empty or ad-only TOC entries while preserving relative order.
    by_ord: dict[tuple[str | None, int], list[int]] = {}
    by_norm: dict[str, list[int]] = {}
    by_prefix: dict[str, list[int]] = {}
    pre_bodies: list[str] = []
    pre_cjks: list[str] = []
    pre_substantial: list[bool] = []
    for j, pre in enumerate(pre_chapters):
        if pre.ordinal is not None:
            by_ord.setdefault((_chapter_unit(pre), pre.ordinal), []).append(j)
        else:
            by_norm.setdefault(pre_norms[j], []).append(j)
            if pre_prefixes[j]:
                by_prefix.setdefault(pre_prefixes[j], []).append(j)
        pb_stripped = [ln.strip() for ln in source_lines[pre.start:pre.end] if ln.strip()]
        pb = "".join(pb_stripped)
        pb_lines = "\n".join(pb_stripped)
        pb_cjk = "".join(_CJK_ONLY_RE.findall(pb[:800]))
        pre_bodies.append(pb)
        pre_cjks.append(pb_cjk)
        pre_substantial.append(
            bool(_STUB_RE.search(pb))
            or _is_tail_truncated(pb_lines)
            or (len(pb) >= 50 and (len(pb_cjk) >= 20 or ("://" not in pb and "www." not in pb.lower())))
        )

    n_ch = len(chapters)
    n_pre = len(pre_chapters)
    shift = n_pre - n_ch
    bit: list[tuple[int, int, int]] = [(0, 0, -1)] * (n_pre + 1)

    def bit_query(pos: int) -> tuple[int, int, int]:
        best = (0, 0, -1)
        idx = pos
        while idx > 0:
            if bit[idx] > best:
                best = bit[idx]
            idx -= idx & -idx
        return best

    def bit_update(pos: int, val: tuple[int, int, int]) -> None:
        idx = pos + 1
        while idx <= n_pre:
            if val > bit[idx]:
                bit[idx] = val
            idx += idx & -idx

    nodes: list[tuple[int, int, int]] = []
    global_best = (0, 0, -1)
    for i, ch in enumerate(chapters):
        if ch.ordinal is not None:
            cands = list(by_ord.get((_chapter_unit(ch), ch.ordinal), ()))
        else:
            seen_j: set[int] = set()
            cands = []
            for j in by_norm.get(ch_norms[i], ()):
                if j not in seen_j:
                    seen_j.add(j)
                    cands.append(j)
            if ch_prefixes[i]:
                for j in by_prefix.get(ch_prefixes[i], ()):
                    if j not in seen_j:
                        seen_j.add(j)
                        cands.append(j)
            cands.sort()
        if not cands:
            continue
        if len(cands) > 40:
            near_head = sorted(cands, key=lambda j: abs(j - i))[:20]
            near_tail = sorted(cands, key=lambda j: abs(j - (i + shift)))[:20]
            cands = sorted(set(near_head) | set(near_tail))

        cb = "".join(ln.strip() for ln in lines[ch.start:ch.end])
        c_cjk = "".join(_CJK_ONLY_RE.findall(cb[:600]))
        use_cjk = len(c_cjk) >= 6
        if use_cjk:
            probes = [c_cjk[:8]]
            if len(c_cjk) >= 24:
                mid = len(c_cjk) // 2
                probes.append(c_cjk[mid : mid + 8])
        elif len(cb) >= 6:
            probes = [cb[:12]]
        else:
            probes = []

        for j in reversed(cands):
            pre = pre_chapters[j]
            tier = _heading_compat(ch, ch_norms[i], ch_prefixes[i], pre, pre_norms[j], pre_prefixes[j])
            if tier <= 0:
                continue
            seq_bonus = 10 if ch.sequence == pre.sequence else 0
            haystack = pre_cjks[j] if use_cjk else pre_bodies[j]
            probe_bonus = 2000 if (probes and any(p in haystack for p in probes)) else 0
            subst_bonus = 500 if pre_substantial[j] else 0
            weight = 10_000 + tier * 100 + seq_bonus + probe_bonus + subst_bonus
            prev_score, prev_sum_j, prev_node = bit_query(j)
            node_id = len(nodes)
            nodes.append((i, j, prev_node))
            cand_val = (prev_score + weight, prev_sum_j + j, node_id)
            bit_update(j, cand_val)
            if cand_val > global_best:
                global_best = cand_val

    aligned: list[tuple[int, _Chapter]] = []
    cur_node = global_best[2]
    while cur_node >= 0:
        ci, pj, cur_node = nodes[cur_node]
        aligned.append((ci, pre_chapters[pj]))
    aligned.reverse()
    return aligned


def analyze_chapter_health(
    lines: Sequence[str],
    *,
    source_lines: Sequence[str] | None = None,
) -> ChapterHealthSummary:
    """Scan chapter bodies; report zero-based chapter indices (not printed ordinals).

    Volume headings and preamble text are not chapters. Suspicion is advisory
    only: neither the input nor any chapter body is changed. When ``source_lines``
    is provided, pre-wash stub and tail-truncation markers are preserved so
    removing boilerplate cannot mask missing chapter content.
    """
    chapters = _chapters(lines)
    stubs: list[int] = []
    truncated: list[int] = []
    giants: list[int] = []
    splices: list[int] = []
    history: deque[_Fingerprint] = deque()
    vocab: Counter[str] = Counter()
    pending_arc: list[_Fingerprint] = []
    min_history = _MIN_HISTORY

    def remember(fingerprint: _Fingerprint) -> None:
        if len(history) == _HISTORY_SIZE:
            for term in history.popleft().terms:
                vocab[term] -= 1
                if vocab[term] == 0:
                    del vocab[term]
        history.append(fingerprint)
        vocab.update(fingerprint.terms)

    for i, chapter in enumerate(chapters):
        stripped_lines = [line.strip() for line in lines[chapter.start:chapter.end] if line.strip()]
        body = "".join(stripped_lines)
        line_body = "\n".join(stripped_lines)
        size = len(body)
        if size < 50 or (size < 400 and _STUB_RE.search(body)):
            stubs.append(i)
        if _is_tail_truncated(line_body):
            truncated.append(i)
        if size > 30000:
            giants.append(i)

        if _INTERLUDE_RE.search(lines[chapter.start - 1]):
            pending_arc.clear()
            continue
        fingerprint = _Fingerprint.from_text(body)
        if _is_splice(fingerprint, list(history), vocab, min_history=min_history):
            splices.append(i)
            # Require substantial pairwise vocabulary overlap, not merely a
            # shared domain or overlap with the union of unrelated chapters.
            if not all(len(fingerprint.terms & other.terms) >= max(
                8, 0.2 * max(len(fingerprint.terms), len(other.terms))) for other in pending_arc):
                pending_arc.clear()
            pending_arc.append(fingerprint)
            if len(pending_arc) >= 3:
                history.clear()
                vocab.clear()
                for member in pending_arc:
                    remember(member)
                min_history = len(pending_arc)
                pending_arc.clear()
                # Keep the original transition alerts as advisory evidence;
                # later chapters are compared to this coherent new arc.
        else:
            pending_arc.clear()
            # Ignore empty chapters and boilerplate-only placeholders as evidence.
            if fingerprint.terms and not _STUB_RE.search(body):
                remember(fingerprint)

    if source_lines is not None and chapters:
        pre_chapters = _chapters(source_lines, allow_long_dirty=True)
        stub_set = set(stubs)
        trunc_set = set(truncated)
        for i, pre_ch in _align_source_chapters(chapters, lines, pre_chapters, source_lines):
            pre_stripped = [line.strip() for line in source_lines[pre_ch.start:pre_ch.end] if line.strip()]
            pre_body = "".join(pre_stripped)
            pre_line_body = "\n".join(pre_stripped)
            if len(pre_body) < 400 and _STUB_RE.search(pre_body):
                stub_set.add(i)
            if _is_tail_truncated(pre_line_body):
                trunc_set.add(i)
        stubs = sorted(stub_set)
        truncated = sorted(trunc_set)

    return ChapterHealthSummary(len(chapters), tuple(stubs), tuple(truncated), tuple(giants),
                                _missing_ranges(chapters), tuple(splices))
