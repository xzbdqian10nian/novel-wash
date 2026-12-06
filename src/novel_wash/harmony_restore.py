"""Layer 3b: Censored placeholder (`**` / `〇〇`) slot restoration.

Provides deterministic dictionary + strict slot-only invariance restoration as Python `EditOp`s.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from .edit_log import EditOp
from .llm_client import RouterConfigError

PLACE_RE = re.compile(r"\*{2,}|[〇○]{2}")
CJK_ONE_RE = re.compile(r"[\u3400-\u9fff]")
CHINESE_YEAR_RE = re.compile(
    r"[一二三四五六七八九][〇○零一二三四五六七八九]{2,}年"
    r"|[一二三四五六七八九][〇○零一二三四五六七八九]{3}"
)
ICHING_HEXAGRAM_RE = re.compile(r"[\u4dc0-\u4dff]")
HEXAGRAM_DIAGRAM_LINE_RE = re.compile(r"[\u4dc0-\u4dff\s*〇○+\-_=.~—–─━·•]+")
HEXAGRAM_ADJACENT_SLOT_RE = re.compile(
    r"[\u4dc0-\u4dff]\s*(?:\*{2,}|[〇○]{2})|(?:\*{2,}|[〇○]{2})\s*[\u4dc0-\u4dff]"
)
SCENE_DIVIDER_RE = re.compile(
    r"[+\-_=.~—–─━·•\s]*\*{2,}(?:[+\-_=.~—–─━·•\s]+\*{2,})*[+\-_=.~—–─━·•\s]*"
)
MARKDOWN_EMPHASIS_RE = re.compile(
    r"(?<!\*)(\*{2,3})(?!\*)([^\s*，。！？；、](?:[^*\r\n，。！？；、]{0,18}[^\s*，。！？；、])?)\1(?!\*)"
)
_DANGLING_EMPHASIS_START = frozenset("的得地了着过和与及或把被让给向从往")
_DANGLING_EMPHASIS_END = frozenset("的得地把被向从往")
_EMPHASIS_BANNED_INNER = frozenset(
    {
        "和",
        "与",
        "及",
        "或",
        "跟",
        "同",
        "还有",
        "以及",
        "还是",
        "或者",
        "并且",
        "而且",
        "的",
        "得",
        "地",
        "了",
        "着",
        "过",
        "在",
        "是",
        "被",
        "把",
        "将",
        "对",
        "向",
        "从",
        "到",
        "给",
        "让",
        "叫",
        "比",
        "而",
        "且",
        "又",
        "也",
        "还",
        "都",
        "就",
        "才",
        "却",
        "但",
        "之",
        "我",
        "你",
        "他",
        "她",
        "它",
        "我们",
        "你们",
        "他们",
        "她们",
    }
)
_PROMPT_CONTROL_TAG_RE = re.compile(r"\[\s*((?:[Ll]\s*\d+)|(?:[Cc][Tt][Xx]))\s*\]")

_P = r"(?:\*{2,}|[〇○]{2})"

KNOWN_RESTORE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(rf"突{_P}况"), "突发状况"),
    (re.compile(rf"感{_P}彩"), "感情色彩"),
    (re.compile(rf"双{_P}错"), "双剑交错"),
    (re.compile(rf"男{_P}望"), "男性欲望"),
    (re.compile(rf"水{_P}融"), "水乳交融"),
    (re.compile(rf"长{_P}女"), "长幼男女"),
    (re.compile(rf"纵{_P}欲"), "纵情纵欲"),
    (re.compile(rf"奸夫{_P}"), "奸夫淫妇"),
    (re.compile(rf"情情{_P}"), "情情爱爱"),
    (re.compile(rf"雪{_P}腻"), "雪白细腻"),
    (re.compile(rf"雪{_P}肉"), "雪白嫩肉"),
    (re.compile(rf"雪{_P}团"), "雪乳团"),
    (re.compile(rf"纯{_P}净"), "纯洁干净"),
    (re.compile(rf"畅{_P}"), "畅快感"),
    (re.compile(rf"爽{_P}"), "爽快感"),
    (re.compile(rf"锦{_P}燕"), "锦玉飞燕"),
    (re.compile(rf"秋{_P}近"), "秋季临近"),
    (re.compile(rf"所想{_P}行"), "所想即行"),
    (re.compile(rf"摸了{_P}口"), "摸了摸胸口"),
    (re.compile(rf"随{_P}谈"), "随意畅谈"),
    (re.compile(rf"来一{_P}感"), "来一场情感"),
    (re.compile(rf"双{_P}叠"), "双脚交叠"),
    (re.compile(rf"气吞{_P}"), "气吞山河"),
    (re.compile(rf"昏{_P}、"), "昏睡药、"),
    (re.compile(rf"{_P}之欢"), "鱼水之欢"),
    (re.compile(rf"{_P}大发"), "兽性大发"),
    (re.compile(rf"被{_P}绑起来"), "被五花大绑起来"),
    (re.compile(rf"那{_P}绑"), "那绳索绑"),
    (re.compile(rf"聊以{_P}"), "聊以自慰"),
    (re.compile(rf"嫩{_P}滑"), "嫩白细滑"),
    (re.compile(rf"雪{_P}嫩"), "雪白粉嫩"),
]

BANNED_FILLS = {"情况", "关系", "咬", "那个", "这样", "那样", "什么", "这个"}


def _spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return not (a_end <= b_start or a_start >= b_end)


def _known_pattern_slot_spans(line: str, excluded_spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    slots: list[tuple[int, int]] = []
    for pat, _ in KNOWN_RESTORE_PATTERNS:
        for m in pat.finditer(line):
            sub_match = PLACE_RE.search(m.group())
            if not sub_match:
                continue
            st = m.start() + sub_match.start()
            en = m.start() + sub_match.end()
            if not any(_spans_overlap(st, en, es, ee) for es, ee in excluded_spans):
                slots.append((st, en))
    return slots


def _is_valid_markdown_emphasis(
    line: str,
    start: int,
    end: int,
    inner: str,
    delim_len: int,
    known_slots: list[tuple[int, int]],
) -> bool:
    if not inner or not re.search(r"[\w]", inner):
        return False
    if inner in _EMPHASIS_BANNED_INNER:
        return False
    if inner[0] in _DANGLING_EMPHASIS_START or inner[-1] in _DANGLING_EMPHASIS_END:
        return False
    open_st, open_en = start, start + delim_len
    close_st, close_en = end - delim_len, end
    if any(
        _spans_overlap(open_st, open_en, ks, ke) or _spans_overlap(close_st, close_en, ks, ke)
        for ks, ke in known_slots
    ):
        return False
    left_ch = line[start - 1] if start > 0 else ""
    right_ch = line[end] if end < len(line) else ""
    left_is_cjk = bool(left_ch and CJK_ONE_RE.match(left_ch))
    right_is_cjk = bool(right_ch and CJK_ONE_RE.match(right_ch))
    if left_is_cjk and right_is_cjk:
        return False
    return True


def _protected_spans(line: str) -> list[tuple[int, int]]:
    """Return spans (Chinese years, hexagram-adjacent slots, inline markdown emphasis) never treated as censored slots."""
    spans: list[tuple[int, int]] = [(m.start(), m.end()) for m in CHINESE_YEAR_RE.finditer(line)]
    if ICHING_HEXAGRAM_RE.search(line):
        spans.extend((m.start(), m.end()) for m in HEXAGRAM_ADJACENT_SLOT_RE.finditer(line))
    known_slots = _known_pattern_slot_spans(line, spans)
    pos = 0
    line_len = len(line)
    while pos < line_len:
        m = MARKDOWN_EMPHASIS_RE.search(line, pos)
        if m is None:
            break
        delim_len = len(m.group(1))
        inner = m.group(2)
        if _is_valid_markdown_emphasis(line, m.start(), m.end(), inner, delim_len, known_slots):
            spans.append((m.start(), m.end()))
            pos = m.end()
        else:
            pos = max(pos + 1, m.end() - delim_len)
    return spans


def _is_hexagram_only_line(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped and ICHING_HEXAGRAM_RE.search(stripped) and HEXAGRAM_DIAGRAM_LINE_RE.fullmatch(stripped))


def _unprotected_placeholder_spans(line: str) -> list[tuple[int, int]]:
    if not line or _is_hexagram_only_line(line) or SCENE_DIVIDER_RE.fullmatch(line.strip()):
        return []
    protected = _protected_spans(line)
    return [
        (m.start(), m.end())
        for m in PLACE_RE.finditer(line)
        if not any(_spans_overlap(m.start(), m.end(), ps, pe) for ps, pe in protected)
    ]


def _split_by_spans(text: str, spans: list[tuple[int, int]]) -> list[str]:
    parts: list[str] = []
    cur = 0
    for st, en in spans:
        parts.append(text[cur:st])
        cur = en
    parts.append(text[cur:])
    return parts


def _sanitize_ctx_text(text: str, *, escape_markers: bool = True) -> str:
    if escape_markers:
        text = text.replace("⟦", "〖").replace("⟧", "〗")
    flat = re.sub(r"[\r\n\u2028\u2029]+", " ", text).strip()
    return _PROMPT_CONTROL_TAG_RE.sub(r"［\1］", flat)


def has_placeholder(s: str) -> bool:
    return bool(PLACE_RE.search(s))


def leftover_count(s: str) -> int:
    return len(_unprotected_placeholder_spans(s))


def is_fill_word(w: str) -> bool:
    return bool(re.fullmatch(r"[\u3400-\u9fff]{1,4}", w or ""))


def is_book_title(line: str) -> bool:
    spans = _unprotected_placeholder_spans(line)
    if not spans:
        return False
    for m in re.finditer(r"《[^》]*》", line):
        if any(m.start() < st and en < m.end() for st, en in spans):
            return True
    return False


def is_uncertain_proper(line: str) -> bool:
    spans = _unprotected_placeholder_spans(line)
    if not spans:
        return False
    span_starts = {st for st, _ in spans}
    for m in re.finditer(r"[颗枚株门本座]\s*([*〇○]{2})", line):
        if m.start(1) in span_starts:
            return True
    if "毒" in line:
        for m in re.finditer(r"[乃则若]是\s*([*〇○]{2})", line):
            if m.start(1) in span_starts:
                return True
    return False


def is_false_positive(line: str) -> bool:
    if not has_placeholder(line):
        return True
    if _is_hexagram_only_line(line):
        return True
    if SCENE_DIVIDER_RE.fullmatch(line.strip()):
        return True
    spans = _unprotected_placeholder_spans(line)
    if not spans:
        return True
    has_unprotected_star = any(line[st] == "*" for st, _ in spans)
    if re.search(r"特[〇○]{2}", line) and not has_unprotected_star:
        return True
    if re.search(r"[的把了]\s*[〇○]{2}", line) and not has_unprotected_star:
        return True
    if re.search(r"[xX]{2,}", line) and not has_unprotected_star:
        return True
    if re.search(r"口口相传|一口口|口水", line) and not has_unprotected_star:
        return True
    return False


def classify_line(line: str) -> str:
    if not has_placeholder(line):
        return "none"
    if is_false_positive(line):
        return "false_positive"
    if is_book_title(line):
        return "book_title"
    if leftover_count(line) >= 3:
        return "multi_slot"
    if is_uncertain_proper(line):
        return "proper"
    return "fill"


def _is_stacked_fill(word: str, left: str, right: str) -> bool:
    last_l = left[-1:]
    first_r = right[:1]
    if last_l and CJK_ONE_RE.match(last_l) and word[0] == last_l:
        return True
    if first_r and CJK_ONE_RE.match(first_r) and word[-1] == first_r:
        return True
    return False


def _is_banned_fill(word: str, left: str) -> bool:
    if word in BANNED_FILLS:
        return True
    if word == "东西" and not left.endswith("的"):
        return True
    return False


def fills_ok(prev: str, words: list[str]) -> bool:
    spans = _unprotected_placeholder_spans(prev)
    parts = _split_by_spans(prev, spans)
    slots = len(spans)
    if len(words) < slots:
        return False
    for i in range(slots):
        w = words[i]
        if not is_fill_word(w):
            return False
        if _is_stacked_fill(w, parts[i], parts[i + 1]):
            return False
        if _is_banned_fill(w, parts[i]):
            return False
    return True


def apply_fills(prev: str, fills: list[str]) -> str | None:
    """Slot-only stitching: guarantees characters outside unprotected `**` / `〇〇` are untouched."""
    spans = _unprotected_placeholder_spans(prev)
    slots = len(spans)
    if not slots or len(fills) < slots:
        return None
    words = fills[:slots]
    if not fills_ok(prev, words):
        return None
    parts = _split_by_spans(prev, spans)
    out_chunks: list[str] = []
    for i, w in enumerate(words):
        out_chunks.append(parts[i])
        out_chunks.append(w)
    out_chunks.append(parts[-1])
    nxt = "".join(out_chunks)
    return nxt if leftover_count(nxt) < leftover_count(prev) else None


def accept_restore(prev: str, nxt: str) -> str | None:
    """Verify a full-line restore string matches `prev` everywhere outside unprotected slot spans."""
    t = nxt.replace("\r", "").rstrip()
    if not t or t == prev:
        return None
    spans = _unprotected_placeholder_spans(prev)
    if not spans:
        return None
    parts = _split_by_spans(prev, spans)
    if len(parts) < 2:
        return None
    extracted: list[str] = []
    rest = t
    for i, p in enumerate(parts):
        if i == 0:
            if not rest.startswith(p):
                return None
            rest = rest[len(p) :]
            continue
        if len(p) == 0:
            if not is_fill_word(rest):
                return None
            extracted.append(rest)
            rest = ""
            continue
        idx = rest.find(p)
        if idx < 1 or idx > 4:
            return None
        filled = rest[:idx]
        if not is_fill_word(filled):
            return None
        extracted.append(filled)
        rest = rest[idx + len(p) :]
    if rest != "":
        return None
    if leftover_count(t) >= leftover_count(prev):
        return None
    if not fills_ok(prev, extracted):
        return None
    return t


def restore_known_slots(
    lines: list[str],
    skip_lines: set[int] | None = None,
    llm_fill: Callable[[str, str], str] | None = None,
    *,
    max_llm_lines: int | None = None,
    stats_out: dict[str, Any] | None = None,
) -> list[EditOp]:
    """Produce slot-level EditOps (`op="sub"`, `tier="harmony"`) for `**` / `〇〇` placeholders.

    Only generates edits for unambiguous dictionary hits (plus optional batched slot-only LLM fills).
    When `max_llm_lines` is `None` (default), all candidate lines are processed without silent truncation.
    """
    skip = skip_lines or set()
    edits: list[EditOp] = []
    all_llm_candidates: list[tuple[int, str, list[tuple[int, int]]]] = []
    uncovered_slot_lines = 0

    for line_num, line in enumerate(lines, start=1):
        if line_num in skip or classify_line(line) != "fill":
            continue
        unprotected_spans = _unprotected_placeholder_spans(line)
        if not unprotected_spans:
            continue
        unprotected_set = set(unprotected_spans)

        # Step 1: Collect ALL deterministic known pattern candidates; only auto-approve when overlapping matches agree.
        raw_candidates: list[tuple[int, int, str]] = []
        for pat, full_repl in KNOWN_RESTORE_PATTERNS:
            for m in pat.finditer(line):
                sub_match = PLACE_RE.search(m.group())
                if not sub_match:
                    continue
                slot_start = m.start() + sub_match.start()
                slot_end = m.start() + sub_match.end()
                if (slot_start, slot_end) not in unprotected_set:
                    continue
                prefix_len = sub_match.start()
                suffix_len = len(m.group()) - sub_match.end()
                fill_word = full_repl[prefix_len : len(full_repl) - suffix_len if suffix_len else None]
                if not is_fill_word(fill_word):
                    continue
                raw_candidates.append((slot_start, slot_end, fill_word))

        covered_slots: set[tuple[int, int]] = set()
        for slot_start, slot_end, fill_word in raw_candidates:
            if (slot_start, slot_end) in covered_slots:
                continue
            overlapping = [
                cand for cand in raw_candidates if _spans_overlap(slot_start, slot_end, cand[0], cand[1])
            ]
            # Fail closed on conflicting overlapping templates: leave slot uncovered for LLM instead of picking arbitrarily.
            if any(cand != (slot_start, slot_end, fill_word) for cand in overlapping):
                continue
            edits.append(
                EditOp(
                    line=line_num,
                    start=slot_start,
                    end=slot_end,
                    op="sub",
                    before=line[slot_start:slot_end],
                    after=fill_word,
                    tier="harmony",
                    reason="known_harmony_patch",
                    source="rule:harmony_restore",
                    status="approved",
                )
            )
            covered_slots.add((slot_start, slot_end))

        # Track remaining uncovered slots even when llm_fill is None
        rem_slots = [
            (st, en)
            for st, en in unprotected_spans
            if not any(_spans_overlap(st, en, cs, ce) for cs, ce in covered_slots)
        ]
        if rem_slots:
            uncovered_slot_lines += 1
            if llm_fill is not None:
                all_llm_candidates.append((line_num, line, rem_slots))

    candidate_lines = len(all_llm_candidates)
    if max_llm_lines is not None:
        cap = max(0, int(max_llm_lines))
        llm_candidates = all_llm_candidates[:cap]
        truncated_lines = max(0, candidate_lines - len(llm_candidates))
    else:
        llm_candidates = all_llm_candidates
        truncated_lines = 0

    processed_lines = 0
    failed_batches = 0
    rejected_fills = 0

    # Optional batched slot-only LLM fill
    if llm_fill is not None and llm_candidates:
        sys_prompt = (
            "你是中文网文被屏蔽词还原器。每行用 ⟦SLOTk⟧ 标出了被平台打码成 ** 或 〇〇 的位置。\n"
            "请结合上下文，为每个槽位输出 1 个 1~4 字最准确的简体汉字还原词。不要输出整句。\n"
            "严格输出 JSON，每行有几个 ⟦SLOT⟧ 槽位就输出几个词（键为 \"L行号\"）：{\"L行号\":[\"词1\",...]}"
        )
        batch_size = 20
        for b_start in range(0, len(llm_candidates), batch_size):
            batch = llm_candidates[b_start : b_start + batch_size]
            prompt_items = []
            for ln, line, slots in batch:
                ctx_prev = _sanitize_ctx_text(lines[ln - 2])[:60] if ln >= 2 else ""
                # Tag slots
                marked = []
                cur = 0
                for si, (st, en) in enumerate(slots, start=1):
                    marked.append(line[cur:st].replace("⟦", "〖").replace("⟧", "〗"))
                    marked.append(f"⟦SLOT{si}⟧")
                    cur = en
                marked.append(line[cur:].replace("⟦", "〖").replace("⟧", "〗"))
                prompt_items.append(f"[ctx] {ctx_prev}\n[L{ln}] {_sanitize_ctx_text(''.join(marked), escape_markers=False)}")
            try:
                raw = llm_fill(sys_prompt, "\n".join(prompt_items))
            except RouterConfigError:
                raise
            except Exception:
                failed_batches += 1
                continue
            if not isinstance(raw, str):
                failed_batches += 1
                continue
            s = raw.strip()
            lo, hi = s.find("{"), s.rfind("}")
            if lo < 0 or hi <= lo:
                failed_batches += 1
                continue
            try:
                parsed = json.loads(s[lo : hi + 1])
            except Exception:
                failed_batches += 1
                continue
            if not isinstance(parsed, dict):
                failed_batches += 1
                continue

            batch_missing = 0
            for ln, line, slots in batch:
                fills = parsed.get(f"L{ln}")
                if fills is None:
                    fills = parsed.get(str(ln))
                if not isinstance(fills, list) or len(fills) < len(slots):
                    batch_missing += 1
                    continue
                line_accepted = 0
                for (st, en), word in zip(slots, fills):
                    w = str(word).strip()
                    left = line[max(0, st - 2) : st]
                    right = line[en : en + 2]
                    if is_fill_word(w) and not _is_stacked_fill(w, left, right) and not _is_banned_fill(w, left):
                        line_accepted += 1
                        edits.append(
                            EditOp(
                                line=ln,
                                start=st,
                                end=en,
                                op="sub",
                                before=line[st:en],
                                after=w,
                                tier="harmony",
                                reason="llm_harmony_slot_fill",
                                source="llm:harmony_restore",
                                status="approved",
                                confidence=0.85,
                            )
                        )
                    else:
                        rejected_fills += 1
                if line_accepted == len(slots):
                    processed_lines += 1
            if batch_missing > 0:
                failed_batches += 1

    if stats_out is not None:
        stats_out.update(
            {
                "candidate_lines": candidate_lines,
                "uncovered_slot_lines": uncovered_slot_lines,
                "processed_lines": processed_lines,
                "truncated_lines": truncated_lines,
                "failed_batches": failed_batches,
                "rejected_fills": rejected_fills,
                "incomplete": bool(
                    failed_batches > 0
                    or truncated_lines > 0
                    or rejected_fills > 0
                    or processed_lines < candidate_lines
                    or (llm_fill is None and uncovered_slot_lines > 0)
                ),
            }
        )

    return edits
