"""Strict encoding detection and chunk-level fallback for Chinese web novels."""

from __future__ import annotations

import codecs
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from charset_normalizer import from_bytes

# Top ~350 high-frequency simplified Chinese characters + common Chinese punctuation
COMMON_ZH_SAMPLE = set(
    "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口东导器压志世金增争济阶油思术极交受联什认六共权收证改清己美再采转更单风切打白教速花带安场身车例真务具万每目至达走积示议声报斗完类八离华名确才科张信马节话米整空元况今集温传土许步群广石记需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连断深难近矿千周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精值号率族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属圆包火住调满县局照参红细引听该铁价严"
    "，。！？：“”‘’、《》；（）"
)


COMMON_ZH_TRAD_SAMPLE = set(
    "臺灣國學會體這個來時們說對過發後裡還開關見聽話書讀寫長門間實現無為與從經"
    "頭萬兩點樣種讓麼難動東車風雲龍馬鳥魚愛親聲鄉廣場萬歲麗夢慶歡樂義氣戰軍"
    "師醫藥電腦網線級總統領區條變處選擇應該覺認識記憶問題顏色傳統簡單鴛鴦"
)
COMMON_ZH_SAMPLE |= COMMON_ZH_TRAD_SAMPLE | set("测试")
SAFE_ZH_ENCODINGS = ("utf-8", "gb18030", "gbk", "big5")
# GBK is already covered by GB18030 in the strict decoder.
_STRICT_ZH_ENCODINGS = ("utf-8", "gb18030", "big5")


@dataclass(frozen=True)
class DecodedFile:
    path: Path
    sha256: str
    encoding: str
    text: str
    lines: list[str]
    line_ending: str
    is_mixed: bool = False
    had_decode_errors: bool = False
    had_trailing_newline: bool = True


_NON_ASCII_RUN_RE = re.compile(r"[^\x00-\x7f]+")
_SCORE_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]")
_STRICT_CTRL_RE = re.compile(r"[\x00-\x08\x0e-\x1f]")
_PUA_RE = re.compile(r"[\ue000-\uf8ff]")


def _take_non_ascii(text: str, limit: int = 200_000) -> str:
    chunks: list[str] = []
    remaining = limit
    for m in _NON_ASCII_RUN_RE.finditer(text):
        s = m.group(0)
        if len(s) >= remaining:
            chunks.append(s[:remaining])
            break
        chunks.append(s)
        remaining -= len(s)
    return "".join(chunks)


def _score_decoded(text: str) -> float:
    if not text:
        return 0.0
    repl = text.count("\ufffd")
    ctrl = len(_SCORE_CTRL_RE.findall(text))
    non_ascii = _take_non_ascii(text, 200_000)
    if not non_ascii:
        return (-repl * 50.0 - ctrl * 30.0) / len(text)
    n = len(non_ascii)
    common = sum(1 for ch in non_ascii if ch in COMMON_ZH_SAMPLE)
    cjk_main = sum(1 for ch in non_ascii if "\u4e00" <= ch <= "\u9fff")
    cjk_ext = sum(1 for ch in non_ascii if "\u3400" <= ch <= "\u4dbf")
    emoji = sum(1 for ch in non_ascii if _is_emoji(ch))
    # PUA is neutral: it may be genuine font-obfuscated prose, not encoding evidence.
    return (common * 3.0 + cjk_main * 1.0 + emoji * 5.5 - cjk_ext * 1.5 - repl * 50.0 - ctrl * 30.0) / n


def _score_non_ascii(text: str) -> float:
    """Score only non-ASCII characters so ASCII padding cannot dilute encoding margins."""
    non_ascii = _take_non_ascii(text, 200_000)
    if not non_ascii:
        return 0.0
    n = len(non_ascii)
    repl = non_ascii.count("\ufffd")
    common = sum(1 for ch in non_ascii if ch in COMMON_ZH_SAMPLE)
    cjk_main = sum(1 for ch in non_ascii if "\u4e00" <= ch <= "\u9fff")
    cjk_ext = sum(1 for ch in non_ascii if "\u3400" <= ch <= "\u4dbf")
    emoji = sum(1 for ch in non_ascii if _is_emoji(ch))
    return (common * 3.0 + cjk_main * 1.0 + emoji * 5.5 - cjk_ext * 1.5 - repl * 50.0) / n


def _score_utf_candidate(text: str) -> float:
    """Score a BOM-less UTF-16/UTF-32 candidate without letting byte-swapped U+XX00 beat real ASCII."""
    if not text:
        return 0.0
    if len(text) <= 200_000:
        sample = text
    else:
        sample = text[:100_000] + _take_non_ascii(text[100_000:], 100_000)
    n = len(sample)
    total = 0.0
    for ch in sample:
        cp = ord(ch)
        if ch == "\ufffd":
            total -= 50.0
        elif cp < 32 and ch not in "\r\n\t":
            total -= 30.0
        elif ch in "\r\n\t" or 0x20 <= cp <= 0x7E:
            total += 1.5
        elif _is_emoji(ch):
            total += 4.0
        elif 0x4E00 <= cp <= 0x9FFF:
            if (cp & 0xFF) == 0 and ch != "一":
                total += 0.2
            elif ch in COMMON_ZH_SAMPLE:
                total += 4.0
            else:
                total += 2.2
        elif ch in COMMON_ZH_SAMPLE:
            total += 4.0
        elif 0x3400 <= cp <= 0x4DBF:
            total -= 1.5
    return total / n


def _detect_bom(raw: bytes) -> tuple[str | None, int]:
    if raw.startswith(b"\xff\xfe\x00\x00"):
        return "utf-32-le", 4
    if raw.startswith(b"\x00\x00\xfe\xff"):
        return "utf-32-be", 4
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig", 3
    if raw.startswith(b"\xff\xfe"):
        return "utf-16-le", 2
    if raw.startswith(b"\xfe\xff"):
        return "utf-16-be", 2
    return None, 0


def _is_emoji(ch: str) -> bool:
    # Genuine emoji / pictographs are positive UTF-8 evidence, not short Latin accidents.
    code = ord(ch)
    return 0x1F300 <= code <= 0x1FAFF or 0x2600 <= code <= 0x27BF


def _detect_bomless_utf_candidates(raw: bytes) -> list[str]:
    """Detect BOM-less UTF-32/UTF-16 candidates via full-buffer code-unit validation."""
    if len(raw) < 8 or b"\x00" not in raw:
        return []
    nul_count = raw.count(0)
    if nul_count < (3 if len(raw) <= 30 else 4):
        return []

    candidates: list[str] = []

    if len(raw) % 4 == 0:
        b0, b1, b2, b3 = raw[0::4], raw[1::4], raw[2::4], raw[3::4]
        has_quad_zero_run = b"\x00\x00\x00\x00" in raw

        def _has_aligned_nul_quad() -> bool:
            if not has_quad_zero_run:
                return False
            return any(raw[i : i + 4] == b"\x00\x00\x00\x00" for i in range(0, len(raw), 4))

        def _utf32_lane_ok(hi_zero: bytes, hi_plane: bytes) -> bool:
            if hi_zero.count(0) != len(hi_zero):
                return False
            bmp_count = hi_plane.count(0)
            if bmp_count < 2:
                return False
            if bmp_count != len(hi_plane) and max(hi_plane) > 0x10:
                return False
            return not _has_aligned_nul_quad()

        if _utf32_lane_ok(b3, b2):
            candidates.append("utf-32-le")
        if _utf32_lane_ok(b0, b1):
            candidates.append("utf-32-be")

    if len(raw) % 2 == 0:
        even, odd = raw[0::2], raw[1::2]
        total_units = len(even)

        def _utf16_ok(low: bytes, high: bytes) -> bool:
            ascii_units = 0
            cjk_zero_low_units = 0
            pos = high.find(0)
            while pos != -1:
                lo = low[pos]
                if lo == 0 or (lo < 0x20 and lo not in (0x09, 0x0A, 0x0D, 0x0B, 0x0C)):
                    return False
                if lo in (0x09, 0x0A, 0x0D) or 0x20 <= lo <= 0x7E:
                    ascii_units += 1
                pos = high.find(0, pos + 1)

            pos = low.find(0)
            while pos != -1:
                hi = high[pos]
                if hi == 0:
                    return False
                if 0x30 <= hi <= 0x9F:
                    cjk_zero_low_units += 1
                pos = low.find(0, pos + 1)

            return (
                ascii_units >= 4
                or (ascii_units >= 3 and ascii_units / total_units >= 0.20)
                or cjk_zero_low_units >= 4
            )

        if _utf16_ok(even, odd):
            candidates.append("utf-16-le")
        if _utf16_ok(odd, even):
            candidates.append("utf-16-be")

    return candidates


def _is_valid_bomless_utf_text(text: str) -> bool:
    if "\x00" in text:
        return False
    if _PUA_RE.search(text) is not None:
        return False
    if _STRICT_CTRL_RE.search(text) is not None:
        return False
    return _score_utf_candidate(text) > 0.0


def _is_single_sided_utf16(raw: bytes) -> bool:
    """Return True if NUL bytes appear strictly on one byte lane (zero NULs on the other lane)."""
    return (0 in raw[0::2]) != (0 in raw[1::2])


def _has_real_cjk_signal(text: str) -> bool:
    """Require >= 2 genuine Chinese Han characters ('一' or non-U+XX00 CJK main), not swapped ASCII."""
    hits = 0
    for ch in text:
        cp = ord(ch)
        if ch == "一" or (0x4E00 <= cp <= 0x9FFF and (cp & 0xFF) != 0):
            hits += 1
            if hits >= 2:
                return True
    return False


def split_physical_lines(text: str) -> list[str]:
    """Split only CRLF, LF and CR, without adding a final empty line."""
    if not text:
        return []
    lines = re.split(r"\r\n|\n|\r", text)
    if text.endswith(("\n", "\r")):
        lines.pop()
    return lines


_split_physical_lines = split_physical_lines


_PHYSICAL_BYTES_LINE_RE = re.compile(rb"[^\r\n]*(?:\r\n|\n|\r)|[^\r\n]+")


def _split_physical_bytes(raw: bytes) -> list[bytes]:
    """Split raw bytes only on CRLF, LF, or CR, preserving each line ending."""
    if not raw:
        return []
    return _PHYSICAL_BYTES_LINE_RE.findall(raw)


def _decode_line_best(
    b_line: bytes,
    *,
    legacy_prefer_enc: str | None = None,
) -> tuple[str, str | None]:
    """Decode one physical line using non-ASCII scoring; single source of truth for mixed detection and fallback."""
    if not any(b >= 0x80 for b in b_line):
        return b_line.decode("ascii"), None
    b_body = b_line.rstrip(b"\r\n")
    eol = b_line[len(b_body) :].decode("ascii")

    u8_t: str | None = None
    try:
        u8_t = b_body.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        pass

    best_legacy_t: str | None = None
    best_legacy_enc: str | None = None
    best_legacy_key: tuple[float, int, int] = (-1e9, -1, -1)
    for enc in ("gb18030", "big5"):
        try:
            t = b_body.decode(enc, errors="strict")
        except UnicodeDecodeError:
            continue
        sc = _score_non_ascii(t)
        common = sum(1 for ch in t if ch in COMMON_ZH_SAMPLE)
        pref = 1 if (legacy_prefer_enc == enc or (legacy_prefer_enc is None and enc == "gb18030")) else 0
        key = (round(sc, 6), common, pref)
        if key > best_legacy_key:
            best_legacy_key = key
            best_legacy_t = t
            best_legacy_enc = enc

    if u8_t is None and best_legacy_t is None:
        return b_line.decode("gb18030", errors="replace"), "gb18030-replace"
    if best_legacy_t is None:
        assert u8_t is not None
        return u8_t + eol, "utf-8"
    if u8_t is None:
        assert best_legacy_enc is not None
        return best_legacy_t + eol, best_legacy_enc

    # Both strict UTF-8 and a strict legacy encoding succeeded.
    legacy_has_cjk = any("\u3400" <= ch <= "\u9fff" for ch in best_legacy_t)
    u8_has_3byte_plus = any(ord(ch) >= 0x0800 for ch in u8_t)
    if not u8_has_3byte_plus and legacy_has_cjk:
        assert best_legacy_enc is not None
        return best_legacy_t + eol, best_legacy_enc

    if _score_non_ascii(u8_t) > _score_non_ascii(best_legacy_t) + 0.30:
        return u8_t + eol, "utf-8"

    assert best_legacy_enc is not None
    return best_legacy_t + eol, best_legacy_enc


def _utf8_beats_legacy(b_line: bytes, whole_enc: str) -> bool:
    """Single-source-of-truth gate: delegates directly to _decode_line_best."""
    _, enc = _decode_line_best(b_line, legacy_prefer_enc=whole_enc)
    return enc == "utf-8"


_is_strong_utf8_win = _utf8_beats_legacy


def _changed_lines_improved(alt_text: str, new_text: str) -> bool:
    alt_lines = _split_physical_lines(alt_text)
    new_lines = _split_physical_lines(new_text)
    if len(alt_lines) != len(new_lines):
        return _score_decoded(new_text) > _score_decoded(alt_text)
    diffs_alt = [a for a, b in zip(alt_lines, new_lines) if a != b]
    diffs_new = [b for a, b in zip(alt_lines, new_lines) if a != b]
    if not diffs_new:
        return False
    return _score_decoded("\n".join(diffs_new)) > _score_decoded("\n".join(diffs_alt))


def _has_mixed_utf8_line_evidence(raw: bytes, whole_enc: str) -> bool:
    """Detect strong UTF-8 evidence on a physical line in a legacy-encoded file."""
    for b_line in _split_physical_bytes(raw):
        if _utf8_beats_legacy(b_line, whole_enc):
            return True
    return False


def _decode_chunk_fallback(
    raw: bytes,
    *,
    legacy_prefer_enc: str | None = None,
) -> tuple[str, str, bool]:
    """Decode physical lines independently so mixed-encoding results are chunk-boundary invariant."""
    parts: list[str] = []
    used_encs: set[str] = set()
    had_decode_errors = False

    for b_line in _split_physical_bytes(raw):
        lt, lenc = _decode_line_best(b_line, legacy_prefer_enc=legacy_prefer_enc)
        parts.append(lt)
        if lenc:
            used_encs.add(lenc)
            had_decode_errors |= lenc == "gb18030-replace"

    if not used_encs:
        used_encs.add("utf-8")
    label = "mixed:" + "+".join(sorted(used_encs)) if len(used_encs) > 1 else next(iter(used_encs))
    return "".join(parts), label, had_decode_errors


def decode_bytes(raw: bytes, path: Path | None = None) -> DecodedFile:
    sha = hashlib.sha256(raw).hexdigest()
    source = path or Path("<memory>")
    bom_enc, bom_skip = _detect_bom(raw)
    if bom_enc is not None:
        had_decode_errors = False
        try:
            text = raw[bom_skip:].decode(bom_enc.replace("-sig", ""), errors="strict")
        except UnicodeDecodeError:
            text = raw[bom_skip:].decode(bom_enc.replace("-sig", ""), errors="replace")
            had_decode_errors = True
        return _finish_decode(
            source, sha, bom_enc, text, is_mixed=False,
            had_decode_errors=had_decode_errors, bom_stripped=True,
        )

    # Only structurally validated BOM-less UTF-32/UTF-16 candidates with clean decoded text
    # can override whole-file strict UTF-8 precedence.
    bomless_candidates = _detect_bomless_utf_candidates(raw)
    if bomless_candidates:
        u8_score: float | None = None
        try:
            u8_score = _score_utf_candidate(raw.decode("utf-8", errors="strict"))
        except UnicodeDecodeError:
            pass

        single_sided_u16 = (len(raw) % 2 == 0) and _is_single_sided_utf16(raw)
        best_bomless: tuple[float, str, str] | None = None
        for enc in bomless_candidates:
            try:
                text = raw.decode(enc, errors="strict")
            except UnicodeDecodeError:
                continue
            if not _is_valid_bomless_utf_text(text):
                continue
            sc = _score_utf_candidate(text)
            if u8_score is not None:
                if enc in ("utf-16-le", "utf-16-be") and not single_sided_u16 and not _has_real_cjk_signal(text):
                    continue
                if sc <= u8_score + 0.5:
                    continue
            if best_bomless is None or sc > best_bomless[0]:
                best_bomless = (sc, enc, text)
        if best_bomless is not None:
            _, best_enc, best_text = best_bomless
            return _finish_decode(source, sha, best_enc, best_text, is_mixed=False, had_decode_errors=False)

    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        pass
    else:
        return _finish_decode(source, sha, "utf-8", text, is_mixed=False, had_decode_errors=False)

    candidates: list[tuple[float, str, str]] = []
    for enc in ("gb18030", "big5"):
        try:
            text = raw.decode(enc, errors="strict")
            candidates.append((_score_decoded(text), enc, text))
        except UnicodeDecodeError:
            continue

    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, best_enc, best_text = candidates[0]
        # Guard against mixed UTF-8 + GB18030/Big5 files that strictly decode as legacy mojibake
        if best_enc in ("gb18030", "big5") and _has_mixed_utf8_line_evidence(raw, best_enc):
            mixed_text, mixed_label, had_decode_errors = _decode_chunk_fallback(
                raw, legacy_prefer_enc=best_enc
            )
            if "+" in mixed_label and not had_decode_errors:
                return _finish_decode(source, sha, mixed_label, mixed_text, is_mixed=True, had_decode_errors=False)
        return _finish_decode(source, sha, best_enc, best_text, is_mixed=False, had_decode_errors=False)

    # Try charset_normalizer whole-file
    cn = from_bytes(raw).best()
    if cn is not None:
        enc = codecs.lookup(cn.encoding).name
        if enc in SAFE_ZH_ENCODINGS:
            try:
                text = raw.decode(enc, errors="strict")
            except UnicodeDecodeError:
                pass
            else:
                return _finish_decode(source, sha, enc, text, is_mixed=False, had_decode_errors=False)

    # Mixed-encoding line-aligned fallback
    text, enc_label, had_decode_errors = _decode_chunk_fallback(raw)
    return _finish_decode(source, sha, enc_label, text, is_mixed=("+" in enc_label), had_decode_errors=had_decode_errors)


def _finish_decode(
    path: Path, sha: str, encoding: str, text: str, *, is_mixed: bool,
    had_decode_errors: bool, bom_stripped: bool = False
) -> DecodedFile:
    # Strip leading BOM if any remained
    if not bom_stripped and text.startswith("\ufeff"):
        text = text[1:]
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    cr = text.count("\r") - crlf
    if crlf > lf and crlf > cr:
        line_ending = "\r\n"
    elif cr > lf and cr > 0:
        line_ending = "\r"
    else:
        line_ending = "\n"
    # Normalize internal line endings to logical lines (original physical line structure preserved)
    lines = _split_physical_lines(text)
    return DecodedFile(
        path=path,
        sha256=sha,
        encoding=encoding,
        text=text,
        lines=lines,
        line_ending=line_ending,
        is_mixed=is_mixed,
        had_decode_errors=had_decode_errors,
        had_trailing_newline=text.endswith(("\n", "\r")),
    )


def read_novel_file(path: Path) -> DecodedFile:
    raw = path.read_bytes()
    return decode_bytes(raw, path=path)
