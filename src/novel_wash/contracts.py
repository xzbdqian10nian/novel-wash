r"""Frozen v2 pipeline interfaces, independent of the implementation stages.

Coordinates are zero-based physical lines from the WP-1-decoded original
(``encoding.split_physical_lines``, splitting only on ``\r\n|\n|\r``).
Offsets are half-open Python code-point indices into the *unfolded* original
line: ``0 <= start <= end <= len(orig_line)``. Neither normalized shadow
coordinates nor offsets into an already edited line are valid here.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Protocol, Sequence

CONTRACT_VERSION = 1
WASH_REPORT_SCHEMA = "wash_report/2"
EDIT_LOG_SCHEMA = "edit_log/2"
STAGE_ORDER: tuple[str, ...] = (
    "pua", "soup", "inline_rules", "harmony", "llm_verify", "post_cleanup",
)
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_INCOMPLETE = 3
EXIT_QUARANTINE = 4

FEATURE_KEYS_V1: tuple[str, ...] = (
    "lines_total", "chars_total", "pua_count", "repl_count", "ad_lines",
    "yueyi_block_lines", "circled_lines", "harmony_slots", "url_lines",
    "gibberish_ratio", "control_char_count",
)
STAGE_TIMING_KEYS_V1: tuple[str, ...] = (
    "decode", "profile", "rules", "llm", "verify", "render",
)


class ProtectionKind(str, Enum):
    NAME = "name"
    IDIOM = "idiom"
    PANEL = "panel"
    TIMESTAMP = "timestamp"
    EQUATION = "equation"
    DATE = "date"
    URL_LEGIT = "url_legit"
    HEXAGRAM = "hexagram"
    YEAR = "year"
    PINYIN = "pinyin"
    OTHER = "other"


class ProtectionStrength(str, Enum):
    HARD = "hard"
    SOFT = "soft"


class EditOpKind(str, Enum):
    DELETE = "delete"
    REPLACE = "replace"
    CLEAR_LINE = "clear_line"


class DecisionVerdict(str, Enum):
    APPLIED = "applied"
    VETOED = "vetoed"
    NARROWED = "narrowed"
    REJECTED = "rejected"


class WashRoute(str, Enum):
    SAFE = "safe"
    STANDARD = "standard"
    AGGRESSIVE = "aggressive"
    QUARANTINE = "quarantine"


class ReportVerdict(str, Enum):
    PASS = "pass"
    DEGRADED = "degraded"
    FAIL = "fail"
    QUARANTINE = "quarantine"


def _require_int(value, name: str, *, min_value: int | None = None) -> None:
    if type(value) is bool or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}")


def _require_finite_float(
    value, name: str, *, lo: float | None = None, hi: float | None = None,
) -> None:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} must be a finite number")
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise ValueError(f"{name} outside allowed range")


def _require_bool(value, name: str) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")


def _validate_span(line: int, start: int, end: int) -> None:
    _require_int(line, "line", min_value=0)
    _require_int(start, "start", min_value=0)
    _require_int(end, "end", min_value=start)


def _json_value(value):
    """Convert asdict output into JSON-native values without aliasing fields."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, frozenset):
        return sorted(value)
    return value


def compute_proposal_id(
    stage: str, rule_id: str, line: int, start: int, end: int,
    op: str, replacement: str,
) -> str:
    """Hash an unambiguous compact JSON array, taking the first 16 hex digits."""
    payload = json.dumps(
        [stage, rule_id, line, start, end, op, replacement],
        ensure_ascii=True, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("ascii")).hexdigest()[:16]


@dataclass(frozen=True)
class ProtectionSpan:
    line: int
    start: int
    end: int
    kind: ProtectionKind
    rule_id: str
    strength: ProtectionStrength

    def __post_init__(self) -> None:
        _validate_span(self.line, self.start, self.end)
        if not isinstance(self.kind, ProtectionKind):
            raise ValueError("kind must be a ProtectionKind")
        if not isinstance(self.strength, ProtectionStrength):
            raise ValueError("strength must be a ProtectionStrength")

    def to_dict(self) -> dict:
        return _json_value(asdict(self))

    @classmethod
    def from_dict(cls, data: dict) -> ProtectionSpan:
        return cls(**{
            **data, "kind": ProtectionKind(data["kind"]),
            "strength": ProtectionStrength(data["strength"]),
        })


@dataclass(frozen=True)
class EditProposal:
    id: str
    line: int
    start: int
    end: int
    expected: str
    replacement: str
    op: EditOpKind
    stage: str
    rule_id: str
    confidence: float
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_span(self.line, self.start, self.end)
        _require_finite_float(self.confidence, "confidence", lo=0.0, hi=1.0)
        if not isinstance(self.op, EditOpKind):
            raise ValueError("op must be an EditOpKind")
        if self.stage not in STAGE_ORDER:
            raise ValueError(f"unknown stage: {self.stage}")

    @classmethod
    def create(
        cls, line: int, start: int, end: int, expected: str, replacement: str,
        op: EditOpKind, stage: str, rule_id: str, confidence: float,
        evidence: tuple[str, ...] = (),
    ) -> EditProposal:
        return cls(
            compute_proposal_id(stage, rule_id, line, start, end, op, replacement),
            line, start, end, expected, replacement, op, stage, rule_id,
            confidence, evidence,
        )

    def to_dict(self) -> dict:
        return _json_value(asdict(self))

    @classmethod
    def from_dict(cls, data: dict) -> EditProposal:
        return cls(**{
            **data, "op": EditOpKind(data["op"]),
            "evidence": tuple(data.get("evidence", ())),
        })


@dataclass(frozen=True)
class EditDecision:
    proposal_id: str
    verdict: DecisionVerdict
    by: str
    reason_code: str
    narrowed_to: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.verdict, DecisionVerdict):
            raise ValueError("verdict must be a DecisionVerdict")
        if self.narrowed_to is not None:
            if self.verdict != DecisionVerdict.NARROWED:
                raise ValueError("only narrowed decisions can specify narrowed_to")
            if len(self.narrowed_to) != 2:
                raise ValueError("narrowed_to must contain two offsets")
            _validate_span(0, *self.narrowed_to)

    def to_dict(self) -> dict:
        return _json_value(asdict(self))

    @classmethod
    def from_dict(cls, data: dict) -> EditDecision:
        return cls(**{
            **data, "verdict": DecisionVerdict(data["verdict"]),
            "narrowed_to": (tuple(data["narrowed_to"])
                            if data.get("narrowed_to") is not None else None),
        })


@dataclass(frozen=True)
class Evidence:
    key: str
    value: float | int | str | bool
    source: str

    def __post_init__(self) -> None:
        if isinstance(self.value, float):
            _require_finite_float(self.value, "value")
        elif not isinstance(self.value, (bool, int, str)):
            raise ValueError("value must be a bool, int, str or finite float")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Evidence:
        return cls(**data)


@dataclass(frozen=True)
class BookProfile:
    attacks: dict[str, tuple[Evidence, ...]]
    protections: frozenset[str]
    route: WashRoute
    features: dict[str, float]

    def __post_init__(self) -> None:
        if not isinstance(self.route, WashRoute):
            raise ValueError("route must be a WashRoute")
        for key, value in self.features.items():
            _require_finite_float(value, f"features[{key!r}]")

    def is_attack_confirmed(self, key: str) -> bool:
        return len({e.source for e in self.attacks.get(key, ())}) >= 2

    def to_dict(self) -> dict:
        return _json_value(asdict(self))

    @classmethod
    def from_dict(cls, data: dict) -> BookProfile:
        return cls(
            attacks={key: tuple(Evidence.from_dict(e) for e in evidence)
                     for key, evidence in data["attacks"].items()},
            protections=frozenset(data["protections"]),
            route=WashRoute(data["route"]),
            features=dict(data["features"]),
        )


@dataclass(frozen=True)
class ChapterHealthSummary:
    chapters_scanned: int
    stub_chapters: tuple[int, ...] = ()
    truncated_chapters: tuple[int, ...] = ()
    giant_chapters: tuple[int, ...] = ()
    missing_ordinal_ranges: tuple[str, ...] = ()
    splice_suspect_chapters: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _require_int(self.chapters_scanned, "chapters_scanned", min_value=0)
        for name in ("stub_chapters", "truncated_chapters", "giant_chapters",
                     "splice_suspect_chapters"):
            for index in getattr(self, name):
                _require_int(index, name, min_value=0)

    def to_dict(self) -> dict:
        return _json_value(asdict(self))

    @classmethod
    def from_dict(cls, data: dict) -> ChapterHealthSummary:
        return cls(**{
            "chapters_scanned": data["chapters_scanned"],
            **{key: tuple(data.get(key, ())) for key in (
                "stub_chapters", "truncated_chapters", "giant_chapters",
                "missing_ordinal_ranges", "splice_suspect_chapters",
            )},
        })


@dataclass(frozen=True, kw_only=True)
class WashReport:
    schema: str = WASH_REPORT_SCHEMA
    tool_version: str
    contract_version: int = CONTRACT_VERSION
    input_sha256: str
    output_sha256: str
    encoding: str
    profile: BookProfile
    pre: dict[str, float]
    post: dict[str, float]
    verdict: ReportVerdict
    reasons: tuple[str, ...]
    decision_counts: dict[str, int]
    incomplete: bool
    stage_timings_ms: dict[str, float]
    chapter_health: ChapterHealthSummary | None = None

    def __post_init__(self) -> None:
        if self.schema != WASH_REPORT_SCHEMA:
            raise ValueError(f"unknown report schema: {self.schema}")
        _require_int(self.contract_version, "contract_version")
        if self.contract_version != CONTRACT_VERSION:
            raise ValueError(f"unknown contract version: {self.contract_version}")
        if not isinstance(self.verdict, ReportVerdict):
            raise ValueError("verdict must be a ReportVerdict")
        _require_bool(self.incomplete, "incomplete")
        for name in ("pre", "post"):
            for key, value in getattr(self, name).items():
                _require_finite_float(value, f"{name}[{key!r}]")
        missing = set(STAGE_TIMING_KEYS_V1) - self.stage_timings_ms.keys()
        if missing:
            raise ValueError(f"missing stage timings: {sorted(missing)}")
        for key, value in self.stage_timings_ms.items():
            _require_finite_float(value, f"stage_timings_ms[{key!r}]", lo=0.0)
        for key, value in self.decision_counts.items():
            _require_int(value, f"decision_counts[{key!r}]", min_value=0)

    def to_dict(self) -> dict:
        return _json_value(asdict(self))

    @classmethod
    def from_dict(cls, data: dict) -> WashReport:
        return cls(**{
            **data,
            "profile": BookProfile.from_dict(data["profile"]),
            "pre": dict(data["pre"]),
            "post": dict(data["post"]),
            "verdict": ReportVerdict(data["verdict"]),
            "reasons": tuple(data["reasons"]),
            "decision_counts": dict(data["decision_counts"]),
            "stage_timings_ms": dict(data["stage_timings_ms"]),
            "chapter_health": (ChapterHealthSummary.from_dict(data["chapter_health"])
                               if data.get("chapter_health") is not None else None),
        })


class Proposer(Protocol):
    def propose(
        self, lines: Sequence[str], profile: BookProfile,
        protections: Sequence[ProtectionSpan],
    ) -> list[EditProposal]: ...


def escape_json_line_separators(json_text: str) -> str:
    return json_text.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def reconcile_proposals(
    lines: Sequence[str], proposals: Sequence[EditProposal],
    protections: Sequence[ProtectionSpan], *, soft_threshold: float = 0.85,
) -> tuple[list[str], list[EditDecision]]:
    """Select edits in original coordinates, then apply each winner once.

    Decisions correspond to the input proposal order. Hard vetoes take priority
    over soft vetoes. An insertion strictly inside an edited/protected span
    conflicts with that span; touching boundaries do not conflict. Only the
    first occurrence of each proposal ID is considered.
    """
    _require_finite_float(soft_threshold, "soft_threshold", lo=0.0, hi=1.0)
    new_lines = list(lines)
    decisions: dict[int, EditDecision] = {}
    protections_by_line: dict[int, list[ProtectionSpan]] = {}
    for span in protections:
        if not (0 <= span.line < len(lines)
                and 0 <= span.start <= span.end <= len(lines[span.line])):
            raise ValueError(f"protection span out of bounds: {span}")
        protections_by_line.setdefault(span.line, []).append(span)

    def decide(index: int, verdict: DecisionVerdict, reason_code: str) -> None:
        decisions[index] = EditDecision(
            proposals[index].id, verdict, "reconciler", reason_code,
        )

    candidates: list[tuple[int, EditProposal]] = []
    seen_ids: set[str] = set()
    for index, p in enumerate(proposals):
        if p.id in seen_ids:
            decide(index, DecisionVerdict.REJECTED, "duplicate_proposal_id")
            continue
        seen_ids.add(p.id)
        if not 0 <= p.line < len(lines):
            decide(index, DecisionVerdict.REJECTED, "line_out_of_range")
            continue
        original = lines[p.line]
        if (p.end > len(original) or original[p.start:p.end] != p.expected
                or (p.op == EditOpKind.CLEAR_LINE
                    and (p.start, p.end) != (0, len(original)))):
            decide(index, DecisionVerdict.REJECTED, "expected_mismatch")
            continue
        overlapping = [s for s in protections_by_line.get(p.line, ())
                       if _overlaps(p.start, p.end, s.start, s.end)]
        if any(s.strength == ProtectionStrength.HARD for s in overlapping):
            decide(index, DecisionVerdict.VETOED, "hard_protection_overlap")
        elif (p.confidence < soft_threshold
              and any(s.strength == ProtectionStrength.SOFT for s in overlapping)):
            decide(index, DecisionVerdict.VETOED, "soft_protection_below_threshold")
        else:
            candidates.append((index, p))

    accepted: dict[int, list[EditProposal]] = {}
    for index, p in sorted(candidates, key=lambda item: (
        -item[1].confidence, STAGE_ORDER.index(item[1].stage),
        item[1].start, item[1].end, item[1].id,
    )):
        winners = accepted.setdefault(p.line, [])
        if any(_overlaps(p.start, p.end, w.start, w.end) for w in winners):
            decide(index, DecisionVerdict.REJECTED, "overlap_lost")
        else:
            winners.append(p)
            decide(index, DecisionVerdict.APPLIED, "applied")

    for line, winners in accepted.items():
        for p in sorted(winners, key=lambda p: (p.start, p.end, p.id), reverse=True):
            replacement = "" if p.op in (EditOpKind.DELETE, EditOpKind.CLEAR_LINE) else p.replacement
            new_lines[line] = new_lines[line][:p.start] + replacement + new_lines[line][p.end:]
    return new_lines, [decisions[i] for i in range(len(proposals))]
