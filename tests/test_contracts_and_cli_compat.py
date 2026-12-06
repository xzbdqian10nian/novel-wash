"""M0 gate: reference v2 interfaces plus current production caller compatibility.

Only WP-1 golden cases execute today. Future milestone reader expectations are
validated as fixture data, not marked as passing cleaning behavior.
"""

import hashlib
import json
import re
import subprocess
import sys
from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path

import pytest

from novel_wash import contracts as c
from novel_wash.encoding import decode_bytes, split_physical_lines
from novel_wash.triage import triage_file


GOLDEN_PATH = Path(__file__).parent / "fixtures" / "golden_v2" / "cases.json"
GOLDEN_CASES = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
WP1_CASES = [case for case in GOLDEN_CASES if case["target_milestone"] == "WP-1"]
CATEGORIES = {
    "encoding", "protection_cjk_name", "protection_pinyin", "protection_technical",
    "protection_panel", "protection_year_hexagram", "safe_path_bug", "clear_line_fp",
    "deformed_ad", "harmony_fp", "line_separator_hazard", "splice_or_stub_chapter",
}


def proposal(start=1, end=2, expected="^", replacement="", **overrides):
    return c.EditProposal.create(**{
        "line": 0, "start": start, "end": end, "expected": expected,
        "replacement": replacement, "op": c.EditOpKind.DELETE,
        "stage": "inline_rules", "rule_id": "caret", "confidence": 0.9,
        **overrides,
    })


def protection(start=1, end=2, **overrides):
    return c.ProtectionSpan(**{
        "line": 0, "start": start, "end": end, "kind": c.ProtectionKind.NAME,
        "rule_id": "name", "strength": c.ProtectionStrength.HARD, **overrides,
    })


def profile():
    return c.BookProfile(
        attacks={
            "confirmed": (c.Evidence("count", 12, "triage"), c.Evidence("pattern", True, "rules")),
            "unconfirmed": (c.Evidence("count", 12, "triage"), c.Evidence("ratio", 0.2, "triage")),
        },
        protections=frozenset({"name", "pinyin"}),
        route=c.WashRoute.STANDARD,
        features={key: 0.0 for key in c.FEATURE_KEYS_V1},
    )


def report():
    return c.WashReport(
        tool_version="0.1.0", input_sha256="a" * 64, output_sha256="b" * 64,
        encoding="utf-8", profile=profile(),
        pre={key: 1.0 for key in c.FEATURE_KEYS_V1},
        post={key: 0.0 for key in c.FEATURE_KEYS_V1},
        verdict=c.ReportVerdict.DEGRADED, reasons=("incomplete_llm", "splice_suspected"),
        decision_counts={"applied": 3, "vetoed": 1}, incomplete=True,
        stage_timings_ms={key: 0.25 for key in c.STAGE_TIMING_KEYS_V1},
        chapter_health=c.ChapterHealthSummary(5, (1,), (2,), (3,), ("6-8",), (5,)),
    )


def test_frozen_constants():
    assert (c.CONTRACT_VERSION, c.WASH_REPORT_SCHEMA, c.EDIT_LOG_SCHEMA) == (1, "wash_report/2", "edit_log/2")
    assert (c.EXIT_OK, c.EXIT_USAGE, c.EXIT_INCOMPLETE, c.EXIT_QUARANTINE) == (0, 2, 3, 4)
    assert c.STAGE_ORDER == ("pua", "soup", "inline_rules", "harmony", "llm_verify", "post_cleanup")
    assert c.FEATURE_KEYS_V1 == (
        "lines_total", "chars_total", "pua_count", "repl_count", "ad_lines", "yueyi_block_lines",
        "circled_lines", "harmony_slots", "url_lines", "gibberish_ratio", "control_char_count",
    )
    assert c.STAGE_TIMING_KEYS_V1 == ("decode", "profile", "rules", "llm", "verify", "render")


@pytest.mark.parametrize("enum,values", [
    (c.ProtectionKind, "name idiom panel timestamp equation date url_legit hexagram year pinyin other"),
    (c.ProtectionStrength, "hard soft"),
    (c.EditOpKind, "delete replace clear_line"),
    (c.DecisionVerdict, "applied vetoed narrowed rejected"),
    (c.WashRoute, "safe standard aggressive quarantine"),
    (c.ReportVerdict, "pass degraded fail quarantine"),
])
def test_enum_wire_values(enum, values):
    assert [e.value for e in enum] == values.split()
    assert json.loads(json.dumps(list(enum))) == values.split()


@pytest.mark.parametrize("original", [
    protection(), proposal(evidence=("pattern", "profile")),
    c.EditDecision("abc", c.DecisionVerdict.NARROWED, "reconciler", "protected", (0, 1)),
    c.EditDecision("abc", c.DecisionVerdict.APPLIED, "reconciler", "applied"),
    c.Evidence("token", "月怡", "rules"), c.Evidence("count", 2, "triage"),
    c.Evidence("ratio", 0.3, "triage"), c.Evidence("confirmed", True, "profile"),
    profile(), c.ChapterHealthSummary(0), report().chapter_health,
    report(), replace(report(), chapter_health=None),
], ids=lambda value: type(value).__name__)
def test_json_round_trip_and_frozen(original):
    wire = original.to_dict()
    # Serialization returns JSON-native structures, not tuples, Enum or sets.
    assert json.loads(json.dumps(wire, ensure_ascii=False)) == wire
    restored = type(original).from_dict(json.loads(json.dumps(wire, ensure_ascii=False)))
    assert restored == original
    for field in fields(original):
        assert type(getattr(restored, field.name)) is type(getattr(original, field.name))
    with pytest.raises(FrozenInstanceError):
        setattr(original, fields(original)[0].name, None)


def test_report_defaults_and_required_timings():
    value = report()
    assert value.schema == "wash_report/2"
    assert value.contract_version == 1
    for key in c.STAGE_TIMING_KEYS_V1:
        assert_invalid_field(value, stage_timings_ms={k: v for k, v in value.stage_timings_ms.items() if k != key})
    wire = value.to_dict()
    wire["profile"]["features"]["lines_total"] = 10.0
    wire["pre"]["lines_total"] = 20.0
    assert value.profile.features["lines_total"] == 0.0
    assert value.pre["lines_total"] == 1.0


@pytest.mark.parametrize("changes", [{"line": -1}, {"start": -1}, {"start": 3, "end": 2}])
def test_invalid_coordinates(changes):
    for obj in (protection(), proposal()):
        with pytest.raises(ValueError):
            replace(obj, **changes)


@pytest.mark.parametrize("changes", [
    {"confidence": -0.01}, {"confidence": 1.01}, {"confidence": float("nan")}, {"stage": "unknown"},
])
def test_invalid_proposals(changes):
    with pytest.raises(ValueError):
        proposal(**changes)


@pytest.mark.parametrize("verdict,span", [
    (c.DecisionVerdict.NARROWED, (-1, 2)), (c.DecisionVerdict.NARROWED, (3, 2)),
    (c.DecisionVerdict.NARROWED, (1,)), (c.DecisionVerdict.APPLIED, (1, 2)),
    (c.DecisionVerdict.VETOED, (1, 2)), (c.DecisionVerdict.REJECTED, (1, 2)),
])
def test_invalid_decisions(verdict, span):
    with pytest.raises(ValueError):
        c.EditDecision("abc", verdict, "reconciler", "reason", span)


def assert_invalid_field(original, **changes):
    """Both construction paths must reject the original, uncoerced values."""
    with pytest.raises(ValueError):
        replace(original, **changes)
    with pytest.raises(ValueError):
        type(original).from_dict({**original.to_dict(), **changes})


@pytest.mark.parametrize("field", ["line", "start", "end"])
@pytest.mark.parametrize("value", [True, False, 0.5, 1.0, "1", -1])
def test_strict_span_coordinates(field, value):
    for obj in (protection(), proposal()):
        assert_invalid_field(obj, **{field: value})


@pytest.mark.parametrize("span", [(True, 2), (0, False), (0.5, 2), (0, 1.0), (0, "1")])
def test_strict_narrowed_offsets(span):
    original = c.EditDecision("abc", c.DecisionVerdict.NARROWED, "reconciler", "reason", (0, 1))
    assert_invalid_field(original, narrowed_to=span)


@pytest.mark.parametrize("value", [True, False, "0.9", None, float("nan"), float("inf"),
                                   -float("inf"), -0.01, 1.01])
def test_strict_confidence(value):
    assert_invalid_field(proposal(), confidence=value)


@pytest.mark.parametrize("original,field,valid_string,invalid_string", [
    (protection(), "kind", "name", "unknown"),
    (protection(), "strength", "hard", "hardt"),
    (proposal(), "op", "delete", "unknown"),
    (c.EditDecision("abc", c.DecisionVerdict.APPLIED, "reconciler", "applied"),
     "verdict", "applied", "unknown"),
    (profile(), "route", "standard", "unknown"),
    (report(), "verdict", "degraded", "unknown"),
])
def test_strict_enum_instances(original, field, valid_string, invalid_string):
    assert_invalid_field(original, **{field: invalid_string})
    # Valid wire strings are accepted only through deserialization.
    with pytest.raises(ValueError):
        replace(original, **{field: valid_string})
    assert type(original).from_dict({**original.to_dict(), field: valid_string}) == original


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), None, [], {}, object()])
def test_invalid_evidence_value(value):
    assert_invalid_field(c.Evidence("token", "月怡", "rules"), value=value)


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), -float("inf"), "1", None])
def test_strict_feature_and_report_metrics(value):
    assert_invalid_field(profile(), features={"lines_total": value})
    for field in ("pre", "post"):
        assert_invalid_field(report(), **{field: {"lines_total": value}})


@pytest.mark.parametrize("value", [True, False, -1, 1.0, 0.5, "1", None])
def test_strict_chapter_counters(value):
    original = report().chapter_health
    assert_invalid_field(original, chapters_scanned=value)
    for field in ("stub_chapters", "truncated_chapters", "giant_chapters", "splice_suspect_chapters"):
        assert_invalid_field(original, **{field: (value,)})


@pytest.mark.parametrize("changes", [
    {"schema": "wash_report/1"}, {"schema": None},
    {"contract_version": True}, {"contract_version": 1.0}, {"contract_version": "1"},
    {"contract_version": 0}, {"contract_version": 2},
    {"incomplete": 1}, {"incomplete": 0}, {"incomplete": "false"}, {"incomplete": None},
])
def test_strict_report_header(changes):
    assert_invalid_field(report(), **changes)


@pytest.mark.parametrize("value", [True, False, float("inf"), -float("inf"), float("nan"), -0.1, "1", None])
def test_strict_stage_timings(value):
    original = report()
    assert_invalid_field(original, stage_timings_ms={**original.stage_timings_ms, "decode": value})
    assert_invalid_field(original, stage_timings_ms={**original.stage_timings_ms, "extra": value})


@pytest.mark.parametrize("value", [True, False, -1, 1.0, 0.5, "1", None])
def test_strict_decision_counts(value):
    assert_invalid_field(report(), decision_counts={"applied": value})


def test_report_deserialization_validates_nested_payloads():
    wire = report().to_dict()
    wire["profile"]["attacks"]["confirmed"][0]["value"] = float("nan")
    with pytest.raises(ValueError):
        c.WashReport.from_dict(wire)

    wire = report().to_dict()
    wire["profile"]["features"]["lines_total"] = True
    with pytest.raises(ValueError):
        c.WashReport.from_dict(wire)

    wire = report().to_dict()
    wire["chapter_health"]["stub_chapters"] = [True]
    with pytest.raises(ValueError):
        c.WashReport.from_dict(wire)


def test_numeric_boundary_values_are_accepted():
    assert proposal(confidence=0).confidence == 0
    assert proposal(confidence=1).confidence == 1
    assert replace(profile(), features={"lines_total": 0}).features == {"lines_total": 0}
    original = replace(report(), pre={"lines_total": 1}, post={"lines_total": 0},
                       stage_timings_ms=dict.fromkeys(c.STAGE_TIMING_KEYS_V1, 0),
                       decision_counts={"applied": 0}, incomplete=False,
                       chapter_health=c.ChapterHealthSummary(0, stub_chapters=(0,)))
    assert c.WashReport.from_dict(original.to_dict()) == original


def test_deterministic_proposal_id():
    p = proposal()
    payload = b'["inline_rules","caret",0,1,2,"delete",""]'
    expected_id = hashlib.sha256(payload).hexdigest()[:16]
    assert p.id == expected_id == c.compute_proposal_id("inline_rules", "caret", 0, 1, 2, "delete", "")
    assert re.fullmatch(r"[0-9a-f]{16}", p.id)
    assert proposal(confidence=0.1, evidence=("extra",)).id == p.id
    for change in ({"line": 1}, {"start": 0}, {"end": 3}, {"stage": "pua"},
                   {"rule_id": "other"}, {"op": c.EditOpKind.REPLACE}, {"replacement": "字"}):
        assert proposal(**change).id != p.id


def test_two_key_rule():
    p = profile()
    assert p.is_attack_confirmed("confirmed") is True
    assert p.is_attack_confirmed("unconfirmed") is False
    assert p.is_attack_confirmed("missing") is False
    assert replace(p, attacks={"empty": ()}).is_attack_confirmed("empty") is False


def test_escape_json_line_separators():
    value = {"text\u2028": "甲\u2028乙\u2029丙\n丁", "literal": r"\u2028"}
    raw = json.dumps(value, ensure_ascii=False)
    escaped = c.escape_json_line_separators(raw)
    assert "\u2028" not in escaped and "\u2029" not in escaped
    assert len(escaped.splitlines()) == 1
    assert json.loads(escaped) == value
    assert c.escape_json_line_separators(escaped) == escaped


def assert_decision(decision, p, verdict, reason):
    assert decision.proposal_id == p.id
    assert decision.verdict == verdict
    assert decision.reason_code == reason


@pytest.mark.parametrize("confidence", [0.0, 0.85, 1.0])
def test_hard_protection_is_absolute(confidence):
    p = proposal(confidence=confidence)
    lines, decisions = c.reconcile_proposals(["甲^乙"], [p], [protection()])
    assert lines == ["甲^乙"]
    assert_decision(decisions[0], p, c.DecisionVerdict.VETOED, "hard_protection_overlap")


@pytest.mark.parametrize("confidence,threshold,allowed", [
    (0.849, 0.85, False), (0.85, 0.85, True), (1.0, 0.85, True), (0.9, 0.95, False),
    (0.0, 0, True), (0.99, 1, False), (1.0, 1, True),
])
def test_soft_protection_threshold(confidence, threshold, allowed):
    p = proposal(confidence=confidence)
    lines, decisions = c.reconcile_proposals(
        ["甲^乙"], [p], [protection(strength=c.ProtectionStrength.SOFT)], soft_threshold=threshold,
    )
    assert lines == ["甲乙" if allowed else "甲^乙"]
    if allowed:
        assert decisions[0].verdict == c.DecisionVerdict.APPLIED
    else:
        assert_decision(decisions[0], p, c.DecisionVerdict.VETOED, "soft_protection_below_threshold")


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), -float("inf"),
                                       True, False, None, "0.85", -0.01, 1.01, 10**400])
def test_invalid_soft_threshold(threshold):
    with pytest.raises(ValueError):
        c.reconcile_proposals(["甲^乙"], [proposal()],
                              [protection(strength=c.ProtectionStrength.SOFT)], soft_threshold=threshold)
    # Validate at entry even when there are no proposals or protections.
    with pytest.raises(ValueError):
        c.reconcile_proposals([], [], [], soft_threshold=threshold)


@pytest.mark.parametrize("lines,span", [
    (["甲^乙"], protection(line=1)),
    (["甲^乙"], protection(1, 4)),
    (["甲^乙"], protection(4, 4)),
    ([], protection(0, 0)),
])
def test_out_of_bounds_protection_rejected(lines, span):
    with pytest.raises(ValueError, match="protection span out of bounds"):
        c.reconcile_proposals(lines, [], [span])


def test_protection_boundary_coordinates_allowed():
    lines, decisions = c.reconcile_proposals(["甲^乙", ""], [], [
        protection(0, 3), protection(3, 3), protection(0, 0, line=1),
    ])
    assert lines == ["甲^乙", ""]
    assert decisions == []


def test_duplicate_insertion_proposal_id_rejected():
    p = proposal(1, 1, "", "字", op=c.EditOpKind.REPLACE)
    distinct = proposal(1, 1, "", "字", op=c.EditOpKind.REPLACE, rule_id="distinct")
    assert distinct.id != p.id
    lines, decisions = c.reconcile_proposals(["甲乙"], [p, p, distinct], [])
    assert lines == ["甲字字乙"]
    assert decisions == [
        c.EditDecision(p.id, c.DecisionVerdict.APPLIED, "reconciler", "applied"),
        c.EditDecision(p.id, c.DecisionVerdict.REJECTED, "reconciler", "duplicate_proposal_id"),
        c.EditDecision(distinct.id, c.DecisionVerdict.APPLIED, "reconciler", "applied"),
    ]


def test_duplicate_id_tracked_independently_of_overlap_and_first_verdict():
    p = proposal(expected="!")
    later = replace(proposal(line=1), id=p.id)
    original = ["甲^乙", "甲^乙"]
    lines, decisions = c.reconcile_proposals(original, [p, later], [])
    assert lines == original
    assert_decision(decisions[0], p, c.DecisionVerdict.REJECTED, "expected_mismatch")
    assert_decision(decisions[1], later, c.DecisionVerdict.REJECTED, "duplicate_proposal_id")


@pytest.mark.parametrize("confidence,early_wins", [(0.8, False), (0.9, True)])
def test_overlapping_priority(confidence, early_wins):
    early = proposal(0, 2, "甲^", "早", op=c.EditOpKind.REPLACE, stage="pua", confidence=confidence)
    late = proposal(1, 3, "^乙", "晚", op=c.EditOpKind.REPLACE, stage="post_cleanup")
    winner, loser = (early, late) if early_wins else (late, early)
    for order in ([early, late], [late, early]):
        lines, decisions = c.reconcile_proposals(["甲^乙"], order, [])
        assert lines == ["早乙" if early_wins else "甲晚"]
        by_id = {d.proposal_id: d for d in decisions}
        assert by_id[winner.id].verdict == c.DecisionVerdict.APPLIED
        assert_decision(by_id[loser.id], loser, c.DecisionVerdict.REJECTED, "overlap_lost")


def test_overlap_remaining_tiebreakers():
    first = proposal(0, 2, "甲^", "早", op=c.EditOpKind.REPLACE, rule_id="a")
    other = proposal(0, 2, "甲^", "另", op=c.EditOpKind.REPLACE, rule_id="b")
    longer = proposal(0, 3, "甲^乙", "长", op=c.EditOpKind.REPLACE)
    later = proposal(1, 2, "^", "晚", op=c.EditOpKind.REPLACE)
    winner = min((first, other), key=lambda p: p.id)
    lines, decisions = c.reconcile_proposals(["甲^乙"], [later, longer, other, first], [])
    assert lines == [winner.replacement + "乙"]
    assert [d.proposal_id for d in decisions if d.verdict == c.DecisionVerdict.APPLIED] == [winner.id]
    assert sum(d.reason_code == "overlap_lost" for d in decisions) == 3


def test_apply_right_to_left_once_in_original_codepoints():
    original = ["🙂甲^乙^丙", "甲^乙"]
    edits = [
        proposal(1, 3, "甲^", "长长的甲", op=c.EditOpKind.REPLACE),
        proposal(4, 5, "^"), proposal(line=1),
    ]
    # A touching protection and one on a different line cannot veto an edit.
    lines, decisions = c.reconcile_proposals(original, edits, [protection(3, 4)])
    assert lines == ["🙂长长的甲乙丙", "甲乙"]
    assert all(d.verdict == c.DecisionVerdict.APPLIED for d in decisions)
    assert original == ["🙂甲^乙^丙", "甲^乙"]
    assert lines is not original


@pytest.mark.parametrize("p,reason", [
    (proposal(expected="!"), "expected_mismatch"),
    (proposal(1, 99, "^乙"), "expected_mismatch"),
    (proposal(line=1), "line_out_of_range"),
])
def test_invalid_original_coordinates_rejected(p, reason):
    original = ["甲^乙"]
    lines, decisions = c.reconcile_proposals(original, [p], [])
    assert lines == original == ["甲^乙"]
    assert_decision(decisions[0], p, c.DecisionVerdict.REJECTED, reason)


@pytest.mark.parametrize("protected,clear_confidence,expected", [
    (True, 1.0, "甲乙"), (False, 1.0, ""), (False, 0.5, "甲乙"),
])
def test_clear_line_conflicts(protected, clear_confidence, expected):
    clear = proposal(0, 3, "甲^乙", op=c.EditOpKind.CLEAR_LINE, confidence=clear_confidence)
    span = proposal()
    original = ["甲^乙"]
    lines, decisions = c.reconcile_proposals(original, [clear, span], [protection(0, 1)] if protected else [])
    assert lines == [expected]
    assert original == ["甲^乙"]
    if protected:
        assert_decision(decisions[0], clear, c.DecisionVerdict.VETOED, "hard_protection_overlap")
    else:
        loser = span if expected == "" else clear
        assert_decision(decisions[1 if expected == "" else 0], loser, c.DecisionVerdict.REJECTED, "overlap_lost")
    assert sum(d.verdict == c.DecisionVerdict.APPLIED for d in decisions) == 1


def test_golden_fixture_schema():
    assert isinstance(GOLDEN_CASES, list)
    assert len(GOLDEN_CASES) == 44
    assert len(WP1_CASES) == 13
    ids = set()
    for case in GOLDEN_CASES:
        assert re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", case["id"])
        assert case["id"] not in ids
        ids.add(case["id"])
        assert case["category"] in CATEGORIES
        assert case["target_milestone"] in {"WP-1", "M1", "M2", "M3"}
        assert ("input_text" in case) != ("input_hex" in case)
        if "input_hex" in case:
            assert isinstance(case["input_hex"], str) and bytes.fromhex(case["input_hex"])
        else:
            assert isinstance(case["input_text"], str) and case["input_text"]
        for key in ("expected_preserve", "expected_remove"):
            assert isinstance(case[key], list)
            assert all(isinstance(item, str) and item for item in case[key])
        assert case["expected_preserve"]
        assert not set(case["expected_preserve"]) & set(case["expected_remove"])
        assert isinstance(case["notes"], str) and case["notes"].strip()
    assert {case["category"] for case in GOLDEN_CASES} == CATEGORIES
    assert {case["target_milestone"] for case in GOLDEN_CASES} == {"WP-1", "M1", "M2", "M3"}


@pytest.mark.parametrize("case", WP1_CASES, ids=lambda case: case["id"])
def test_wp1_golden_decode(case):
    raw = bytes.fromhex(case["input_hex"]) if "input_hex" in case else case["input_text"].encode("utf-8")
    decoded = decode_bytes(raw)
    assert decoded.text == case["expected_decoded_text"]
    assert decoded.encoding == case["expected_encoding"]
    assert decoded.lines == split_physical_lines(decoded.text) == case["expected_lines"]
    assert decoded.had_decode_errors is case["expected_decode_errors"]
    assert decoded.is_mixed is case["expected_mixed"]
    assert decoded.had_trailing_newline is case["expected_trailing_newline"]
    for text in case["expected_preserve"]:
        assert text in decoded.text
    for text in case["expected_remove"]:
        assert text not in decoded.text
    if case["expected_no_pua"]:
        assert not any("\ue000" <= ch <= "\uf8ff" for ch in decoded.text)


@pytest.mark.parametrize("caller,filename", [("quark-ingest", "raw.txt"), ("novel-channel-fetch", "combined.raw.txt")])
def test_production_cli_compat(tmp_path, caller, filename):
    raw = tmp_path / filename
    text = "第一章 开始\n这是小说正文。\n他推门走了出去。\n"
    raw.write_text(text, encoding="utf-8")
    out = tmp_path / ("out" if caller == "quark-ingest" else "wash_dir")
    root = tmp_path / "project"
    root.mkdir()
    # Exercise the CLI as a process, not a mocked call to wash_book.
    options = ["--no-model", "--no-epub", "--project-root", str(root)]
    if caller == "novel-channel-fetch":
        options = ["--no-epub", "--project-root", str(root), "--no-model"]
    executable = Path(sys.executable).with_name("novel-wash.exe" if sys.platform == "win32" else "novel-wash")
    result = subprocess.run(
        [str(executable), "wash", str(raw), "--out", str(out), *options],
        capture_output=True, text=True, timeout=60,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.returncode == c.EXIT_OK, result.stderr + result.stdout
    reader = out / "reader" / f"{raw.stem}.reader.txt"
    assert reader.is_file()
    # Reader rendering intentionally inserts blank lines after chapter headings.
    assert [line for line in reader.read_text(encoding="utf-8").splitlines() if line] == text.splitlines()
    assert not list(out.rglob("*.epub"))
    assert raw.read_text(encoding="utf-8") == text
    if caller == "quark-ingest":
        log = out / "edit_logs" / f"{raw.stem}.edit_log.json"
        assert log.is_file()
        stats = json.loads(log.read_text(encoding="utf-8"))["stats"]
        assert stats["llm_stats"]["clean_safe_mode"] is True
        for key in ("total_approved_edits", "soup_cleared_lines", "rule_pre_edits", "harmony_edits", "pua_total"):
            assert type(stats[key]) is int, key


def test_quark_ingest_triage_contract(tmp_path):
    raw = tmp_path / "raw.txt"
    raw.write_text("第一章 开始\n这是小说正文。\n", encoding="utf-8")
    result = triage_file(raw).to_dict()
    assert isinstance(result, dict)
    required = {"grade", "pua_count", "repl_count", "yueyi_block_lines", "circled_lines", "ad_lines", "harmony_slots"}
    assert required <= result.keys()
    assert isinstance(result["grade"], str)
    for key in required - {"grade"}:
        assert type(result[key]) is int, key
