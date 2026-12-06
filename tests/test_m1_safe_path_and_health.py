"""M1 safe-path, physical JSON writer, and chapter health regression tests."""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from novel_wash import cli
from novel_wash.chapter_health import analyze_chapter_health
from novel_wash.contracts import ChapterHealthSummary, EXIT_INCOMPLETE, STAGE_TIMING_KEYS_V1
from novel_wash.edit_log import BookEditLog, EditOp
from novel_wash.encoding import decode_bytes, split_physical_lines
from novel_wash.triage import triage_decoded
from novel_wash.llm_client import RouterConfigError, RouterContentPolicyError
from novel_wash.pua_solver import PuaSolveResult


@pytest.fixture(autouse=True)
def no_ambient_strict_mode(monkeypatch):
    monkeypatch.delenv("NOVEL_WASH_V2_STRICT", raising=False)


@pytest.mark.parametrize("sentence", [
    "Ⅲ型机甲的测量单位是μm，π≈3.14，α、β、θ依次排列。",
    "他用C语言编程，把U盘插进去，发现了T病毒。她说这个人真是sāo包。",
    "二〇〇一年和二○○二年，他参加了Ⅰ、Ⅱ、Ⅲ型机甲试验。",
    "医生用B超和X光，她穿着T恤，检测仪显示san值。",
    "，".join(f"这是{term}测试" for term in (
        "DNA RNA CPU GPU VIP NPC HP MP LV EXP PK BOSS APP AI QQ BGM CG PV MV ID IP TV USB WiFi 5G 4G 3D 2D KTV ATM ICU CEO CFO HR PR OK".split()
        + [f"{ch}级" for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
        + [f"{ch}型" for ch in "STUVWXYZ"]
    )),
])
def test_legitimate_prose_triages_clean(sentence):
    triage = triage_decoded(decode_bytes((sentence + "\n").encode() * 30))
    assert triage.grade == "clean"
    assert triage.yueyi_block_lines == triage.latin_cjk_lines == triage.harmony_slots == 0
    assert len(triage.to_dict()) == 15


def test_triage_still_detects_real_noise_and_harmony_slots():
    text = "他𝓐在说话。\n他\u200b在说话。\n他а在说话。\n他⑴在说话。\n他〡在说话。\n二〇〇一年，突**况，突〇〇况。\n他a在说话。"
    triage = triage_decoded(decode_bytes(text.encode()))
    assert triage.grade == "heavy_soup_block"
    assert triage.yueyi_block_lines == 5
    assert triage.harmony_slots == 2
    assert triage.latin_cjk_lines == 1


def test_edit_log_escapes_physical_line_separators(tmp_path):
    before = "甲\u2028乙\u2029丙"
    after = "丁\u2029戊\u2028己\\u2028"
    edit = EditOp(1, 0, len(before), "sub", before, after, "rule_sym", "test", "test")
    log = BookEditLog("原文.txt", "hash", "utf-8", 1, edits=[edit])
    path = tmp_path / "book.edit_log.json"
    log.save(path)
    raw = path.read_bytes()
    assert b"\xe2\x80\xa8" not in raw and b"\xe2\x80\xa9" not in raw
    assert b"\\u2028" in raw and b"\\u2029" in raw
    assert BookEditLog.load(path).to_dict() == log.to_dict()


@pytest.mark.parametrize("case_id,field,expected", [
    ("chapter_stub", "stub_chapters", (0,)),
    ("chapter_truncated", "truncated_chapters", (0,)),
    ("chapter_gap", "missing_ordinal_ranges", ("11-12",)),
    ("chapter_frankenstein_vip", "splice_suspect_chapters", (40,)),
])
def test_golden_health_cases(case_id, field, expected):
    cases = json.loads((Path(__file__).parent / "fixtures/golden_v2/cases.json").read_text(encoding="utf-8"))
    case = next(c for c in cases if c["id"] == case_id)
    lines = split_physical_lines(case["input_text"])
    original = lines.copy()
    health = analyze_chapter_health(lines)
    assert getattr(health, field) == expected
    assert lines == original
    if case_id == "chapter_frankenstein_vip":
        assert health.chapters_scanned == 41
        assert health.missing_ordinal_ranges == health.truncated_chapters == health.giant_chapters == ()
    assert analyze_chapter_health(lines) == health


def test_chapter_size_thresholds_and_tail_window():
    lines = [
        "第1章", "正文" * 24 + "。",  # 49 chars
        "第2章", "正文" * 25,  # short, but no placeholder
        "第3章", "请稍候刷新" + "文字" * 100,
        "第4章", "请刷新页面" + "文字" * 200,  # not a stub
        "第5章", "文字" * 15000,
        "第6章", "文字" * 15000 + "。",
        "第7章", "点击下一页" + "文字" * 101,  # outside tail window
        "第8章", "文字" * 100 + "未完待续，请翻页",
    ]
    result = analyze_chapter_health(lines)
    assert result == ChapterHealthSummary(8, (0, 2), (7,), (5,))


def test_ordinal_gap_volume_reset_and_misprint():
    headings = ["第一卷 开始", "第九十八章", "第九十九章", "第一百零二章",
                "第103章", "第120章", "第104章", "第105章", "第二卷 新篇",
                "第一章", "第二章", "第三章", "第400章", "第4章", "第5章"]
    lines = [line for heading in headings for line in (heading, "正文段落。" * 30)]
    result = analyze_chapter_health(lines)
    assert result.chapters_scanned == len(headings) - 2
    assert result.missing_ordinal_ranges == ("100-101",)
    assert result.stub_chapters == result.splice_suspect_chapters == ()


def test_normal_multichapter_book_no_false_positives():
    passages = [
        "青云宗的掌门召来林舟，师父传授剑诀，众弟子在山门前观礼。",
        "林舟随师姐进入秘境，古阵中灵力涌动，他们取出阵图寻找出口。",
        "城中行人穿梭，林舟买了饭菜与茶水，听隔壁孩子谈起球场和篮球。",
        "林舟与同门修炼归来，长老检查剑法，安排他们守护灵脉和宗门。",
    ]
    lines = [line for n in range(1, 25) for line in (f"第{n}章", passages[n % 4] * 12)]
    assert analyze_chapter_health(lines) == ChapterHealthSummary(24)
    assert analyze_chapter_health(["没有章节标题的普通正文。"] * 3) == ChapterHealthSummary(0)


@pytest.mark.parametrize("options,env,expected", [
    ([], False, True),
    (["--no-harmony"], False, False),
    (["--strict-v2"], False, False),
    (["--strict-v2", "--harmony"], False, True),
    (["--strict-v2", "--harmony-llm"], False, True),
    ([], True, False),
    (["--harmony"], True, True),
])
def test_cli_harmony_flags_and_telemetry(tmp_path, monkeypatch, capsys, options, env, expected):
    if env:
        monkeypatch.setenv("NOVEL_WASH_V2_STRICT", "1")
    src = tmp_path / "book.txt"
    src.write_text("第1章\n应对突**况，保持冷静。\n突〇〇况发生了。\n", encoding="utf-8")
    out = tmp_path / "out"
    assert cli.main(["wash", str(src), "--no-model", "--no-epub", "--project-root", str(tmp_path),
                     "--out", str(out), *options]) == 0
    result, = json.loads(capsys.readouterr().out)
    stats = result["stats"]
    assert stats == BookEditLog.load(Path(result["log_path"])).stats
    assert set(stats["stage_timings_ms"]) == set(STAGE_TIMING_KEYS_V1)
    assert all(v >= 0 for v in stats["stage_timings_ms"].values())
    assert stats["stage_timings_ms"]["llm"] == 0
    assert stats["chapter_health"]["chapters_scanned"] == 1
    assert stats["chapter_health"]["stub_chapters"] == [0]
    assert stats["llm_stats"]["clean_safe_mode"] is True
    assert stats["llm_stats"]["incomplete"] is False
    assert stats["llm_stats"]["pua_llm_failures"] == stats["llm_stats"]["harmony_llm_failures"] == 0
    for key in ("total_approved_edits", "soup_cleared_lines", "rule_pre_edits", "harmony_edits", "pua_total"):
        assert type(stats[key]) is int
    assert stats["harmony_edits"] == (2 if expected else 0)
    reader = Path(result["reader_path"]).read_text(encoding="utf-8")
    assert ("突发状况" in reader) is expected
    assert ("突**况" in reader and "突〇〇况" in reader) is not expected


@pytest.mark.parametrize("kwargs,expected", [
    ({}, 1), ({"enable_harmony": False}, 0), ({"strict_v2": True}, 0),
    ({"strict_v2": True, "enable_harmony": True}, 1),
])
def test_wash_book_harmony_controls(tmp_path, kwargs, expected):
    src = tmp_path / "book.txt"
    src.write_text("应对突**况，保持冷静。", encoding="utf-8")
    result = cli.wash_book(src, project_root=tmp_path, out_dir=tmp_path / "out",
                           use_model=False, render_epub=False, **kwargs)
    assert result["stats"]["harmony_edits"] == expected


@pytest.mark.parametrize("strict,env,expected", [(False, False, 0), (True, False, EXIT_INCOMPLETE),
                                                (False, True, EXIT_INCOMPLETE)])
def test_incomplete_exit_is_opt_in(tmp_path, monkeypatch, capsys, strict, env, expected):
    src = tmp_path / "book.txt"
    src.write_text("这是普通正文。", encoding="utf-8")
    if env:
        monkeypatch.setenv("NOVEL_WASH_V2_STRICT", "1")
    # Stub the LLM stage, not the CLI or the wash pipeline, so the real stats
    # serialization and batch exit logic are exercised without network calls.
    router = SimpleNamespace(config={}, default_primary="test", default_secondary=None,
                             ledger=SimpleNamespace(total_cost_cny=lambda: 0.0), close=lambda: None)
    monkeypatch.setattr(cli, "LLMRouter", lambda *a, **kw: router)
    monkeypatch.setattr(cli, "analyze_inline_pollution", lambda *a: SimpleNamespace(
        pre_edits=[], proper_nouns=[], tasks=[SimpleNamespace(line_num=1)]))
    monkeypatch.setattr(cli, "run_llm_inline_cleaning", lambda *a, **kw: ([], [], {"incomplete": True}))
    args = ["wash", str(src), "--force-full-rules", "--no-epub", "--out", str(tmp_path / "out"),
            "--project-root", str(tmp_path)]
    if strict:
        args.append("--strict-v2")
    assert cli.main(args) == expected
    result, = json.loads(capsys.readouterr().out)
    assert result["stats"]["llm_stats"] == {
        "incomplete": True, "clean_safe_mode": False,
        "pua_llm_failures": 0, "harmony_llm_failures": 0, "harmony_failed_batches": 0,
    }
    assert result["stats"]["stage_timings_ms"]["llm"] >= 0
    assert BookEditLog.load(Path(result["log_path"])).stats == result["stats"]


def test_latin_safe_spans_do_not_mask_adjacent_noise():
    result = triage_decoded(decode_bytes("他用C语言a编程。\n".encode() * 100))
    assert result.latin_cjk_lines == 100
    assert result.grade == "heavy_inline"


@pytest.mark.parametrize("sentence,slots,grade", [
    ("她正值〇〇年华。", 20, "moderate"),
    ("二〇〇一年夏天。", 0, "clean"),
    ("一九〇〇年冬天。", 0, "clean"),
    ("二〇〇八年春天。", 0, "clean"),
])
def test_harmony_year_exemption(sentence, slots, grade):
    result = triage_decoded(decode_bytes((sentence + "\n").encode() * 20))
    assert (result.harmony_slots, result.grade) == (slots, grade)


def _chapter_lines(headings):
    return [line for heading in headings for line in (heading, "两人相逢后一起漫步街头。" * 20)]


@pytest.mark.parametrize("empty_prefix", [0, 1, 2])
@pytest.mark.parametrize("toc", ["none", "plain", "volume"])
def test_detected_numbered_chapters(empty_prefix, toc):
    headings = [f"{n}. 相逢" for n in range(1, 7)]
    lines = headings[:empty_prefix] + _chapter_lines(headings[empty_prefix:])
    if toc != "none":
        divider = ["第一卷"] if toc == "volume" else []
        lines = ["目录", *headings, *divider, *lines]
    assert analyze_chapter_health(lines) == ChapterHealthSummary(6, stub_chapters=tuple(range(empty_prefix)))


@pytest.mark.parametrize("standard_headings", [False, True])
def test_numbered_prose_lists_not_chapters(standard_headings):
    items = [f"{n}. 第{label}点需要注意。" for n, label in enumerate("一二三四五六", 1)]
    if standard_headings:
        lines = _chapter_lines(["第1章 相逢", "第2章 重逢"])
        lines[2:2] = items
        expected = 2
    else:
        lines = ["他列出了以下注意事项。", *items, "他收起了笔记。"]
        expected = 0
    assert analyze_chapter_health(lines) == ChapterHealthSummary(expected)


@pytest.mark.parametrize("body", [[], ["这一点需要注意。"]])
def test_short_numbered_list_without_bodies_not_chapters(body):
    lines = [line for n in range(1, 7) for line in (f"{n}. 条目", *body)]
    assert analyze_chapter_health(lines) == ChapterHealthSummary(0)


def test_long_numbered_list_inside_standard_chapter_not_chapters():
    lines = _chapter_lines(["第1章 相逢"]) + _chapter_lines(f"{n}. 条目" for n in range(1, 31))
    lines += _chapter_lines(["第2章 重逢"])
    assert analyze_chapter_health(lines) == ChapterHealthSummary(2)


@pytest.mark.parametrize("toc_header", [[], ["目录", ""]])
def test_leading_inline_toc(toc_header):
    headings = [f"第{n}章 相逢" for n in range(1, 21)]
    toc = [line for heading in headings for line in (heading, "")]
    assert analyze_chapter_health(toc_header + toc + _chapter_lines(headings)) == ChapterHealthSummary(20)


@pytest.mark.parametrize("toc_header", [[], ["目录"]])
def test_leading_toc_with_volume_divider(toc_header):
    headings = [f"第{n}章 相逢" for n in range(1, 5)]
    lines = toc_header + headings + ["第一卷"] + _chapter_lines(headings)
    assert analyze_chapter_health(lines) == ChapterHealthSummary(4)


def test_explicit_toc_preserves_empty_real_opening_chapter():
    lines = ["目录", "第1章", "第2章", "第1章"] + _chapter_lines(["第2章"])
    assert analyze_chapter_health(lines) == ChapterHealthSummary(2, stub_chapters=(0,))


def test_leading_toc_with_internal_and_final_volume_boundaries():
    headings = [f"第{n}章 相逢" for n in range(1, 5)]
    lines = ["目录", "第一卷", *headings[:2], "第二卷", *headings[2:],
             "第一卷", headings[0]] + _chapter_lines(headings[1:])
    assert analyze_chapter_health(lines) == ChapterHealthSummary(4, stub_chapters=(0,))


@pytest.mark.parametrize("real_ordinal", [1, 22])
def test_explicit_toc_without_empty_real_chapters(real_ordinal):
    lines = ["目录", *[f"第{n}章 相逢" for n in range(2, 22)]] + _chapter_lines([f"第{real_ordinal}章 相逢"])
    assert analyze_chapter_health(lines) == ChapterHealthSummary(1)


def test_empty_leading_standard_chapters_without_toc_evidence():
    lines = ["第1章", "第2章", "第3章"] + _chapter_lines(["第4章", "第5章"])
    assert analyze_chapter_health(lines) == ChapterHealthSummary(5, stub_chapters=(0, 1, 2))


def test_episode_and_compound_volume_headings():
    episodes = _chapter_lines(["第01集：相逢", "第02集：相逢", "第04集：重逢"])
    assert analyze_chapter_health(episodes) == ChapterHealthSummary(3, missing_ordinal_ranges=("3",))
    compound = _chapter_lines(["第一卷 第1章 初见", "第一卷 第3章 相逢", "第一卷 第4章 重逢",
                               "第二卷 第1章 新篇", "第二卷 第2章 相逢"])
    assert analyze_chapter_health(compound) == ChapterHealthSummary(5, missing_ordinal_ranges=("2",))
    assert analyze_chapter_health(_chapter_lines(["第一篇 开始", "第1章", "第2章"])) == ChapterHealthSummary(2)


@pytest.mark.parametrize("ordinals,missing", [
    ([1, 2, 30, 4, 5], ()),
    ([1, 2, 999, 3, 4], ()),
    ([1, 2, 5, 6], ("3-4",)),
    ([1, 2, 80, 81, 82], ("3-79",)),
    ([1, 2, 600, 601, 602], ("3-599",)),
    ([1, 2, 600, 603, 604], ("3-599", "601-602")),
    ([1, 2, 4, 5, 6], ("3",)),
])
def test_ordinal_misprint_and_confirmed_jump(ordinals, missing):
    assert analyze_chapter_health(_chapter_lines(f"第{n}章" for n in ordinals)).missing_ordinal_ranges == missing


_ARC_ORIGINAL = "青云宗掌门召来弟子，师父传授剑诀，众同门进入秘境寻找灵脉。" * 12
_ARC_NEW = "星舰驾驶员顾远启动量子引擎，指挥宇宙飞船跃迁至太空港。" * 12


def _arc_prefix():
    return [line for n in range(1, 21) for line in (f"第{n}章", _ARC_ORIGINAL)]


@pytest.mark.parametrize("label", ["番外", "外传", "后记", "感言", "楔子", "序章", "序幕", "尾声", "间幕", "间章", "引子"])
@pytest.mark.parametrize("numbered", [False, True])
def test_explicit_interlude_not_splice(label, numbered):
    title = ("第21章 " if numbered else "") + label + "：星舰"
    result = analyze_chapter_health(_arc_prefix() + [title, _ARC_NEW])
    assert result.chapters_scanned == 21
    assert result.splice_suspect_chapters == ()


def test_sustained_viewpoint_switch_updates_baseline():
    lines = _arc_prefix()
    for n in range(21, 46):
        lines.extend([f"第{n}章", _ARC_NEW + f"顾远记录第{n}次航行日志。"])
    health = analyze_chapter_health(lines)
    assert health.chapters_scanned == 45
    assert health.splice_suspect_chapters == (20, 21, 22)


def test_incoherent_consecutive_splices_do_not_replace_baseline():
    passages = [
        "机甲跃迁星际，宇宙飞船反应堆过载。",
        "篮球教练部署战术，前锋抢到篮板，终场比分逆转。",
        "总裁主持董事会，股东讨论季度营收和并购合同。",
        "护士推送患者进入急诊，医生检查诊断报告及心电图。",
        "皇帝召见御史，朝廷诸臣迎接太子登基。",
    ]
    lines = _arc_prefix()
    for n, passage in enumerate(passages, 21):
        lines.extend([f"第{n}章", passage * 12])
    lines.extend(["第26章", _ARC_ORIGINAL])
    assert analyze_chapter_health(lines).splice_suspect_chapters == tuple(range(20, 25))


@pytest.fixture
def stage_router(monkeypatch):
    def install(chat, *, pooled=False):
        router = SimpleNamespace(config={"pools": {"primary": []}} if pooled else {},
                                 default_primary="test", default_secondary=None,
                                 ledger=SimpleNamespace(total_cost_cny=lambda: 0.0), close=lambda: None,
                                 chat=chat, chat_pool=chat)
        monkeypatch.setattr(cli, "LLMRouter", lambda *a, **kw: router)
        return router
    return install


@pytest.mark.parametrize("stage,mode,pooled", [
    ("pua", "runtime", False), ("pua", "timeout", False), ("pua", "length", False),
    ("pua", "gate", False), ("pua", "http", False), ("harmony", "runtime", False), ("harmony", "timeout", False),
    ("harmony", "length", False), ("harmony", "http", False), ("harmony", "length", True), ("harmony", "policy", True),
])
@pytest.mark.parametrize("strict", [False, True])
def test_attempted_stage_failure_batch_exit(tmp_path, capsys, stage_router, stage, mode, pooled, strict):
    calls = []

    def chat(*args, **kwargs):
        calls.append(args)
        if mode == "runtime":
            raise RuntimeError("upstream failed")
        if mode == "timeout":
            raise TimeoutError("upstream timed out")
        if mode == "http":
            request = httpx.Request("POST", "https://example.invalid/chat")
            raise httpx.HTTPStatusError("upstream 503", request=request,
                                        response=httpx.Response(503, request=request))
        if mode == "policy":
            raise RouterContentPolicyError("provider rejected request")
        return "{}", SimpleNamespace(finish_reason="length" if mode == "length" else "stop")

    stage_router(chat, pooled=pooled)
    clean = tmp_path / "clean.txt"
    clean.write_text("普通正文。", encoding="utf-8")
    dirty = tmp_path / "dirty.txt"
    dirty.write_text("这里有\ue000字。" if stage == "pua" else "船员观察**变化。", encoding="utf-8")
    args = ["wash", str(clean), str(dirty), "--no-epub", "--harmony-llm", "--out", str(tmp_path / "out"),
            "--project-root", str(tmp_path)]
    if strict:
        args.append("--strict-v2")
    if pooled:
        args.append("--use-pools")
    assert cli.main(args) == (EXIT_INCOMPLETE if strict else 0)
    clean_result, dirty_result = json.loads(capsys.readouterr().out)
    clean_stats = clean_result["stats"]["llm_stats"]
    assert clean_stats["incomplete"] is False
    assert clean_stats["pua_llm_failures"] == clean_stats["harmony_llm_failures"] == 0
    stats = dirty_result["stats"]["llm_stats"]
    assert calls and stats["incomplete"] is True
    assert stats[f"{stage}_llm_failures"] == (0 if mode == "gate" else len(calls))
    assert stats["harmony_llm_failures" if stage == "pua" else "pua_llm_failures"] == 0
    assert BookEditLog.load(Path(dirty_result["log_path"])).stats == dirty_result["stats"]


@pytest.mark.parametrize("use_model", [False, True])
def test_unattempted_pua_gate_not_incomplete(tmp_path, monkeypatch, stage_router, use_model):
    def unexpected(*args, **kwargs):
        pytest.fail("No LLM call expected")

    router = stage_router(unexpected)
    monkeypatch.setattr(cli, "solve_pua_cipher", lambda *a, **kw: PuaSolveResult(
        1, 1, {}, [], False, 0.0, 0.0, ["gate_failed:coherence"]))
    src = tmp_path / "book.txt"
    src.write_text("这里有\ue000字。", encoding="utf-8")
    result = cli.wash_book(src, project_root=tmp_path, out_dir=tmp_path / "out", router=router,
                           use_model=use_model, render_epub=False, strict_v2=True)
    stats = result["stats"]["llm_stats"]
    assert stats["incomplete"] is False
    assert stats["pua_llm_failures"] == stats["harmony_llm_failures"] == 0


@pytest.mark.parametrize("text", ["这里有\ue000字。", "船员观察**变化。"])
def test_stage_config_error_remains_fatal(tmp_path, stage_router, text):
    def chat(*args, **kwargs):
        raise RouterConfigError("invalid configuration")

    src = tmp_path / "book.txt"
    src.write_text(text, encoding="utf-8")
    with pytest.raises(RouterConfigError, match="invalid configuration"):
        cli.wash_book(src, project_root=tmp_path, out_dir=tmp_path / "out", router=stage_router(chat),
                      use_model=True, render_epub=False, restore_harmony_with_llm=True)


@pytest.mark.parametrize("stage,text,response", [
    ("pua", "学\ue000。", '{"P001":"习"}'),
    ("harmony", "船员观察**变化。", '{"L1":["气温"]}'),
])
def test_successful_stage_not_incomplete(tmp_path, stage_router, stage, text, response):
    calls = []

    def chat(*args, **kwargs):
        calls.append(args)
        return response, SimpleNamespace(finish_reason="stop")

    src = tmp_path / "book.txt"
    src.write_text(text, encoding="utf-8")
    result = cli.wash_book(src, project_root=tmp_path, out_dir=tmp_path / "out", router=stage_router(chat),
                           use_model=True, render_epub=False, restore_harmony_with_llm=True, strict_v2=True)
    stats = result["stats"]["llm_stats"]
    assert calls
    assert stats["incomplete"] is False
    assert stats[f"{stage}_llm_failures"] == 0


@pytest.mark.parametrize("ad_line", [
    "本书首发来自纵横中文网 www.zongheng.com，第一时间看正版内容！",
    "更多免费电子书下载 http://www.pan58.com",
    "热盘搜最新地址：http://www.repanso.com/book/123",
    "TXT小说天堂 http://www.xiaoshuotxt.com",
    "～小  说t  xt 天,堂",
    "小＿说txt天'堂",
    "<a href=http://www.qidian.com>起点中文网 www.qidian.com 欢迎广大书友光临阅读</a>",
    "<a href=http://www.qidian.com>",
    "更多小说加群 712273271",
    "www.kziwx.com",
    "yeudusk",
    "101kks",
    "ujxsw",
    "suimeng",
    "suimеng",
    "分享废卢，刺猬猫等全网小说，每个群的文件不一样（之前的群没了，以下是新群）",
    "（全网小说资源）网盘地址",
    "https://pan.quark.cn/s/69be9df384fa",
    "（小说交流一群：712576368）",
    "（ 备用2群893964460）",
    "以上群号搜不到可以加qq264235286",
    "【本作品来自互联网及出版图书，如侵犯作者合法权益，可私下联系处理，内容版权归作者所有】作品仅供读者预览,请在下载24小时内删除，不得用作商业用途，如果觉得本书不错，请购买正版书籍，感谢对作者的支持！】",
    "手打中！！！！请稍后刷新！！！",
    "正在手打中，客官请稍等片刻，，才能获取最新更新！",
    "本章未完，点击[下一页]继续阅读-->>",
    "(本章未完！)",
    "刚才苏元下令，并没(本章未完！)",
])
def test_triage_catches_real_book_ad_domains_and_blocks_clean_safe_mode(ad_line):
    body = "\n".join([ad_line] * 5 + ["正常小说正文段落。"] * 20)
    tr_utf8 = triage_decoded(decode_bytes(body.encode("utf-8")))
    assert tr_utf8.ad_lines == 5
    assert tr_utf8.grade not in ("clean", "encoding_only")

    # Even legacy GB18030 books with >= 5 real ads must not be misgraded as `encoding_only`
    if "е" not in ad_line:
        tr_gb = triage_decoded(decode_bytes(body.encode("gb18030")))
        assert tr_gb.ad_lines == 5
        assert tr_gb.grade not in ("clean", "encoding_only")


def test_triage_ad_re_spares_legitimate_tech_domains_and_prose():
    safe_lines = [
        "他使用socket.io通信，后端用asp.net和node.js开发。",
        "她打开 https://github.com/org/repo 和 <a href=https://github.com/org/repo>文档</a>。",
        "<a href=https://github.com/user/qidian.txt>笔记</a> 与 <a href=https://example.com/blog/biquge.html>博客</a>。",
        "<a href=https://github.com/user/qidian.com>归档</a> 与 <a href=https://example.com?ref=biquge.com>引用</a>。",
        "<a href=https://notqidian.com>官网</a> 与 <a href=https://qidian.co.evil.com>镜像</a>。",
        "参考 pan58.com.evil.com 与 www.zongheng.com.evil.com 的安全测试样例。",
        "他说这个panel很不错，不是pan580，也不是repanso0。",
        "她写了一本小说。txt文件存放在天堂镇的档案柜里。",
        "他走进了房间。VIP室就在对面。",
        "交易所里的东西还在不断刷新，成功交易的商品就会消失。",
        "营寨此时还未完全建好，但大概的框架已经完成。",
        "逝者已逝，活着的人还要把未完成的事做下去。",
        "“本章未完”四个字印在报尾。",
        "他打开百度云搜索了一份公开课件，又聊起网盘搜索神器的话题。",
    ]
    tr = triage_decoded(decode_bytes(("\n".join(safe_lines * 10)).encode("utf-8")))
    assert tr.ad_lines == 0
    assert tr.grade == "clean"
