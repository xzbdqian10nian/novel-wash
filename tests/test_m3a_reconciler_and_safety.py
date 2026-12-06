"""M3a: original-coordinate vetoes and prompt-only delimiter escaping."""
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import pytest

from novel_wash import cli, inline_rules, llm_cleaner, harmony_restore, pua_solver
from novel_wash.contracts import DecisionVerdict, ProtectionKind, ProtectionStrength
from novel_wash.edit_log import EditOp, apply_and_verify, render_ai_edition, render_reader_edition
from novel_wash.protections import extract_protection_spans, find_kaomoji_spans, reconcile_edit_ops
from novel_wash.verifier import verify_line_decisions


@pytest.mark.parametrize('face', ['Σ(ŎдŎ|||)ﾉﾉ', '(￣ω￣=)', '(╯°□°）╯︵ ┻━┻', '╮(╯▽╰)╭',
                                  '(・∀・)', '(´･_･`)', 'o(*￣▽￣*)ブ', 'QAQ', 'Orz', 'T_T', '=ω=', '(>﹏<)'])
def test_kaomoji(face):
    line = '他说' + face + '然后走了。'
    assert find_kaomoji_spans(line) == [(2, 2 + len(face))]
    assert all(inline_rules._protected_cluster_mask(line, 0)[2:2 + len(face)])


@pytest.mark.parametrize('text', ['(12345678)', '(①②③④)', '(http://example.org)', '（他叹了口气）'])
def test_not_kaomoji(text):
    assert not find_kaomoji_spans(text)


def test_protection_categories():
    lines = ['  第一章 新世界', '二〇〇一年、一九九八年、一九〇〇', '䷀䷿',
             '陆月怡和伍大人、张肆、月怡姑娘、一蹴而就、顾小明', 'HP 100/100',
             '希腊α和²，2^n、mc^2、E=mc^2、ⅠⅡⅢⅣ、C语言、U盘、T病毒、B超、A级、CPU、GPU、WiFi、socket.io、node.js、vue.js、next.js、C++、.NET。',
             '\u200bsāo包 qiāng jǐng', '他说 https://rss.sfacg.com/img/cover.jpg 和 https://github.com/org/repo',
             'Σ(ŎдŎ|||)ﾉﾉ', '一二三四五六七八九', '壹贰叁肆伍', '记住网址：https://example.org']
    spans = extract_protection_spans(lines, proper_nouns={'顾小明', '壹贰叁肆伍'})
    assert all(s.strength == ProtectionStrength.HARD and 0 <= s.start < s.end <= len(lines[s.line]) for s in spans)
    def texts(line, kind):
        return {lines[line][s.start:s.end] for s in spans if s.line == line and s.kind == kind}
    assert texts(0, ProtectionKind.OTHER) == {'  第一章'}
    assert texts(1, ProtectionKind.YEAR) == {'二〇〇一年', '一九九八年', '一九〇〇'}
    assert texts(2, ProtectionKind.HEXAGRAM) == {'䷀䷿'}
    assert {'陆月怡', '伍大人', '张肆', '月怡姑娘', '顾小明'} <= texts(3, ProtectionKind.NAME)
    assert texts(3, ProtectionKind.IDIOM) == {'一蹴而就'}
    assert texts(4, ProtectionKind.PANEL) == {'HP 100/100'}
    assert set('α ² 2^n mc^2 E=mc^2 ⅠⅡⅢⅣ C语言 U盘 T病毒 B超 A级 CPU GPU WiFi socket.io node.js vue.js next.js C++ .NET'.split()) <= texts(5, ProtectionKind.EQUATION)
    assert texts(6, ProtectionKind.PINYIN) == {'sāo', 'qiāng', 'jǐng'}
    assert texts(7, ProtectionKind.URL_LEGIT) == {'https://rss.sfacg.com/img/cover.jpg', 'https://github.com/org/repo'}
    assert texts(8, ProtectionKind.OTHER) == {lines[8]}
    assert not texts(9, ProtectionKind.YEAR)
    assert not texts(10, ProtectionKind.NAME)
    assert not texts(11, ProtectionKind.URL_LEGIT)


@pytest.mark.parametrize('line', ['(' * 10000, 'a' * 9998 + '//', 'a+' * 4999 + '==',
                                  'QAQ ' * 2500, '（他叹了口气）' * 1250, 'https://example.org/' + 'a' * 9980,
                                  'a' * 9900 + ' 记住网址：https://example.org'])
def test_pathological_line_budget(line):
    extract_protection_spans(['warmup'])
    start = perf_counter()
    find_kaomoji_spans(line)
    assert perf_counter() - start < .05
    start = perf_counter()
    extract_protection_spans([line])
    assert perf_counter() - start < .05


def test_clean_book_budget():
    lines = ['她走到窗边，望着远处的山峦，轻声说道。'] * 10000
    start = perf_counter()
    assert not extract_protection_spans(lines)
    assert perf_counter() - start < 1.0


def test_reconcile_original_coordinates():
    lines = ['陆月怡\u200b走过。', '第一章 \ue001', 'HP 100/100', '甲乙丙']
    def op(line, start, end, tier='rule_sym', after='', status='approved'):
        return EditOp(line, start, end, 'sub' if after else 'del', lines[line-1][start:end],
                      after, tier, 'test', 'test', status)
    edits = [op(1, 0, 1), op(1, 3, 4), op(2, 0, 3, 'ad'), op(2, 4, 5, 'pua', '甲'),
             op(3, 0, 2, 'ad'), op(4, 0, 1), op(4, 0, 2, status='review'), op(4, 2, 3, status='review')]
    kept, decisions, rows = reconcile_edit_ops(lines, edits, extract_protection_spans(lines))
    assert [d.verdict for d in decisions].count(DecisionVerdict.VETOED) == 2
    assert len(rows) == 2 and all(r['reason'].startswith('vetoed_by_protection:') for r in rows)
    assert rows[0]['original'] == lines[0]
    assert apply_and_verify(lines, kept)[0] == ['陆月怡走过。', '第一章 甲', ' 100/100', '乙丙']
    assert apply_and_verify(lines, kept, include_review=True)[0][-1] == '乙'
    # A less confident PUA substitution is still authoritative on its span.
    pua = replace(op(2, 4, 5, 'pua', '甲'), confidence=.3)
    kept, _, _ = reconcile_edit_ops(lines, [pua, op(2, 4, 5)], extract_protection_spans(lines))
    assert kept == [pua]


def test_verifier_hard_veto():
    line = '陆月怡甲'
    task = inline_rules.DirtyLineTask(1, line, line, list(range(len(line))), '⟦1陆⟧月怡⟦2甲⟧', [
        inline_rules.InlineCandidateSite(1, 0, 1, '陆', 'N', 'test'),
        inline_rules.InlineCandidateSite(2, 3, 4, '甲', 'N', 'test'),
    ])
    out = verify_line_decisions(task, {1, 2}, 'test', protections=extract_protection_spans([line]))
    assert out.rejected_count == 1
    assert [e.before for e in out.edits] == ['甲']


def test_prompt_escaping():
    literal = '⟦1甲⟧、⟦SLOT0⟧、⟦?⟧'
    escaped = '〖1甲〗、〖SLOT0〗、〖?〗'
    line = f'他{literal}看见霖Ƨ亻尔〃月漪。'
    res = inline_rules.analyze_inline_pollution([line], [], set())
    task = res.tasks[0]
    assert task.orig_line == line and literal in task.pre_peeled_line
    assert escaped in task.tagged_text
    assert all(f'⟦{site.cid}{site.char}⟧' in task.tagged_text for site in task.candidates)
    task = replace(task, line_num=2)
    context = [literal, task.pre_peeled_line, literal]
    assert llm_cleaner._task_context_pair(2, context) == (escaped, escaped)
    prompt = llm_cleaner.format_batch_user_prompt([task], context)
    assert prompt.count(escaped) == 3
    assert literal not in prompt

    prompts = []
    def fill(system, prompt):
        prompts.append(prompt)
        return '{"L2":["淡然"]}'
    harmony_restore.restore_known_slots([literal, f'他**地一笑，写下{literal}。'], llm_fill=fill)
    assert prompts and prompts[0].count(escaped) == 2
    assert prompts[0].count('⟦SLOT1⟧') == 1
    assert '⟦SLOT0⟧' not in prompts[0]
    cp = '\ue001'
    assert pua_solver._collect_contexts([literal + cp], [cp], {})[cp] == [escaped + '⟦?⟧']
    assert pua_solver._render_tag_line(literal + cp, {}, highlight_cp=cp) == escaped + '⟦?⟧'


def test_wash_preserves_prose_and_replay(tmp_path):
    lines = ['Σ(ŎдŎ|||)ﾉﾉ', '(￣ω￣=)', '陆月怡见到伍大人。', '二〇〇一年', '䷀', 'HP 100/100',
             'https://rss.sfacg.com/img/cover.jpg', '\u200bsāo包', '他写下⟦1甲⟧、⟦SLOT0⟧、⟦?⟧。']
    src = tmp_path / 'book.txt'
    src.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    result = cli.wash_book(src, project_root=tmp_path, out_dir=tmp_path / 'out', use_model=False,
                           render_epub=False, force_full_rules=True)
    log = json.loads(Path(result['log_path']).read_text())
    report = json.loads(Path(result['report_path']).read_text())
    assert set(report['decision_counts']) == {'applied', 'review', 'review_queue', 'rejected'}
    assert result['stats']['vetoed_by_protection'] > 0
    assert report['decision_counts']['rejected'] >= result['stats']['vetoed_by_protection']
    edits = [EditOp.from_dict(e) for e in log['edits']]
    expected = [line.replace('\u200b', '') for line in lines]
    for include_review in (False, True):
        assert apply_and_verify(lines, edits, include_review=include_review)[0] == expected
    assert Path(result['ai_path']).read_text() == render_ai_edition(lines, edits)
    assert Path(result['reader_path']).read_text() == render_reader_edition(lines, edits)
    assert all(line in Path(result['reader_path']).read_text() for line in expected)


def test_p2_37_cleared_soup_lines_seed_self_learner():
    lines = [
        '他走进房间，轻轻叹了口气。',
        '群号：饵衫*丝捂}硫琦岜氿依',
        '群号：饵衫*丝捂}硫琦岜氿依',
        '群号：饵衫*丝捂}硫琦岜氿依',
    ]
    soup_edits = [
        EditOp(
            line=ln, start=0, end=len(lines[ln - 1]), op='clear_line',
            before=lines[ln - 1], after='', tier='soup', reason='group_soup_high_conf',
            source='rule:group_soup', status='approved',
        )
        for ln in (2, 3, 4)
    ]
    res = inline_rules.analyze_inline_pollution(lines, soup_edits, {2, 3, 4})
    assert {'饵', '衫', '丝', '捂', '硫', '琦', '岜', '氿', '依'}.issubset(res.eligible_cjk)
    assert '群' in res.eligible_cjk


def test_m3_golden_cases_and_truncation_health_preservation(tmp_path):
    cases = [
        c for c in json.loads(
            (Path(__file__).parent / 'fixtures/golden_v2/cases.json').read_text(encoding='utf-8')
        )
        if c['target_milestone'] == 'M3'
    ]
    assert len(cases) >= 6
    for case in cases:
        case_dir = tmp_path / case['id']
        case_dir.mkdir()
        src = case_dir / 'book.txt'
        src.write_text(case['input_text'], encoding='utf-8')
        result = cli.wash_book(src, project_root=case_dir, out_dir=case_dir / 'out',
                               use_model=False, render_epub=False)
        reader = Path(result['reader_path']).read_text(encoding='utf-8')
        for keep in case['expected_preserve']:
            assert keep in reader, case['id']
        for drop in case['expected_remove']:
            assert drop not in reader, case['id']

    # Mid-chapter pagination stitch inside a full chapter is removed WITHOUT flagging truncated_chapters,
    # whereas tail truncation removes boilerplate WHILE preserving truncated_chapters=(1,).
    book = tmp_path / 'trunc_mix.txt'
    filler = '他沿着青石小径缓缓前行，风吹过竹林发出沙沙声响。' * 15
    book.write_text(
        f'第1章 完整章\n{filler}\n本章未完，请点击下一页继续阅读\n{filler}\n'
        f'第2章 截断章\n{filler}\n突然门开了，本章未完，请点击下一页继续阅读\n',
        encoding='utf-8',
    )
    res = cli.wash_book(book, project_root=tmp_path / 'tm', out_dir=tmp_path / 'tm_out',
                        use_model=False, render_epub=False)
    reader = Path(res['reader_path']).read_text(encoding='utf-8')
    assert '本章未完' not in reader
    assert res['stats']['chapter_health']['truncated_chapters'] == [1]
    report = json.loads(Path(res['report_path']).read_text(encoding='utf-8'))
    assert report['chapter_health']['truncated_chapters'] == [1]
    assert report['verdict'] != 'pass'


def test_p0_1_tail_group_soup_and_ad_tier_hard_veto(tmp_path):
    lines = [
        '“我带你去。”https://github.com/org/repo/issues/123',
        '“我带你去。”一九九八',
        '“我带你去。”⟦SLOT123⟧',
        '“我带你去。”（123°ω°）',
        '“我带你去。”HP 100/100',
        '正文[img]some⟦SLOT0⟧/file[/img]结束。',
    ]
    ir = inline_rules.analyze_inline_pollution(lines, [], set())
    tail_ops = [e for e in ir.pre_edits if e.reason == 'tail_group_soup']
    assert tail_ops and all(e.tier == 'soup' for e in tail_ops)

    src = tmp_path / 'p01.txt'
    src.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    res = cli.wash_book(src, project_root=tmp_path / 'p', out_dir=tmp_path / 'o',
                        use_model=False, render_epub=False, force_full_rules=True)
    reader_lines = Path(res['reader_path']).read_text(encoding='utf-8').splitlines()
    assert reader_lines == lines

    # tier='ad' clear_line on structured panel line MUST be vetoed, and tier='ad' del
    # MUST still obey all non-panel HARD protections while allowing inline ad del on panel.
    panel_lines = [
        'HP 100/100',
        'HP 100/100 记住网址：https://example.org',
        '正文[img]some⟦SLOT0⟧/file[/img]结束。',
        '陆月怡 一九九八 https://github.com/org/repo E=mc^2 sāo ䷀ QAQ',
    ]
    spans = extract_protection_spans(panel_lines)
    ad_clear_panel = EditOp(1, 0, len(panel_lines[0]), 'clear_line', panel_lines[0], '', 'ad', 'ad_clear', 'rule:group_soup', 'approved')
    ad_start = panel_lines[1].index('记住网址')
    ad_inline_on_panel = EditOp(2, ad_start, len(panel_lines[1]), 'del', panel_lines[1][ad_start:], '', 'ad', 'inline_ad', 'rule:group_soup', 'approved')
    ad_img_marker = EditOp(3, 2, panel_lines[2].index('结束'), 'del', panel_lines[2][2:panel_lines[2].index('结束')], '', 'ad', 'inline_ad', 'rule:group_soup', 'approved')
    ad_hard_tokens = [
        EditOp(4, panel_lines[3].index(tok), panel_lines[3].index(tok) + len(tok), 'del', tok, '', 'ad', 'inline_ad', 'rule:group_soup', 'approved')
        for tok in ('陆月怡', '一九九八', 'https://github.com/org/repo', 'E=mc^2', 'sāo', '䷀', 'QAQ')
    ]
    kept, decs, rows = reconcile_edit_ops(panel_lines, [ad_clear_panel, ad_inline_on_panel, ad_img_marker, *ad_hard_tokens], spans)
    assert decs[0].verdict == DecisionVerdict.VETOED
    assert decs[1].verdict == DecisionVerdict.APPLIED
    assert decs[2].verdict == DecisionVerdict.VETOED
    assert all(d.verdict == DecisionVerdict.VETOED for d in decs[3:])
    assert kept == [ad_inline_on_panel]
    assert len(rows) == 2 + len(ad_hard_tokens)


def test_p0_2_reconcile_before_post_cleanup_and_post_cleanup_veto(tmp_path, monkeypatch):
    # 1. Equation inside parens + glued math-italic noise: opening `（` must NOT be deleted when equation edit is vetoed.
    src1 = tmp_path / 'eq.txt'
    src1.write_text('他写下（x_1=y）𝐚噪声。\n', encoding='utf-8')
    res1 = cli.wash_book(src1, project_root=tmp_path / 'p1', out_dir=tmp_path / 'o1',
                         use_model=False, render_epub=False, force_full_rules=True)
    out1 = Path(res1['reader_path']).read_text(encoding='utf-8').strip()
    assert out1 == '他写下（x_1=y）𝐚噪声。'

    # 2. Vetoed name deletion inside parens must NOT trigger post_cleanup empty-bracket deletion of `（` and `）`.
    lines2 = ['他说（伍大人）来了。', '她看到（陆月怡）走过。']
    orig_analyze = cli.analyze_inline_pollution

    def fake_analyze(work_lines, soup_edits, soup_nums):
        res = orig_analyze(work_lines, soup_edits, soup_nums)
        res.pre_edits.extend([
            EditOp(1, 3, 6, 'del', '伍大人', '', 'rule_sym', 'test_name_del', 'rule:inline_rules', 'approved'),
            EditOp(2, 4, 7, 'del', '陆月怡', '', 'rule_sym', 'test_name_del', 'rule:inline_rules', 'approved'),
        ])
        return res

    monkeypatch.setattr(cli, 'analyze_inline_pollution', fake_analyze)
    src2 = tmp_path / 'names.txt'
    src2.write_text('\n'.join(lines2) + '\n', encoding='utf-8')
    res2 = cli.wash_book(src2, project_root=tmp_path / 'p2', out_dir=tmp_path / 'o2',
                         use_model=False, render_epub=False, force_full_rules=True)
    assert Path(res2['reader_path']).read_text(encoding='utf-8').splitlines() == lines2

    # 3. Post-cleanup edit itself overlapping a HARD protection must ALSO be vetoed.
    monkeypatch.setattr(cli, 'analyze_inline_pollution', orig_analyze)
    monkeypatch.setattr(
        cli, 'cleanup_post_edit_artifacts',
        lambda raw_lines, surviving: [
            EditOp(1, 3, 6, 'del', '伍大人', '', 'post_cleanup', 'post_edit_bad_cleanup', 'rule:post_cleanup', 'approved')
        ],
    )
    res3 = cli.wash_book(src2, project_root=tmp_path / 'p3', out_dir=tmp_path / 'o3',
                         use_model=False, render_epub=False, force_full_rules=True)
    assert Path(res3['reader_path']).read_text(encoding='utf-8').splitlines() == lines2
    assert res3['stats']['vetoed_by_protection'] >= 1


def test_p1_2_pua_decoded_protections_on_working_lines(tmp_path, monkeypatch):
    from novel_wash.pua_solver import PuaSolveResult

    raw_lines = [
        '第\ue001章 新世界',
        '陆\ue002怡见到顾小\ue003。',
        '二〇〇\ue001年',
    ]
    cmap = {'\ue001': '一', '\ue002': '月', '\ue003': '明'}
    pua_edits = pua_solver._build_pua_edits(raw_lines, cmap, source='pua:test')
    monkeypatch.setattr(
        cli, 'solve_pua_cipher',
        lambda lines, cache_dir, **kw: PuaSolveResult(
            char_map=cmap, edits=pua_edits, pua_count=len(pua_edits), unique_codepoints=len(cmap),
            jieba_ratio_before=0.5, jieba_ratio_after=0.95, cache_hit=False, uncertain_codepoints=[],
        ),
    )
    orig_analyze = cli.analyze_inline_pollution

    def fake_analyze(work_lines, soup_edits, soup_nums):
        res = orig_analyze(work_lines, soup_edits, soup_nums)
        res.proper_nouns = ['顾小明']
        res.pre_edits.extend([
            EditOp(1, 0, 3, 'del', work_lines[0][0:3], '', 'rule_sym', 'bad_heading', 'rule:inline_rules', 'approved'),
            EditOp(2, 0, 3, 'del', work_lines[1][0:3], '', 'rule_sym', 'bad_name1', 'rule:inline_rules', 'approved'),
            EditOp(2, 5, 8, 'del', work_lines[1][5:8], '', 'rule_sym', 'bad_name2', 'rule:inline_rules', 'approved'),
            EditOp(3, 0, 5, 'del', work_lines[2][0:5], '', 'rule_sym', 'bad_year', 'rule:inline_rules', 'approved'),
        ])
        return res

    monkeypatch.setattr(cli, 'analyze_inline_pollution', fake_analyze)
    src = tmp_path / 'pua_prot.txt'
    src.write_text('\n'.join(raw_lines) + '\n', encoding='utf-8')
    res = cli.wash_book(src, project_root=tmp_path / 'pp', out_dir=tmp_path / 'po',
                        use_model=False, render_epub=False, force_full_rules=True)
    assert Path(res['ai_path']).read_text(encoding='utf-8').splitlines() == [
        '第一章 新世界',
        '陆月怡见到顾小明。',
        '二〇〇一年',
    ]
    assert [ln for ln in Path(res['reader_path']).read_text(encoding='utf-8').splitlines() if ln] == [
        '第一章 新世界',
        '陆月怡见到顾小明。',
        '二〇〇一年',
    ]
    assert res['stats']['vetoed_by_protection'] == 4


def test_pua_codepoint_verification_and_forgery_rejection():
    assert not pua_solver._is_valid_bijection({'\ue001': '甲', '第': '错'})
    assert pua_solver._is_valid_bijection({'\ue001': '甲', '\ue002': '乙'})
    built = pua_solver._build_pua_edits(['第\ue001章'], {'\ue001': '一', '第': '错'}, source='test')
    assert [(e.start, e.end, e.before, e.after) for e in built] == [(1, 2, '\ue001', '一')]

    lines = ['第一章 新世界', '陆月怡走了。']
    spans = extract_protection_spans(lines)
    forged_clear = EditOp(1, 0, len(lines[0]), 'clear_line', lines[0], '', 'pua', 'pua_fake', 'pua_fake', 'approved', 1.0)
    forged_sub = EditOp(2, 0, 1, 'sub', '陆', '错', 'pua', 'pua_fake', 'pua_fake', 'approved', 1.0)
    kept, decs, rows = reconcile_edit_ops(lines, [forged_clear, forged_sub], spans)
    assert [d.verdict for d in decs] == [DecisionVerdict.VETOED, DecisionVerdict.VETOED]
    assert not kept and len(rows) == 2


def test_reconciler_invariants_and_llm_protections_and_decision_counts(tmp_path, monkeypatch):
    # 1. Duplicate proposal IDs on HARD span -> first VETOED, second REJECTED(duplicate_proposal_id), 1 veto row.
    lines_dup = ['陆月怡走了。']
    op_dup = EditOp(1, 0, 3, 'del', '陆月怡', '', 'rule_sym', 'dup', 'test', 'approved', 0.9)
    kept_d, decs_d, rows_d = reconcile_edit_ops(lines_dup, [op_dup, op_dup], extract_protection_spans(lines_dup))
    assert [(d.verdict, d.reason_code) for d in decs_d] == [
        (DecisionVerdict.VETOED, 'hard_protection_overlap'),
        (DecisionVerdict.REJECTED, 'duplicate_proposal_id'),
    ]
    assert not kept_d and len(rows_d) == 1

    # 2. clear_line vs zero-width ins(0, 0) and ins(len, len) NEVER both APPLIED.
    lines_ci = ['外裙1234567']
    cl = EditOp(1, 0, len(lines_ci[0]), 'clear_line', lines_ci[0], '', 'soup', 'c', 'rule:group_soup', 'approved', 0.95)
    ins0 = EditOp(1, 0, 0, 'ins', '', '序', 'rule_sym', 'i0', 'test', 'approved', 0.90)
    ins_end = EditOp(1, len(lines_ci[0]), len(lines_ci[0]), 'ins', '', '尾', 'rule_sym', 'ie', 'test', 'approved', 0.99)
    for pair in ([cl, ins0], [cl, ins_end]):
        kept_ci, decs_ci, _ = reconcile_edit_ops(lines_ci, pair, [])
        assert [d.verdict for d in decs_ci].count(DecisionVerdict.APPLIED) == 1
        assert [d.verdict for d in decs_ci].count(DecisionVerdict.REJECTED) == 1
        apply_and_verify(lines_ci, kept_ci, include_review=True)

    # 3. status='review' overlapping HARD protection is dropped so include_review=True preserves HARD spans.
    rev_op = EditOp(1, 0, 3, 'del', '陆月怡', '', 'llm_tier_c', 'tier_c', 'llm:test', 'review', 0.5)
    kept_r, _, rows_r = reconcile_edit_ops(lines_dup, [rev_op], extract_protection_spans(lines_dup))
    assert not kept_r and len(rows_r) == 1
    assert apply_and_verify(lines_dup, kept_r, include_review=True)[0] == lines_dup

    # 4. run_llm_inline_cleaning passes protections to verify_line_decisions.
    line_llm = '陆月怡甲'
    task = inline_rules.DirtyLineTask(1, line_llm, line_llm, list(range(len(line_llm))), '⟦1陆⟧月怡⟦2甲⟧', [
        inline_rules.InlineCandidateSite(1, 0, 1, '陆', 'N', 'test'),
        inline_rules.InlineCandidateSite(2, 3, 4, '甲', 'N', 'test'),
    ])
    analysis = inline_rules.InlineAnalysisResult(
        pre_edits=[], proper_nouns=[], eligible_cjk=set(), tasks=[task], dirty_line_nums={1},
    )

    class _FakeRouter:
        config = {}
        ledger = type('L', (), {'total_cost_cny': staticmethod(lambda: 0.0)})()

        def chat(self, model, sys_p, usr_p, group=None):
            return '{"L1":{"del":[1,2],"keep":[]}}', type('M', (), {'finish_reason': 'stop'})()

    llm_edits, _, llm_stats = llm_cleaner.run_llm_inline_cleaning(
        analysis, [line_llm], _FakeRouter(),
        primary_model='test-m', secondary_model=None, source_sha256='abc',
        protections=extract_protection_spans([line_llm]),
    )
    assert llm_stats['rejected_ops'] == 1
    assert [e.before for e in llm_edits] == ['甲']

    # 5. wash_book decision_counts['rejected'] includes reconciler REJECTED + VETOED with exact 4 keys.
    orig_reconcile = cli.reconcile_edit_ops

    def inject_duplicate(raw_lines, edits, prots, **kw):
        dup = EditOp(1, 0, 3, 'del', '陆月怡', '', 'rule_sym', 'dup', 'test', 'approved', 0.9)
        return orig_reconcile(raw_lines, [*edits, dup, dup], prots, **kw)

    monkeypatch.setattr(cli, 'reconcile_edit_ops', inject_duplicate)
    src = tmp_path / 'counts.txt'
    src.write_text('陆月怡走了。\n', encoding='utf-8')
    res = cli.wash_book(src, project_root=tmp_path / 'cp', out_dir=tmp_path / 'co',
                        use_model=False, render_epub=False, force_full_rules=True)
    report = json.loads(Path(res['report_path']).read_text(encoding='utf-8'))
    assert set(report['decision_counts']) == {'applied', 'review', 'review_queue', 'rejected'}
    # 1 VETOED + 1 REJECTED(duplicate_proposal_id) => rejected >= vetoed + 1
    assert res['stats']['vetoed_by_protection'] >= 1
    assert report['decision_counts']['rejected'] >= res['stats']['vetoed_by_protection'] + 1


def test_kaomoji_boundaries_long_urls_panel_colon_and_uppercase_years(tmp_path):
    neg_kaomoji = [
        '（气温30°C，混入\u200b噪声）',
        '（室温20°C，\u200b继续）',
        '（结城・明日奈\u200b）',
        '（这是一个co-op游戏\u200b）',
        '（www.biquget.org）',
        '(30°C)',
        '(45°)',
        '(co-op)',
        '(test.org)',
    ]
    for s in neg_kaomoji:
        assert not find_kaomoji_spans(s), s
    assert find_kaomoji_spans('（123°ω°）') == [(0, 8)]

    # Invisible chars inside temperature/name/co-op parentheticals MUST be cleaned by wash_book.
    src = tmp_path / 'neg_k.txt'
    prose_neg = neg_kaomoji[:4]
    src.write_text('\n'.join(prose_neg) + '\n', encoding='utf-8')
    res = cli.wash_book(src, project_root=tmp_path / 'kp', out_dir=tmp_path / 'ko',
                        use_model=False, render_epub=False, force_full_rules=True)
    assert Path(res['reader_path']).read_text(encoding='utf-8').splitlines() == [
        s.replace('\u200b', '') for s in prose_neg
    ]

    # Long (>256 char) scraper URLs must NOT get URL_LEGIT, while legitimate URLs still do.
    prefix = '甲' * 300 + ' '
    for bad_url in (
        'https://www.biquge.com/book/123.html',
        'https://www.69shuba.com/txt/123.htm',
        'https://www.piaotian.com/html/1/123.html',
        'https://www.biquge5200.cc/12_34/56.html',
    ):
        spans = extract_protection_spans([prefix + bad_url])
        assert not [s for s in spans if s.kind == ProtectionKind.URL_LEGIT], bad_url
    good_line = prefix + 'https://github.com/org/repo'
    good_spans = [s for s in extract_protection_spans([good_line]) if s.kind == ProtectionKind.URL_LEGIT]
    assert [good_line[s.start:s.end] for s in good_spans] == ['https://github.com/org/repo']

    # Structured line with colon (`ID: ABCDEF`) receives PANEL span.
    panel_spans = [s for s in extract_protection_spans(['ID: ABCDEF']) if s.kind == ProtectionKind.PANEL]
    assert len(panel_spans) == 1 and panel_spans[0].rule_id == 'structured_line'

    # Uppercase Chinese financial years emit YEAR without blocking adjacent financial watermark removal.
    year_lines = [
        '石碑立于壹玖玖陆年秋。',
        '壹玖玖捌年与贰零零捌年。',
        '石碑立于壹贰叁肆壹玖玖陆年秋。',
    ]
    y_spans = extract_protection_spans(year_lines)
    assert [year_lines[0][s.start:s.end] for s in y_spans if s.line == 0 and s.kind == ProtectionKind.YEAR] == ['壹玖玖陆年']
    assert [year_lines[1][s.start:s.end] for s in y_spans if s.line == 1 and s.kind == ProtectionKind.YEAR] == ['壹玖玖捌年', '贰零零捌年']
    assert [year_lines[2][s.start:s.end] for s in y_spans if s.line == 2 and s.kind == ProtectionKind.YEAR] == ['壹玖玖陆年']


def test_pua_polish_round3_escapes_prompt_delimiters():
    from collections import Counter

    literal = '⟦1甲⟧、⟦SLOT0⟧、⟦?⟧'
    escaped = '〖1甲〗、〖SLOT0〗、〖?〗'
    lines = [
        f'无加密行包含{literal}测试。',
        f'含加密\ue001行包含{literal}测试。',
    ]
    seen_r3_prompts: list[str] = []

    def fake_llm(sys_p: str, usr_p: str, model: str) -> str:
        if '当前译字[HEX]' in sys_p:
            seen_r3_prompts.append(usr_p)
        return '{}'

    pua_solver._polish_pua_map_globally(
        lines=lines,
        ordered_cps=['\ue001'],
        char_map={'\ue001': '字'},
        lines_by_cp={'\ue001': [lines[1]]},
        counts=Counter({'\ue001': 1}),
        llm_call=fake_llm,
        primary_model='m1',
        secondary_model='m2',
    )
    assert seen_r3_prompts
    r3_text = '\n'.join(seen_r3_prompts)
    assert r3_text.count(escaped) == 2
    assert '⟦' not in r3_text and '⟧' not in r3_text


def test_chapter_health_vocab_tail_truncation_toc_volume_and_alignment(tmp_path):
    from novel_wash.chapter_health import analyze_chapter_health

    filler500 = '他沿着青石小径缓缓前行，微风拂过竹林发出沙沙声响。' * 21
    tail100 = '远处灯火渐明，两人相视一笑，快步走向山门。' * 5

    # 1. Unified stub & truncation vocab (simplified + traditional)
    for stub_phrase in (
        '内容更新后需要重新刷新',
        '內容更新後，需要重新刷新',
        '請稍後刷新',
        '本章內容正在手打',
        '請刷新頁面',
    ):
        h = analyze_chapter_health(['第1章 占位', stub_phrase + '，正文稍后补全。' * 4])
        assert h.stub_chapters == (0,), stub_phrase

    for trunc_phrase in (
        '突然门开了，本章未完，点击下一页继续阅读',
        '突然门开了，请翻页继续阅读！',
        '突然门开了，請翻頁繼續閱讀！',
        '突然门开了，點擊下一頁',
        '突然门开了，請點擊下一頁繼續閱讀',
        '小主，这个章节后面还有哦，后面更精彩！',
        '小主，這個章節後面還有哦，後面更精彩！',
        '未完待续，请翻页',
    ):
        h = analyze_chapter_health(['第1章 截断', filler500 + trunc_phrase])
        assert h.truncated_chapters == (0,), trunc_phrase

    # 2. Mid-chapter pagination stitch inside last 200 chars with 100 chars prose after is NOT truncated.
    h_mid = analyze_chapter_health(['第1章 正常', filler500 + '本章未完，请点击下一页继续阅读' + tail100])
    assert h_mid.truncated_chapters == ()

    # 3. _toc_end must NOT overwrite chapter-1 restart with a later volume divider when ch1 is empty.
    h_toc = analyze_chapter_health(['目录', '第1章 初遇', '第2章 重逢', '第1章 初遇', '第一卷', '第2章 重逢', filler500])
    assert h_toc.chapters_scanned == 2
    assert h_toc.stub_chapters == (0,)

    # 4a. TOC + www.yeudusk.com + duplicate body titles alignment (end-to-end via wash_book).
    src_a = tmp_path / 'align_a.txt'
    src_a.write_text('\n'.join([
        '目录', '第一章 同名', 'www.yeudusk.com', '第二章 结局',
        '第一章 同名', filler500, '本章未完，请点击下一页继续阅读',
        '第二章 结局', filler500,
    ]) + '\n', encoding='utf-8')
    res_a = cli.wash_book(src_a, project_root=tmp_path / 'pa', out_dir=tmp_path / 'oa', use_model=False, render_epub=False)
    assert res_a['stats']['chapter_health']['chapters_scanned'] == 2
    assert res_a['stats']['chapter_health']['truncated_chapters'] == [0]

    # 4b. Dirty pre-wash heading >50 chars must NOT be dropped and merged into chapter 1.
    dirty_h2 = '第2章 暗室 ｈｔｔｐｓ://www.yeudusk.com/book/123456789012345678901234567890.html'
    src_b = tmp_path / 'align_b.txt'
    src_b.write_text('\n'.join([
        '第1章 序幕', filler500,
        dirty_h2, filler500, '本章未完，请点击下一页继续阅读',
    ]) + '\n', encoding='utf-8')
    res_b = cli.wash_book(src_b, project_root=tmp_path / 'pb', out_dir=tmp_path / 'ob', use_model=False, render_epub=False)
    assert res_b['stats']['chapter_health']['chapters_scanned'] == 2
    assert res_b['stats']['chapter_health']['truncated_chapters'] == [1]

    # 4c. Duplicate unnumbered headings (`番外 www.yeudusk.com` complete vs `番外` truncated).
    src_c = tmp_path / 'align_c.txt'
    src_c.write_text('\n'.join([
        '番外 www.yeudusk.com', filler500,
        '番外', filler500, '本章未完，请点击下一页继续阅读',
    ]) + '\n', encoding='utf-8')
    res_c = cli.wash_book(src_c, project_root=tmp_path / 'pc', out_dir=tmp_path / 'oc', use_model=False, render_epub=False)
    assert res_c['stats']['chapter_health']['chapters_scanned'] == 2
    assert res_c['stats']['chapter_health']['truncated_chapters'] == [1]

    # Also verify duplicate unnumbered headings when an extra TOC `番外` causes len(pre) > len(chapters).
    h_c_toc = analyze_chapter_health(
        ['番外', '甲' * 300, '番外', '乙' * 300],
        source_lines=['番外', 'www.yeudusk.com', '番外 www.yeudusk.com', '甲' * 300, '番外', '乙' * 300, '本章未完，请点击下一页继续阅读'],
    )
    assert h_c_toc.chapters_scanned == 2
    assert h_c_toc.truncated_chapters == (1,)


def test_m3_r3_closure_regressions():
    import time
    from novel_wash.chapter_health import analyze_chapter_health
    from novel_wash.group_soup import detect_explicit_ads_only, detect_soup_and_ads

    # 1. baf67384 P1-NEW: chapter_health dirty heading tail ReDoS must stay linear (< 0.05s)
    for bad_line in (
        'a' * 20000 + 'x',
        '[img]a' * 2000 + 'x',
        '第1章 标题' + ' www.a.com' * 2000,
    ):
        t0 = time.perf_counter()
        h = analyze_chapter_health(['第1章 开始', '正文内容。' * 20], source_lines=['第1章 开始', bad_line])
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.05, f'chapter_health slow ({elapsed:.3f}s) on {bad_line[:30]!r}'
        assert h.chapters_scanned == 1

    # 2. Sol P1-1: old lingdian patterns must not strip https://m.lingdiancom.org/paper or m.lingdianlab.org/paper
    for legit in ('证据保存在 https://m.lingdiancom.org/paper。', '证据保存在 https://m.lingdianlab.org/paper。'):
        assert detect_explicit_ads_only([legit]) == []
        se, _, _, _ = detect_soup_and_ads([legit])
        assert se == []

    # 3. Sol P1-2: paired dialogue > 120 chars protects inline ads, and pathological unclosed quotes stay O(N)
    long_dialogue = '她说：“' + '这是很长的一段人物对话内容。' * 12 + '证据在 www.yeudusk.com，别改。”'
    assert len(long_dialogue) > 160
    assert detect_explicit_ads_only([long_dialogue]) == []
    se_ld, _, _, _ = detect_soup_and_ads([long_dialogue])
    assert se_ld == []
    t0 = time.perf_counter()
    assert detect_explicit_ads_only(['“' * 10000 + 'www.yeudusk.com']) is not None
    assert time.perf_counter() - t0 < 0.05

    # 4. Sol P1-3: long line (>256 chars) keeps URL_LEGIT protection inside dialogue quotes
    long_url_line = '前文说明。' * 55 + '她说：“记住网址：https://github.com/org/repo。”'
    assert len(long_url_line) > 260
    spans = extract_protection_spans([long_url_line])
    assert any(sp.rule_id == 'legitimate_url' and long_url_line[sp.start:sp.end] == 'https://github.com/org/repo' for sp in spans)

    # 5. Sol P1-4: pagination marker + standalone URL line + 100-char continuation must NOT flag truncated_chapters
    cont = '接下来的真实正文内容继续展开。' * 10
    h_cont = analyze_chapter_health(
        ['第1章 续接', '前段正文。' * 40, cont],
        source_lines=['第1章 续接', '前段正文。' * 40, '本章未完，请点击下一页继续阅读', 'https://www.yeudusk.com/next', cont],
    )
    assert h_cont.truncated_chapters == ()

    # 6. Sol IRI tail bonus: https://github.com/路径/资料 fully covered by URL_LEGIT before CJK & ASCII punct
    for iri_line in (
        '详见 https://github.com/路径/资料。',
        '详见 (https://github.com/路径/资料), 后续',
        '详见 https://github.com/路径/资料; 后续',
    ):
        iri_spans = extract_protection_spans([iri_line])
        assert any(sp.rule_id == 'legitimate_url' and iri_line[sp.start:sp.end] == 'https://github.com/路径/资料' for sp in iri_spans), iri_line


def test_live_shadow_audit_polishes():
    from novel_wash.group_soup import detect_explicit_ads_only, detect_soup_and_ads

    # 1. qimao:215780 glued `阅读库 www.yeudusk.comyeudusk www.yeudusk.com`
    glued = '他走进房间。阅读库 www.yeudusk.comyeudusk www.yeudusk.com'
    for edits in (detect_explicit_ads_only([glued]), detect_soup_and_ads([glued])[0]):
        out, _ = apply_and_verify([glued], edits)
        assert out[0].strip() == '他走进房间。'

    # 2. qq:57945897 truncated fullwidth `一秒记住ｈｔｔｐs://ｍ．` (full-line & inline; dialogue preserved)
    for line, expected in (
        ('一秒记住ｈｔｔｐs://ｍ．', ''),
        ('正文结尾。一秒记住ｈｔｔｐs://ｍ．', '正文结尾。'),
        ('他说：“一秒记住ｈｔｔｐs://ｍ．”', '他说：“一秒记住ｈｔｔｐs://ｍ．”'),
        ('他访问了www.kziwx.com。', '他访问了。'),
    ):
        out_exp, _ = apply_and_verify([line], detect_explicit_ads_only([line]))
        out_full, _ = apply_and_verify([line], detect_soup_and_ads([line])[0])
        assert out_exp[0] == expected and out_full[0] == expected

    # 3. sfacg:785527 additional light-novel kaomoji without false-protecting prose/temps
    for km in ('（〃д〃）', 'ᗜ֊ᗜ', 'ᗜˬᗜ', '(ᵕᴗᵕ)', '(´Д`)'):
        assert find_kaomoji_spans(km) == [(0, len(km))]
    for non_km in ('（气温30°C，\u200b）', '（结城・明日奈\u200b）', '（www.yeudusk.com）'):
        assert find_kaomoji_spans(non_km) == []


def test_real_book_audit_protections_and_html_equation_boundary():
    from novel_wash.group_soup import detect_explicit_ads_only

    # 1. Numbered short headings, single-char LitRPG stats, and date signatures get HARD protections
    protected = [
        '005、出气', '006、五哥', '016、期待', '021、生气', '031、留一笔', '049、巫教',
        '体：4560+2700', '法：8268+7500', '力：13896', '敏：13820',
        '2017/8/14 宋玖槿', '2017.08.24 宋玖槿',
    ]
    spans = extract_protection_spans(protected)
    by_line = {sp.line + 1: (sp.kind, sp.rule_id) for sp in spans}
    for ln in range(1, 7):
        assert by_line[ln] == (ProtectionKind.OTHER, 'numbered_chapter_title')
    for ln in range(7, 13):
        assert by_line[ln] == (ProtectionKind.PANEL, 'structured_line')

    # Simulated accidental clear_line edits on all 12 lines MUST be vetoed
    bad_clears = [
        EditOp(i, 0, len(txt), 'clear_line', txt, '', 'soup', 'bad_soup_clear', 'rule:group_soup', 'approved')
        for i, txt in enumerate(protected, 1)
    ]
    kept, decs, rows = reconcile_edit_ops(protected, bad_clears, spans)
    assert kept == [] and len(rows) == len(protected)
    assert all(d.verdict == DecisionVerdict.VETOED for d in decs)

    # 2. Real QQ group soup is NOT protected
    assert extract_protection_spans(['PS：读者群号：二八一一二零六八二。']) == []

    # 3. HTML `href=http://...` and URL query `?ch=2` must NOT falsely trigger EQUATION/URL_LEGIT veto
    ad_and_query = [
        '<a href=http://www.qidian.com>起点中文网 www.qidian.com 欢迎广大书友光临阅读</a>',
        '本书首发来自纵横中文网 http://www.zongheng.com，第一时间看正版内容！',
        '广告 www.yeudusk.com?ch=2 正文',
    ]
    ad_spans = extract_protection_spans(ad_and_query)
    assert ad_spans == []
    kept_ads, _, veto_ads = reconcile_edit_ops(ad_and_query, detect_explicit_ads_only(ad_and_query), ad_spans)
    assert veto_ads == []
    out_ads, _ = apply_and_verify(ad_and_query, kept_ads)
    assert out_ads == ['', '', '广告  正文']


def test_baf67384_protection_reconciliation_closures():
    from novel_wash.group_soup import detect_explicit_ads_only, detect_soup_and_ads

    # [P1-2] Numbered short chapter titles with appended inline ads strip ads (0 vetoes) while preserving heading protection
    for line in ('005、出气（pan58.com）', '005、出气(kziwx.com)', '005、出气(101kks.com)'):
        spans = extract_protection_spans([line])
        heading_spans = [sp for sp in spans if sp.rule_id == 'numbered_chapter_title']
        assert len(heading_spans) == 1 and line[heading_spans[0].start:heading_spans[0].end] == '005、出气'
        for ops in (detect_explicit_ads_only([line]), detect_soup_and_ads([line])[0]):
            kept, _, vetoed = reconcile_edit_ops([line], ops, spans)
            assert vetoed == []
            out, _ = apply_and_verify([line], kept)
            assert out == ['005、出气']
        # Accidental clear_line on the same heading is still vetoed by the heading span
        bad_clear = [EditOp(1, 0, len(line), 'clear_line', line, '', 'soup', 'bad', 'rule:group_soup', 'approved')]
        kept_c, decs_c, _ = reconcile_edit_ops([line], bad_clear, spans)
        assert kept_c == [] and decs_c[0].verdict == DecisionVerdict.VETOED

    # [P1-3] Real equations after fullwidth Chinese `？` keep EQUATION protection; URL `？ch=2` does not
    q_prose = '……你明白其中的原理吗？x=1 显然不是唯一解，那么为何如此？E=mc^2 才成立。'
    q_spans = extract_protection_spans([q_prose])
    eq_tokens = [q_prose[sp.start:sp.end] for sp in q_spans if sp.kind == ProtectionKind.EQUATION and sp.rule_id == 'equation']
    assert 'x=1' in eq_tokens and 'E=mc^2' in eq_tokens

    for ad_q, want in (('www.yeudusk.com？ch=2', ''), ('广告 www.yeudusk.com？ch=2 正文', '广告  正文')):
        sp_q = extract_protection_spans([ad_q])
        assert sp_q == []
        for ops in (detect_explicit_ads_only([ad_q]), detect_soup_and_ads([ad_q])[0]):
            kept, _, vetoed = reconcile_edit_ops([ad_q], ops, sp_q)
            out, _ = apply_and_verify([ad_q], kept)
            assert vetoed == [] and out == [want]

    # [P1-4a] Long line (>256 chars) with spaced `<a href = ...>` must not be vetoed by URL_LEGIT
    long_prefix = '他缓步走过幽暗的长廊，石壁上的火把忽明忽暗，映出古老的铭文与斑驳的刻痕。' * 8
    long_a_line = long_prefix + '<a href = http://www.qidian.com>起点中文网</a>随后他推开沉重的铁门。'
    assert len(long_a_line) > 256
    long_spans = extract_protection_spans([long_a_line])
    assert not [sp for sp in long_spans if sp.kind == ProtectionKind.URL_LEGIT]
    for ops in (detect_explicit_ads_only([long_a_line]), detect_soup_and_ads([long_a_line])[0]):
        kept, _, vetoed = reconcile_edit_ops([long_a_line], ops, long_spans)
        out, _ = apply_and_verify([long_a_line], kept)
        assert vetoed == [] and out == [long_prefix + '随后他推开沉重的铁门。']

    # [P1-4b] Quoted URL / full-line ad decisions are 100% aligned across soup, explicit-ad, and protections
    for kept_quoted in ('"https://www.zongheng.com/book/123.html"', '“本书首发来自纵横中文网 http://www.zongheng.com”'):
        sp_k = extract_protection_spans([kept_quoted])
        assert any(sp.kind == ProtectionKind.URL_LEGIT for sp in sp_k)
        assert detect_explicit_ads_only([kept_quoted]) == []
        assert detect_soup_and_ads([kept_quoted])[0] == []

    for cleared_quoted in ('"本书首发来自纵横中文网 http://www.zongheng.com"', '"http://www.yeudusk.com"'):
        sp_c = extract_protection_spans([cleared_quoted])
        assert sp_c == []
        for ops in (detect_explicit_ads_only([cleared_quoted]), detect_soup_and_ads([cleared_quoted])[0]):
            kept, _, vetoed = reconcile_edit_ops([cleared_quoted], ops, sp_c)
            out, _ = apply_and_verify([cleared_quoted], kept)
            assert vetoed == [] and out == ['']


def test_wave2_round3_wash_book_clean_safe_mode_and_chapter_health(tmp_path):
    filler = '他沿着青石长街缓缓走去，晚风掠过屋檐下的灯笼，街角茶铺里飘来阵阵热气与低语。' * 15

    # 1. Clean-safe book with <5 quark_1 footer lines still removes standalone footer while keeping inline quark URL
    src_safe = tmp_path / 'quark_safe_mode.txt'
    src_safe.write_text('\n'.join([
        '第1章 起始',
        filler,
        '他发来一条 https://pan.quark.cn/s/abc12345 链接。',
        'https://pan.quark.cn/s/69be9df384fa',
        '（小说交流一群：712576368）',
        '以上群号搜不到可以加qq264235286',
    ]) + '\n', encoding='utf-8')
    res_safe = cli.wash_book(src_safe, project_root=tmp_path / 'ps', out_dir=tmp_path / 'os',
                             use_model=False, render_epub=False)
    reader_safe = Path(res_safe['reader_path']).read_text(encoding='utf-8')
    assert '他发来一条 https://pan.quark.cn/s/abc12345 链接。' in reader_safe
    assert '69be9df384fa' not in reader_safe
    assert '712576368' not in reader_safe
    assert '264235286' not in reader_safe

    # 2. Washing handtype / next-page interstitials preserves stub_chapters & truncated_chapters diagnostics
    src_ch = tmp_path / 'stub_trunc_round3.txt'
    src_ch.write_text('\n'.join([
        '第1章 正常章节',
        filler,
        '第2章 占位一',
        '手打中！！！！请稍后刷新！！！',
        '第3章 占位二',
        '正在手打中，客官请稍等片刻，，才能获取最新更新！',
        '第4章 截断一',
        filler,
        '本章未完，点击[下一页]继续阅读-->>',
        '第5章 截断二',
        filler,
        '刚才苏元下令，并没(本章未完！)',
        '第6章 截断三',
        filler,
        '请点击[下一页]继续阅读-->>',
    ]) + '\n', encoding='utf-8')
    res_ch = cli.wash_book(src_ch, project_root=tmp_path / 'pc', out_dir=tmp_path / 'oc',
                           use_model=False, render_epub=False)
    ch = res_ch['stats']['chapter_health']
    reader_ch = Path(res_ch['reader_path']).read_text(encoding='utf-8')
    assert ch['stub_chapters'] == [1, 2]
    assert ch['truncated_chapters'] == [3, 4, 5]
    assert '手打中' not in reader_ch and '本章未完' not in reader_ch and '继续阅读' not in reader_ch
    assert '刚才苏元下令，并没' in reader_ch
