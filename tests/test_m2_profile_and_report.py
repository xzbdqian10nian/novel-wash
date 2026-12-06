"""M2 observes the frozen M1 pipeline; its recommendations never drive edits."""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from types import SimpleNamespace
from dataclasses import replace
from pathlib import Path

import pytest

from novel_wash import cli
from novel_wash.chapter_health import analyze_chapter_health
from novel_wash.contracts import (
    ChapterHealthSummary, FEATURE_KEYS_V1, ReportVerdict, STAGE_TIMING_KEYS_V1,
    WashReport, WashRoute, escape_json_line_separators,
)
from novel_wash.encoding import decode_bytes, split_physical_lines
from novel_wash.harmony_restore import leftover_count
from novel_wash.profile import evaluate_wash_report, extract_features, profile_book
from novel_wash.triage import triage_decoded

CASES = json.loads((Path(__file__).parent / 'fixtures/golden_v2/cases.json').read_text(encoding='utf-8'))
GOLDEN = [c for c in CASES if c['target_milestone'] in {'WP-1', 'M1', 'M2'}]


def report(profile, post=None, **kwargs):
    args = dict(input_sha256='a' * 64, output_sha256='b' * 64, encoding='utf-8',
                profile=profile, pre=profile.features, post=profile.features if post is None else post,
                decision_counts={'applied': 0, 'review': 0}, incomplete=False,
                stage_timings_ms=dict.fromkeys(STAGE_TIMING_KEYS_V1, 0.0),
                chapter_health=None, tool_version='test')
    args.update(kwargs)
    return evaluate_wash_report(**args)


@pytest.mark.parametrize('case', GOLDEN, ids=lambda c: c['id'])
def test_golden_profiles(case):
    raw = bytes.fromhex(case['input_hex']) if 'input_hex' in case else case['input_text'].encode()
    decoded = decode_bytes(raw)
    triage = triage_decoded(decoded)
    snapshot = decoded.lines.copy()
    p = profile_book(decoded.lines, decoded=decoded, triage_res=triage)
    assert p.features == extract_features(decoded.lines)
    for k in ('pua_count', 'repl_count', 'ad_lines', 'yueyi_block_lines', 'circled_lines', 'harmony_slots'):
        assert p.features[k] == getattr(triage, k)
    assert p.features['harmony_slots'] == sum(leftover_count(line.strip()) for line in snapshot)
    assert decoded.lines == snapshot
    assert set(p.features) == set(FEATURE_KEYS_V1)
    assert all(type(v) is float and math.isfinite(v) for v in p.features.values())
    assert 0 <= p.features['gibberish_ratio'] <= 1
    h = analyze_chapter_health(snapshot)
    r = report(p, chapter_health=h, use_model=False)
    assert WashReport.from_dict(json.loads(json.dumps(r.to_dict()))) == r
    if case['target_milestone'] == 'M2':
        assert h.splice_suspect_chapters == (40,)
        assert r.verdict in {ReportVerdict.DEGRADED, ReportVerdict.QUARANTINE}
        assert 'splice_suspect_chapters' in r.reasons
        assert p.route == WashRoute.SAFE
    elif case['id'] == 'gb18030_invalid_byte':
        assert p.route == WashRoute.QUARANTINE
        assert r.verdict == ReportVerdict.QUARANTINE
    elif case['id'] in {'chapter_stub', 'chapter_truncated', 'chapter_gap'}:
        assert r.verdict == ReportVerdict.DEGRADED
    elif case['category'].startswith('protection_') or case['id'] in {
        'cjk_numeric_names', 'cjk_yueyi_names', 'panel_hp_mp', 'technical_greek',
        'chinese_years', 'hexagrams', 'equation_code', 'pinyin_dialogue',
    }:
        assert p.route == WashRoute.SAFE
        assert r.verdict == ReportVerdict.PASS


def test_all_features_and_one_traversal():
    lines = ['甲\ue001\ufffd\x01\u200bƧ乙', '① 笔趣阁 www.example.com', '突**况',
             '二〇〇一年 ䷀**', '甲|乙|丙', '\t👩\u200d💻', '']

    class Once(list):
        traversals = 0

        def __iter__(self):
            self.traversals += 1
            assert self.traversals == 1
            return super().__iter__()

    expected = dict(lines_total=float(len(lines)), chars_total=float(sum(map(len, lines))),
                    pua_count=1., repl_count=1., ad_lines=1., yueyi_block_lines=1.,
                    circled_lines=1., harmony_slots=1., url_lines=1.,
                    gibberish_ratio=4 / sum(not ch.isspace() for l in lines for ch in l),
                    control_char_count=2.)
    assert extract_features(Once(lines)) == expected
    assert profile_book(Once(lines)).features == expected
    assert extract_features([]) == dict.fromkeys(FEATURE_KEYS_V1, 0.)


@pytest.mark.parametrize('line', ['ｈｔｔｐ://example.com', 'www.example.com', 'example.org', 'example.net',
                                'example.cc', 'example.la', 'yeudusk', '101kks', 'ujxsw',
                                'suimeng', 'suimеng', 'w w w . b i q u g e . c o m',
                                'ｈｔｔｐｓ：／／ｗｗｗ．ｅｘａｍｐｌｅ．ｃｏｍ'])
def test_url_telemetry(line):
    assert extract_features([line, '正常正文'])['url_lines'] == 1


@pytest.mark.parametrize('attack,weak,strong', [
    ('pua_cipher', ['甲\ue000乙'], ['甲\ue000\ue001\ue002乙']),
    ('yueyi_watermark', ['甲𝟡乙'], ['甲𝟡乙 月漪首发']),
    ('group_soup', ['①②③④⑤⑥⑦⑧⑨'], ['①②③④⑤⑥⑦⑧⑨'] * 2),
    ('financial_watermark', ['壹贰叁肆伍陆柒捌玖'], ['壹贰叁肆伍陆柒捌玖'] * 2),
    ('encoding_corruption', ['甲�乙'], ['甲� Ã¤']),
    ('deformed_url', ['ｈｔｔｐ://example.com'], ['记住网址：ｈｔｔｐ：／／suimeng．ｃｏｍ']),
    ('site_ads', ['笔趣阁'], ['笔趣阁 发布页：https://example.com']),
    ('harmony_censored', ['他望向**。'], ['突**况']),
])
def test_two_key_evidence(attack, weak, strong):
    p = profile_book(weak)
    assert p.attacks[attack]
    assert not p.is_attack_confirmed(attack)
    p = profile_book(strong)
    assert p.is_attack_confirmed(attack)
    assert len({e.source for e in p.attacks[attack]}) >= 2


def test_all_protections_and_safe_route():
    lines = ['【属性面板】', 'HP: 1200/1200 MP: 800/800', 'Lv.10',
             'E = mc^2，μm，π，α', '这是sāo包的步qiāng。', 'DNA CPU WiFi C语言 U盘',
             '伍大人请江柒柒和张肆、陸月怡入席，一蹴而就。', '二〇〇一年，一九〇〇',
             '䷀**', '玄幻|冒险|成长', '*****', '他打开 https://example.com 查资料。']
    p = profile_book(lines)
    assert p.protections == frozenset({'litrpg_panels', 'math_science', 'pinyin_euphemism',
                                        'latin_modern', 'name_numerals', 'chinese_years',
                                        'hexagrams', 'tag_lists'})
    assert p.route == WashRoute.SAFE
    assert not any(p.is_attack_confirmed(key) for key in p.attacks)
    assert p.features['harmony_slots'] == 0
    assert p.features['gibberish_ratio'] == 0


@pytest.mark.parametrize('lines,route', [
    ([], WashRoute.SAFE), (['正常正文。'], WashRoute.SAFE),
    (['笔趣阁 发布页：https://example.com'], WashRoute.STANDARD),
    (['\ue000' * 10], WashRoute.STANDARD),
    (['�' * 50], WashRoute.QUARANTINE),
])
def test_routes(lines, route):
    assert profile_book(lines).route == route


def test_decode_errors_independent_evidence():
    decoded = decode_bytes('甲�乙'.encode())
    assert not profile_book(decoded.lines, decoded=decoded).is_attack_confirmed('encoding_corruption')
    assert profile_book(decoded.lines, decoded=replace(decoded, had_decode_errors=True)).route == WashRoute.QUARANTINE


@pytest.mark.parametrize('key', ['pua_count', 'repl_count', 'yueyi_block_lines', 'harmony_slots', 'ad_lines', 'control_char_count', 'circled_lines'])
def test_verification_monotonic(key):
    p = profile_book(['正常正文。'])
    r = report(p, {**p.features, key: 1.})
    assert r.verdict == ReportVerdict.FAIL
    assert f'increased_{key}' in r.reasons


def test_verification_verdicts():
    clean = profile_book(['正文。'])
    heavy = profile_book(['\ue000' * 20])
    corrupt = profile_book(['�' * 50])
    assert report(clean).verdict == ReportVerdict.PASS
    assert report(clean, incomplete=True).verdict == ReportVerdict.DEGRADED
    assert report(heavy, clean.features).verdict == ReportVerdict.PASS
    assert report(heavy).verdict == ReportVerdict.DEGRADED
    assert report(heavy, incomplete=True).verdict == ReportVerdict.FAIL
    assert report(heavy, use_model=False).verdict == ReportVerdict.QUARANTINE
    assert report(corrupt, clean.features).verdict == ReportVerdict.QUARANTINE
    assert report(clean, {**clean.features, 'repl_count': 50.}).verdict == ReportVerdict.FAIL
    assert report(clean, {**clean.features, 'url_lines': 6.}).verdict == ReportVerdict.DEGRADED
    assert report(clean, chapter_health=ChapterHealthSummary(10, stub_chapters=(0,))).verdict == ReportVerdict.DEGRADED
    assert report(clean, chapter_health=ChapterHealthSummary(10, splice_suspect_chapters=(8, 9))).verdict == ReportVerdict.QUARANTINE
    assert report(clean, post_lines=['第1章', '正在手打中']).verdict == ReportVerdict.DEGRADED


def test_report_json_roundtrip():
    r = report(profile_book(['正文']), encoding='utf\u2028-8', tool_version='M2\u2029test')
    payload = escape_json_line_separators(json.dumps(r.to_dict(), ensure_ascii=False))
    assert '\u2028' not in payload and '\u2029' not in payload
    restored = WashReport.from_dict(json.loads(payload))
    assert r == restored
    assert json.dumps(restored.to_dict(), sort_keys=True, ensure_ascii=False) == json.dumps(r.to_dict(), sort_keys=True, ensure_ascii=False)


def test_end_to_end_observe_only(tmp_path):
    src = tmp_path / 'book.txt'
    src.write_text('正文\u2028仍是正文\u2029。\n', encoding='utf-8')
    out = tmp_path / 'out'
    result = cli.wash_book(src, project_root=tmp_path, out_dir=out, use_model=False, render_epub=False)
    path = Path(result['report_path'])
    assert path == out / 'reports/book.wash_report.json'
    r = WashReport.from_dict(json.loads(path.read_text(encoding='utf-8')))
    assert result['wash_report_verdict'] == r.verdict.value
    assert r.input_sha256 == hashlib.sha256(src.read_bytes()).hexdigest()
    reader = Path(result['reader_path']).read_bytes()
    assert reader == src.read_bytes()
    assert r.output_sha256 == hashlib.sha256(reader).hexdigest()
    assert r.post == extract_features(split_physical_lines(reader.decode()))
    assert r.pre == r.profile.features
    assert r.stage_timings_ms == result['stats']['stage_timings_ms']
    assert set(r.stage_timings_ms) == set(STAGE_TIMING_KEYS_V1)
    assert all(v >= 0 for v in r.stage_timings_ms.values())
    log = json.loads(Path(result['log_path']).read_text())
    assert log['stats'] == result['stats']
    assert log['stats']['llm_stats']['clean_safe_mode'] is True
    assert r.decision_counts['applied'] == log['stats']['total_approved_edits']
    assert not list(out.rglob('.nw_tmp_*'))


def test_cli_long_filename_and_quarantine_observe_only(tmp_path, capsys):
    src = tmp_path / ('夜' * 83 + 'ab.txt')
    assert len(src.name.encode()) == 255
    src.write_text('�' * 50, encoding='utf-8')
    out = tmp_path / 'out'
    assert cli.main(['wash', str(src), '--project-root', str(tmp_path), '--out', str(out),
                     '--no-model', '--no-epub']) == 0
    result = json.loads(capsys.readouterr().out)[0]
    assert result['wash_report_verdict'] == 'quarantine'
    for key in ('ai_path', 'reader_path', 'log_path', 'report_path'):
        path = Path(result[key])
        assert path.is_file() and len(path.name.encode()) <= 255
    assert not list(out.rglob('.nw_tmp_*'))


@pytest.mark.parametrize('alias', ['symlink', 'hardlink'])
def test_report_cannot_overwrite_source(tmp_path, alias, capsys):
    src = tmp_path / 'book.txt'
    src.write_text('完整的正文。', encoding='utf-8')
    out = tmp_path / 'out'
    target = out / 'reports/book.wash_report.json'
    target.parent.mkdir(parents=True)
    if alias == 'symlink':
        target.symlink_to(src)
    else:
        os.link(src, target)
    direct = cli.wash_book(src, project_root=tmp_path, out_dir=out, use_model=False, render_epub=False)
    assert direct['report_path'] is None
    assert 'Refusing to overwrite source' in direct['report_error']
    assert cli.main(['wash', str(src), '--project-root', str(tmp_path), '--out', str(out),
                     '--no-model', '--no-epub']) == 0
    captured = capsys.readouterr()
    assert 'Refusing to overwrite source' in captured.err
    assert json.loads(captured.out)[0]['report_path'] is None
    assert src.read_text(encoding='utf-8') == '完整的正文。'
    assert (out / 'reader/book.reader.txt').is_file()


def test_m2_splice_report_preserves_reader_content(tmp_path):
    case = next(c for c in GOLDEN if c['id'] == 'chapter_frankenstein_vip')
    src = tmp_path / 'splice.txt'
    src.write_text(case['input_text'], encoding='utf-8')
    result = cli.wash_book(src, project_root=tmp_path, out_dir=tmp_path / 'out',
                           use_model=False, render_epub=False)
    r = WashReport.from_dict(json.loads(Path(result['report_path']).read_text()))
    assert r.chapter_health.splice_suspect_chapters == (40,)
    assert r.verdict != ReportVerdict.PASS
    reader = Path(result['reader_path']).read_text()
    assert [line for line in reader.splitlines() if line] == case['input_text'].splitlines()
    assert result['stats']['llm_stats']['clean_safe_mode'] is True


def test_fullwidth_scheme_with_ascii_domain_and_single_source():
    assert profile_book(['笔趣阁 ｈｔｔｐ://example.com']).is_attack_confirmed('deformed_url')
    assert not profile_book(['suimeng']).is_attack_confirmed('site_ads')
    assert not profile_book(['记住网址']).is_attack_confirmed('site_ads')
    assert not profile_book(['https://example.com']).is_attack_confirmed('site_ads')


def test_report_atomic_replace_uses_short_fsynced_temp(tmp_path, monkeypatch):
    src = tmp_path / 'book.txt'
    src.write_text('完整正文。', encoding='utf-8')
    out = tmp_path / 'out'
    target = out / 'reports/book.wash_report.json'
    target.parent.mkdir(parents=True)
    target.write_text('old report')
    original_replace = os.replace
    original_fsync = os.fsync
    events = []

    def fsync(fd):
        events.append(('fsync', os.fstat(fd).st_ino))
        return original_fsync(fd)

    def publish(source, destination):
        if Path(destination) == target:
            staged = Path(source)
            assert staged.parent == target.parent
            assert staged.name.startswith('.nw_tmp_')
            assert target.read_text() == 'old report'
            assert ('fsync', staged.stat().st_ino) in events
            events.append(('report', staged.stat().st_ino))
        return original_replace(source, destination)

    monkeypatch.setattr(os, 'fsync', fsync)
    monkeypatch.setattr(os, 'replace', publish)
    cli.wash_book(src, project_root=tmp_path, out_dir=out, use_model=False, render_epub=False)
    assert any(event[0] == 'report' for event in events)
    assert WashReport.from_dict(json.loads(target.read_text())).verdict == ReportVerdict.PASS
    assert not list(out.rglob('.nw_tmp_*'))


@pytest.mark.parametrize('line', [
    'a' + ' ' * 10000 + 'b', '[' + 'a' * 10000 + ']',
    '[img]' + '/a' * 2000, 'a' + '+a' * 2000,
    '首发' + ' ' * 1990 + 'b', 'http' + '\u3000' * 1990 + 'b',
    'a' * 10000 + ' ā',
])
def test_long_line_scan_budget(line):
    started = time.perf_counter()
    p = profile_book([line])
    assert extract_features([line]) == p.features
    assert time.perf_counter() - started < .1


def test_clean_book_scan_budget():
    lines = ['他走进了房间，望着窗外的风景，轻轻叹了口气。夜色渐深，街道上空无一人。'] * 5000
    assert 490_000 <= len('\n'.join(lines).encode()) <= 550_000
    started = time.perf_counter()
    p = profile_book(lines)
    assert extract_features(lines) == p.features
    elapsed = time.perf_counter() - started
    assert elapsed < .25, f'clean book scan took {elapsed:.3f}s'
    assert p.route == WashRoute.SAFE


@pytest.mark.parametrize('line', [
    '他走进了房间。VIP室就在对面。', '他打开了电视。TV上正在播报新闻。',
    '他在写代码。IO操作非常慢。', '他冲上了榜首。TOP级的强者！',
    '太棒了。LA的夜景真美。', '这是她的名字。CC笑了笑。', '他说。Me',
    '他用.NET写程序', 'HTTP协议很重要', '他使用socket.io通信',
    '他使用node.js、vue.js和next.js。', '他学习C++.com语法', 'ｈｔｔｐ',
    '他写完了代码．NET是开发平台。',
])
def test_url_false_positives(line):
    p = profile_book([line])
    assert p.features['url_lines'] == 0
    assert p.route == WashRoute.SAFE


@pytest.mark.parametrize('line', ['example。com', 'ｅｘａｍｐｌｅ．ｃｏｍ', 'https://socket.io', 't.me/channel'])
def test_contextual_url_folding(line):
    assert profile_book([line]).features['url_lines'] == 1


@pytest.mark.parametrize('line', ['裙：一二三四五六七八九!', '裙#一二三四五六七八九#',
                                  '群|七八九零一二三四五|', '①二三四五六七八九'])
def test_group_numbers_survive_year_protection(line):
    p = profile_book([line] * 3)
    assert p.is_attack_confirmed('group_soup')
    assert p.route == WashRoute.AGGRESSIVE
    assert 'chinese_years' not in p.protections


@pytest.mark.parametrize('line', ['二〇〇一年', '那是一九〇〇的冬天'])
def test_bounded_year_protection(line):
    p = profile_book([line] * 3)
    assert 'chinese_years' in p.protections
    assert not p.is_attack_confirmed('group_soup')
    assert p.route == WashRoute.SAFE


@pytest.mark.parametrize('attack,lines', [
    ('pua_cipher', ['\ue000' * 10]),
    ('harmony_censored', ['他望向**。'] * 3),
    ('yueyi_watermark', ['甲\u200b乙', '①②③', '和^谐', '月漪首发']),
    ('yueyi_watermark', ['和^谐']),
    ('financial_watermark', ['壹贰叁肆伍陆柒捌玖', '玖捌柒陆伍肆叁贰壹']),
    ('site_ads', ['请收藏本书', 'https://example.com']),
    ('site_ads', ['m.lingdian']),
    ('deformed_url', ['笔趣阁 https://example.com', 'ｈｔｔｐ']),
    ('deformed_url', ['笔趣阁 https://example.com', 'ｈｔｔｐ://example.com']),
])
def test_independent_evidence_not_bookwide_collision(attack, lines):
    p = profile_book(lines)
    assert not p.is_attack_confirmed(attack)


def test_ascii_ad_has_no_deformed_evidence():
    p = profile_book(['笔趣阁 https://example.com'])
    assert p.is_attack_confirmed('site_ads')
    assert 'deformed_url' not in p.attacks
    p = profile_book(['笔趣阁 ｈｔｔｐ://example.com'])
    assert p.is_attack_confirmed('deformed_url')
    assert {e.source for e in p.attacks['deformed_url']}.isdisjoint(e.source for e in p.attacks['site_ads'])


@pytest.mark.parametrize('line', [
    '飞卢小说网提醒您：本小说及人物纯属虚构，如有雷同，纯属巧合，切勿模仿。',
    '[img]https://example.com[/img]', 'Telegram频道：@handle',
])
def test_explicit_ads_are_corroborated(line):
    p = profile_book([line])
    assert p.is_attack_confirmed('site_ads')
    assert p.route == WashRoute.STANDARD


def test_encoding_evidence_and_severe_damage_are_separate():
    literal = decode_bytes(('正文' * 50 + '�').encode())
    assert not literal.had_decode_errors
    p = profile_book(literal.lines, decoded=literal)
    assert {e.source for e in p.attacks['encoding_corruption']} == {'repl_chars'}
    assert p.route == WashRoute.STANDARD
    for field, source in [('had_decode_errors', 'decode_errors'), ('is_mixed', 'mixed_encoding')]:
        p = profile_book(literal.lines, decoded=replace(literal, **{field: True}))
        assert p.is_attack_confirmed('encoding_corruption')
        assert {e.source for e in p.attacks['encoding_corruption']} == {'repl_chars', source}
        assert p.route == WashRoute.STANDARD
    p = profile_book(['正文' * 50 + '�Ã¤'])
    assert p.is_attack_confirmed('encoding_corruption')
    assert {e.source for e in p.attacks['encoding_corruption']} == {'repl_chars', 'mojibake'}
    assert profile_book(['�' * 50]).route == WashRoute.QUARANTINE
    assert not profile_book(['�' * 50]).is_attack_confirmed('encoding_corruption')
    assert profile_book(['甲\u200b' * 100 + '�']).route != WashRoute.QUARANTINE


@pytest.mark.parametrize('tag,positive,negative', [
    ('name_numerals', '伍大人和张肆', ['他放肆地笑', '队伍出发', '大陆', '大陸']),
    ('litrpg_panels', 'HP 10/10', ['int 10', 'def 1', 'ep 12', 'con 2025', 'HP 10 HP 20']),
    ('latin_modern', 'CPU和A级芯片', ['hello world', 'the quick brown fox']),
    ('math_science', 'E = mc^2', ['普通正文']),
    ('pinyin_euphemism', '他的步qiāng', ['普通正文']),
    ('chinese_years', '二〇〇一年', ['一二三四五六七八九']),
    ('hexagrams', '䷀乾为天', ['普通正文']),
    ('tag_lists', '玄幻|冒险|成长', ['正常正文|末尾']),
])
def test_each_protection_tag(tag, positive, negative):
    assert tag in profile_book([positive]).protections
    for line in negative:
        assert tag not in profile_book([line]).protections


def test_control_exceptions_and_noise_union():
    lines = ['\ufeff正文\t\r\n\u00ad👩\u200d💻🏴\U000e0067\U000e007f',
             '甲\ufeff\u200b\u200d\x01\u0890\x85乙']
    f = extract_features(lines)
    assert f['control_char_count'] == 6
    assert f['gibberish_ratio'] == 5 / sum(len(''.join(line.split())) for line in lines)


@pytest.mark.parametrize('key', ['pua_count', 'repl_count', 'yueyi_block_lines', 'harmony_slots',
                                 'ad_lines', 'control_char_count', 'circled_lines'])
def test_regression_beats_quarantine(key):
    p = profile_book(['�' * 50])
    r = report(p, {**p.features, key: p.features[key] + 1.})
    assert r.verdict == ReportVerdict.FAIL
    assert 'profile_quarantine' in r.reasons
    assert f'increased_{key}' in r.reasons


@pytest.mark.parametrize('failure', ['profile_book', 'extract_features', 'evaluate_wash_report', '_atomic_write_text'])
def test_report_failure_preserves_m1_artifacts(tmp_path, monkeypatch, capsys, failure):
    # Timings are intentionally nondeterministic telemetry; freeze the clock
    # so the edit log itself can be compared byte-for-byte.
    monkeypatch.setattr(cli.time, 'perf_counter', lambda: 10.)
    src = tmp_path / 'book.txt'
    src.write_text('第1章\n他走向远方。突**况。', encoding='utf-8')
    args = ['wash', str(src), '--project-root', str(tmp_path), '--out', str(tmp_path / 'out'), '--no-model', '--no-epub']
    assert cli.main(args) == 0
    baseline = json.loads(capsys.readouterr().out)[0]
    artifacts = {key: Path(baseline[key]).read_bytes() for key in ('ai_path', 'reader_path', 'log_path')}
    original = getattr(cli, failure)

    def fail(*args, **kwargs):
        if failure == '_atomic_write_text' and args[0].parent.name != 'reports':
            return original(*args, **kwargs)
        raise RuntimeError('injected observe-only failure')

    monkeypatch.setattr(cli, failure, fail)
    assert cli.main(args) == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)[0]
    assert result['report_path'] is None
    assert result['wash_report_verdict'] is None
    assert result['report_error'] == 'RuntimeError: injected observe-only failure'
    assert 'Warning:' in captured.err
    for key, expected in artifacts.items():
        assert result[key] == baseline[key]
        assert Path(result[key]).read_bytes() == expected


@pytest.mark.parametrize('size', [239, 240, 241])
def test_independent_report_slug_budget(tmp_path, size):
    stem = '夜' * (size // 3) + 'a' * (size % 3)
    src = tmp_path / (stem + '.txt')
    src.write_text('第1章\n完整正文。', encoding='utf-8')
    out = tmp_path / 'out'
    assert cli._allocate_batch_slugs([src]) == [stem]
    result = cli.wash_book(src, project_root=tmp_path, out_dir=out, use_model=False)
    for key, suffix in [('ai_path', '.ai.txt'), ('reader_path', '.reader.txt'),
                        ('log_path', '.edit_log.json'), ('epub_path', '.epub')]:
        path = Path(result[key])
        assert path.name == stem + suffix
        assert path.is_file()
    path = Path(result['report_path'])
    assert path.name.endswith('_' + hashlib.sha256(stem.encode()).hexdigest()[:16] + '.wash_report.json')
    assert len(path.name.encode()) <= 255
    assert path.is_file()


def test_empty_book_and_empty_slug_override(tmp_path):
    src = tmp_path / 'empty.txt'
    src.touch()
    result = cli.wash_book(src, project_root=tmp_path, out_dir=tmp_path / 'out', use_model=False, slug_override='')
    assert result['report_error'] is None
    assert Path(result['report_path']).name == 'book.wash_report.json'
    assert result['epub_path'] is None
    r = WashReport.from_dict(json.loads(Path(result['report_path']).read_text()))
    assert r.pre == extract_features([])
    assert r.verdict == ReportVerdict.PASS


def test_profile_only_timing_and_single_triage(tmp_path, monkeypatch):
    src = tmp_path / 'book.txt'
    src.write_text('正常正文。', encoding='utf-8')
    seconds = [0.]
    calls = []
    monkeypatch.setattr(cli.time, 'perf_counter', lambda: seconds[0])
    def profile(*args, **kwargs):
        seconds[0] += 1
        return profile_book(*args, **kwargs)
    def triage(*args, **kwargs):
        calls.append(args[0])
        seconds[0] += 10
        return triage_decoded(*args, **kwargs)
    monkeypatch.setattr(cli, 'profile_book', profile)
    monkeypatch.setattr(cli, 'triage_decoded', triage)
    result = cli.wash_book(src, project_root=tmp_path, out_dir=tmp_path / 'out', use_model=False, render_epub=False)
    assert len(calls) == 1
    assert result['stats']['stage_timings_ms']['profile'] == 1000.


def test_model_full_rules_report_decision_counts(tmp_path, monkeypatch):
    src = tmp_path / 'model.txt'
    src.write_text('他**地一笑。\n甲𝟡乙。', encoding='utf-8')
    router = SimpleNamespace(config={}, default_primary='test', default_secondary=None,
                             ledger=SimpleNamespace(total_cost_cny=lambda: 0.), close=lambda: None)
    # Supply deterministic inline results with a nonzero rejection/review
    # count; no paid requests are needed to exercise the full-rules seam.
    original = cli.analyze_inline_pollution
    def analyze(*args, **kwargs):
        result = original(*args, **kwargs)
        if not result.tasks:
            result.tasks.append(object())
        return result
    monkeypatch.setattr(cli, 'analyze_inline_pollution', analyze)
    monkeypatch.setattr(cli, 'run_llm_inline_cleaning', lambda *a, **kw: ([], [{'reason': 'test-review'}], {'rejected_ops': 2}))
    restore = cli.restore_known_slots
    def harmony(*args, **kwargs):
        result = restore(*args, **kwargs)
        kwargs['stats_out']['rejected_fills'] = 3
        return result
    monkeypatch.setattr(cli, 'restore_known_slots', harmony)
    result = cli.wash_book(src, project_root=tmp_path, out_dir=tmp_path / 'out', router=router,
                           use_model=True, force_full_rules=True, render_epub=False)
    assert result['report_error'] is None
    r = WashReport.from_dict(json.loads(Path(result['report_path']).read_text()))
    assert r.incomplete is False
    assert r.decision_counts == {'applied': result['stats']['total_approved_edits'],
                                 'review': result['stats']['total_review_edits'],
                                 'review_queue': result['stats']['review_queue_count'], 'rejected': 5}
    assert r.decision_counts['review_queue'] >= 1


@pytest.mark.parametrize('case', [c for c in CASES if c['category'] == 'deformed_ad'], ids=lambda c: c['id'])
def test_golden_attack_profiles(case):
    p = profile_book(case['input_text'].splitlines())
    expected = {
        'ad_yeudusk': ('site_ads', False),  # Alias alone is one key.
        'ad_fullwidth_url': ('deformed_url', True),
        'ad_cyrillic': ('deformed_url', True),
        'ad_spaced_domain': ('deformed_url', True),
        'ad_next_page': ('site_ads', True),
        'ad_manual_typing': ('site_ads', True),
    }
    attack, confirmed = expected[case['id']]
    assert p.is_attack_confirmed(attack) is confirmed
    assert p.route == WashRoute.STANDARD


def test_expensive_helpers_skipped_without_hints(monkeypatch):
    from novel_wash import profile as scanner

    def unexpected(*args, **kwargs):
        pytest.fail('expensive detector called without required hint or length guard')

    monkeypatch.setattr(scanner.soup, 'find_inline_ad_spans', unexpected)
    monkeypatch.setattr(scanner.soup, 'analyze_soup_line', unexpected)
    monkeypatch.setattr(scanner.unicodedata, 'normalize', unexpected)
    assert profile_book(['他走进了房间。'] * 5).route == WashRoute.SAFE
    monkeypatch.undo()
    monkeypatch.setattr(scanner.soup, 'find_inline_ad_spans', unexpected)
    profile_book(['[img]https://example.com', 'https://example.com/' + 'a' * 2000])


def test_full_rules_paid_harmony_work_survives_report_failure(tmp_path, monkeypatch):
    src = tmp_path / 'model.txt'
    src.write_text('他**地一笑。', encoding='utf-8')
    calls = []

    def chat(model, system, prompt, *, group):
        calls.append(prompt)
        return '{"L1":["淡然"]}', SimpleNamespace(finish_reason='stop')

    router = SimpleNamespace(config={}, default_primary='test', default_secondary=None,
                             ledger=SimpleNamespace(total_cost_cny=lambda: 0.), close=lambda: None,
                             chat=chat)
    opts = dict(project_root=tmp_path, out_dir=tmp_path / 'out', router=router, use_model=True,
                force_full_rules=True, restore_harmony_with_llm=True, render_epub=False)
    baseline = cli.wash_book(src, **opts)
    assert baseline['report_error'] is None
    assert len(calls) == 1
    assert Path(baseline['reader_path']).read_text() == '他淡然地一笑。\n'
    r = WashReport.from_dict(json.loads(Path(baseline['report_path']).read_text()))
    assert set(r.decision_counts) == {'applied', 'review', 'review_queue', 'rejected'}
    original = cli._atomic_write_text

    def fail_report(path, text):
        if path.parent.name == 'reports':
            raise OSError('report destination unavailable')
        return original(path, text)

    monkeypatch.setattr(cli, '_atomic_write_text', fail_report)
    result = cli.wash_book(src, **opts)
    assert len(calls) == 2
    assert result['report_error'] == 'OSError: report destination unavailable'
    assert result['report_path'] is None
    assert Path(result['reader_path']).read_text() == '他淡然地一笑。\n'
    assert not result['stats']['llm_stats']['incomplete']


def test_rare_cjk_homophone_soup_detected():
    p = profile_book(['饵衫*丝捂}硫琦岜氿依'] * 3)
    assert p.is_attack_confirmed('group_soup')
    assert p.route == WashRoute.AGGRESSIVE
