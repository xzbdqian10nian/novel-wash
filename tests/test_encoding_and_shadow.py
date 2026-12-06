import os
from pathlib import Path

import pytest

from novel_wash.encoding import decode_bytes, read_novel_file
from novel_wash.shadow import build_shadow
from novel_wash.triage import triage_file


def test_gb18030_and_utf8_decoding():
    text = "第一章 开始\n　　“你好，世界！”她笑道。\n"
    gb_bytes = text.encode("gb18030")
    dec = decode_bytes(gb_bytes)
    assert dec.encoding == "gb18030"
    assert not dec.is_mixed
    assert dec.lines[0] == "第一章 开始"
    assert "“你好，世界！”" in dec.lines[1]


def test_mixed_utf8_and_gb18030_within_one_chunk_no_mojibake():
    raw = "你好\n".encode("utf-8") + "世界\n".encode("gb18030")
    dec = decode_bytes(raw)
    assert dec.is_mixed
    assert dec.text == "你好\n世界\n"
    assert "浣犲ソ" not in dec.text
    assert "\ufffd" not in dec.text


def test_sparse_mixed_utf8_inside_predominantly_gb18030_file():
    raw = (
        ("这是一段正常的国标中文正文测试内容。\n" * 20).encode("gb18030")
        + "你好\n".encode("utf-8")
        + "这是国标结尾。\n".encode("gb18030")
    )
    dec = decode_bytes(raw)
    assert dec.is_mixed
    assert "你好" in dec.text
    assert "浣犲ソ" not in dec.text
    assert "\ufffd" not in dec.text


def test_mixed_encoding_chunk_fallback():
    chunk1 = ("第一章 测试\n" + "这是正常的简体中文测试内容，包含标点符号。\n" * 150).encode("utf-8")
    chunk2 = ("第二章 混合\n" + "这里是混合拼接的国标编码段落内容，应该能分别正确解码。\n" * 150).encode("gb18030")
    dec = decode_bytes(chunk1 + chunk2)
    assert dec.is_mixed
    assert "第一章 测试" in dec.text
    assert "第二章 混合" in dec.text
    assert "\ufffd" not in dec.text


def test_shadow_preserves_fullwidth_punctuation_and_exact_spans():
    orig = "“靈夢：测试ＡＢＣ１２３，怎么样？！”"
    sh = build_shadow(orig)
    assert sh.text == "“灵梦：测试ABC123，怎么样？！”"
    # Verify exact offset projection for '灵梦' -> '靈夢'
    pos = sh.text.find("灵梦")
    o_st, o_en = sh.to_orig_span(pos, pos + 2)
    assert orig[o_st:o_en] == "靈夢"
    # Fullwidth punctuation unchanged in shadow and original
    assert "：" in sh.text and "，" in sh.text and "？" in sh.text and "！" in sh.text


def test_optional_gb18030_vs_utf8_parity():
    gb_env = os.environ.get("NOVEL_WASH_PARITY_GB_FILE")
    u8_env = os.environ.get("NOVEL_WASH_PARITY_U8_FILE")
    if not (gb_env and u8_env):
        pytest.skip("Optional local GB18030/UTF-8 parity env vars not set")
    gb_path = Path(gb_env)
    u8_path = Path(u8_env)
    if not (gb_path.exists() and u8_path.exists()):
        pytest.skip("Optional local GB18030/UTF-8 parity fixtures not present")
    d_gb = read_novel_file(gb_path)
    d_u8 = read_novel_file(u8_path)
    assert d_gb.encoding == "gb18030"
    assert len(d_gb.lines) == len(d_u8.lines)
    assert d_gb.lines[0] == d_u8.lines[0]


def test_triage_clean_traps():
    corpus_dir = os.environ.get("NOVEL_WASH_CLEAN_CORPUS_DIR")
    if not corpus_dir or not Path(corpus_dir).is_dir():
        pytest.skip("Optional NOVEL_WASH_CLEAN_CORPUS_DIR not set")
    txts = sorted(Path(corpus_dir).glob("*.txt"))
    if not txts:
        pytest.skip("No clean corpus txt fixtures found")
    for p in txts[:5]:
        res = triage_file(p)
        assert res.grade == "clean"
        assert res.hard_cjk_lines == 0


def test_round4_mixed_encoding_cr_only_line_resolution():
    raw = (
        "测试国标。\r".encode("gb18030")
        + "你好\r".encode("utf-8")
        + "测试国标。\r".encode("gb18030")
    )
    dec = decode_bytes(raw)
    assert dec.is_mixed is True
    assert dec.lines == ["测试国标。", "你好", "测试国标。"]
    assert dec.line_ending == "\r"
    assert "浣犲ソ" not in dec.text
    assert "\ufffd" not in dec.text


@pytest.mark.parametrize("text", ["鴛鴦", "🙂", "θ", "é", "中国\ue000", "é\x1a", "é\ufffd", "A\ufffd"])
def test_strict_utf8_precedence(text):
    dec = decode_bytes(text.encode("utf-8"))
    assert dec.encoding == "utf-8"
    assert dec.text == text
    assert not dec.had_decode_errors


@pytest.mark.parametrize("raw", [
    b"A\x00B\x00C\x00D\x00\x00N",
    b"a\x00b\x00c\x00d\x00\x00N",
    b"N\x00O\x00P\x00Q\x00\x00N",
])
def test_bomless_utf8_with_non_aligned_nuls(raw):
    # Near-misses for UTF-16LE/BE: dual-sided NULs without genuine CJK signal stay UTF-8.
    dec = decode_bytes(raw)
    assert dec.encoding == "utf-8"
    assert dec.text == raw.decode("utf-8")
    assert not dec.had_decode_errors


def test_big5_traditional_common_chars():
    dec = decode_bytes("臺灣".encode("big5"))
    assert dec.encoding == "big5"
    assert dec.text == "臺灣"


@pytest.mark.parametrize("encoding,bom", [
    ("utf-32-le", b"\xff\xfe\x00\x00"),
    ("utf-32-be", b"\x00\x00\xfe\xff"),
    ("utf-16-le", b"\xff\xfe"),
    ("utf-16-be", b"\xfe\xff"),
    ("utf-8", b"\xef\xbb\xbf"),
])
@pytest.mark.parametrize("text", ["甲", "\ufeffA"])
def test_bom_order_and_preserve_content_bom(encoding, bom, text):
    dec = decode_bytes(bom + text.encode(encoding))
    assert dec.encoding == ("utf-8-sig" if encoding == "utf-8" else encoding)
    assert dec.text == text
    assert not dec.had_decode_errors


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"])
def test_bomless_unicode_with_nuls(encoding):
    text = "第一章 A\n中国\n"
    dec = decode_bytes(text.encode(encoding))
    assert dec.encoding == encoding
    assert dec.text == text


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"])
@pytest.mark.parametrize("text", [
    "第一一章 A\n一一中国\n",
    "一" * 10 + " A\nB\nC\n",
    "一" * 100 + " A\nB\nC\n",
    "一" * 2050 + " A\nB\nC\n",
    "一" * 2050,
    "第一章 倀\n" + "\u5000" * 2050 + "\n",
    "你好" * 100_000 + "\n" * 4 + "你好" * 200_000,
    "helloworld",
    "你好abcdefghij",
    "一二三abcdefghijklmno",
    "中国english_title_here",
    "第一章 A\n" + "─" * 10 + "\n中国\n",
    "第一章 A\n☀\n中国\n",
    "A" * 200_000 + "第一章 开始\n这是正文。\n",
    "A" * 200_000 + "你好\n",
])
def test_bomless_unicode_multiple_u_xx00_han(encoding, text):
    dec = decode_bytes(text.encode(encoding))
    assert dec.encoding == encoding
    assert dec.text == text
    assert not dec.had_decode_errors


@pytest.mark.parametrize("encoding", ["utf-32-le", "utf-32-be"])
def test_bomless_utf32_pure_rare_u_xx00(encoding):
    text = "\u5000" * 2050
    dec = decode_bytes(text.encode(encoding))
    assert dec.encoding == encoding
    assert dec.text == text
    assert not dec.had_decode_errors


def test_big5_with_200k_ascii_prefix_not_blinded():
    text = "A" * 200_000 + "臺灣這是一段繁體中文。\n"
    dec = decode_bytes(text.encode("big5"))
    assert dec.encoding == "big5"
    assert dec.text == text
    assert not dec.is_mixed
    assert not dec.had_decode_errors


@pytest.mark.parametrize("separator", ["\n", "\r", "\r\n"])
@pytest.mark.parametrize("utf8_line", ["测试é", "🙂", "😷"])
def test_mixed_utf8_line_evidence(separator, utf8_line):
    raw = ("中国" + separator).encode("gb18030") + (utf8_line + separator).encode("utf-8")
    dec = decode_bytes(raw)
    assert dec.is_mixed
    assert dec.encoding == "mixed:gb18030+utf-8"
    assert dec.lines == ["中国", utf8_line]
    assert dec.text == f"中国{separator}{utf8_line}{separator}"
    assert "馃樂" not in dec.text
    assert not dec.had_decode_errors


@pytest.mark.parametrize("lines", [
    ["目录", "这是正文。"],
    ["女", "怒", "路", "陆", "木", "目", "这是正文。"],
    ["中国", "茅"],
])
def test_gb18030_accidental_two_byte_utf8_lines(lines):
    text = "\n".join(lines) + "\n"
    dec = decode_bytes(text.encode("gb18030"))
    assert dec.encoding == "gb18030"
    assert not dec.is_mixed
    assert dec.lines == lines
    assert dec.text == text
    assert not dec.had_decode_errors


@pytest.mark.parametrize("layout", ["single_chunk", "legacy_tail", "utf8_dominant_chunk"])
def test_mixed_utf8_preserves_accidental_legacy_lines(layout):
    prefix = "你好\n"
    legacy = "目录\n这是正文。\n"
    if layout == "legacy_tail":
        # Flush the first chunk before the trailing accidental UTF-8 line.
        legacy = "这是正文。" * 500 + "\n目录\n"
    elif layout == "utf8_dominant_chunk":
        # The first chunk is all valid UTF-8 bytes, but includes GB18030 目录.
        prefix = "你好" * 682 + "\n"
    dec = decode_bytes(prefix.encode("utf-8") + legacy.encode("gb18030"))
    assert dec.encoding == "mixed:gb18030+utf-8"
    assert dec.is_mixed
    assert dec.text == prefix + legacy
    assert dec.lines == prefix.splitlines() + legacy.splitlines()
    assert not dec.had_decode_errors


@pytest.mark.parametrize("n", [680, 681, 682, 683, 684, 685])
def test_mixed_encoding_chunk_boundary_invariance(n):
    raw = (
        ("你好" * n + "\n").encode("utf-8")
        + "😷\n".encode("utf-8")
        + "目录\n这是正文。\n".encode("gb18030")
    )
    dec = decode_bytes(raw)
    assert dec.encoding == "mixed:gb18030+utf-8"
    assert dec.is_mixed
    assert dec.lines == ["你好" * n, "😷", "目录", "这是正文。"]
    assert "馃樂" not in dec.text
    assert "Ŀ¼" not in dec.text
    assert not dec.had_decode_errors


@pytest.mark.parametrize("k", [0, 1, 10, 100, 1000, 200_000])
def test_mixed_utf8_emoji_with_ascii_prefix_not_diluted(k):
    prefix = "A" * k
    raw = (prefix + "😷\n").encode("utf-8") + "目录\n这是正文。\n".encode("gb18030")
    dec = decode_bytes(raw)
    assert dec.encoding == "mixed:gb18030+utf-8"
    assert dec.is_mixed
    assert dec.lines == [prefix + "😷", "目录", "这是正文。"]
    assert "馃樂" not in dec.text
    assert "Ŀ¼" not in dec.text
    assert not dec.had_decode_errors


@pytest.mark.parametrize("k", [0, 10, 100])
def test_gb18030_accidental_two_byte_with_ascii_prefix_stays_gb18030(k):
    prefix = "A" * k
    text = f"{prefix}目录\n这是正文。\n"
    dec = decode_bytes(text.encode("gb18030"))
    assert dec.encoding == "gb18030"
    assert not dec.is_mixed
    assert dec.lines == [prefix + "目录", "这是正文。"]
    assert dec.text == text
    assert not dec.had_decode_errors


@pytest.mark.parametrize("raw", [
    b"\xd6\xd0\xb9\xfa\x81", b"\xd6\xd0\xb9\xfa\xff", b"\x81\xff",
    bytes.fromhex("d6 d0 b9 fa 81 ff e0 00"),
])
def test_corrupt_legacy_bytes_use_safe_replacement(raw):
    dec = decode_bytes(raw)
    assert dec.encoding == "gb18030-replace"
    assert dec.text == raw.decode("gb18030", errors="replace")
    assert dec.had_decode_errors
    assert not any("\ue000" <= ch <= "\uf8ff" for ch in dec.text)


def test_corrupt_mixed_line_does_not_use_exotic_detector():
    raw = "你好\n".encode() + b"\xd6\xd0\xb9\xfa\x81\n"
    dec = decode_bytes(raw)
    assert dec.encoding == "mixed:gb18030-replace+utf-8"
    assert dec.lines == ["你好", "中国\ufffd"]
    assert dec.had_decode_errors


@pytest.mark.parametrize("payload,had_errors", [("A\ufffd".encode("utf-8"), False), (b"A\xff", True)])
def test_bom_decode_error_flag(payload, had_errors):
    dec = decode_bytes(b"\xef\xbb\xbf" + payload)
    assert dec.encoding == "utf-8-sig"
    assert dec.text == "A\ufffd"
    assert dec.had_decode_errors is had_errors


@pytest.mark.parametrize("text,lines,trailing", [
    ("a\u2028b\u2029c\x85d\x0be\x0cf", ["a\u2028b\u2029c\x85d\x0be\x0cf"], False),
    ("中国\x0b\x0c", ["中国\x0b\x0c"], False),
    ("a\r\nb\nc\rd\n", ["a", "b", "c", "d"], True),
    ("a\n\n", ["a", ""], True),
    ("\r\n", [""], True),
    ("", [], False),
])
def test_physical_lines_and_trailing_newline(text, lines, trailing):
    dec = decode_bytes(text.encode("utf-8"))
    assert dec.text == text
    assert dec.lines == lines
    assert dec.had_trailing_newline is trailing


def _wash_args(tmp_path, *paths):
    return ["wash", *map(str, paths), "--no-model", "--project-root", str(tmp_path), "--out", str(tmp_path / "out")]


def test_batch_disambiguates_all_colliding_slugs(tmp_path, capsys):
    import hashlib
    import json

    from novel_wash.cli import main

    paths = [tmp_path / folder / "夜.txt" for folder in ("A", "B")]
    texts = ["这是第一本小说的正文。\n", "这是第二本小说的正文。\n"]
    for path, text in zip(paths, texts):
        path.parent.mkdir()
        path.write_text(text, encoding="utf-8")
    assert main(_wash_args(tmp_path, *paths)) == 0
    results = json.loads(capsys.readouterr().out)
    for path, text, result in zip(paths, texts, results):
        slug = f"夜_{hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:8]}"
        for key, folder, suffix in [("ai_path", "ai", ".ai.txt"), ("reader_path", "reader", ".reader.txt")]:
            target = tmp_path / "out" / folder / (slug + suffix)
            assert Path(result[key]) == target
            assert target.read_text(encoding="utf-8").strip() == text.strip()
        log = Path(result["log_path"])
        assert log.name == slug + ".edit_log.json"
        assert json.loads(log.read_text(encoding="utf-8"))["source_file"] == str(path)
        assert Path(result["epub_path"]).name == slug + ".epub"
    assert not list((tmp_path / "out").rglob("*.tmp"))


@pytest.mark.parametrize("alias", ["direct", "hardlink", "symlink"])
def test_batch_preflight_rejects_source_alias_before_any_write(tmp_path, capsys, alias):
    from novel_wash.cli import main

    first = tmp_path / "first.txt"
    book = tmp_path / "book.txt"
    target = tmp_path / "out" / "ai" / "book.ai.txt"
    target.parent.mkdir(parents=True)
    first.write_bytes(b"first")
    book.write_bytes(b"book")
    second = target if alias == "direct" else tmp_path / "second.txt"
    second.write_bytes(b"do not overwrite")
    if alias == "hardlink":
        os.link(second, target)
    elif alias == "symlink":
        target.symlink_to(second)
    assert main(_wash_args(tmp_path, first, book, second)) == 2
    assert "Refusing to overwrite source path" in capsys.readouterr().err
    assert first.read_bytes() == b"first"
    assert book.read_bytes() == b"book"
    assert second.read_bytes() == target.read_bytes() == b"do not overwrite"
    assert list((tmp_path / "out").rglob("*.txt")) == [target]
    assert not (tmp_path / "out" / "edit_logs").exists()


def test_single_wash_rejects_hardlink(tmp_path):
    from novel_wash.cli import wash_book

    book = tmp_path / "book.txt"
    book.write_bytes(b"original")
    target = tmp_path / "out" / "reader" / "book.reader.txt"
    target.parent.mkdir(parents=True)
    os.link(book, target)
    with pytest.raises(ValueError, match="Refusing to overwrite source path"):
        wash_book(book, project_root=tmp_path, out_dir=tmp_path / "out", use_model=False)
    assert book.read_bytes() == target.read_bytes() == b"original"


@pytest.mark.parametrize("render_epub", [True, False])
def test_empty_reader_removes_stale_epub(tmp_path, render_epub):
    from novel_wash.cli import wash_book

    book = tmp_path / "book.txt"
    book.write_text("", encoding="utf-8")
    out = tmp_path / "out"
    epub = out / "epub" / "book.epub"
    epub.parent.mkdir(parents=True)
    epub.write_bytes(b"stale EPUB")
    result = wash_book(book, project_root=tmp_path, out_dir=out, use_model=False, render_epub=render_epub)
    assert result["epub_path"] is None
    assert not epub.exists()
    assert result["reader_path"] == str(out / "reader" / "book.reader.txt")
    assert not Path(result["reader_path"]).read_text(encoding="utf-8").strip()
    assert Path(result["log_path"]).exists()
    assert not list(out.rglob("*.tmp"))


@pytest.mark.parametrize("failure", ["policy", "log", "epub"])
def test_wash_preparation_failure_keeps_existing_artifacts(tmp_path, monkeypatch, failure):
    from novel_wash import cli

    book = tmp_path / "book.txt"
    book.write_text("这是小说正文。\n", encoding="utf-8")
    out = tmp_path / "out"
    targets = cli._output_paths(out, "book")
    for target in targets:
        target.parent.mkdir(parents=True)
        target.write_bytes(b"old artifact")

    def fail(*args, **kwargs):
        raise RuntimeError("preparation failed")

    if failure == "policy":
        monkeypatch.setattr(cli, "scan_book_policy", fail)
    elif failure == "log":
        monkeypatch.setattr(cli.BookEditLog, "save", fail)
    else:
        monkeypatch.setattr(cli, "build_epub", fail)
    with pytest.raises(RuntimeError, match="preparation failed"):
        cli.wash_book(book, project_root=tmp_path, out_dir=out, use_model=False)
    assert all(target.read_bytes() == b"old artifact" for target in targets)
    assert not list(out.rglob("*.tmp"))


def test_atomic_edit_log_concurrent_saves_use_unique_temps(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from novel_wash.edit_log import BookEditLog

    path = tmp_path / "book.edit_log.json"
    first = BookEditLog("first.txt", "first", "utf-8", 1)
    second = BookEditLog("second.txt", "second", "utf-8", 2)
    barrier = Barrier(2, timeout=5)
    original_replace = os.replace
    temp_paths = []

    def synchronized_replace(src, dst):
        temp_paths.append(Path(src))
        barrier.wait()
        original_replace(src, dst)

    monkeypatch.setattr(os, "replace", synchronized_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda log: log.save(path), [first, second]))
    assert len(set(temp_paths)) == 2
    assert BookEditLog.load(path).to_dict() in (first.to_dict(), second.to_dict())
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("artifact", ["text", "log"])
def test_atomic_writes_clean_up_on_replace_failure(tmp_path, monkeypatch, artifact):
    from novel_wash.cli import _atomic_write_text
    from novel_wash.edit_log import BookEditLog

    path = tmp_path / "existing"
    path.write_bytes(b"old artifact")

    def fail_replace(*args):
        raise OSError("replacement failed")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        if artifact == "text":
            _atomic_write_text(path, "new text")
        else:
            BookEditLog("book.txt", "hash", "utf-8", 1).save(path)
    assert path.read_bytes() == b"old artifact"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("collision", ["reserved_hash", "casefold"])
def test_batch_reserves_unique_slugs_before_disambiguation(tmp_path, capsys, collision):
    import hashlib
    import json

    from novel_wash.cli import main

    if collision == "reserved_hash":
        first = tmp_path / "A" / "夜.txt"
        digest = hashlib.sha256(str(first.resolve()).encode()).hexdigest()
        paths = [first, tmp_path / "B" / "夜.txt", tmp_path / f"夜_{digest[:8]}.txt"]
    else:
        paths = [tmp_path / "A" / "Book.txt", tmp_path / "B" / "book.txt"]
    texts = [f"这是第{i}本小说的正文。\n" for i in range(len(paths))]
    for path, text in zip(paths, texts):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    assert main(_wash_args(tmp_path, *paths)) == 0
    results = json.loads(capsys.readouterr().out)
    assert len(results) == len(paths)
    for key in ("ai_path", "reader_path", "log_path", "epub_path"):
        targets = [Path(result[key]) for result in results]
        assert len({str(p.resolve()).casefold() for p in targets}) == len(paths)
        assert all(p.is_file() for p in targets)
    for result, text, path in zip(results, texts, paths):
        assert Path(result["reader_path"]).read_text(encoding="utf-8").strip() == text.strip()
        assert json.loads(Path(result["log_path"]).read_text(encoding="utf-8"))["source_file"] == str(path)
    if collision == "reserved_hash":
        assert Path(results[0]["ai_path"]).name == f"夜_{digest[:10]}.ai.txt"
        assert Path(results[2]["ai_path"]).name == f"夜_{digest[:8]}.ai.txt"
    else:
        assert all(Path(result["ai_path"]).name.casefold().startswith("book_") for result in results)


def test_batch_slug_allocator_handles_repeat_paths(tmp_path):
    from novel_wash.cli import _allocate_batch_slugs

    path = tmp_path / "book.txt"
    slugs = _allocate_batch_slugs([path] * 7)
    assert len(set(slugs)) == 7
    assert slugs[-2].endswith("_2")
    assert slugs[-1].endswith("_3")
    assert _allocate_batch_slugs([path]) == ["book"]


def test_batch_preflight_rejects_output_alias(tmp_path, capsys):
    from novel_wash.cli import main

    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("第一本正文。", encoding="utf-8")
    second.write_text("第二本正文。", encoding="utf-8")
    folder = tmp_path / "out" / "ai"
    folder.mkdir(parents=True)
    target = folder / "first.ai.txt"
    target.write_bytes(b"old artifact")
    alias = folder / "second.ai.txt"
    alias.symlink_to(target)
    assert main(_wash_args(tmp_path, first, second)) == 2
    assert "Refusing colliding output path" in capsys.readouterr().err
    assert target.read_bytes() == alias.read_bytes() == b"old artifact"
    assert not (tmp_path / "out" / "edit_logs").exists()


def test_wash_policy_uses_physical_lines(tmp_path):
    from novel_wash.cli import wash_book

    book = tmp_path / "book.txt"
    book.write_text("这是正文。\u2028文化大革命。\n", encoding="utf-8")
    result = wash_book(book, project_root=tmp_path, out_dir=tmp_path / "out", use_model=False, render_epub=False)
    samples = result["stats"]["policy_scan"]["samples"]
    assert any(sample["term"] == "文化大革命" and sample["line"] == 1 for sample in samples)
    assert not (tmp_path / "out" / "epub").exists()


def test_staged_epub_fsynced_before_replace(tmp_path, monkeypatch):
    from novel_wash import cli

    book = tmp_path / "book.txt"
    book.write_text("这是小说正文。\n", encoding="utf-8")
    events = []
    original_fsync = cli._fsync_file
    original_replace = os.replace

    def record_fsync(path):
        original_fsync(path)
        events.append(("fsync", Path(path)))

    def record_replace(src, dst):
        if Path(dst) == tmp_path / "out" / "epub" / "book.epub":
            events.append(("replace", Path(src)))
        original_replace(src, dst)

    monkeypatch.setattr(cli, "_fsync_file", record_fsync)
    monkeypatch.setattr(os, "replace", record_replace)
    result = cli.wash_book(book, project_root=tmp_path, out_dir=tmp_path / "out", use_model=False)
    assert len(events) == 2
    assert [event[0] for event in events] == ["fsync", "replace"]
    assert events[0][1] == events[1][1]
    assert Path(result["epub_path"]).is_file()


def test_long_han_filename_atomic_writes(tmp_path):
    from novel_wash.cli import wash_book
    from novel_wash.edit_log import BookEditLog

    book = tmp_path / ("夜" * 76 + ".txt")
    book.write_text("这是小说正文。\n", encoding="utf-8")
    result = wash_book(book, project_root=tmp_path, out_dir=tmp_path / "out", use_model=False)
    log_path = Path(result["log_path"])
    assert len(log_path.name.encode("utf-8")) == 242
    log = BookEditLog.load(log_path)
    assert log.source_file == str(book)
    direct_path = tmp_path / log_path.name
    log.save(direct_path)
    assert BookEditLog.load(direct_path).to_dict() == log.to_dict()
    assert all(Path(result[key]).is_file() for key in ("ai_path", "reader_path", "log_path", "epub_path"))
    assert not list(tmp_path.rglob("*.tmp"))


def test_batch_slug_allocator_and_preflight_nfc_casefold(tmp_path, monkeypatch, capsys):
    import unicodedata

    from novel_wash import cli

    slugs = cli._allocate_batch_slugs([Path("A/café.txt"), Path("B/cafe\u0301.txt")])
    assert len(slugs) == 2
    assert len({unicodedata.normalize("NFC", s).casefold() for s in slugs}) == 2
    assert all(unicodedata.normalize("NFC", s).casefold().startswith("café_") for s in slugs)

    mixed_case_slugs = cli._allocate_batch_slugs([Path("A/CAFÉ.txt"), Path("B/cafe\u0301.txt")])
    assert len({unicodedata.normalize("NFC", s).casefold() for s in mixed_case_slugs}) == 2

    # Preflight must independently reject NFC/NFD colliding output paths before any write.
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("第一本正文。\n", encoding="utf-8")
    second.write_text("第二本正文。\n", encoding="utf-8")
    monkeypatch.setattr(cli, "_allocate_batch_slugs", lambda _paths: ["café", "cafe\u0301"])
    assert cli.main(_wash_args(tmp_path, first, second)) == 2
    assert "Refusing colliding output path" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_batch_slug_enforces_255_byte_budget_across_hash_escalation(tmp_path, capsys):
    import hashlib
    import json
    import unicodedata

    from novel_wash.cli import _allocate_batch_slugs, _safe_slug, main

    han80 = "夜" * 80
    a = tmp_path / "A" / f"{han80}.txt"
    b = tmp_path / "B" / f"{han80}.txt"
    d = hashlib.sha256(str(a.resolve()).encode()).hexdigest()

    # Pre-collide lengths 8, 10, 12 to force escalation to 14 hex chars (plus repeat escalation to 16 & _2).
    pre8 = tmp_path / f"{'夜' * 77}_{d[:8]}.txt"
    pre10 = tmp_path / f"{'夜' * 76}_{d[:10]}.txt"
    pre12 = tmp_path / f"{'夜' * 76}_{d[:12]}.txt"
    batch_paths = [a, b, pre8, pre10, pre12, a, a]
    slugs = _allocate_batch_slugs(batch_paths)

    assert len(slugs) == len(batch_paths)
    assert len({unicodedata.normalize("NFC", s).casefold() for s in slugs}) == len(batch_paths)
    assert slugs[0].endswith(f"_{d[:14]}")
    assert slugs[5].endswith(f"_{d[:16]}")
    assert slugs[6].endswith(f"_{d[:16]}_2")
    for slug in slugs:
        assert len((slug + ".edit_log.json").encode("utf-8")) <= 255

    # 4-byte UTF-8 stem is also bounded within the 255-byte filename budget.
    emoji_slug = _safe_slug(Path("😀" * 80 + ".txt"))
    assert len((emoji_slug + ".edit_log.json").encode("utf-8")) <= 255

    # End-to-end batch wash on colliding 80-Han paths writes all artifacts cleanly without ENAMETOOLONG.
    for path, body in ((a, "第一本八十汉字正文。\n"), (b, "第二本八十汉字正文。\n")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    assert main(_wash_args(tmp_path, a, b)) == 0
    results = json.loads(capsys.readouterr().out)
    assert len(results) == 2
    for result in results:
        for key in ("ai_path", "reader_path", "log_path", "epub_path"):
            p = Path(result[key])
            assert p.is_file()
            assert len(p.name.encode("utf-8")) <= 255
    assert not list((tmp_path / "out").rglob("*.tmp"))
