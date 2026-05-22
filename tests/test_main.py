"""Tests for diff_generator.

Organized by section:
  - helpers: tiny CLI driver
  - unit tests: pure functions (read_lines, compute_diff, etc.)
  - integration tests: end-to-end CLI runs
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

import main


# --- helpers --------------------------------------------------------------

def run_cli(*argv: str) -> main.RunResult:
    return main.run(main.parse_args(list(argv)))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def rows_by_file(path: Path) -> dict[str, dict[str, str]]:
    return {r["file"]: r for r in read_csv(path)}


# =========================================================================
# Unit tests — pure functions
# =========================================================================

# --- split_lines ----------------------------------------------------------

def test_split_lines_lf_only():
    assert main.split_lines("a\nb\nc\n") == ["a\n", "b\n", "c\n"]


def test_split_lines_crlf():
    assert main.split_lines("a\r\nb\r\n") == ["a\r\n", "b\r\n"]


def test_split_lines_cr_only():
    assert main.split_lines("a\rb\r") == ["a\r", "b\r"]


def test_split_lines_no_trailing_newline():
    assert main.split_lines("a\nb") == ["a\n", "b"]


def test_split_lines_empty():
    assert main.split_lines("") == []


def test_split_lines_does_not_split_on_form_feed():
    """str.splitlines splits on \\f / \\v / U+2028; we must not."""
    text = "first\fstill-first\nsecond\n"
    assert main.split_lines(text) == ["first\fstill-first\n", "second\n"]


# --- read_lines -----------------------------------------------------------

def test_read_lines_utf8(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("hello\nworld\n", encoding="utf-8")
    assert main.read_lines(p) == ["hello\n", "world\n"]


def test_read_lines_strips_utf8_bom(tmp_path):
    p = tmp_path / "f.txt"
    p.write_bytes(b"\xef\xbb\xbfhello\nworld\n")
    # BOM-prefixed file should not show as different from a non-BOM version
    assert main.read_lines(p) == ["hello\n", "world\n"]


def test_read_lines_binary_returns_none(tmp_path):
    p = tmp_path / "blob.bin"
    p.write_bytes(b"\xff\xfe\x00\x01raw")
    assert main.read_lines(p) is None


def test_read_lines_empty_file(tmp_path):
    p = tmp_path / "empty.txt"
    p.write_text("", encoding="utf-8")
    assert main.read_lines(p) == []


# --- collect_files --------------------------------------------------------

def test_collect_files_recursive(tmp_path):
    (tmp_path / "top.txt").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.txt").write_text("y")
    files, skipped = main.collect_files(tmp_path, recursive=True)
    assert set(files.keys()) == {"top.txt", "sub/nested.txt"}
    assert skipped == []


def test_collect_files_non_recursive_skips_subdirs(tmp_path):
    (tmp_path / "top.txt").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.txt").write_text("y")
    files, _ = main.collect_files(tmp_path, recursive=False)
    assert set(files.keys()) == {"top.txt"}


# --- link_relative --------------------------------------------------------

def test_link_relative_sibling(tmp_path):
    target = tmp_path / "a" / "x.txt"
    anchor = tmp_path / "b"
    target.parent.mkdir()
    anchor.mkdir()
    assert main.link_relative(target, anchor) == "../a/x.txt"


def test_link_relative_descendant(tmp_path):
    target = tmp_path / "a" / "deep" / "x.txt"
    anchor = tmp_path / "a"
    target.parent.mkdir(parents=True)
    assert main.link_relative(target, anchor) == "deep/x.txt"


def test_link_relative_cross_drive_falls_back_to_absolute(monkeypatch):
    """On Windows, os.path.relpath raises ValueError across drives. We
    must not crash; fall back to the absolute path."""
    import os
    def fake_relpath(target, start):
        raise ValueError("path is on mount 'D:', start on mount 'C:'")
    monkeypatch.setattr(os.path, "relpath", fake_relpath)
    target = Path("/tmp/some/where.txt")
    anchor = Path("/other/dir")
    result = main.link_relative(target, anchor)
    # falls back to the absolute path, posix-style
    assert "/" in result
    assert not result.startswith("../")


# --- markdown helpers -----------------------------------------------------

def test_md_inline_code_basic():
    assert main.md_inline_code("hello") == "`hello`"


def test_md_inline_code_with_backtick_uses_longer_fence():
    # contains a single backtick → must use double-backtick fence + padding
    out = main.md_inline_code("a`b")
    assert out.startswith("``") and out.endswith("``")
    assert "a`b" in out


def test_md_inline_code_starts_with_backtick_padded():
    out = main.md_inline_code("`code")
    # per CommonMark, must pad with a space when content starts with `
    assert out == "`` `code ``"


def test_md_table_cell_escapes_pipe():
    cell = main.md_table_cell("a|b")
    assert "\\|" in cell


def test_code_fence_for_plain_text_is_triple():
    assert main.code_fence_for("nothing special") == "```"


def test_code_fence_for_text_with_triple_backticks_uses_longer():
    fence = main.code_fence_for("here is ``` inside")
    assert len(fence) == 4
    assert fence == "````"


# --- compute_diff ---------------------------------------------------------

def test_compute_diff_identical():
    fd = main.compute_diff("f", ["x\n"], ["x\n"])
    assert fd.status == main.Status.IDENTICAL
    assert fd.diff_text == ""
    assert fd.lines_added == 0 and fd.lines_removed == 0


def test_compute_diff_added_and_removed():
    fd = main.compute_diff("f", ["a\n", "b\n"], ["a\n", "B\n", "c\n"])
    assert fd.status == main.Status.MODIFIED
    assert fd.lines_added == 2
    assert fd.lines_removed == 1
    assert fd.hunks == 1


def test_compute_diff_content_line_starting_with_plus_plus():
    """A content line that happens to start with '++' produces a diff line
    '+++...' when added. The header-detection must be positional, not
    prefix-based, or it'll skip this real change."""
    fd = main.compute_diff("f", [], ["++plus-plus content\n"])
    assert fd.lines_added == 1, fd.diff_text


def test_compute_diff_content_line_starting_with_minus_minus():
    fd = main.compute_diff("f", ["--minus-minus content\n"], [])
    assert fd.lines_removed == 1, fd.diff_text


def test_compute_diff_no_newline_marker_not_counted():
    """Both files end without trailing newline; difflib emits the
    '\\ No newline at end of file' marker. It must not inflate counts."""
    fd = main.compute_diff("f", ["alpha"], ["beta"])
    assert fd.lines_added == 1
    assert fd.lines_removed == 1


def test_compute_diff_content_line_starting_with_backslash():
    """A real content line starting with '\\' (TeX, escaped path) gets
    prefixed by +/-/space in the diff, so it never collides with the
    '\\ No newline...' marker. Sanity-check the count is right."""
    fd = main.compute_diff("f", [], ["\\section{Intro}\n"])
    assert fd.lines_added == 1, fd.diff_text


# --- changes_only_text ----------------------------------------------------

def test_changes_only_text_strips_headers_hunks_context():
    diff = (
        "--- a/f\n"
        "+++ b/f\n"
        "@@ -1,3 +1,3 @@\n"
        " context line\n"
        "-removed line\n"
        "+added line\n"
        " more context\n"
    )
    out = main.changes_only_text(diff)
    assert out == "-removed line\n+added line\n"


def test_changes_only_text_empty_for_no_diff():
    assert main.changes_only_text("") == ""


# --- equivalence config ---------------------------------------------------

def test_load_equivalences_happy(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"equivalences": [["a", "b"]]}))
    groups, ci = main.load_equivalences(cfg)
    assert groups == [["a", "b"]]
    assert ci is False


def test_load_equivalences_case_insensitive_flag(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({
        "case_insensitive": True,
        "equivalences": [["a", "b"]],
    }))
    _, ci = main.load_equivalences(cfg)
    assert ci is True


def test_load_equivalences_empty_variant_rejected(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"equivalences": [["", "x"]]}))
    with pytest.raises(ValueError, match="empty string"):
        main.load_equivalences(cfg)


def test_load_equivalences_intra_group_duplicate_rejected(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"equivalences": [["red", "crimson", "red"]]}))
    with pytest.raises(ValueError, match="appears more than once"):
        main.load_equivalences(cfg)


def test_load_equivalences_intra_group_case_insensitive_collision(tmp_path):
    """In case-insensitive mode, ["Red", "RED"] in one group collide on the
    case-folded key. Must be rejected, not silently deduped."""
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({
        "case_insensitive": True,
        "equivalences": [["red", "Red", "RED"]],
    }))
    with pytest.raises(ValueError, match="appears more than once"):
        main.load_equivalences(cfg)


def test_load_equivalences_cross_group_case_insensitive_collision(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({
        "case_insensitive": True,
        "equivalences": [["red", "crimson"], ["Red", "scarlet"]],
    }))
    with pytest.raises(ValueError, match="appears in both"):
        main.load_equivalences(cfg)


def test_load_equivalences_cross_group_collision_rejected(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({
        "equivalences": [["green", "emerald"], ["green", "olive"]],
    }))
    with pytest.raises(ValueError, match="appears in both"):
        main.load_equivalences(cfg)


def test_load_equivalences_malformed_json(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text("{ not json")
    with pytest.raises(ValueError, match="invalid JSON"):
        main.load_equivalences(cfg)


# --- build_canonicalizer --------------------------------------------------

def test_build_canonicalizer_empty_groups_is_identity():
    f = main.build_canonicalizer([])
    assert f("anything goes") == "anything goes"


def test_build_canonicalizer_basic_substitution():
    f = main.build_canonicalizer([["red", "crimson"]])
    assert f("the crimson sky") == "the red sky"


def test_build_canonicalizer_phrase_with_at_sign():
    f = main.build_canonicalizer([["@here", "@channel"]])
    assert f("hey @channel folks") == "hey @here folks"


def test_build_canonicalizer_case_insensitive_normalizes_canonical():
    f = main.build_canonicalizer([["red", "crimson"]], case_insensitive=True)
    # both the variant and a different-case canonical normalize to "red"
    assert f("Red and crimson") == "red and red"


def test_build_canonicalizer_does_not_match_inside_word():
    f = main.build_canonicalizer([["red", "crimson"]])
    # "red" inside "redder" must not be replaced
    assert f("redder is more red") == "redder is more red"


# =========================================================================
# Integration tests — end-to-end CLI runs
# =========================================================================

# --- basic statuses -------------------------------------------------------

def test_identical_files_produce_no_diff_file(folders, write_file):
    a, b, out = folders
    write_file(a / "same.txt", "hello\nworld\n")
    write_file(b / "same.txt", "hello\nworld\n")
    rc = run_cli(str(a), str(b), "-O", str(out)).exit_code
    assert rc == 0
    assert not (out / "diffs" / "same.txt.diff").exists()
    rows = read_csv(out / "summary.csv")
    assert len(rows) == 1
    assert rows[0]["status"] == "identical"
    assert rows[0]["diff_path"] == ""


def test_modified_files_count_added_and_removed(folders, write_file):
    a, b, out = folders
    write_file(a / "f.txt", "one\ntwo\nthree\n")
    write_file(b / "f.txt", "one\nTWO\nthree\nfour\n")
    rc = run_cli(str(a), str(b), "-O", str(out)).exit_code
    assert rc == 0
    rows = read_csv(out / "summary.csv")
    assert rows[0]["status"] == "modified"
    assert int(rows[0]["lines_added"]) == 2
    assert int(rows[0]["lines_removed"]) == 1
    assert (out / "diffs" / "f.txt.diff").exists()


def test_diff_file_content_matches_expected(folders, write_file):
    """Asserting existence isn't enough — verify the on-disk content is the
    actual unified diff."""
    a, b, out = folders
    write_file(a / "f.txt", "alpha\n")
    write_file(b / "f.txt", "beta\n")
    run_cli(str(a), str(b), "-O", str(out))
    content = (out / "diffs" / "f.txt.diff").read_text(encoding="utf-8")
    assert content.startswith("--- a/f.txt\n")
    assert "+beta\n" in content
    assert "-alpha\n" in content


def test_only_in_a_and_only_in_b(folders, write_file):
    a, b, out = folders
    write_file(a / "left.txt", "x\n")
    write_file(b / "right.txt", "y\n")
    run_cli(str(a), str(b), "-O", str(out), "--include-unmatched")
    rows = rows_by_file(out / "summary.csv")
    assert rows["left.txt"]["status"] == "only_in_a"
    assert rows["right.txt"]["status"] == "only_in_b"


def test_only_in_b_excluded_by_default(folders, write_file):
    a, b, out = folders
    write_file(a / "left.txt", "x\n")
    write_file(b / "right.txt", "y\n")
    run_cli(str(a), str(b), "-O", str(out))  # no --include-unmatched
    rows = rows_by_file(out / "summary.csv")
    assert "right.txt" not in rows
    assert "left.txt" in rows


def test_binary_files_both_sides(folders):
    a, b, _ = folders
    out = a.parent / "out"
    (a / "blob.bin").write_bytes(b"\xff\xfe\x00\x01garbage")
    (b / "blob.bin").write_bytes(b"\xff\xfe\x00\x02garbage")
    run_cli(str(a), str(b), "-O", str(out))
    rows = read_csv(out / "summary.csv")
    assert rows[0]["status"] == "binary"
    assert not (out / "diffs" / "blob.bin.diff").exists()


def test_binary_on_one_side_only_preserves_line_count(folders, write_file):
    """When A is text and B is binary (or vice versa), report BINARY but
    preserve the readable side's line count so the user knows it wasn't
    empty."""
    a, b, out = folders
    write_file(a / "f.bin", "line1\nline2\nline3\n")
    (b / "f.bin").write_bytes(b"\xff\xfe\x00garbage")
    run_cli(str(a), str(b), "-O", str(out))
    row = read_csv(out / "summary.csv")[0]
    assert row["status"] == "binary"
    assert int(row["lines_a"]) == 3
    assert int(row["lines_b"]) == 0


def test_no_newline_at_end_does_not_inflate_counts(folders, write_file):
    a, b, out = folders
    write_file(a / "f.txt", "alpha")
    write_file(b / "f.txt", "beta")
    run_cli(str(a), str(b), "-O", str(out))
    row = read_csv(out / "summary.csv")[0]
    assert int(row["lines_added"]) == 1
    assert int(row["lines_removed"]) == 1


def test_empty_folders_produces_valid_outputs(folders):
    a, b, out = folders
    result = run_cli(str(a), str(b), "-O", str(out))
    assert result.exit_code == 0
    assert (out / "summary.csv").exists()
    assert (out / "report.md").exists()
    # the report should mention "0 files compared" and not crash on empty data
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "0 files compared" in text


# --- recursion and --flat -------------------------------------------------

def test_recursive_subdirectories_are_diffed(folders, write_file):
    a, b, out = folders
    write_file(a / "sub" / "nested.txt", "v1\n")
    write_file(b / "sub" / "nested.txt", "v2\n")
    run_cli(str(a), str(b), "-O", str(out))
    rows = rows_by_file(out / "summary.csv")
    assert "sub/nested.txt" in rows
    assert rows["sub/nested.txt"]["status"] == "modified"
    assert (out / "diffs" / "sub" / "nested.txt.diff").exists()


def test_flat_excludes_subdirectories(folders, write_file):
    a, b, out = folders
    write_file(a / "top.txt", "x\n")
    write_file(b / "top.txt", "x\n")
    write_file(a / "sub" / "nested.txt", "v1\n")
    write_file(b / "sub" / "nested.txt", "v2\n")
    run_cli(str(a), str(b), "-O", str(out), "--flat")
    rows = rows_by_file(out / "summary.csv")
    assert "top.txt" in rows
    assert "sub/nested.txt" not in rows


# --- CSV / report shape ---------------------------------------------------

def test_csv_has_exact_fieldnames(folders, write_file):
    a, b, out = folders
    write_file(a / "f.txt", "x\n")
    write_file(b / "f.txt", "y\n")
    run_cli(str(a), str(b), "-O", str(out))
    with (out / "summary.csv").open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == [
            "file", "status", "lines_a", "lines_b",
            "lines_added", "lines_removed", "hunks", "diff_path",
        ]


def test_csv_diff_path_is_relative_to_csv_location(folders, write_file):
    a, b, _ = folders
    out = a.parent / "out"
    summary = a.parent / "reports" / "summary.csv"
    diffs = out / "diffs"
    write_file(a / "f.txt", "x\n")
    write_file(b / "f.txt", "y\n")
    run_cli(str(a), str(b), "-O", str(out),
            "-s", str(summary), "-o", str(diffs))
    row = read_csv(summary)[0]
    # link must be a *relative* path (not absolute) AND resolve to the diff
    assert not Path(row["diff_path"]).is_absolute()
    assert (summary.parent / row["diff_path"]).resolve() == \
        (diffs / "f.txt.diff").resolve()


def test_markdown_report_diff_link_is_relative_to_report(folders, write_file):
    a, b, _ = folders
    out = a.parent / "out"
    report = a.parent / "elsewhere" / "report.md"
    diffs = out / "diffs"
    write_file(a / "f.txt", "x\n")
    write_file(b / "f.txt", "y\n")
    run_cli(str(a), str(b), "-O", str(out),
            "-r", str(report), "-o", str(diffs))
    text = report.read_text(encoding="utf-8")
    m = re.search(r"\[file\]\(([^)]+)\)", text)
    assert m is not None
    link = m.group(1)
    assert not Path(link).is_absolute()
    assert (report.parent / link).resolve() == (diffs / "f.txt.diff").resolve()


def test_report_body_has_heading_label_for_only_in_a(folders, write_file):
    a, b, out = folders
    write_file(a / "alone.txt", "x\n")
    run_cli(str(a), str(b), "-O", str(out), "--include-unmatched")
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "**ONLY IN FOLDER A**" in text
    assert "### 1. `alone.txt`" in text


def test_report_body_has_modified_label(folders, write_file):
    a, b, out = folders
    write_file(a / "f.txt", "x\n")
    write_file(b / "f.txt", "y\n")
    run_cli(str(a), str(b), "-O", str(out))
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "### 1. `f.txt` — modified" in text


def test_changes_only_block_collapsed_in_report(folders, write_file):
    """The consolidated report has a <details> block with the changes-only
    view of each modified file."""
    a, b, out = folders
    write_file(a / "f.txt", "ctx1\nold\nctx2\n")
    write_file(b / "f.txt", "ctx1\nnew\nctx2\n")
    run_cli(str(a), str(b), "-O", str(out))
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "<summary>Changes only (no context)</summary>" in text
    # full diff block has context; changes-only block should not.
    # Find the changes-only section and verify it lacks @@ and context lines.
    co_start = text.index("<summary>Changes only")
    co_end = text.index("</details>", co_start)
    co_block = text[co_start:co_end]
    assert "+new" in co_block
    assert "-old" in co_block
    assert "@@" not in co_block


# --- markdown escaping ----------------------------------------------------

def test_filename_with_pipe_escaped_in_table(folders, write_file):
    a, b, out = folders
    # Pipes are illegal in Windows filenames; this test relies on POSIX-ish
    # filename rules. Skip on Windows-only filesystems if needed; on tmp_path
    # backed by NTFS the write itself may fail, which we accept.
    name = "pipe|name.txt"
    try:
        write_file(a / name, "x\n")
        write_file(b / name, "y\n")
    except OSError:
        pytest.skip("filesystem rejects pipe in filename")
    run_cli(str(a), str(b), "-O", str(out))
    text = (out / "report.md").read_text(encoding="utf-8")
    # the cell should contain escaped pipe, not a bare | that breaks the table
    assert "\\|" in text


def test_filename_with_backtick_uses_longer_fence(folders, write_file):
    a, b, out = folders
    name = "back`tick.txt"
    try:
        write_file(a / name, "x\n")
        write_file(b / name, "y\n")
    except OSError:
        pytest.skip("filesystem rejects backtick in filename")
    run_cli(str(a), str(b), "-O", str(out))
    text = (out / "report.md").read_text(encoding="utf-8")
    # the table cell wrapping the name must NOT use bare single-backtick
    # spans (which would close prematurely on the embedded `)
    assert "``" in text


def test_diff_content_with_triple_backticks_uses_longer_fence(folders, write_file):
    """A diff body containing ``` would close a 3-backtick fence early.
    Renderer must pick a 4+ backtick fence in that case."""
    a, b, out = folders
    write_file(a / "f.md", "one\nold ``` code ``` block\nthree\n")
    write_file(b / "f.md", "one\nnew ``` code ``` block\nthree\n")
    run_cli(str(a), str(b), "-O", str(out))
    text = (out / "report.md").read_text(encoding="utf-8")
    # find the fence around the diff for f.md; must be at least 4 backticks
    # (i.e. ````diff, not ```diff)
    assert "````diff" in text or "`````diff" in text


# --- equivalence integration ---------------------------------------------

def test_equivalence_collapses_substitution(folders, write_file):
    """File is modified raw, but identical after normalization. The
    consolidated report's summary table shows the status change."""
    a, b, out = folders
    write_file(a / "f.txt", "color is red\n")
    write_file(b / "f.txt", "color is crimson\n")
    cfg = a.parent / "eq.json"
    cfg.write_text(json.dumps({"equivalences": [["red", "crimson"]]}))
    run_cli(str(a), str(b), "-O", str(out), "-e", str(cfg))
    # raw csv keeps modified status (csv is always the raw view)
    assert read_csv(out / "summary.csv")[0]["status"] == "modified"
    # report summary table shows "modified | identical" for the file
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "| modified | identical |" in text
    # per-file section notes the status transition
    assert "modified → identical after normalization" in text
    # collapsible normalized-view block exists
    assert "<summary>After equivalence normalization</summary>" in text


def test_equivalence_phrase_starting_with_at_sign(folders, write_file):
    a, b, out = folders
    write_file(a / "f.txt", "hey @channel everyone\n")
    write_file(b / "f.txt", "hey @here everyone\n")
    cfg = a.parent / "eq.json"
    cfg.write_text(json.dumps({"equivalences": [["@channel", "@here"]]}))
    run_cli(str(a), str(b), "-O", str(out), "-e", str(cfg))
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "| modified | identical |" in text


def test_equivalence_case_insensitive_opt_in(folders, write_file):
    a, b, out = folders
    write_file(a / "f.txt", "Red is nice\n")
    write_file(b / "f.txt", "crimson is nice\n")
    cfg = a.parent / "eq.json"
    cfg.write_text(json.dumps({
        "case_insensitive": True,
        "equivalences": [["red", "crimson"]],
    }))
    run_cli(str(a), str(b), "-O", str(out), "-e", str(cfg))
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "| modified | identical |" in text


def test_equivalence_default_is_case_sensitive(folders, write_file):
    a, b, out = folders
    write_file(a / "f.txt", "Red\n")
    write_file(b / "f.txt", "Crimson\n")
    cfg = a.parent / "eq.json"
    cfg.write_text(json.dumps({"equivalences": [["red", "crimson"]]}))
    run_cli(str(a), str(b), "-O", str(out), "-e", str(cfg))
    text = (out / "report.md").read_text(encoding="utf-8")
    # mismatched case: normalization does NOT make it identical, so the
    # "After norm." column should stay empty for this file
    assert "| modified |  |" in text


def test_equivalence_preamble_lists_groups(folders, write_file):
    a, b, out = folders
    write_file(a / "f.txt", "x\n")
    write_file(b / "f.txt", "y\n")
    cfg = a.parent / "eq.json"
    cfg.write_text(json.dumps({"equivalences": [["a", "b"], ["c", "d"]]}))
    run_cli(str(a), str(b), "-O", str(out), "-e", str(cfg))
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "## Equivalence groups" in text
    assert "2 group(s)" in text
    assert "`a` = `b`" in text
    assert "`c` = `d`" in text


def test_longest_variant_matches_first(folders, write_file):
    a, b, out = folders
    write_file(a / "f.txt", "a phrase part here\n")
    write_file(b / "f.txt", "a phrase here\n")
    cfg = a.parent / "eq.json"
    cfg.write_text(json.dumps({
        "equivalences": [["X", "phrase", "phrase part"]],
    }))
    run_cli(str(a), str(b), "-O", str(out), "-e", str(cfg))
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "| modified | identical |" in text


def test_report_has_after_norm_column_only_with_equivalence(folders, write_file):
    a, b, out = folders
    write_file(a / "f.txt", "x\n")
    write_file(b / "f.txt", "y\n")
    # without -e: no After norm. column
    run_cli(str(a), str(b), "-O", str(out))
    assert "After norm." not in (out / "report.md").read_text(encoding="utf-8")
    # with -e: column is present
    cfg = a.parent / "eq.json"
    cfg.write_text(json.dumps({"equivalences": [["a", "b"]]}))
    run_cli(str(a), str(b), "-O", str(out), "-e", str(cfg))
    assert "After norm." in (out / "report.md").read_text(encoding="utf-8")


def test_identical_files_appear_in_per_file_section(folders, write_file):
    """Identical files used to be filtered out of the per-file section. They
    should now appear with a brief 'identical' note, so the per-file index
    matches the summary table 1:1."""
    a, b, out = folders
    write_file(a / "same.txt", "hello\n")
    write_file(b / "same.txt", "hello\n")
    write_file(a / "diff.txt", "x\n")
    write_file(b / "diff.txt", "y\n")
    run_cli(str(a), str(b), "-O", str(out))
    text = (out / "report.md").read_text(encoding="utf-8")
    # both files have a numbered heading
    assert "### 1. `diff.txt` — modified" in text
    assert "### 2. `same.txt` — identical" in text
    # the identical file has the explanatory note, not a fenced diff body
    same_idx = text.index("### 2. `same.txt`")
    same_section = text[same_idx:]
    assert "Files are identical" in same_section
    # nothing should look like a diff fence between this heading and EOF
    # (no ```diff before the end of the file)
    assert "```diff" not in same_section


def test_per_file_headings_numbered_in_summary_table_order(folders, write_file):
    """The 1-based indices in the per-file headings must match the row order
    in the summary table."""
    a, b, out = folders
    # sorted order: aaa, bbb, ccc
    for name in ("ccc.txt", "aaa.txt", "bbb.txt"):
        write_file(a / name, f"{name} a\n")
        write_file(b / name, f"{name} b\n")
    run_cli(str(a), str(b), "-O", str(out))
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "### 1. `aaa.txt`" in text
    assert "### 2. `bbb.txt`" in text
    assert "### 3. `ccc.txt`" in text
    # summary table rows also carry the index in column 1
    assert "| 1 | `aaa.txt` |" in text
    assert "| 2 | `bbb.txt` |" in text
    assert "| 3 | `ccc.txt` |" in text


def test_binary_file_shows_brief_note_in_per_file_section(folders, write_file):
    a, b, out = folders
    (a / "blob.bin").write_bytes(b"\xff\xfe\x00\x01")
    (b / "blob.bin").write_bytes(b"\xff\xfe\x00\x02")
    run_cli(str(a), str(b), "-O", str(out))
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "### 1. `blob.bin` — binary" in text
    assert "Binary file" in text


def test_single_report_only_no_legacy_outputs(folders, write_file):
    """We consolidated to one markdown report. The legacy changes-only and
    normalized markdown files, plus the diffs_normalized dir, must NOT be
    written by the current pipeline."""
    a, b, out = folders
    write_file(a / "f.txt", "x\n")
    write_file(b / "f.txt", "y\n")
    cfg = a.parent / "eq.json"
    cfg.write_text(json.dumps({"equivalences": [["a", "b"]]}))
    run_cli(str(a), str(b), "-O", str(out), "-e", str(cfg))
    assert (out / "report.md").exists()
    assert not (out / "changes_only.md").exists()
    assert not (out / "normalized.md").exists()
    assert not (out / "diffs_normalized").exists()


# --- error paths ----------------------------------------------------------

def test_equivalence_malformed_json_returns_exit_2(folders, write_file, capsys):
    a, b, out = folders
    write_file(a / "f.txt", "x\n")
    write_file(b / "f.txt", "y\n")
    cfg = a.parent / "eq.json"
    cfg.write_text("{ this is not json")
    rc = run_cli(str(a), str(b), "-O", str(out), "-e", str(cfg)).exit_code
    assert rc == 2
    assert "invalid JSON" in capsys.readouterr().err


def test_equivalence_missing_config_returns_exit_2(folders, write_file, capsys):
    a, b, out = folders
    write_file(a / "f.txt", "x\n")
    write_file(b / "f.txt", "y\n")
    rc = run_cli(
        str(a), str(b), "-O", str(out),
        "-e", str(a.parent / "nope.json"),
    ).exit_code
    assert rc == 2
    err = capsys.readouterr().err
    assert "equivalence config" in err


def test_missing_folder_returns_exit_2(tmp_path, capsys):
    out = tmp_path / "out"
    rc = run_cli(
        str(tmp_path / "nope_a"), str(tmp_path / "nope_b"),
        "-O", str(out),
    ).exit_code
    assert rc == 2
    assert "is not a directory" in capsys.readouterr().err


# --- RunResult / library API ---------------------------------------------

def test_run_returns_structured_result(folders, write_file):
    a, b, out = folders
    write_file(a / "f.txt", "x\n")
    write_file(b / "f.txt", "y\n")
    result = run_cli(str(a), str(b), "-O", str(out))
    assert result.exit_code == 0
    assert result.counts == {"modified": 1}
    assert out / "summary.csv" in result.written
    assert out / "diffs" in result.written_dirs


def test_run_without_equivalence_has_no_normalized_section(folders, write_file):
    """When -e isn't provided, the report should NOT contain an Equivalence
    groups section or any normalization-related body."""
    a, b, out = folders
    write_file(a / "f.txt", "x\n")
    write_file(b / "f.txt", "y\n")
    run_cli(str(a), str(b), "-O", str(out))
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "Equivalence groups" not in text
    assert "After equivalence normalization" not in text


def test_run_does_not_print_when_called_as_library(folders, write_file, capsys):
    """run() should not write to stdout or stderr — print_summary() handles
    the CLI summary, and the symlink/exclusion notices live there too. This
    lets library users call run() without log noise."""
    a, b, out = folders
    write_file(a / "f.txt", "x\n")
    write_file(b / "f.txt", "y\n")
    run_cli(str(a), str(b), "-O", str(out))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


# =========================================================================
# Crash / robustness fixes (round 5 review)
# =========================================================================

def test_equivalence_config_is_directory_returns_exit_2(folders, write_file, capsys):
    """Passing a directory as the equivalence config used to crash with an
    uncaught IsADirectoryError/PermissionError; now it exits 2 cleanly."""
    a, b, out = folders
    write_file(a / "f.txt", "x\n")
    write_file(b / "f.txt", "y\n")
    cfg_dir = a.parent / "cfg_is_dir"
    cfg_dir.mkdir()
    rc = run_cli(str(a), str(b), "-O", str(out), "-e", str(cfg_dir)).exit_code
    assert rc == 2
    assert "equivalence config" in capsys.readouterr().err


def test_summary_parent_is_existing_file_returns_exit_2(folders, write_file, capsys):
    """If a path component of --summary points at an existing file,
    mkdir(parents=True) would raise NotADirectoryError; we catch it."""
    a, b, out = folders
    write_file(a / "f.txt", "x\n")
    write_file(b / "f.txt", "y\n")
    blocker = a.parent / "blocker"
    blocker.write_text("I am a file, not a dir", encoding="utf-8")
    summary = blocker / "summary.csv"
    rc = run_cli(
        str(a), str(b), "-O", str(out), "-s", str(summary),
    ).exit_code
    assert rc == 2
    assert "error writing output" in capsys.readouterr().err


def test_diff_path_outside_diffs_dir_refused(tmp_path):
    """Defense in depth: even if FileDiff.rel were crafted, write_diff_file
    must refuse to write outside diffs_dir."""
    diffs_dir = tmp_path / "diffs"
    diffs_dir.mkdir()
    fd = main.FileDiff(
        rel="../escape",
        status=main.Status.MODIFIED,
        diff_text="--- a\n+++ b\n@@ @@\n+escape\n",
    )
    with pytest.raises(ValueError, match="outside"):
        main.write_diff_file(fd, diffs_dir)


def test_link_relative_unresolvable_target_does_not_crash(monkeypatch):
    """When os.path.relpath raises (cross-drive) AND target.resolve() also
    raises, we should still return *something* without an uncaught error."""
    import os
    def fake_relpath(*_):
        raise ValueError("cross-drive")
    monkeypatch.setattr(os.path, "relpath", fake_relpath)

    class _BadResolve(type(Path())):
        def resolve(self, *_, **__):
            raise OSError("drive does not exist")
    bad = _BadResolve("Z:/missing.txt")
    # must not raise
    result = main.link_relative(bad, Path("/anchor"))
    assert isinstance(result, str) and result


def test_empty_string_path_override_rejected(capsys):
    """argparse must reject ``--summary ""`` with a clear error message,
    not silently accept it and crash later with [Errno 2]."""
    with pytest.raises(SystemExit):
        main.parse_args(["a", "b", "-s", ""])
    err = capsys.readouterr().err
    assert "path must be non-empty" in err


def test_whitespace_only_variant_rejected(tmp_path):
    """A whitespace-only variant would produce a regex that fires between
    every pair of non-word chars."""
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"equivalences": [["canonical", "  "]]}))
    with pytest.raises(ValueError, match="whitespace"):
        main.load_equivalences(cfg)


def test_only_in_b_excluded_count_in_runresult(folders, write_file):
    """When --include-unmatched is off, files only in B should be counted
    in RunResult so main() can tell the user."""
    a, b, out = folders
    write_file(a / "shared.txt", "x\n")
    write_file(b / "shared.txt", "x\n")
    write_file(b / "extra1.txt", "y\n")
    write_file(b / "extra2.txt", "z\n")
    result = run_cli(str(a), str(b), "-O", str(out))
    assert result.exit_code == 0
    assert result.only_in_b_excluded == 2


def test_only_in_b_excluded_zero_when_include_unmatched(folders, write_file):
    a, b, out = folders
    write_file(b / "extra.txt", "y\n")
    result = run_cli(str(a), str(b), "-O", str(out), "--include-unmatched")
    assert result.only_in_b_excluded == 0


def test_print_summary_surfaces_only_in_b_excluded(capsys):
    """main()'s print_summary should warn the user via stderr."""
    result = main.RunResult(
        exit_code=0, counts={"identical": 1}, only_in_b_excluded=3,
    )
    main.print_summary(result)
    err = capsys.readouterr().err
    assert "3 file(s) exist only in folder_b" in err
    assert "--include-unmatched" in err


def test_print_summary_surfaces_skipped_symlinks(capsys):
    result = main.RunResult(
        exit_code=0,
        counts={"identical": 1},
        skipped_symlinks=[Path("/tmp/link")],
    )
    main.print_summary(result)
    err = capsys.readouterr().err
    assert "skipped symlink/junction" in err
    assert "/tmp/link" in err


def test_unicode_casefold_mismatch_does_not_keyerror(tmp_path):
    """build_canonicalizer must safely fall back when re.IGNORECASE and
    str.casefold disagree on an exotic Unicode pair (e.g. German ß)."""
    # build_canonicalizer is called with already-validated groups
    f = main.build_canonicalizer(
        [["canonical", "ß"]], case_insensitive=True,
    )
    # ß matches itself via the regex; ci_lookup is keyed by casefold("ß")=="ss".
    # The matched group "ß" casefolds to "ss" → found → returns canonical.
    assert f("hello ß world") == "hello canonical world"
    # Plain ASCII still works
    assert f("nothing") == "nothing"
