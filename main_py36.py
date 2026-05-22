"""Generate per-file diffs between two folders plus CSV + markdown reports.

Python 3.6.8-compatible port of main.py. Stdlib-only, no pip dependencies.

Behavior is identical to main.py; the differences are syntactic only:
  - no ``from __future__ import annotations``
  - ``StrEnum`` (3.11+) replaced with ``str, Enum`` mixin
  - ``@dataclass`` (3.7+) replaced with plain classes
  - PEP 585 generics (``list[X]``) replaced with ``typing.List[X]``
  - PEP 604 unions (``X | None``) replaced with ``typing.Optional[X]``
  - ``Path.is_relative_to`` (3.9+) replaced with try/except ``relative_to``
  - ``Path.glob("**/*")`` replaced with ``os.walk(followlinks=False)``
    (pathlib glob followed symlinks during ``**`` until 3.13)
"""

import argparse
import csv
import difflib
import json
import os
import re
import sys
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple


# --- types ---------------------------------------------------------------

class Status(str, Enum):
    """``str, Enum`` mixin gives StrEnum-like behavior without the 3.11+
    dependency: ``Status.IDENTICAL == "identical"`` is True and ``.value``
    returns the underlying string."""

    IDENTICAL = "identical"
    MODIFIED = "modified"
    ONLY_IN_A = "only_in_a"
    ONLY_IN_B = "only_in_b"
    BINARY = "binary"

    @property
    def heading_label(self):
        # type: () -> str
        return {
            Status.ONLY_IN_A: " — **ONLY IN FOLDER A** (missing from folder B)",
            Status.ONLY_IN_B: " — **ONLY IN FOLDER B** (missing from folder A)",
            Status.MODIFIED: " — modified",
            Status.IDENTICAL: " — identical",
            Status.BINARY: " — binary",
        }.get(self, "")


class FileDiff(object):
    """One file's diff result. Mutable — ``status`` and ``diff_path`` are
    stamped by the pipeline after construction."""

    def __init__(
        self,
        rel,                  # type: str
        status,               # type: Status
        lines_a=0,            # type: int
        lines_b=0,            # type: int
        lines_added=0,        # type: int
        lines_removed=0,      # type: int
        hunks=0,              # type: int
        diff_text="",         # type: str
        diff_path=None,       # type: Optional[Path]
    ):
        self.rel = rel
        self.status = status
        self.lines_a = lines_a
        self.lines_b = lines_b
        self.lines_added = lines_added
        self.lines_removed = lines_removed
        self.hunks = hunks
        self.diff_text = diff_text
        self.diff_path = diff_path


class ReportSpec(object):
    def __init__(self, path, title, folder_a, folder_b):
        # type: (Path, str, Path, Path) -> None
        self.path = path
        self.title = title
        self.folder_a = folder_a
        self.folder_b = folder_b


class NormalizationContext(object):
    """The optional second half of a consolidated report: the diffs as they
    would render after applying the equivalence config, plus the metadata
    needed to render the preamble."""

    def __init__(
        self,
        config_path,          # type: Path
        groups,               # type: List[List[str]]
        case_insensitive,     # type: bool
        diffs_by_rel,         # type: Dict[str, FileDiff]
    ):
        self.config_path = config_path
        self.groups = groups
        self.case_insensitive = case_insensitive
        self.diffs_by_rel = diffs_by_rel


class RunResult(object):
    """What run() returns instead of printing — keeps the function library-
    friendly. main() does the printing for the CLI experience."""

    def __init__(
        self,
        exit_code,                # type: int
        counts=None,              # type: Optional[Dict[str, int]]
        written=None,             # type: Optional[List[Path]]
        written_dirs=None,        # type: Optional[List[Path]]
        skipped_symlinks=None,    # type: Optional[List[Path]]
        only_in_b_excluded=0,     # type: int
    ):
        self.exit_code = exit_code
        self.counts = counts if counts is not None else {}
        self.written = written if written is not None else []
        self.written_dirs = written_dirs if written_dirs is not None else []
        self.skipped_symlinks = (
            skipped_symlinks if skipped_symlinks is not None else []
        )
        self.only_in_b_excluded = only_in_b_excluded


# --- IO helpers ----------------------------------------------------------

_LINE_SPLIT = re.compile(r"(\r\n|\r|\n)")


def split_lines(text):
    # type: (str) -> List[str]
    """Like ``str.splitlines(keepends=True)`` but only splits on the three
    standard newline forms (LF, CR, CRLF). ``str.splitlines`` also splits on
    vertical tab, form feed, U+2028, etc., which is wrong for text files
    that legitimately contain those bytes (LaTeX page breaks, etc.)."""
    if not text:
        return []
    parts = _LINE_SPLIT.split(text)
    lines = []  # type: List[str]
    i = 0
    while i < len(parts):
        line = parts[i]
        sep = parts[i + 1] if i + 1 < len(parts) else ""
        if line or sep:
            lines.append(line + sep)
        i += 2
    return lines


def read_lines(path):
    # type: (Path) -> Optional[List[str]]
    """Return the file's lines (with terminators), or None if it's not UTF-8.

    Strips a leading UTF-8 BOM so BOM-prefixed files don't false-positive as
    "different" from their non-BOM counterparts.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None
    if text.startswith("﻿"):
        text = text[1:]
    return split_lines(text)


def _is_reparse_point(p):
    # type: (Path) -> bool
    """True for symlinks (and NTFS junctions on Python >= 3.12). On 3.6
    ``os.path.isjunction`` doesn't exist, so junctions slip through
    ``is_symlink``. Document the limitation if running on Windows + junctions."""
    if p.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None:
        try:
            return bool(isjunction(str(p)))
        except OSError:
            return False
    return False


def collect_files(folder, recursive):
    # type: (Path, bool) -> Tuple[Dict[str, Path], List[Path]]
    """Walk ``folder`` and return ``(files, skipped)``.

    ``files`` maps ``relative-posix-path -> Path`` for every regular file.
    ``skipped`` lists every symlink/junction we refused to follow — callers
    decide how (or whether) to surface that to the user, so this function
    stays library-friendly (no stdout/stderr writes).

    Uses ``os.walk(followlinks=False)`` rather than ``Path.glob`` because
    pathlib's glob followed symlinks during ``**`` recursion until 3.13
    (potential infinite loop on a self-referential symlink); ``os.walk``
    defaults to safe behavior across all supported versions.
    """
    out = {}             # type: Dict[str, Path]
    skipped = []         # type: List[Path]

    if recursive:
        for root, dirs, files in os.walk(str(folder)):
            root_path = Path(root)
            # explicitly skip symlinked subdirs so they show up in `skipped`
            # (os.walk with followlinks=False doesn't descend, but it still
            # yields them in `dirs`).
            for d in list(dirs):
                dp = root_path / d
                if _is_reparse_point(dp):
                    skipped.append(dp)
                    dirs.remove(d)
            for f in files:
                p = root_path / f
                if _is_reparse_point(p):
                    skipped.append(p)
                    continue
                rel = p.relative_to(folder).as_posix()
                if Path(rel).is_absolute() or ".." in Path(rel).parts:
                    # defense-in-depth: shouldn't happen, but if `rel`
                    # somehow escapes `folder` we'd write outside diffs_dir.
                    skipped.append(p)
                    continue
                out[rel] = p
    else:
        for p in folder.iterdir():
            if _is_reparse_point(p):
                skipped.append(p)
                continue
            if p.is_file():
                rel = p.relative_to(folder).as_posix()
                if Path(rel).is_absolute() or ".." in Path(rel).parts:
                    skipped.append(p)
                    continue
                out[rel] = p
    return out, skipped


def link_relative(target, anchor_dir):
    # type: (Path, Path) -> str
    """Posix-style relative path from ``anchor_dir`` to ``target``.

    Falls back to the absolute posix path if the two paths can't be expressed
    as relative — most commonly on Windows when they're on different drives
    (``os.path.relpath`` raises ``ValueError`` for that case). If even that
    fails (e.g. the target's drive doesn't exist), returns the un-resolved
    string form so callers still get *something* renderable.
    """
    try:
        return Path(os.path.relpath(str(target), str(anchor_dir))).as_posix()
    except ValueError:
        pass
    try:
        return target.resolve().as_posix()
    except OSError:
        return Path(target).as_posix()


def _path_is_relative_to(child, parent):
    # type: (Path, Path) -> bool
    """Polyfill for ``Path.is_relative_to`` (3.9+) using the always-available
    ``relative_to``."""
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


# --- markdown helpers ----------------------------------------------------

_BACKTICK_RUN = re.compile(r"`+")


def md_inline_code(text):
    # type: (str) -> str
    """Wrap ``text`` in a backtick code span using a fence long enough to
    contain any backtick runs inside the text. Per CommonMark, pad with a
    single space when the content itself begins or ends with a backtick."""
    longest = max(
        (len(m.group(0)) for m in _BACKTICK_RUN.finditer(text)), default=0
    )
    fence = "`" * (longest + 1)
    pad = " " if (text.startswith("`") or text.endswith("`")) else ""
    return "{0}{1}{2}{1}{0}".format(fence, pad, text)


def md_table_cell(text):
    # type: (str) -> str
    """Render ``text`` as a safe markdown table cell wrapped in code-span
    backticks. The leading ``\\|`` escape is required even inside code spans
    for GFM tables: the table parser splits on bare ``|`` regardless."""
    escaped = text.replace("|", "\\|")
    return md_inline_code(escaped)


def code_fence_for(text):
    # type: (str) -> str
    """Return a code-fence string ('```' or longer) guaranteed not to be
    closed by any backtick run inside ``text``."""
    longest = max(
        (len(m.group(0)) for m in _BACKTICK_RUN.finditer(text)), default=0
    )
    return "`" * max(3, longest + 1)


# --- diffing -------------------------------------------------------------

_NO_NEWLINE_MARKER_PREFIX = "\\ No newline at end of file"


def _walk_diff_body(diff_lines):
    # type: (List[str]) -> Iterator[str]
    """Yield body lines of a unified diff, skipping the two ``---``/``+++``
    file headers positionally. Headers are *always* the first two lines that
    difflib emits; identifying them by content prefix is wrong because a
    legitimate added content line ``+foo`` whose source text was ``++foo``
    becomes ``+++foo`` in the diff and looks like a header."""
    for i, line in enumerate(diff_lines):
        if i < 2:
            continue  # --- a/... and +++ b/... headers
        yield line


def compute_diff(rel, a_lines, b_lines):
    # type: (str, List[str], List[str]) -> FileDiff
    """Build a FileDiff from already-loaded line lists. Pure — no IO."""
    diff_lines = list(
        difflib.unified_diff(
            a_lines, b_lines,
            fromfile="a/{}".format(rel), tofile="b/{}".format(rel),
        )
    )

    added = removed = hunks = 0
    for line in _walk_diff_body(diff_lines):
        # The "\ No newline at end of file" marker is special and always
        # starts with a backslash; real content lines have a +/-/space prefix
        # first so they can't collide with this.
        if line.startswith(_NO_NEWLINE_MARKER_PREFIX):
            continue
        if line.startswith("@@ "):
            hunks += 1
            continue
        if not line:
            continue
        first = line[0]
        if first == "+":
            added += 1
        elif first == "-":
            removed += 1

    status = Status.IDENTICAL if not diff_lines else Status.MODIFIED

    return FileDiff(
        rel=rel,
        status=status,
        lines_a=len(a_lines),
        lines_b=len(b_lines),
        lines_added=added,
        lines_removed=removed,
        hunks=hunks,
        diff_text="".join(diff_lines),
    )


def changes_only_text(diff_text):
    # type: (str) -> str
    """Return only the +/- body lines of ``diff_text`` (no headers, hunks,
    context, or no-newline markers). Computed on demand at render time."""
    if not diff_text:
        return ""
    diff_lines = split_lines(diff_text)
    kept = []  # type: List[str]
    for line in _walk_diff_body(diff_lines):
        if line.startswith(_NO_NEWLINE_MARKER_PREFIX):
            continue
        if line.startswith("@@ "):
            continue
        if not line:
            continue
        first = line[0]
        if first == "+" or first == "-":
            kept.append(line)
    return "".join(kept)


def write_diff_file(fd, diffs_dir):
    # type: (FileDiff, Path) -> Optional[Path]
    """Persist ``fd.diff_text`` under ``diffs_dir``. Returns the written
    path, or None when there was no diff content to write.

    Defensively asserts that the resolved output path stays inside
    ``diffs_dir`` — guards against a malformed ``rel`` ever writing outside
    the user's chosen output directory.
    """
    if not fd.diff_text:
        return None
    out_path = diffs_dir / "{}.diff".format(fd.rel)
    resolved = out_path.resolve()
    diffs_root = diffs_dir.resolve()
    if not _path_is_relative_to(resolved, diffs_root):
        raise ValueError(
            "refusing to write {} outside of {}".format(out_path, diffs_dir)
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(fd.diff_text)
    return out_path


# --- equivalence config --------------------------------------------------

def load_equivalences(path):
    # type: (Path) -> Tuple[List[List[str]], bool]
    """Load the equivalence config. Returns (groups, case_insensitive)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(
            "{}: invalid JSON ({} at line {})".format(path, e.msg, e.lineno)
        )

    if not isinstance(data, dict):
        raise ValueError("{}: top level must be a JSON object".format(path))

    raw_groups = data.get("equivalences", [])
    if not isinstance(raw_groups, list):
        raise ValueError(
            "{}: 'equivalences' must be a list of lists".format(path)
        )

    case_insensitive = bool(data.get("case_insensitive", False))

    cleaned = []          # type: List[List[str]]
    seen_variants = {}    # type: Dict[str, int]
    for idx, g in enumerate(raw_groups):
        if not isinstance(g, list) or not all(isinstance(x, str) for x in g):
            raise ValueError(
                "{}: equivalence group {} must be a list of strings".format(
                    path, idx
                )
            )
        if any(s == "" for s in g):
            raise ValueError(
                "{}: equivalence group {} contains an empty string".format(
                    path, idx
                )
            )
        if any(s.strip() == "" for s in g):
            # A whitespace-only variant produces a regex that fires between
            # every pair of non-word chars, rewriting double-spaces and
            # silently destroying real diffs.
            raise ValueError(
                "{}: equivalence group {} contains a whitespace-only "
                "variant".format(path, idx)
            )
        if len(g) < 2:
            continue
        local_keys = set()  # type: set
        for variant in g:
            # In case-insensitive mode, collisions are measured on the
            # case-folded key so ["Red", "RED"] within one group, or "Red" in
            # one group and "red" in another, are both flagged.
            key = variant.casefold() if case_insensitive else variant
            if key in local_keys:
                raise ValueError(
                    "{}: '{}' appears more than once in equivalence "
                    "group {}".format(path, variant, idx)
                )
            local_keys.add(key)
            prev = seen_variants.get(key)
            if prev is not None and prev != idx:
                raise ValueError(
                    "{}: '{}' appears in both equivalence group {} and "
                    "group {}".format(path, variant, prev, idx)
                )
            seen_variants[key] = idx
        cleaned.append(g)

    return cleaned, case_insensitive


def build_canonicalizer(groups, case_insensitive=False):
    # type: (List[List[str]], bool) -> Callable[[str], str]
    """Return a function that rewrites every variant to its group's canonical
    (first) member. Uses lookarounds so variants starting/ending with
    non-word chars (``@channel``, ``#tag``) still match."""
    lookup = {}  # type: Dict[str, str]
    for group in groups:
        canonical = group[0]
        members = group if case_insensitive else group[1:]
        for member in members:
            lookup[member] = canonical
    if not lookup:
        return lambda s: s

    variants = sorted(lookup.keys(), key=len, reverse=True)
    pattern_src = (
        r"(?<!\w)(?:" + "|".join(re.escape(v) for v in variants) + r")(?!\w)"
    )
    flags = re.IGNORECASE if case_insensitive else 0
    pattern = re.compile(pattern_src, flags)

    if case_insensitive:
        ci_lookup = {k.casefold(): v for k, v in lookup.items()}

        def _ci_sub(m):
            matched = m.group(0)
            # re.IGNORECASE uses simple case folding; str.casefold uses full
            # Unicode case folding. They can disagree (German ß, Turkish İ).
            # If the casefolded match doesn't appear in our lookup, fall back
            # to the exact match, then to leaving the text alone — so an
            # exotic Unicode edge case can never KeyError.
            return ci_lookup.get(
                matched.casefold(), lookup.get(matched, matched)
            )

        return lambda s: pattern.sub(_ci_sub, s)
    return lambda s: pattern.sub(lambda m: lookup[m.group(0)], s)


# --- pipeline ------------------------------------------------------------

class DiffSet(object):
    """A loaded pair of folders: keys + cached line reads. A pure container —
    no methods that touch disk."""

    def __init__(
        self,
        folder_a,                 # type: Path
        folder_b,                 # type: Path
        keys,                     # type: List[str]
        a_lines,                  # type: Dict[str, Optional[List[str]]]
        b_lines,                  # type: Dict[str, Optional[List[str]]]
        skipped_symlinks=None,    # type: Optional[List[Path]]
        only_in_b_excluded=0,     # type: int
    ):
        self.folder_a = folder_a
        self.folder_b = folder_b
        self.keys = keys
        self.a_lines = a_lines
        self.b_lines = b_lines
        self.skipped_symlinks = (
            skipped_symlinks if skipped_symlinks is not None else []
        )
        self.only_in_b_excluded = only_in_b_excluded


def load_diff_set(folder_a, folder_b, recursive, include_unmatched):
    # type: (Path, Path, bool, bool) -> DiffSet
    a_files, a_skipped = collect_files(folder_a, recursive)
    b_files, b_skipped = collect_files(folder_b, recursive)
    if include_unmatched:
        keys = sorted(set(a_files) | set(b_files))
        excluded = 0
    else:
        keys = sorted(a_files)
        excluded = len(set(b_files) - set(a_files))
    a_lines = {rel: read_lines(p) for rel, p in a_files.items() if rel in keys}
    b_lines = {rel: read_lines(p) for rel, p in b_files.items() if rel in keys}
    return DiffSet(
        folder_a=folder_a,
        folder_b=folder_b,
        keys=keys,
        a_lines=a_lines,
        b_lines=b_lines,
        skipped_symlinks=a_skipped + b_skipped,
        only_in_b_excluded=excluded,
    )


def compute_diffs(ds, transform=None):
    # type: (DiffSet, Optional[Callable[[str], str]]) -> List[FileDiff]
    """Pure: compute one FileDiff per key in ``ds``. No IO.

    If ``transform`` is supplied it MUST preserve each line's newline
    structure — take one line in, return one line out, no embedded newlines
    added or removed. ``build_canonicalizer`` honors this; a library-supplied
    transform that violates it will produce malformed rendered diff bodies
    (counts stay right, but visual lines run together).
    """
    results = []  # type: List[FileDiff]
    for rel in ds.keys:
        a = ds.a_lines.get(rel)
        b = ds.b_lines.get(rel)
        a_present = rel in ds.a_lines
        b_present = rel in ds.b_lines

        # If either present side is binary, mark BINARY but preserve the
        # countable side's line count so the user can see it wasn't empty.
        if (a_present and a is None) or (b_present and b is None):
            results.append(FileDiff(
                rel=rel,
                status=Status.BINARY,
                lines_a=len(a) if a is not None else 0,
                lines_b=len(b) if b is not None else 0,
            ))
            continue

        a_eff = a if a is not None else []
        b_eff = b if b is not None else []
        if transform is not None:
            a_eff = [transform(line) for line in a_eff]
            b_eff = [transform(line) for line in b_eff]

        fd = compute_diff(rel, a_eff, b_eff)
        if not a_present:
            fd.status = Status.ONLY_IN_B
        elif not b_present:
            fd.status = Status.ONLY_IN_A
        results.append(fd)
    return results


def persist_diffs(diffs, diffs_dir):
    # type: (List[FileDiff], Path) -> None
    """Side effect: write each FileDiff's content as a ``.diff`` file under
    ``diffs_dir`` and stamp the resulting path back onto ``FileDiff.diff_path``."""
    diffs_dir.mkdir(parents=True, exist_ok=True)
    for d in diffs:
        d.diff_path = write_diff_file(d, diffs_dir)


# --- rendering -----------------------------------------------------------

def write_summary_csv(diffs, summary_path):
    # type: (List[FileDiff], Path) -> None
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "file", "status", "lines_a", "lines_b",
        "lines_added", "lines_removed", "hunks", "diff_path",
    ]
    with summary_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for d in diffs:
            writer.writerow({
                "file": d.rel,
                "status": d.status.value,
                "lines_a": d.lines_a,
                "lines_b": d.lines_b,
                "lines_added": d.lines_added,
                "lines_removed": d.lines_removed,
                "hunks": d.hunks,
                "diff_path": (
                    link_relative(d.diff_path, summary_path.parent)
                    if d.diff_path else ""
                ),
            })


def _counts_breakdown(diffs):
    # type: (List[FileDiff]) -> str
    counts = {}  # type: Dict[str, int]
    for d in diffs:
        counts[d.status.value] = counts.get(d.status.value, 0) + 1
    return (
        ", ".join("{} {}".format(n, s) for s, n in sorted(counts.items()))
        or "(none)"
    )


def _fenced_diff_block(text):
    # type: (str) -> List[str]
    fence = code_fence_for(text)
    out = ["{}diff\n".format(fence), text]
    if not text.endswith("\n"):
        out.append("\n")
    out.append("{}\n".format(fence))
    return out


def write_report(diffs, spec, normalization=None):
    # type: (List[FileDiff], ReportSpec, Optional[NormalizationContext]) -> None
    """Render the single consolidated markdown report.

    Per file, shows the full unified diff, with collapsible ``<details>``
    blocks for the changes-only view and (when ``normalization`` is given)
    the diff after equivalence normalization. The summary table appears once
    at the top.
    """
    anchor = spec.path.parent

    out = []  # type: List[str]
    out.append("# {}\n\n".format(spec.title))
    out.append("| Folder | Path |\n|---|---|\n")
    out.append("| A | {} |\n".format(md_table_cell(str(spec.folder_a))))
    out.append("| B | {} |\n\n".format(md_table_cell(str(spec.folder_b))))
    out.append("**{} files compared** — {}\n".format(
        len(diffs), _counts_breakdown(diffs)
    ))
    if normalization is not None:
        norm_breakdown = _counts_breakdown(
            list(normalization.diffs_by_rel.values())
        )
        out.append("\n**After equivalence normalization:** {}\n".format(
            norm_breakdown
        ))
    out.append("\n")

    # --- summary table ---
    out.append("## Summary\n\n")
    if normalization is not None:
        out.append(
            "| # | File | Status | After norm. | Lines A | Lines B | +Added "
            "| -Removed | Hunks | Diff |\n"
            "|---:|---|---|---|---:|---:|---:|---:|---:|---|\n"
        )
    else:
        out.append(
            "| # | File | Status | Lines A | Lines B | +Added | -Removed "
            "| Hunks | Diff |\n"
            "|---:|---|---|---:|---:|---:|---:|---:|---|\n"
        )
    for idx, d in enumerate(diffs, start=1):
        diff_cell = (
            "[file]({})".format(link_relative(d.diff_path, anchor))
            if d.diff_path else ""
        )
        if normalization is not None:
            norm = normalization.diffs_by_rel.get(d.rel)
            norm_cell = (
                norm.status.value
                if (norm is not None and norm.status != d.status) else ""
            )
            out.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n".format(
                    idx, md_table_cell(d.rel), d.status.value, norm_cell,
                    d.lines_a, d.lines_b, d.lines_added, d.lines_removed,
                    d.hunks, diff_cell,
                )
            )
        else:
            out.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} |\n".format(
                    idx, md_table_cell(d.rel), d.status.value,
                    d.lines_a, d.lines_b, d.lines_added, d.lines_removed,
                    d.hunks, diff_cell,
                )
            )
    out.append("\n")

    # --- equivalence preamble + per-file diff bodies ---
    if normalization is not None:
        out.append(_equivalence_section(normalization))

    if diffs:
        out.append("## Per-file diffs\n\n")
        for idx, d in enumerate(diffs, start=1):
            norm = (
                normalization.diffs_by_rel.get(d.rel)
                if normalization is not None else None
            )
            out.extend(_render_file_section(idx, d, norm))

    spec.path.parent.mkdir(parents=True, exist_ok=True)
    # newline="" disables Windows \n -> \r\n translation so fenced diff
    # blocks (which carry their own \n line endings from difflib) stay clean.
    with spec.path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("".join(out))


def _equivalence_section(ctx):
    # type: (NormalizationContext) -> str
    ci_note = " (case-insensitive)" if ctx.case_insensitive else ""
    groups_md = "\n".join(
        "  - {}".format(" = ".join(md_inline_code(x) for x in g))
        for g in ctx.groups
    )
    return (
        "## Equivalence groups\n\n"
        "_Normalized using equivalences from {}{}._\n\n"
        "{} group(s):\n\n"
        "{}\n\n".format(
            md_inline_code(ctx.config_path.as_posix()),
            ci_note,
            len(ctx.groups),
            groups_md,
        )
    )


_NO_DIFF_BODY_NOTE = {
    Status.IDENTICAL: "_Files are identical — no diff to show._",
    Status.BINARY: "_Binary file (non-UTF-8) — skipped._",
}


def _render_file_section(idx, raw, norm):
    # type: (int, FileDiff, Optional[FileDiff]) -> List[str]
    """Render the per-file block: numbered heading, full diff (or an
    "identical / binary" note when there's nothing to show), collapsible
    changes-only, and (if normalization provided) a collapsible normalized
    view."""
    out = []  # type: List[str]
    heading = "### {}. {}{}".format(
        idx, md_inline_code(raw.rel), raw.status.heading_label
    )
    if norm is not None and norm.status != raw.status:
        heading += "  _({} → {} after normalization)_".format(
            raw.status.value, norm.status.value
        )
    out.append("{}\n\n".format(heading))

    if raw.diff_text:
        out.extend(_fenced_diff_block(raw.diff_text))
        out.append("\n")

        co = changes_only_text(raw.diff_text)
        if co:
            out.append(
                "<details>\n<summary>Changes only (no context)</summary>\n\n"
            )
            out.extend(_fenced_diff_block(co))
            out.append("\n</details>\n\n")
    else:
        note = _NO_DIFF_BODY_NOTE.get(raw.status, "_No diff content._")
        out.append("{}\n\n".format(note))

    if norm is not None:
        if norm.diff_text and norm.diff_text != raw.diff_text:
            out.append(
                "<details>\n<summary>After equivalence normalization</summary>\n\n"
            )
            out.extend(_fenced_diff_block(norm.diff_text))
            out.append("\n</details>\n\n")
        elif not norm.diff_text and raw.diff_text:
            out.append(
                "<details>\n<summary>After equivalence normalization</summary>"
                "\n\n_(identical after normalization)_\n\n</details>\n\n"
            )
    return out


# --- orchestration -------------------------------------------------------

def run(args):
    # type: (argparse.Namespace) -> RunResult
    """Pipeline entry point. Returns a structured RunResult; printing is
    handled by main()/print_summary() so run() stays library-friendly."""
    for folder, label in ((args.folder_a, "first"), (args.folder_b, "second")):
        if not folder.is_dir():
            print(
                "error: {} folder '{}' is not a directory".format(label, folder),
                file=sys.stderr,
            )
            return RunResult(exit_code=2)

    try:
        ds = load_diff_set(
            args.folder_a, args.folder_b,
            recursive=not args.flat,
            include_unmatched=args.include_unmatched,
        )

        diffs = compute_diffs(ds)
        persist_diffs(diffs, args.output)
        write_summary_csv(diffs, args.summary)

        normalization = None  # type: Optional[NormalizationContext]
        if args.equivalence_config is not None:
            try:
                groups, ci = load_equivalences(args.equivalence_config)
            # OSError covers FileNotFoundError, IsADirectoryError,
            # PermissionError — any file-system reason we couldn't read the
            # config — without leaking a traceback to the user.
            except (OSError, ValueError) as e:
                print(
                    "error: equivalence config: {}".format(e),
                    file=sys.stderr,
                )
                return RunResult(exit_code=2)
            canonicalize = build_canonicalizer(groups, case_insensitive=ci)
            norm_diffs = compute_diffs(ds, transform=canonicalize)
            normalization = NormalizationContext(
                config_path=args.equivalence_config,
                groups=groups,
                case_insensitive=ci,
                diffs_by_rel={d.rel: d for d in norm_diffs},
            )

        write_report(
            diffs,
            ReportSpec(
                path=args.report,
                title="Diff report",
                folder_a=args.folder_a,
                folder_b=args.folder_b,
            ),
            normalization=normalization,
        )

        written = [args.summary, args.report]
        written_dirs = [args.output]
    except (OSError, ValueError) as e:
        # OSError covers any output-path mishap (NotADirectoryError because
        # an ancestor is a file, PermissionError, disk-full, etc.).
        # ValueError covers write_diff_file's containment-check failure —
        # an impossible-path guard that should never fire, but if it does we
        # exit clean instead of tracebacking.
        print("error writing output: {}".format(e), file=sys.stderr)
        return RunResult(exit_code=2)

    counts = {}  # type: Dict[str, int]
    for d in diffs:
        counts[d.status.value] = counts.get(d.status.value, 0) + 1

    return RunResult(
        exit_code=0,
        counts=counts,
        written=written,
        written_dirs=written_dirs,
        skipped_symlinks=ds.skipped_symlinks,
        only_in_b_excluded=ds.only_in_b_excluded,
    )


def print_summary(result):
    # type: (RunResult) -> None
    total = sum(result.counts.values())
    print("Compared {} file(s).".format(total))
    for status, n in sorted(result.counts.items()):
        print("  {}: {}".format(status, n))
    if result.only_in_b_excluded:
        n = result.only_in_b_excluded
        print(
            "Note: {} file(s) exist only in folder_b and were excluded; "
            "pass --include-unmatched to list them.".format(n),
            file=sys.stderr,
        )
    for link in result.skipped_symlinks:
        print(
            "Note: skipped symlink/junction {}".format(link.as_posix()),
            file=sys.stderr,
        )
    if result.written or result.written_dirs:
        print("Wrote:")
        for p in result.written:
            print("  {}".format(p.as_posix()))
        for d in result.written_dirs:
            print("  {}/".format(d.as_posix()))


DEFAULT_LAYOUT = {
    "output": "diffs",
    "summary": "summary.csv",
    "report": "report.md",
}


def _path_arg(s):
    # type: (str) -> Path
    """argparse type for path-valued flags. Rejects empty strings so a user
    passing ``--summary ""`` gets a clear error instead of an opaque
    ``[Errno 2]`` deeper in the pipeline."""
    if not s:
        raise argparse.ArgumentTypeError("path must be non-empty")
    return Path(s)


def parse_args(argv=None):
    # type: (Optional[List[str]]) -> argparse.Namespace
    p = argparse.ArgumentParser(
        description=(
            "Diff every file in folder_a against the same-named file in "
            "folder_b. Files only in folder_a are always included; pass "
            "--include-unmatched to also list files only in folder_b."
        ),
    )
    p.add_argument("folder_a", type=_path_arg, help="First (left) folder.")
    p.add_argument("folder_b", type=_path_arg, help="Second (right) folder.")
    p.add_argument(
        "-O", "--out-dir", type=_path_arg, default=Path("out"),
        help="Parent directory for all outputs (default: ./out). Individual "
             "path flags override this for specific files.",
    )
    p.add_argument("-o", "--output", type=_path_arg, default=None,
                   help="Override per-file .diff directory.")
    p.add_argument("-s", "--summary", type=_path_arg, default=None,
                   help="Override CSV summary path.")
    p.add_argument("-r", "--report", type=_path_arg, default=None,
                   help="Override markdown report path.")
    p.add_argument(
        "-e", "--equivalence-config", type=_path_arg, default=None,
        help='Path to a JSON config of equivalence groups, e.g. '
             '{"equivalences": [["red","crimson"]]}. Optional '
             '"case_insensitive": true at top level. When set, the report '
             "includes a normalized view for each file.",
    )
    p.add_argument(
        "--flat", action="store_true",
        help="Only consider files at the top level of each folder.",
    )
    p.add_argument(
        "--include-unmatched", action="store_true",
        help="Also include files that exist only in folder_b (off by default).",
    )
    args = p.parse_args(argv)

    for attr, leaf in DEFAULT_LAYOUT.items():
        if getattr(args, attr) is None:
            setattr(args, attr, args.out_dir / leaf)
    return args


def main():
    # type: () -> int
    try:
        args = parse_args()
        result = run(args)
        if result.exit_code == 0:
            print_summary(result)
        return result.exit_code
    except BrokenPipeError:
        # Standard tooling pattern: when stdout is closed early (e.g.
        # ``... | head``), exit cleanly without a traceback.
        try:
            sys.stdout.close()
        except OSError:
            pass
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
