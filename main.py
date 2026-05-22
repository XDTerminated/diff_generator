"""Generate per-file diffs between two folders plus CSV + markdown reports."""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

# --- types ---------------------------------------------------------------


class Status(StrEnum):
    IDENTICAL = "identical"
    MODIFIED = "modified"
    ONLY_IN_A = "only_in_a"
    ONLY_IN_B = "only_in_b"
    BINARY = "binary"

    @property
    def heading_label(self) -> str:
        return {
            Status.ONLY_IN_A: " — **ONLY IN FOLDER A** (missing from folder B)",
            Status.ONLY_IN_B: " — **ONLY IN FOLDER B** (missing from folder A)",
            Status.MODIFIED: " — modified",
            Status.IDENTICAL: " — identical",
            Status.BINARY: " — binary",
        }.get(self, "")


@dataclass
class FileDiff:
    rel: str
    status: Status
    lines_a: int = 0
    lines_b: int = 0
    lines_added: int = 0
    lines_removed: int = 0
    hunks: int = 0
    diff_text: str = ""
    diff_path: Path | None = None


@dataclass
class ReportSpec:
    path: Path
    title: str
    folder_a: Path
    folder_b: Path


@dataclass
class NormalizationContext:
    """The optional second half of a consolidated report: the diffs as they
    would render after applying the equivalence config, plus the metadata
    needed to render the preamble."""

    config_path: Path
    groups: list[list[str]]
    case_insensitive: bool
    diffs_by_rel: dict[str, "FileDiff"]


@dataclass
class RunResult:
    """What run() returns instead of printing — keeps the function library-
    friendly. main() does the printing for the CLI experience."""

    exit_code: int
    counts: dict[str, int] = field(default_factory=dict)
    written: list[Path] = field(default_factory=list)
    written_dirs: list[Path] = field(default_factory=list)
    skipped_symlinks: list[Path] = field(default_factory=list)
    only_in_b_excluded: int = 0


# --- IO helpers ----------------------------------------------------------

_LINE_SPLIT = re.compile(r"(\r\n|\r|\n)")


def split_lines(text: str) -> list[str]:
    """Like ``str.splitlines(keepends=True)`` but only splits on the three
    standard newline forms (LF, CR, CRLF). ``str.splitlines`` also splits on
    vertical tab, form feed, U+2028, etc., which is wrong for text files
    that legitimately contain those bytes (LaTeX page breaks, etc.)."""
    if not text:
        return []
    parts = _LINE_SPLIT.split(text)
    lines: list[str] = []
    i = 0
    while i < len(parts):
        line = parts[i]
        sep = parts[i + 1] if i + 1 < len(parts) else ""
        if line or sep:
            lines.append(line + sep)
        i += 2
    return lines


def read_lines(path: Path) -> list[str] | None:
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


def _is_reparse_point(p: Path) -> bool:
    """True for symlinks AND NTFS junctions / mount points. ``is_symlink``
    alone doesn't catch junctions — those are reparse points the user can
    create with ``mklink /J``."""
    if p.is_symlink():
        return True
    # os.path.isjunction was added in Python 3.12; we require 3.13.
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None:
        try:
            return bool(isjunction(p))
        except OSError:
            return False
    return False


def collect_files(folder: Path, recursive: bool) -> tuple[dict[str, Path], list[Path]]:
    """Walk ``folder`` and return ``(files, skipped)``.

    ``files`` maps ``relative-posix-path -> Path`` for every regular file.
    ``skipped`` lists every symlink/junction we refused to follow — callers
    decide how (or whether) to surface that to the user, so this function
    stays library-friendly (no stdout/stderr writes).
    """
    pattern = "**/*" if recursive else "*"
    out: dict[str, Path] = {}
    skipped: list[Path] = []
    for p in folder.glob(pattern):
        if _is_reparse_point(p):
            skipped.append(p)
            continue
        if p.is_file():
            rel = p.relative_to(folder).as_posix()
            if Path(rel).is_absolute() or ".." in Path(rel).parts:
                # defense-in-depth: glob shouldn't produce these, but if it
                # somehow did we'd be writing outside diffs_dir.
                skipped.append(p)
                continue
            out[rel] = p
    return out, skipped


def link_relative(target: Path, anchor_dir: Path) -> str:
    """Posix-style relative path from ``anchor_dir`` to ``target``.

    Falls back to the absolute posix path if the two paths can't be expressed
    as relative — most commonly on Windows when they're on different drives
    (``os.path.relpath`` raises ``ValueError`` for that case). If even that
    fails (e.g. the target's drive doesn't exist), returns the un-resolved
    string form so callers still get *something* renderable.
    """
    try:
        return Path(os.path.relpath(target, anchor_dir)).as_posix()
    except ValueError:
        pass
    try:
        return target.resolve().as_posix()
    except OSError:
        return Path(target).as_posix()


# --- markdown helpers ----------------------------------------------------

_BACKTICK_RUN = re.compile(r"`+")


def md_inline_code(text: str) -> str:
    """Wrap ``text`` in a backtick code span using a fence long enough to
    contain any backtick runs inside the text. Per CommonMark, pad with a
    single space when the content itself begins or ends with a backtick."""
    longest = max((len(m.group(0)) for m in _BACKTICK_RUN.finditer(text)), default=0)
    fence = "`" * (longest + 1)
    pad = " " if (text.startswith("`") or text.endswith("`")) else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def md_table_cell(text: str) -> str:
    """Render ``text`` as a safe markdown table cell wrapped in code-span
    backticks. The leading ``\\|`` escape is required even inside code spans
    for GFM tables: the table parser splits on bare ``|`` regardless."""
    escaped = text.replace("|", "\\|")
    return md_inline_code(escaped)


def code_fence_for(text: str) -> str:
    """Return a code-fence string ('```' or longer) guaranteed not to be
    closed by any backtick run inside ``text``."""
    longest = max((len(m.group(0)) for m in _BACKTICK_RUN.finditer(text)), default=0)
    return "`" * max(3, longest + 1)


# --- diffing -------------------------------------------------------------

_NO_NEWLINE_MARKER_PREFIX = "\\ No newline at end of file"


def _walk_diff_body(diff_lines: list[str]):
    """Yield body lines of a unified diff, skipping the two ``---``/``+++``
    file headers positionally. Headers are *always* the first two lines that
    difflib emits; identifying them by content prefix is wrong because a
    legitimate added content line ``+foo`` whose source text was ``++foo``
    becomes ``+++foo`` in the diff and looks like a header."""
    for i, line in enumerate(diff_lines):
        if i < 2:
            continue  # --- a/... and +++ b/... headers
        yield line


def compute_diff(rel: str, a_lines: list[str], b_lines: list[str]) -> FileDiff:
    """Build a FileDiff from already-loaded line lists. Pure — no IO."""
    diff_lines = list(
        difflib.unified_diff(a_lines, b_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}")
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


def changes_only_text(diff_text: str) -> str:
    """Return only the +/- body lines of ``diff_text`` (no headers, hunks,
    context, or no-newline markers). Computed on demand at render time."""
    if not diff_text:
        return ""
    diff_lines = split_lines(diff_text)
    kept: list[str] = []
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


def write_diff_file(fd: FileDiff, diffs_dir: Path) -> Path | None:
    """Persist ``fd.diff_text`` under ``diffs_dir``. Returns the written
    path, or None when there was no diff content to write.

    Defensively asserts that the resolved output path stays inside
    ``diffs_dir`` — guards against a malformed ``rel`` ever writing outside
    the user's chosen output directory.
    """
    if not fd.diff_text:
        return None
    out_path = diffs_dir / f"{fd.rel}.diff"
    resolved = out_path.resolve()
    diffs_root = diffs_dir.resolve()
    if not resolved.is_relative_to(diffs_root):
        raise ValueError(f"refusing to write {out_path} outside of {diffs_dir}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(fd.diff_text)
    return out_path


# --- equivalence config --------------------------------------------------


def load_equivalences(path: Path) -> tuple[list[list[str]], bool]:
    """Load the equivalence config. Returns (groups, case_insensitive)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: invalid JSON ({e.msg} at line {e.lineno})") from e

    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a JSON object")

    raw_groups = data.get("equivalences", [])
    if not isinstance(raw_groups, list):
        raise ValueError(f"{path}: 'equivalences' must be a list of lists")

    case_insensitive = bool(data.get("case_insensitive", False))

    cleaned: list[list[str]] = []
    seen_variants: dict[str, int] = {}
    for idx, g in enumerate(raw_groups):
        if not isinstance(g, list) or not all(isinstance(x, str) for x in g):
            raise ValueError(
                f"{path}: equivalence group {idx} must be a list of strings"
            )
        if any(s == "" for s in g):
            raise ValueError(
                f"{path}: equivalence group {idx} contains an empty string"
            )
        if any(s.strip() == "" for s in g):
            # A whitespace-only variant produces a regex that fires between
            # every pair of non-word chars, rewriting double-spaces and
            # silently destroying real diffs.
            raise ValueError(
                f"{path}: equivalence group {idx} contains a whitespace-only " "variant"
            )
        if len(g) < 2:
            continue
        local_keys: set[str] = set()
        for variant in g:
            # In case-insensitive mode, collisions are measured on the
            # case-folded key so ["Red", "RED"] within one group, or "Red" in
            # one group and "red" in another, are both flagged.
            key = variant.casefold() if case_insensitive else variant
            if key in local_keys:
                raise ValueError(
                    f"{path}: '{variant}' appears more than once in "
                    f"equivalence group {idx}"
                )
            local_keys.add(key)
            prev = seen_variants.get(key)
            if prev is not None and prev != idx:
                raise ValueError(
                    f"{path}: '{variant}' appears in both equivalence "
                    f"group {prev} and group {idx}"
                )
            seen_variants[key] = idx
        cleaned.append(g)

    return cleaned, case_insensitive


def build_canonicalizer(
    groups: list[list[str]],
    case_insensitive: bool = False,
) -> Callable[[str], str]:
    """Return a function that rewrites every variant to its group's canonical
    (first) member. Uses lookarounds so variants starting/ending with
    non-word chars (``@channel``, ``#tag``) still match."""
    lookup: dict[str, str] = {}
    for group in groups:
        canonical = group[0]
        members = group if case_insensitive else group[1:]
        for member in members:
            lookup[member] = canonical
    if not lookup:
        return lambda s: s

    variants = sorted(lookup.keys(), key=len, reverse=True)
    pattern_src = r"(?<!\w)(?:" + "|".join(re.escape(v) for v in variants) + r")(?!\w)"
    flags = re.IGNORECASE if case_insensitive else 0
    pattern = re.compile(pattern_src, flags)

    if case_insensitive:
        ci_lookup = {k.casefold(): v for k, v in lookup.items()}

        def _ci_sub(m: re.Match) -> str:
            matched = m.group(0)
            # re.IGNORECASE uses simple case folding; str.casefold uses full
            # Unicode case folding. They can disagree (German ß, Turkish İ).
            # If the casefolded match doesn't appear in our lookup, fall back
            # to the exact match, then to leaving the text alone — so an
            # exotic Unicode edge case can never KeyError.
            return ci_lookup.get(matched.casefold(), lookup.get(matched, matched))

        return lambda s: pattern.sub(_ci_sub, s)
    return lambda s: pattern.sub(lambda m: lookup[m.group(0)], s)


# --- pipeline ------------------------------------------------------------


@dataclass
class DiffSet:
    """A loaded pair of folders: keys + cached line reads. A pure container —
    no methods that touch disk."""

    folder_a: Path
    folder_b: Path
    keys: list[str]
    a_lines: dict[str, list[str] | None]  # None = binary
    b_lines: dict[str, list[str] | None]
    skipped_symlinks: list[Path] = field(default_factory=list)
    only_in_b_excluded: int = 0  # count of files only-in-B dropped because
    # --include-unmatched was off


def load_diff_set(
    folder_a: Path,
    folder_b: Path,
    recursive: bool,
    include_unmatched: bool,
) -> DiffSet:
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


def compute_diffs(
    ds: DiffSet,
    transform: Callable[[str], str] | None = None,
) -> list[FileDiff]:
    """Pure: compute one FileDiff per key in ``ds``. No IO.

    If ``transform`` is supplied it MUST preserve each line's newline
    structure — take one line in, return one line out, no embedded newlines
    added or removed. ``build_canonicalizer`` honors this; a library-supplied
    transform that violates it will produce malformed rendered diff bodies
    (counts stay right, but visual lines run together).
    """
    results: list[FileDiff] = []
    for rel in ds.keys:
        a = ds.a_lines.get(rel)
        b = ds.b_lines.get(rel)
        a_present = rel in ds.a_lines
        b_present = rel in ds.b_lines

        # If either present side is binary, mark BINARY but preserve the
        # countable side's line count so the user can see it wasn't empty.
        if (a_present and a is None) or (b_present and b is None):
            results.append(
                FileDiff(
                    rel=rel,
                    status=Status.BINARY,
                    lines_a=len(a) if a is not None else 0,
                    lines_b=len(b) if b is not None else 0,
                )
            )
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


def persist_diffs(diffs: list[FileDiff], diffs_dir: Path) -> None:
    """Side effect: write each FileDiff's content as a ``.diff`` file under
    ``diffs_dir`` and stamp the resulting path back onto ``FileDiff.diff_path``."""
    diffs_dir.mkdir(parents=True, exist_ok=True)
    for d in diffs:
        d.diff_path = write_diff_file(d, diffs_dir)


# --- rendering -----------------------------------------------------------


def write_summary_csv(diffs: list[FileDiff], summary_path: Path) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "file",
        "status",
        "lines_a",
        "lines_b",
        "lines_added",
        "lines_removed",
        "hunks",
        "diff_path",
    ]
    with summary_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for d in diffs:
            writer.writerow(
                {
                    "file": d.rel,
                    "status": d.status.value,
                    "lines_a": d.lines_a,
                    "lines_b": d.lines_b,
                    "lines_added": d.lines_added,
                    "lines_removed": d.lines_removed,
                    "hunks": d.hunks,
                    "diff_path": (
                        link_relative(d.diff_path, summary_path.parent)
                        if d.diff_path
                        else ""
                    ),
                }
            )


def _counts_breakdown(diffs: list[FileDiff]) -> str:
    counts: dict[str, int] = {}
    for d in diffs:
        counts[d.status.value] = counts.get(d.status.value, 0) + 1
    return ", ".join(f"{n} {s}" for s, n in sorted(counts.items())) or "(none)"


def _fenced_diff_block(text: str) -> list[str]:
    fence = code_fence_for(text)
    out = [f"{fence}diff\n", text]
    if not text.endswith("\n"):
        out.append("\n")
    out.append(f"{fence}\n")
    return out


def write_report(
    diffs: list[FileDiff],
    spec: ReportSpec,
    normalization: NormalizationContext | None = None,
) -> None:
    """Render the single consolidated markdown report.

    Per file, shows the full unified diff, with collapsible ``<details>``
    blocks for the changes-only view and (when ``normalization`` is given)
    the diff after equivalence normalization. The summary table appears once
    at the top.
    """
    anchor = spec.path.parent

    out: list[str] = []
    out.append(f"# {spec.title}\n\n")
    out.append("| Folder | Path |\n|---|---|\n")
    out.append(f"| A | {md_table_cell(str(spec.folder_a))} |\n")
    out.append(f"| B | {md_table_cell(str(spec.folder_b))} |\n\n")
    out.append(f"**{len(diffs)} files compared** — {_counts_breakdown(diffs)}\n")
    if normalization is not None:
        norm_breakdown = _counts_breakdown(list(normalization.diffs_by_rel.values()))
        out.append(f"\n**After equivalence normalization:** {norm_breakdown}\n")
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
            f"[file]({link_relative(d.diff_path, anchor)})" if d.diff_path else ""
        )
        if normalization is not None:
            norm = normalization.diffs_by_rel.get(d.rel)
            # only show a value when the status actually changed under norm
            norm_cell = (
                norm.status.value
                if (norm is not None and norm.status != d.status)
                else ""
            )
            out.append(
                f"| {idx} | {md_table_cell(d.rel)} | {d.status.value} "
                f"| {norm_cell} "
                f"| {d.lines_a} | {d.lines_b} "
                f"| {d.lines_added} | {d.lines_removed} "
                f"| {d.hunks} | {diff_cell} |\n"
            )
        else:
            out.append(
                f"| {idx} | {md_table_cell(d.rel)} | {d.status.value} "
                f"| {d.lines_a} | {d.lines_b} "
                f"| {d.lines_added} | {d.lines_removed} "
                f"| {d.hunks} | {diff_cell} |\n"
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
                if normalization is not None
                else None
            )
            out.extend(_render_file_section(idx, d, norm))

    spec.path.parent.mkdir(parents=True, exist_ok=True)
    # newline="" disables Windows \n -> \r\n translation so fenced diff
    # blocks (which carry their own \n line endings from difflib) stay clean.
    with spec.path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("".join(out))


def _equivalence_section(ctx: NormalizationContext) -> str:
    ci_note = " (case-insensitive)" if ctx.case_insensitive else ""
    groups_md = "\n".join(
        f"  - {' = '.join(md_inline_code(x) for x in g)}" for g in ctx.groups
    )
    return (
        "## Equivalence groups\n\n"
        f"_Normalized using equivalences from "
        f"{md_inline_code(ctx.config_path.as_posix())}{ci_note}._\n\n"
        f"{len(ctx.groups)} group(s):\n\n"
        f"{groups_md}\n\n"
    )


_NO_DIFF_BODY_NOTE = {
    Status.IDENTICAL: "_Files are identical — no diff to show._",
    Status.BINARY: "_Binary file (non-UTF-8) — skipped._",
}


def _render_file_section(idx: int, raw: FileDiff, norm: FileDiff | None) -> list[str]:
    """Render the per-file block: numbered heading, full diff (or an
    "identical / binary" note when there's nothing to show), collapsible
    changes-only, and (if normalization provided) a collapsible normalized
    view."""
    out: list[str] = []
    heading = f"### {idx}. {md_inline_code(raw.rel)}{raw.status.heading_label}"
    if norm is not None and norm.status != raw.status:
        heading += f"  _({raw.status.value} → {norm.status.value} after normalization)_"
    out.append(f"{heading}\n\n")

    if raw.diff_text:
        out.extend(_fenced_diff_block(raw.diff_text))
        out.append("\n")

        co = changes_only_text(raw.diff_text)
        if co:
            out.append("<details>\n<summary>Changes only (no context)</summary>\n\n")
            out.extend(_fenced_diff_block(co))
            out.append("\n</details>\n\n")
    else:
        note = _NO_DIFF_BODY_NOTE.get(raw.status, "_No diff content._")
        out.append(f"{note}\n\n")

    if norm is not None:
        # only show the normalized block when it differs from raw
        if norm.diff_text and norm.diff_text != raw.diff_text:
            out.append(
                "<details>\n<summary>After equivalence normalization</summary>\n\n"
            )
            out.extend(_fenced_diff_block(norm.diff_text))
            out.append("\n</details>\n\n")
        elif not norm.diff_text and raw.diff_text:
            # the file became identical after normalization
            out.append(
                "<details>\n<summary>After equivalence normalization</summary>"
                "\n\n_(identical after normalization)_\n\n</details>\n\n"
            )
    return out


# --- orchestration -------------------------------------------------------


def run(args: argparse.Namespace) -> RunResult:
    """Pipeline entry point. Returns a structured RunResult; printing is
    handled by main()/print_summary() so run() stays library-friendly."""
    for folder, label in ((args.folder_a, "first"), (args.folder_b, "second")):
        if not folder.is_dir():
            print(
                f"error: {label} folder '{folder}' is not a directory",
                file=sys.stderr,
            )
            return RunResult(exit_code=2)

    try:
        ds = load_diff_set(
            args.folder_a,
            args.folder_b,
            recursive=not args.flat,
            include_unmatched=args.include_unmatched,
        )

        diffs = compute_diffs(ds)
        persist_diffs(diffs, args.output)
        write_summary_csv(diffs, args.summary)

        normalization: NormalizationContext | None = None
        if args.equivalence_config is not None:
            try:
                groups, ci = load_equivalences(args.equivalence_config)
            # OSError covers FileNotFoundError, IsADirectoryError,
            # PermissionError — any file-system reason we couldn't read the
            # config — without leaking a traceback to the user.
            except (OSError, ValueError) as e:
                print(f"error: equivalence config: {e}", file=sys.stderr)
                return RunResult(exit_code=2)
            canonicalize = build_canonicalizer(groups, case_insensitive=ci)
            # normalized diffs live only in memory; their content is rendered
            # inline in the consolidated report, no separate .diff files.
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
        print(f"error writing output: {e}", file=sys.stderr)
        return RunResult(exit_code=2)

    counts: dict[str, int] = {}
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


def print_summary(result: RunResult) -> None:
    total = sum(result.counts.values())
    print(f"Compared {total} file(s).")
    for status, n in sorted(result.counts.items()):
        print(f"  {status}: {n}")
    if result.only_in_b_excluded:
        n = result.only_in_b_excluded
        print(
            f"Note: {n} file(s) exist only in folder_b and were excluded; "
            "pass --include-unmatched to list them.",
            file=sys.stderr,
        )
    for link in result.skipped_symlinks:
        print(
            f"Note: skipped symlink/junction {link.as_posix()}",
            file=sys.stderr,
        )
    if result.written or result.written_dirs:
        print("Wrote:")
        for p in result.written:
            print(f"  {p.as_posix()}")
        for d in result.written_dirs:
            print(f"  {d.as_posix()}/")


DEFAULT_LAYOUT = {
    "output": "diffs",
    "summary": "summary.csv",
    "report": "report.md",
}


def _path_arg(s: str) -> Path:
    """argparse type for path-valued flags. Rejects empty strings so a user
    passing ``--summary ""`` gets a clear error instead of an opaque
    ``[Errno 2]`` deeper in the pipeline."""
    if not s:
        raise argparse.ArgumentTypeError("path must be non-empty")
    return Path(s)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
        "-O",
        "--out-dir",
        type=_path_arg,
        default=Path("out"),
        help="Parent directory for all outputs (default: ./out). Individual "
        "path flags override this for specific files.",
    )
    p.add_argument(
        "-o",
        "--output",
        type=_path_arg,
        default=None,
        help="Override per-file .diff directory.",
    )
    p.add_argument(
        "-s",
        "--summary",
        type=_path_arg,
        default=None,
        help="Override CSV summary path.",
    )
    p.add_argument(
        "-r",
        "--report",
        type=_path_arg,
        default=None,
        help="Override markdown report path.",
    )
    p.add_argument(
        "-e",
        "--equivalence-config",
        type=_path_arg,
        default=None,
        help="Path to a JSON config of equivalence groups, e.g. "
        '{"equivalences": [["red","crimson"]]}. Optional '
        '"case_insensitive": true at top level. When set, the report '
        "includes a normalized view for each file.",
    )
    p.add_argument(
        "--flat",
        action="store_true",
        help="Only consider files at the top level of each folder.",
    )
    p.add_argument(
        "--include-unmatched",
        action="store_true",
        help="Also include files that exist only in folder_b (off by default).",
    )
    args = p.parse_args(argv)

    for attr, leaf in DEFAULT_LAYOUT.items():
        if getattr(args, attr) is None:
            setattr(args, attr, args.out_dir / leaf)
    return args


def main() -> int:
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
