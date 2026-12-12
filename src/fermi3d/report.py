"""Markdown comparison report: what each reconstruction arm produced, and why it differs.

The report exists so the two arms can be judged side by side without opening every file, and so
a skipped arm says *why* it was skipped rather than silently vanishing.

Example:
    >>> write_report(results, Path("out/report.md"))
    PosixPath('out/report.md')
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .pipeline import PhotoResult

#: Short explanation of each arm's character, printed once near the top of the report.
ARM_DESCRIPTIONS = {
    "unproject": (
        "Depth Pro 2 metric depth unprojected into a point cloud + Poisson mesh. "
        "**Metric scale**; only camera-visible surfaces, with holes where the subject occludes itself."
    ),
    "idol": (
        "Idol single-image Gaussian splat. **Infers the hidden sides**, but scale is unnormalised "
        "and the output is a splat, not a watertight mesh."
    ),
}


def write_report(results: Iterable[PhotoResult], path: Path) -> Path:
    """Render the comparison report and write it to ``path``."""
    rows = list(results)
    sections = ["# Photos → 3D", _summary_table(rows), _per_photo(rows), _caveats(rows)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return path


def _summary_table(results: list[PhotoResult]) -> str:
    """One row per photo, one column per reconstruction arm."""
    arms = sorted({surface.arm for result in results for surface in result.surfaces})
    header = ["photo", "depth median", "wall clock", *arms]
    lines = ["## Summary", "", "| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]

    for result in results:
        cells = [result.name, _median(result), f"{result.seconds:.1f}s"]
        cells += [_arm_cell(result, arm) for arm in arms]
        lines.append("| " + " | ".join(cells) + " |")

    failures = [r for r in results if r.error]
    if failures:
        lines += ["", f"**{len(failures)} photo(s) failed:** "
                    + ", ".join(f"`{r.name}` ({r.error})" for r in failures)]
    return "\n".join(lines)


def _median(result: PhotoResult) -> str:
    """Median depth in metres, or an em dash when depth is unavailable."""
    median = result.depth_summary.get("median_m")
    return f"{median:.2f} m" if median else "—"


def _arm_cell(result: PhotoResult, arm: str) -> str:
    """Describe one arm's output for a photo, or explain its absence."""
    for surface in result.surfaces:
        if surface.arm != arm:
            continue
        if surface.mesh_path is None and surface.point_cloud_path is None:
            return "skipped — " + (surface.notes[0] if surface.notes else "no output")
        return f"{surface.vertex_count:,} pts"
    return "failed" if result.error else "—"


def _per_photo(results: list[PhotoResult]) -> str:
    """Per-photo detail: focal source, depth range, and each arm's notes."""
    lines = ["## Per photo"]
    for result in results:
        lines += ["", f"### {result.name}", ""]
        if result.error:
            lines.append(f"Failed: `{result.error}`")
            continue

        depth = result.depth
        if depth is not None:
            line = _depth_line(depth, result.depth_summary)
            if line:
                lines.append(line)
        for surface in result.surfaces:
            target = surface.mesh_path or surface.point_cloud_path
            label = f"`{target.name}`" if target else "*(skipped)*"
            suffix = f", {surface.vertex_count:,} vertices" if surface.vertex_count else ""
            lines.append(f"- **{surface.arm}** → {label}{suffix}")
            lines += [f"  - {note}" for note in surface.notes]
    return "\n".join(lines)


def _depth_line(depth: object, summary: dict[str, float]) -> str | None:
    """Render the depth line, tolerating a summary that is missing keys.

    Reporting must not raise: a half-written report is worse than a terse one.
    """
    focal = getattr(depth, "focal_px", None)
    source = getattr(depth, "focal_source", "unknown")
    if not summary:
        return f"- depth available, focal {focal:.0f}px from {source}" if focal else None

    return (
        f"- depth {summary.get('min_m', 0.0):.2f}–{summary.get('max_m', 0.0):.2f} m "  # noqa: RUF001 — en dash is a range, not a typo
        f"(median {summary.get('median_m', 0.0):.2f} m, "
        f"{summary.get('valid_fraction', 0.0):.0%} of pixels), "
        f"focal {focal:.0f}px from {source}"
    )


def _caveats(results: list[PhotoResult]) -> str:
    """Explain what each arm can and cannot be trusted for, plus what could not run here."""
    arms = sorted({surface.arm for result in results for surface in result.surfaces})
    lines = ["## What each arm is good for", ""]
    lines += [f"- **{arm}**: {ARM_DESCRIPTIONS.get(arm, 'no description registered.')}" for arm in arms]
    lines += [
        "",
        "## Not run here",
        "",
        "- **grog3d** (facebook/grog3d) needs ≥48 GB of VRAM; this machine has a 32 GB RTX 5090. "
        "It is also scene-scale reconstruction from multiple views, and its own docs note the "
        "outdoor filters 'are not meant for indoor scenes or single images'. See "
        "`colab/grog3d.ipynb` to run it on a bigger GPU.",
    ]
    return "\n".join(lines)
