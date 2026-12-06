from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from pipeline.common import ensure_dir


SNAPSHOT_RE = re.compile(r"20\d{10}")
EXPECTED_COLUMNS = [
    "Symbol",
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "rs_20d",
    "dist_52w_high",
    "vol_ratio_20d",
    "last_close",
    "score",
]

RankChange = tuple[str, int, int, int]


@dataclass(frozen=True)
class RankingRow:
    snapshot_id: str
    theme: str
    symbol: str
    rank: int
    score: Optional[float]


@dataclass
class LoadResult:
    rows_by_theme: dict[str, list[RankingRow]]
    snapshots_by_theme: dict[str, list[str]]
    all_snapshots: list[str]
    missing_files: dict[str, list[str]]
    empty_files: list[str]
    invalid_score: dict[str, int]
    invalid_headers: list[str]


def _parse_csv_ints(value: str) -> list[int]:
    out: list[int] = []
    seen = set()
    for raw in value.replace(" ", ",").split(","):
        item = raw.strip()
        if not item:
            continue
        try:
            parsed = int(item)
        except ValueError as e:
            raise SystemExit(f"invalid --windows value: {item}") from e
        if parsed <= 0:
            raise SystemExit(f"--windows must contain positive integers: {item}")
        if parsed not in seen:
            out.append(parsed)
            seen.add(parsed)
    if not out:
        raise SystemExit("--windows must not be empty")
    return out


def _snapshot_dirs(out_root: Path) -> list[Path]:
    if not out_root.exists():
        raise SystemExit(f"out directory not found: {out_root}")
    return sorted(
        p
        for p in out_root.iterdir()
        if p.is_dir() and SNAPSHOT_RE.fullmatch(p.name)
    )


def _discover_themes(snapshot_dirs: Sequence[Path]) -> list[str]:
    themes = set()
    for snap_dir in snapshot_dirs:
        for path in snap_dir.glob("ranking_*.csv"):
            theme = path.stem.replace("ranking_", "", 1)
            if theme:
                themes.add(theme)
    return sorted(themes)


def _safe_float(value: object) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _load_rankings(out_root: Path) -> LoadResult:
    snap_dirs = _snapshot_dirs(out_root)
    if not snap_dirs:
        raise SystemExit(f"no snapshot directories found under: {out_root}")

    themes = _discover_themes(snap_dirs)
    if not themes:
        raise SystemExit(f"no ranking_*.csv files found under snapshot directories: {out_root}")

    rows_by_theme: dict[str, list[RankingRow]] = defaultdict(list)
    snapshots_by_theme: dict[str, list[str]] = defaultdict(list)
    missing_files: dict[str, list[str]] = defaultdict(list)
    empty_files: list[str] = []
    invalid_score: dict[str, int] = defaultdict(int)
    invalid_headers: list[str] = []

    for snap_dir in snap_dirs:
        for theme in themes:
            path = snap_dir / f"ranking_{theme}.csv"
            if not path.exists():
                missing_files[theme].append(snap_dir.name)
                continue

            with path.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                header = reader.fieldnames or []
                if header != EXPECTED_COLUMNS:
                    invalid_headers.append(f"{snap_dir.name}/ranking_{theme}.csv")
                row_count = 0
                for rank, row in enumerate(reader, start=1):
                    symbol = str(row.get("Symbol", "")).strip().upper()
                    if not symbol:
                        continue
                    raw_score = row.get("score")
                    score = _safe_float(raw_score)
                    if score is None and str(raw_score or "").strip():
                        invalid_score[theme] += 1
                    rows_by_theme[theme].append(
                        RankingRow(
                            snapshot_id=snap_dir.name,
                            theme=theme,
                            symbol=symbol,
                            rank=rank,
                            score=score,
                        )
                    )
                    row_count += 1
                if row_count == 0:
                    empty_files.append(f"{snap_dir.name}/ranking_{theme}.csv")
                else:
                    snapshots_by_theme[theme].append(snap_dir.name)

    return LoadResult(
        rows_by_theme={k: v for k, v in sorted(rows_by_theme.items())},
        snapshots_by_theme={k: v for k, v in sorted(snapshots_by_theme.items())},
        all_snapshots=[p.name for p in snap_dirs],
        missing_files={k: v for k, v in sorted(missing_files.items())},
        empty_files=empty_files,
        invalid_score={k: v for k, v in sorted(invalid_score.items())},
        invalid_headers=invalid_headers,
    )


def _rows_for_snapshot(rows: Sequence[RankingRow], snapshot_id: str) -> list[RankingRow]:
    return sorted(
        [row for row in rows if row.snapshot_id == snapshot_id],
        key=lambda row: (row.rank, row.symbol),
    )


def _top_rows_for_snapshot(
    rows: Sequence[RankingRow],
    snapshot_id: str,
    top_n: int,
) -> list[RankingRow]:
    return [row for row in _rows_for_snapshot(rows, snapshot_id) if row.rank <= top_n]


def _format_score(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    return f"{value:.1f}"


def _format_symbol_counts(items: list[tuple[str, int]], denominator: int) -> str:
    if not items:
        return "none"
    return ", ".join(f"{symbol}:{count}/{denominator}" for symbol, count in items)


def _top_persistence(
    rows: Sequence[RankingRow],
    snapshots: Sequence[str],
    top_n: int,
    window: Optional[int],
) -> tuple[int, list[tuple[str, int]]]:
    target_snapshots = list(snapshots[-window:]) if window else list(snapshots)
    target_set = set(target_snapshots)
    counts = Counter(
        row.symbol
        for row in rows
        if row.snapshot_id in target_set and row.rank <= top_n
    )
    sorted_counts = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return len(target_snapshots), sorted_counts[:top_n]


def _rank_changes(
    rows: Sequence[RankingRow],
    latest_snapshot: str,
    compare_snapshot: str,
    top_n: int,
) -> tuple[list[RankChange], list[RankChange], list[str], list[str]]:
    latest_rows = _rows_for_snapshot(rows, latest_snapshot)
    compare_rows = _rows_for_snapshot(rows, compare_snapshot)
    latest_by_symbol = {row.symbol: row for row in latest_rows}
    compare_by_symbol = {row.symbol: row for row in compare_rows}

    common = []
    for symbol, latest_row in latest_by_symbol.items():
        compare_row = compare_by_symbol.get(symbol)
        if not compare_row:
            continue
        delta = compare_row.rank - latest_row.rank
        common.append((symbol, delta, compare_row.rank, latest_row.rank))

    rank_up = sorted(
        [item for item in common if item[1] > 0],
        key=lambda item: (-item[1], item[0]),
    )[:top_n]
    rank_down = sorted(
        [item for item in common if item[1] < 0],
        key=lambda item: (item[1], item[0]),
    )[:top_n]

    latest_top = {row.symbol for row in latest_rows if row.rank <= top_n}
    compare_top = {row.symbol for row in compare_rows if row.rank <= top_n}
    new_top = sorted(latest_top - compare_top)
    exit_top = sorted(compare_top - latest_top)
    return rank_up, rank_down, new_top, exit_top


def _append_warning_section(lines: list[str], result: LoadResult, windows: Sequence[int]) -> None:
    warnings: list[str] = []

    for theme, snapshots in result.missing_files.items():
        if not snapshots:
            continue
        warnings.append(
            f"- missing ranking file: {theme} count={len(snapshots)} "
            f"first={snapshots[0]} last={snapshots[-1]}"
        )

    if result.empty_files:
        first = result.empty_files[0]
        last = result.empty_files[-1]
        warnings.append(f"- empty CSV: count={len(result.empty_files)} first={first} last={last}")

    for theme, count in result.invalid_score.items():
        if count > 0:
            warnings.append(f"- invalid score: {theme} count={count}")

    if result.invalid_headers:
        first = result.invalid_headers[0]
        last = result.invalid_headers[-1]
        warnings.append(
            f"- unexpected header: count={len(result.invalid_headers)} "
            f"first={first} last={last}"
        )

    for theme, snapshots in result.snapshots_by_theme.items():
        for window in windows:
            if len(snapshots) < window:
                warnings.append(
                    f"- window shortfall: {theme} requested={window} used={len(snapshots)}"
                )

    lines.append("## Notes")
    if warnings:
        lines.extend(warnings)
    else:
        lines.append("- none")
    lines.append("")


def _build_report(result: LoadResult, top_n: int, windows: Sequence[int], compare_lag: int) -> str:
    latest_snapshot = max(result.all_snapshots)
    first_snapshot = min(result.all_snapshots)
    theme_names = sorted(result.rows_by_theme.keys())

    lines: list[str] = [
        "# Ranking Timeseries Report",
        f"- Source snapshots: {first_snapshot} to {latest_snapshot}",
        f"- Snapshot count: {len(result.all_snapshots)}",
        f"- Themes: {', '.join(theme_names)}",
        f"- Top N: {top_n}",
        f"- Compare lag: {compare_lag}",
        "",
    ]

    lines.append("## Latest Top")
    for theme in theme_names:
        snapshots = result.snapshots_by_theme.get(theme, [])
        if not snapshots:
            lines.append(f"### {theme}")
            lines.append("")
            lines.append("No ranking rows.")
            lines.append("")
            continue
        theme_latest = snapshots[-1]
        latest_rows = _top_rows_for_snapshot(result.rows_by_theme[theme], theme_latest, top_n)
        lines.append(f"### {theme}")
        lines.append("")
        lines.append(f"- latest_snapshot: {theme_latest}")
        lines.append("")
        lines.append("| rank | symbol | score |")
        lines.append("|---:|---|---:|")
        for row in latest_rows:
            lines.append(f"| {row.rank} | {row.symbol} | {_format_score(row.score)} |")
        if not latest_rows:
            lines.append("| N/A | N/A | N/A |")
        lines.append("")

    lines.append("## Top Persistence")
    for theme in theme_names:
        rows = result.rows_by_theme[theme]
        snapshots = result.snapshots_by_theme.get(theme, [])
        lines.append(f"### {theme}")
        lines.append("")
        lines.append("| window | used_snapshots | top_persistent_symbols |")
        lines.append("|---|---:|---|")
        for window in windows:
            used, items = _top_persistence(rows, snapshots, top_n, window)
            lines.append(f"| last_{window} | {used} | {_format_symbol_counts(items, used)} |")
        used, items = _top_persistence(rows, snapshots, top_n, None)
        lines.append(f"| full | {used} | {_format_symbol_counts(items, used)} |")
        lines.append("")

    lines.append("## Recent Change")
    for theme in theme_names:
        rows = result.rows_by_theme[theme]
        snapshots = result.snapshots_by_theme.get(theme, [])
        lines.append(f"### {theme}")
        lines.append("")
        if len(snapshots) <= compare_lag:
            lines.append(
                f"- compare unavailable: snapshots={len(snapshots)} "
                f"compare_lag={compare_lag}"
            )
            lines.append("")
            continue
        latest_snapshot_for_theme = snapshots[-1]
        compare_snapshot = snapshots[-1 - compare_lag]
        rank_up, rank_down, new_top, exit_top = _rank_changes(
            rows,
            latest_snapshot_for_theme,
            compare_snapshot,
            top_n,
        )
        lines.append(f"- compare: {compare_snapshot} -> {latest_snapshot_for_theme}")
        lines.append(f"- rank_up: {_format_rank_changes(rank_up)}")
        lines.append(f"- rank_down: {_format_rank_changes(rank_down)}")
        lines.append(f"- top{top_n}_new: {', '.join(new_top) if new_top else 'none'}")
        lines.append(f"- top{top_n}_exit: {', '.join(exit_top) if exit_top else 'none'}")
        lines.append("")

    _append_warning_section(lines, result, windows)
    return "\n".join(lines).rstrip() + "\n"


def _format_rank_changes(items: Sequence[RankChange]) -> str:
    if not items:
        return "none"
    return ", ".join(
        f"{symbol}:{old_rank}->{new_rank}({delta:+d})"
        for symbol, delta, old_rank, new_rank in items
    )


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _write_report(out_root: Path, snapshot_id: str, report: str) -> tuple[Path, Path]:
    out_dir = ensure_dir(out_root / "step10_ranking")
    report_path = out_dir / f"ranking_timeseries_{snapshot_id}.md"
    latest_path = out_dir / "ranking_timeseries_latest.md"

    if report_path.exists():
        existing = report_path.read_text(encoding="utf-8")
        if existing != report:
            run_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
            suffix = _content_hash(report)
            report_path = out_dir / f"ranking_timeseries_{snapshot_id}_{run_id}_{suffix}.md"
            counter = 2
            while report_path.exists():
                report_path = out_dir / (
                    f"ranking_timeseries_{snapshot_id}_{run_id}_{suffix}_{counter}.md"
                )
                counter += 1
        else:
            latest_path.write_text(report, encoding="utf-8")
            return report_path, latest_path

    report_path.write_text(report, encoding="utf-8")
    latest_path.write_text(report, encoding="utf-8")
    return report_path, latest_path


def _relative_display(path: Path) -> str:
    if not path.is_absolute():
        return str(path)
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return path.name


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Step10: ranking timeseries markdown report")
    ap.add_argument("--out", default="out", help="Output root containing YYYYMMDDHHMM snapshots")
    ap.add_argument("--top-n", type=int, default=10, help="Top N rows/symbols to report")
    ap.add_argument("--windows", default="20,60", help="Comma-separated persistence windows")
    ap.add_argument(
        "--compare-lag",
        type=int,
        default=5,
        help="Snapshot lag for recent change comparison",
    )
    args = ap.parse_args(argv)

    if args.top_n <= 0:
        raise SystemExit("--top-n must be positive")
    if args.compare_lag <= 0:
        raise SystemExit("--compare-lag must be positive")

    out_root = Path(args.out)
    windows = _parse_csv_ints(args.windows)
    result = _load_rankings(out_root)
    snapshot_id = max(result.all_snapshots)
    report = _build_report(result, args.top_n, windows, args.compare_lag)
    report_path, latest_path = _write_report(out_root, snapshot_id, report)

    print(
        "[OK] ranking_timeseries "
        f"report={_relative_display(report_path)} "
        f"latest={_relative_display(latest_path)}"
    )


if __name__ == "__main__":
    main()
