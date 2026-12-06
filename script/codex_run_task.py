#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Sequence

DEFAULT_PYTEST = "tests/test_run_phase3_pipeline_smoke.py"
DEFAULT_COMPILE = "phase3/risk_engine.py phase3/execution_engine.py"
DEFAULT_REPORT_DIR = "task/reports"
LIVE_BROKER_PATTERNS = (
    "mode: live",
    "broker: oanda",
    "broker: ib",
    "broker: dukascopy",
)
WARNING_PATTERNS = (
    "rm -rf",
    "drop database",
    "live order",
    "real broker",
)
STOP_REQUESTED = False


@dataclass
class StepResult:
    name: str
    exit_code: int | None
    stdout: str = ""
    stderr: str = ""
    skipped: bool = False
    error: str | None = None


@dataclass
class TaskDirs:
    base: Path
    queue: Path
    running: Path
    done: Path
    failed: Path
    reports: Path


@dataclass
class TaskContext:
    task_path: Path
    original_task_path: Path
    mode: str
    claimed_at: str
    final_task_path: Path | None = None
    status: str = "failed"
    error_summary: str | None = None





def notify(title: str, message: str) -> None:
    try:
        safe_title = title.replace('"', "'")
        safe_message = message.replace('"', "'")
        subprocess.run(
            [
                "osascript",
                "-e",
                f'display notification "{safe_message}" with title "{safe_title}"',
            ],
            check=False,
        )
    except Exception:
        pass


def detect_usage_limit_message(*texts: str) -> bool:
    lowered = "\n".join(texts).lower()
    return (
        "you've hit your usage limit" in lowered
        or "purchase more credits" in lowered
        or "upgrade to pro" in lowered
        or "try again at" in lowered
    )


def now_utc_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def find_repo_root(start: Path | None = None) -> Path:
    current = (start or Path(__file__).resolve()).resolve()
    for path in (current, *current.parents):
        if (path / ".git").exists():
            return path
    return Path(__file__).resolve().parents[1]


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def ensure_task_dirs(repo_root: Path) -> TaskDirs:
    base = repo_root / "task"
    dirs = TaskDirs(
        base=base,
        queue=base / "queue",
        running=base / "running",
        done=base / "done",
        failed=base / "failed",
        reports=repo_root / DEFAULT_REPORT_DIR,
    )
    for path in (dirs.queue, dirs.running, dirs.done, dirs.failed, dirs.reports):
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def read_task_markdown(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def ensure_task_path(task: str, repo_root: Path) -> Path:
    path = Path(task)
    if not path.is_absolute():
        path = repo_root / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"task markdown not found: {path}")
    if path.suffix.lower() != ".md":
        raise ValueError(f"task must be markdown: {path}")
    return path


def find_python_bin(repo_root: Path) -> str:
    venv_python = repo_root / ".venv" / "bin" / "python"
    if venv_python.exists() and os.access(venv_python, os.X_OK):
        return str(venv_python)
    return sys.executable or "python3"


def detect_safety_issues(task_text: str, block_live_broker: bool) -> tuple[list[str], list[str]]:
    lowered = task_text.lower()
    warnings = [pattern for pattern in WARNING_PATTERNS if pattern in lowered]
    blockers: list[str] = []
    if block_live_broker:
        non_code_text = strip_fenced_code_blocks(lowered)
        blockers = [pattern for pattern in LIVE_BROKER_PATTERNS if pattern in non_code_text]
    return warnings, blockers


def strip_fenced_code_blocks(text: str) -> str:
    lines: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            lines.append(line)
    return "\n".join(lines)


def split_targets(value: str | None) -> list[str]:
    if not value:
        return []
    return [item for item in shlex.split(value) if item]


def run_subprocess(
    command: Sequence[str],
    *,
    cwd: Path,
    input_text: str | None = None,
) -> StepResult:
    try:
        completed = subprocess.run(
            list(command),
            cwd=cwd,
            input=input_text,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        return StepResult(
            name=Path(command[0]).name,
            exit_code=127,
            error=str(exc),
            stderr=str(exc),
        )
    return StepResult(
        name=Path(command[0]).name,
        exit_code=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def run_codex(task_text: str, cwd: Path, final_message_path: Path) -> StepResult:
    command = [
        "codex",
        "exec",
        "--full-auto",
        "--color",
        "never",
        "--cd",
        str(cwd),
        "--output-last-message",
        str(final_message_path),
        "-",
    ]
    return run_subprocess(command, cwd=cwd, input_text=task_text)


def run_py_compile(targets: list[str], cwd: Path, python_bin: str) -> StepResult:
    if not targets:
        return StepResult(name="py_compile", exit_code=None, skipped=True)
    result = run_subprocess([python_bin, "-m", "py_compile", *targets], cwd=cwd)
    result.name = "py_compile"
    return result


def run_pytest(targets: list[str], cwd: Path, python_bin: str) -> StepResult:
    if not targets:
        return StepResult(name="pytest", exit_code=None, skipped=True)
    result = run_subprocess([python_bin, "-m", "pytest", "-q", *targets], cwd=cwd)
    result.name = "pytest"
    return result


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_tail_lines(path: Path, max_lines: int = 40) -> str:
    if max_lines <= 0:
        return ""
    try:
        from collections import deque

        with path.open("r", encoding="utf-8", errors="replace") as handle:
            tail = deque(handle, maxlen=max_lines)
        return "".join(tail).rstrip()
    except FileNotFoundError:
        return ""
    except Exception as exc:
        return f"[tail_read_error] {exc}"


def to_report_path(path: Path | None, repo_root: Path) -> str | None:
    if path is None:
        return None
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return str(path)


def make_lifecycle(
    *,
    report_version: int,
    repo_root: Path,
    context: TaskContext,
    started_at: str | None,
) -> dict[str, object]:
    task_basename = context.task_path.stem
    return {
        "report_version": report_version,
        "task_file": to_report_path(context.task_path, repo_root),
        "original_task_file": to_report_path(context.original_task_path, repo_root),
        "final_task_path": to_report_path(context.final_task_path, repo_root),
        "mode": context.mode,
        "status": None,
        "claimed_at": context.claimed_at,
        "started_at": started_at,
        "finished_at": None,
        "duration_sec": None,
        "error_summary": None,
        "codex_returncode": None,
        "py_compile_returncode": None,
        "pytest_returncode": None,
        "dangerous_command_warning": False,
        "live_broker_blocked": False,
        "stale_recovered": False,
        "task_name": context.task_path.name,
        "task_basename": task_basename,
        "claimed_from": to_report_path(context.original_task_path.parent, repo_root),
        "finalized_to": to_report_path(context.final_task_path.parent, repo_root) if context.final_task_path else None,
        "exception_type": None,
        "pytest_ran": False,
        "py_compile_ran": False,
        "codex_ran": False,
    }


def set_lifecycle_timing(lifecycle: dict[str, object], *, started_at: str | None, finished_at: str | None) -> None:
    lifecycle["started_at"] = started_at
    lifecycle["finished_at"] = finished_at
    if started_at is None or finished_at is None:
        lifecycle["duration_sec"] = None
        return
    started_dt = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
    finished_dt = datetime.fromisoformat(finished_at.replace("Z", "+00:00"))
    lifecycle["duration_sec"] = round((finished_dt - started_dt).total_seconds(), 3)


def write_lifecycle_json(reports_dir: Path, report_basename: str, lifecycle: dict[str, object]) -> Path | None:
    output_path = reports_dir / f"{report_basename}.lifecycle.json"
    try:
        reports_dir.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(lifecycle, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return output_path
    except Exception as exc:
        fallback_path = reports_dir / f"{report_basename}.lifecycle.write_error.txt"
        try:
            fallback_path.write_text(str(exc) + "\n", encoding="utf-8")
        except Exception:
            pass
        print(f"[task] lifecycle write failed path={output_path} error={exc}", file=sys.stderr)
        return None


def build_main_log(
    *,
    task_path: Path,
    original_task_path: Path,
    mode: str,
    warnings: list[str],
    blockers: list[str],
    codex_result: StepResult,
    compile_result: StepResult,
    pytest_result: StepResult,
) -> str:
    sections = [
        f"task={task_path}",
        f"original_task={original_task_path}",
        f"mode={mode}",
        f"warnings={warnings}",
        f"blockers={blockers}",
        "[codex stdout]",
        codex_result.stdout,
        "[codex stderr]",
        codex_result.stderr,
        "[py_compile stdout]",
        compile_result.stdout,
        "[py_compile stderr]",
        compile_result.stderr,
        "[pytest stdout]",
        pytest_result.stdout,
        "[pytest stderr]",
        pytest_result.stderr,
    ]
    return "\n".join(sections).strip() + "\n"


def render_report(
    *,
    context: TaskContext,
    started_at: str,
    finished_at: str,
    dry_run: bool,
    warnings: list[str],
    blockers: list[str],
    codex_result: StepResult,
    compile_result: StepResult,
    pytest_result: StepResult,
    log_path: Path,
    codex_stdout_path: Path,
    codex_stderr_path: Path,
    compile_log_path: Path,
    pytest_log_path: Path,
    final_message_path: Path,
) -> str:
    def format_exit_code(result: StepResult) -> str:
        if result.skipped:
            return "skipped"
        return str(result.exit_code)

    def pytest_summary_line() -> str:
        summary = (pytest_result.stdout or pytest_result.stderr).strip()
        if summary:
            return summary.splitlines()[-1]
        return "skipped" if pytest_result.skipped else "no_output"

    is_success = context.status == "success" and context.error_summary is None
    lines = [
        "# Codex Runner Report",
        "",
        f"- status: {context.status}",
        f"- task_file: {context.task_path}",
        f"- original_task_file: {context.original_task_path}",
        f"- final_task_path: {context.final_task_path}",
        f"- codex_exit_code: {format_exit_code(codex_result)}",
        f"- py_compile_exit_code: {format_exit_code(compile_result)}",
        f"- pytest_exit_code: {format_exit_code(pytest_result)}",
    ]
    if is_success:
        lines.append(f"- pytest_summary: {pytest_summary_line()}")
        return "\n".join(lines) + "\n"

    if context.error_summary:
        lines.append(f"- error_summary: {context.error_summary}")
    if codex_result.error:
        lines.append(f"- codex_error: {codex_result.error}")
    if compile_result.error:
        lines.append(f"- py_compile_error: {compile_result.error}")
    if pytest_result.error:
        lines.append(f"- pytest_error: {pytest_result.error}")
    if warnings:
        lines.append(f"- warnings: {', '.join(warnings)}")
    if blockers:
        lines.append(f"- blockers: {', '.join(blockers)}")

    lines.extend(
        [
            "",
            "## logs",
            f"- runner log: {log_path}",
            f"- codex stdout: {codex_stdout_path}",
            f"- codex stderr: {codex_stderr_path}",
            f"- py_compile log: {compile_log_path}",
            f"- pytest log: {pytest_log_path}",
            f"- final message: {final_message_path}",
            "",
            "## stderr tail",
            "```",
            read_tail_lines(codex_stderr_path, 40) or "(empty)",
            "```",
            "",
            "## pytest tail",
            "```",
            read_tail_lines(pytest_log_path, 60) or "(empty)",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def claim_task(md_path: Path, running_dir: Path) -> Path | None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = running_dir / f"{timestamp}__{md_path.name}"
    try:
        md_path.rename(destination)
    except FileNotFoundError:
        return None
    return destination


def finalize_task(md_path: Path, success: bool, done_dir: Path, failed_dir: Path) -> Path:
    destination = plan_final_task_path(md_path, success=success, done_dir=done_dir, failed_dir=failed_dir)
    md_path.rename(destination)
    return destination


def list_queued_tasks(queue_dir: Path) -> list[Path]:
    tasks = [path for path in queue_dir.iterdir() if path.is_file() and path.suffix.lower() == ".md"]
    return sorted(tasks, key=lambda path: (path.stat().st_mtime, path.name))


def plan_final_task_path(md_path: Path, *, success: bool, done_dir: Path, failed_dir: Path) -> Path:
    final_dir = done_dir if success else failed_dir
    destination = final_dir / md_path.name
    if destination.exists():
        stem = md_path.stem
        suffix = md_path.suffix
        destination = final_dir / f"{stem}_{datetime.now().strftime('%H%M%S')}{suffix}"
    return destination


def resolve_report_dir(repo_root: Path, env_values: dict[str, str]) -> Path:
    report_value = env_values.get("CODEX_REPORT_DIR", DEFAULT_REPORT_DIR)
    report_path = Path(report_value)
    if not report_path.is_absolute():
        report_path = repo_root / report_path
    return report_path


def process_task_file(
    md_path: Path,
    *,
    repo_root: Path,
    reports_dir: Path,
    env_values: dict[str, str],
    mode: str,
    original_task_path: Path | None = None,
    dry_run: bool = False,
    compile_targets_override: str | None = None,
    pytest_targets_override: str | None = None,
    claimed_at: str | None = None,
    final_task_path: Path | None = None,
    done_dir: Path | None = None,
    failed_dir: Path | None = None,
) -> int:
    reports_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    started_at = now_utc_iso()
    report_basename = f"{timestamp}__{md_path.stem}"
    original_task = original_task_path or md_path
    context = TaskContext(
        task_path=md_path,
        original_task_path=original_task,
        mode=mode,
        claimed_at=claimed_at or started_at,
        final_task_path=final_task_path,
    )
    lifecycle = make_lifecycle(
        report_version=1,
        repo_root=repo_root,
        context=context,
        started_at=started_at,
    )
    python_bin = find_python_bin(repo_root)

    codex_result = StepResult(name="codex", exit_code=None, skipped=dry_run)
    compile_result = StepResult(name="py_compile", exit_code=None, skipped=dry_run)
    pytest_result = StepResult(name="pytest", exit_code=None, skipped=dry_run)
    warnings: list[str] = []
    blockers: list[str] = []

    log_path = reports_dir / f"{report_basename}_codex_runner.log"
    codex_stdout_path = reports_dir / f"{report_basename}_codex_stdout.log"
    codex_stderr_path = reports_dir / f"{report_basename}_codex_stderr.log"
    compile_log_path = reports_dir / f"{report_basename}_py_compile.log"
    pytest_log_path = reports_dir / f"{report_basename}_pytest.log"
    final_message_path = reports_dir / f"{report_basename}_codex_last_message.txt"

    task_name = original_task.name
    exit_code = 0
    try:
        task_text = read_task_markdown(md_path)
        warnings, blockers = detect_safety_issues(
            task_text,
            block_live_broker=env_values.get("CODEX_BLOCK_LIVE_BROKER", "1") != "0",
        )
        lifecycle["dangerous_command_warning"] = bool(warnings)
        lifecycle["live_broker_blocked"] = bool(blockers)
        compile_targets = split_targets(compile_targets_override or env_values.get("CODEX_DEFAULT_COMPILE", DEFAULT_COMPILE))
        pytest_targets = split_targets(pytest_targets_override or env_values.get("CODEX_DEFAULT_PYTEST", DEFAULT_PYTEST))

        print(f"[task] start file={md_path}")
        if blockers:
            codex_result = StepResult(
                name="codex",
                exit_code=99,
                error="blocked by live broker safety check",
                stderr="blocked by live broker safety check",
            )
            context.error_summary = "live_broker_blocked"
            context.status = "blocked"
            exit_code = 99
        elif not dry_run and shutil.which("codex") is None:
            codex_result = StepResult(
                name="codex",
                exit_code=127,
                error="codex CLI is not installed or not on PATH",
                stderr="codex CLI is not installed or not on PATH",
            )
            context.error_summary = "codex_missing"
            exit_code = 127
            notify("Codex Runner", f"FAILED: {task_name}")
        else:
            if not dry_run:
                lifecycle["codex_ran"] = True
                codex_result = run_codex(task_text, repo_root, final_message_path)
                lifecycle["codex_returncode"] = codex_result.exit_code
                print(f"[task] codex finished rc={codex_result.exit_code}")
                if detect_usage_limit_message(codex_result.stdout, codex_result.stderr):
                    notify("Codex Runner", "USAGE LIMIT reached")
                lifecycle["py_compile_ran"] = True
                compile_result = run_py_compile(compile_targets, repo_root, python_bin)
                lifecycle["py_compile_returncode"] = compile_result.exit_code
                print(f"[task] py_compile rc={compile_result.exit_code}")
                lifecycle["pytest_ran"] = True
                pytest_result = run_pytest(pytest_targets, repo_root, python_bin)
                lifecycle["pytest_returncode"] = pytest_result.exit_code
                print(f"[task] pytest rc={pytest_result.exit_code}")
                exit_code = codex_result.exit_code or 0
                if exit_code == 0:
                    exit_code = compile_result.exit_code or 0
                if exit_code == 0:
                    exit_code = pytest_result.exit_code or 0
                if codex_result.exit_code:
                    context.error_summary = "codex_failed"
                elif compile_result.exit_code:
                    context.error_summary = "py_compile_failed"
                elif pytest_result.exit_code:
                    context.error_summary = "pytest_failed"
            else:
                write_text(codex_stdout_path, "")
                write_text(codex_stderr_path, "")
        if context.status == "blocked":
            lifecycle["status"] = "blocked"
            notify("Codex Runner", f"FAILED: {task_name}")
        elif exit_code == 0:
            context.status = "success"
            context.error_summary = None
            lifecycle["status"] = "success"
            notify("Codex Runner", f"SUCCESS: {task_name}")
        else:
            context.status = "failed"
            lifecycle["status"] = "failed"
            notify("Codex Runner", f"FAILED: {task_name}")
        if mode == "watch" and done_dir is not None and failed_dir is not None:
            context.final_task_path = plan_final_task_path(
                md_path,
                success=exit_code == 0,
                done_dir=done_dir,
                failed_dir=failed_dir,
            )
            lifecycle["final_task_path"] = to_report_path(context.final_task_path, repo_root)
            lifecycle["finalized_to"] = to_report_path(context.final_task_path.parent, repo_root)
    except Exception as exc:
        codex_result = StepResult(name="codex", exit_code=1, error=str(exc), stderr=str(exc))
        context.status = "failed"
        context.error_summary = str(exc)
        lifecycle["status"] = "internal_error"
        lifecycle["error_summary"] = str(exc)
        lifecycle["exception_type"] = exc.__class__.__name__
        if mode == "watch" and done_dir is not None and failed_dir is not None:
            context.final_task_path = plan_final_task_path(
                md_path,
                success=False,
                done_dir=done_dir,
                failed_dir=failed_dir,
            )
            lifecycle["final_task_path"] = to_report_path(context.final_task_path, repo_root)
            lifecycle["finalized_to"] = to_report_path(context.final_task_path.parent, repo_root)
        exit_code = 1
        notify("Codex Runner", f"FAILED: {task_name}")

    write_text(codex_stdout_path, codex_result.stdout)
    write_text(codex_stderr_path, codex_result.stderr)
    write_text(compile_log_path, compile_result.stdout + compile_result.stderr)
    write_text(pytest_log_path, pytest_result.stdout + pytest_result.stderr)
    write_text(
        log_path,
        build_main_log(
            task_path=md_path,
            original_task_path=original_task,
            mode=mode,
            warnings=warnings,
            blockers=blockers,
            codex_result=codex_result,
            compile_result=compile_result,
            pytest_result=pytest_result,
        ),
    )
    finished_at = now_utc_iso()
    set_lifecycle_timing(lifecycle, started_at=started_at, finished_at=finished_at)
    lifecycle["error_summary"] = context.error_summary
    lifecycle["task_file"] = to_report_path(context.task_path, repo_root)
    lifecycle["original_task_file"] = to_report_path(context.original_task_path, repo_root)
    if context.final_task_path is not None:
        lifecycle["final_task_path"] = to_report_path(context.final_task_path, repo_root)
        lifecycle["finalized_to"] = to_report_path(context.final_task_path.parent, repo_root)
    if lifecycle["status"] is None:
        lifecycle["status"] = "success" if exit_code == 0 else "failed"
    report_suffix = "report" if exit_code == 0 else "error"
    report_path = reports_dir / f"{report_basename}_codex_runner_{report_suffix}.md"
    write_text(
        report_path,
        render_report(
            context=context,
            started_at=started_at,
            finished_at=finished_at,
            dry_run=dry_run,
            warnings=warnings,
            blockers=blockers,
            codex_result=codex_result,
            compile_result=compile_result,
            pytest_result=pytest_result,
            log_path=log_path,
            codex_stdout_path=codex_stdout_path,
            codex_stderr_path=codex_stderr_path,
            compile_log_path=compile_log_path,
            pytest_log_path=pytest_log_path,
            final_message_path=final_message_path,
        ),
    )
    write_lifecycle_json(reports_dir, report_basename, lifecycle)
    if exit_code != 0:
        print(f"[task] failed file={md_path} reason={context.error_summary or 'unknown'}")
    print(report_path)
    return exit_code


def recover_stale_running(dirs: TaskDirs) -> None:
    for stale_path in sorted(dirs.running.glob("*.md")):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_basename = f"{timestamp}__{stale_path.stem}"
        claimed_at = now_utc_iso()
        final_path = finalize_task(stale_path, success=False, done_dir=dirs.done, failed_dir=dirs.failed)
        context = TaskContext(
            task_path=stale_path,
            original_task_path=stale_path,
            mode="watch",
            claimed_at=claimed_at,
            final_task_path=final_path,
            status="failed",
            error_summary="recovered_from_stale_running",
        )
        finished_at = now_utc_iso()
        lifecycle = make_lifecycle(
            report_version=1,
            repo_root=dirs.base.parent,
            context=context,
            started_at=None,
        )
        lifecycle["status"] = "failed"
        lifecycle["stale_recovered"] = True
        lifecycle["error_summary"] = "recovered_from_stale_running"
        lifecycle["exception_type"] = None
        lifecycle["final_task_path"] = to_report_path(final_path, dirs.base.parent)
        lifecycle["finalized_to"] = to_report_path(final_path.parent, dirs.base.parent)
        set_lifecycle_timing(lifecycle, started_at=None, finished_at=finished_at)
        report_path = dirs.reports / f"{report_basename}_codex_runner_error.md"
        log_path = dirs.reports / f"{report_basename}_codex_runner.log"
        codex_stdout_path = dirs.reports / f"{report_basename}_codex_stdout.log"
        codex_stderr_path = dirs.reports / f"{report_basename}_codex_stderr.log"
        compile_log_path = dirs.reports / f"{report_basename}_py_compile.log"
        pytest_log_path = dirs.reports / f"{report_basename}_pytest.log"
        final_message_path = dirs.reports / f"{report_basename}_codex_last_message.txt"
        write_text(log_path, "recovered_from_stale_running\n")
        write_text(codex_stdout_path, "")
        write_text(codex_stderr_path, "recovered_from_stale_running\n")
        write_text(compile_log_path, "")
        write_text(pytest_log_path, "")
        write_text(
            report_path,
            render_report(
                context=context,
                started_at=context.claimed_at,
                finished_at=context.claimed_at,
                dry_run=False,
                warnings=[],
                blockers=[],
                codex_result=StepResult(name="codex", exit_code=1, error="recovered_from_stale_running"),
                compile_result=StepResult(name="py_compile", exit_code=None, skipped=True),
                pytest_result=StepResult(name="pytest", exit_code=None, skipped=True),
                log_path=log_path,
                codex_stdout_path=codex_stdout_path,
                codex_stderr_path=codex_stderr_path,
                compile_log_path=compile_log_path,
                pytest_log_path=pytest_log_path,
                final_message_path=final_message_path,
            ),
        )
        write_lifecycle_json(dirs.reports, report_basename, lifecycle)


def _signal_handler(signum: int, _frame: object) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"[watch] stop requested signal={signum}")


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def acquire_watch_lock(lock_path: Path) -> int | None:
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode("utf-8"))
            return fd
        except FileExistsError:
            try:
                existing_pid = int(lock_path.read_text(encoding="utf-8").strip() or "0")
            except Exception:
                existing_pid = 0
            if existing_pid > 0 and _pid_is_alive(existing_pid):
                return None
            try:
                lock_path.unlink()
            except FileNotFoundError:
                continue


def release_watch_lock(lock_path: Path, fd: int | None) -> None:
    if fd is not None:
        os.close(fd)
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass


def watch_loop(
    repo_root: Path,
    *,
    env_values: dict[str, str],
    interval_sec: int = 5,
    once: bool = False,
    dry_run: bool = False,
    compile_targets_override: str | None = None,
    pytest_targets_override: str | None = None,
) -> int:
    dirs = ensure_task_dirs(repo_root)
    recover_stale_running(dirs)
    lock_path = dirs.base / ".codex_watch.lock"
    lock_fd = acquire_watch_lock(lock_path)
    if lock_fd is None:
        print(f"[watch] lock active path={lock_path}", file=sys.stderr)
        return 3

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)
    print(f"[watch] started queue={dirs.queue} interval={interval_sec}s")
    try:
        while not STOP_REQUESTED:
            try:
                tasks = list_queued_tasks(dirs.queue)
                if not tasks:
                    if once:
                        return 0
                    time.sleep(interval_sec)
                    continue

                processed_any = False
                for task in tasks:
                    print(f"[watch] found task path={task}")
                    claimed = claim_task(task, dirs.running)
                    if claimed is None:
                        continue
                    print(f"[watch] claimed task running={claimed}")
                    claimed_at = now_utc_iso()
                    processed_any = True
                    success = False
                    try:
                        success = (
                            process_task_file(
                                claimed,
                                repo_root=repo_root,
                                reports_dir=dirs.reports,
                                env_values=env_values,
                                mode="watch",
                                original_task_path=task,
                                dry_run=dry_run,
                                compile_targets_override=compile_targets_override,
                                pytest_targets_override=pytest_targets_override,
                                claimed_at=claimed_at,
                                done_dir=dirs.done,
                                failed_dir=dirs.failed,
                            )
                            == 0
                        )
                    except Exception as exc:
                        print(f"[watch] task error path={claimed} error={exc}")
                        success = False
                    final_path = finalize_task(claimed, success=success, done_dir=dirs.done, failed_dir=dirs.failed)
                    if success:
                        print(f"[task] success final={final_path}")
                    else:
                        print(f"[task] moved final={final_path}")
                    if once:
                        return 0 if success else 1
                if not processed_any and once:
                    return 0
            except KeyboardInterrupt:
                print("[watch] stopped by signal")
                return 0
            except Exception as exc:
                print(f"[watch] loop error: {exc}")
                if once:
                    return 1
                time.sleep(interval_sec)
    finally:
        release_watch_lock(lock_path, lock_fd)
    print("[watch] stopped by signal")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", nargs="?")
    parser.add_argument("--task", dest="task_option", default=None)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=5)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--pytest-target", default=None)
    parser.add_argument("--compile-target", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.task = args.task_option or args.task
    if args.watch and args.task:
        parser.error("TASK_MD and --watch are mutually exclusive")
    if not args.watch and not args.task:
        parser.error("TASK_MD is required unless --watch is used")
    return args


def main() -> int:
    args = parse_args()
    repo_root = find_repo_root()
    env_values = parse_env_file(repo_root / "script" / "codex_tasks.env")
    reports_dir = resolve_report_dir(repo_root, env_values)
    reports_dir.mkdir(parents=True, exist_ok=True)
    ensure_task_dirs(repo_root)

    if args.watch:
        return watch_loop(
            repo_root,
            env_values=env_values,
            interval_sec=args.interval,
            once=args.once,
            dry_run=args.dry_run,
            compile_targets_override=args.compile_target,
            pytest_targets_override=args.pytest_target,
        )

    task_path = ensure_task_path(args.task, repo_root)
    return process_task_file(
        task_path,
        repo_root=repo_root,
        reports_dir=reports_dir,
        env_values=env_values,
        mode="single",
        original_task_path=task_path,
        dry_run=args.dry_run,
        compile_targets_override=args.compile_target,
        pytest_targets_override=args.pytest_target,
        claimed_at=now_utc_iso(),
        final_task_path=task_path,
    )


if __name__ == "__main__":
    raise SystemExit(main())
