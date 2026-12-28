"""Multi-branch / multi-camera worker supervisor.

Launches one isolated `python -m src.main` process per enabled camera from a fleet
manifest JSON so a single stalled or crashed camera never interrupts other branches.

Usage:
    # Preview commands without launching workers:
    python -m src.multi_camera --fleet configs/fleet.example.json --dry-run

    # Run every enabled camera across all branches 24/7:
    python -m src.multi_camera --fleet configs/fleet.json --headless

    # Run only one branch:
    python -m src.multi_camera --fleet configs/fleet.json --branch mansoura --headless
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv

from src.config import PROJECT_ROOT
from src.fleet import CameraSpec, load_fleet_config, redact_source

logger = logging.getLogger("remas.fleet")


def build_worker_command(
    spec: CameraSpec,
    *,
    source: str,
    headless: bool = False,
    no_video: bool = False,
    append: bool = False,
    python_executable: str = sys.executable,
) -> list[str]:
    """Build the CLI invocation for one camera worker process."""
    command = [
        python_executable,
        "-m",
        "src.main",
        "--branch",
        spec.branch,
        "--camera",
        spec.name,
        "--video",
        source,
        "--output",
        str(spec.output_video_path),
    ]
    if spec.config_path is not None:
        command.extend(["--camera-config", str(spec.config_path)])
    if spec.model_path is not None:
        command.extend(["--model", str(spec.model_path)])
    if spec.process_fps is not None:
        command.extend(["--process-fps", str(spec.process_fps)])
    if headless:
        command.append("--headless")
    elif no_video:
        command.append("--no-video")
    if append:
        command.append("--append")
    return command


def build_worker_env(
    spec: CameraSpec,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the environment dictionary for one camera worker process."""
    env = dict(os.environ if base_env is None else base_env)
    env["BRANCH_NAME"] = spec.branch
    env["CAMERA_NAME"] = spec.name
    env["LOG_DIR"] = str(spec.output_dir / "logs")
    if spec.ppe_model_path is not None:
        env["PPE_MODEL_PATH"] = str(spec.ppe_model_path)
    if spec.staff_classifier_path is not None:
        env["STAFF_CLASSIFIER_PATH"] = str(spec.staff_classifier_path)
    return env


@dataclass
class _WorkerState:
    spec: CameraSpec
    source: str
    command: list[str]
    env: dict[str, str]
    process: subprocess.Popen | None = None
    restarts: int = 0
    next_start_time: float = 0.0
    finished: bool = False


def _stop_all_workers(workers: list[_WorkerState]) -> None:
    for worker in workers:
        if worker.process is not None and worker.process.poll() is None:
            logger.info("Stopping worker [%s]", worker.spec.identifier)
            worker.process.terminate()
    deadline = time.monotonic() + 8.0
    for worker in workers:
        if worker.process is None or worker.process.poll() is not None:
            continue
        remaining = max(0.1, deadline - time.monotonic())
        try:
            worker.process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            logger.warning("Force-killing worker [%s]", worker.spec.identifier)
            worker.process.kill()


def run_fleet(
    specs: list[CameraSpec],
    *,
    headless: bool = False,
    no_video: bool = False,
    append: bool = False,
    restart_delay_s: float = 5.0,
    max_restarts: int = 0,
    dry_run: bool = False,
    stop_event: threading.Event | None = None,
) -> int:
    """Supervise all configured camera workers across branches."""
    if not specs:
        logger.warning("No enabled cameras matched the fleet configuration.")
        return 0

    workers: list[_WorkerState] = []
    for spec in specs:
        source = spec.resolve_source()
        command = build_worker_command(
            spec,
            source=source,
            headless=headless,
            no_video=no_video,
            append=append,
        )
        env = build_worker_env(spec)
        if dry_run:
            safe_command = [
                redact_source(part) if part == source else part
                for part in command
            ]
            print(f"[{spec.identifier}] source={redact_source(source)} out={spec.output_dir}")
            print("  " + " ".join(safe_command))
            continue
        workers.append(_WorkerState(spec=spec, source=source, command=command, env=env))

    if dry_run:
        return 0

    local_stop = stop_event if stop_event is not None else threading.Event()
    exit_code = 0

    try:
        while not local_stop.is_set():
            now = time.monotonic()
            active_count = 0

            for worker in workers:
                if worker.finished:
                    continue

                if worker.process is None:
                    if now < worker.next_start_time:
                        active_count += 1
                        continue
                    worker.spec.output_dir.mkdir(parents=True, exist_ok=True)
                    logger.info(
                        "Starting worker [%s] | source=%s | out=%s",
                        worker.spec.identifier,
                        redact_source(worker.source),
                        worker.spec.output_dir,
                    )
                    worker.process = subprocess.Popen(
                        worker.command,
                        env=worker.env,
                        cwd=str(PROJECT_ROOT),
                    )
                    active_count += 1
                    continue

                return_code = worker.process.poll()
                if return_code is None:
                    active_count += 1
                    continue

                is_live_stream = "://" in worker.source
                worker.process = None

                if return_code == 0 and not is_live_stream:
                    logger.info("Worker [%s] completed cleanly.", worker.spec.identifier)
                    worker.finished = True
                    continue

                can_restart = is_live_stream and (max_restarts == 0 or worker.restarts < max_restarts)
                if not can_restart:
                    logger.error(
                        "Worker [%s] exited with code %s (no restart).",
                        worker.spec.identifier,
                        return_code,
                    )
                    worker.finished = True
                    exit_code = 1
                    continue

                worker.restarts += 1
                backoff = min(60.0, restart_delay_s * (2 ** min(worker.restarts - 1, 4)))
                worker.next_start_time = now + backoff
                logger.warning(
                    "Worker [%s] exited with code %s; restarting in %.1fs (attempt %d).",
                    worker.spec.identifier,
                    return_code,
                    backoff,
                    worker.restarts,
                )
                active_count += 1

            if active_count == 0:
                break
            local_stop.wait(timeout=1.0)
    finally:
        _stop_all_workers(workers)

    return exit_code


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run multiple CCTV cameras across multiple branches")
    parser.add_argument("--fleet", type=Path, required=True, help="path to fleet JSON manifest")
    parser.add_argument("--branch", default=None, help="optional branch filter (run only one branch)")
    parser.add_argument("--headless", action="store_true", help="24/7 mode: no GUI, no MP4 output")
    parser.add_argument("--no-video", action="store_true", help="skip writing annotated MP4 files")
    parser.add_argument("--append", action="store_true", help="append to existing CSV files")
    parser.add_argument("--restart-delay", type=float, default=5.0, help="initial restart delay (seconds)")
    parser.add_argument("--max-restarts", type=int, default=0, help="0 = infinite restarts for live streams")
    parser.add_argument("--dry-run", action="store_true", help="print resolved camera commands and exit")
    args = parser.parse_args()

    specs = load_fleet_config(args.fleet, branch_filter=args.branch)
    stop_event = threading.Event()

    def _handle_stop(signum, _frame):
        logger.info("Received signal %d; stopping all camera workers...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop)

    raise SystemExit(
        run_fleet(
            specs,
            headless=args.headless,
            no_video=args.no_video,
            append=args.append,
            restart_delay_s=args.restart_delay,
            max_restarts=args.max_restarts,
            dry_run=args.dry_run,
            stop_event=stop_event,
        )
    )


if __name__ == "__main__":
    main()
