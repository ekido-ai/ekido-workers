"""Where a run's files live: names checked before they become paths, and the customer's files deleted when the run is over."""
import logging
import re
import shutil
import time
from pathlib import Path
from uuid import UUID

log = logging.getLogger("gpuchain.agent")

KEPT_FILES = frozenset({"runtime.log", "events.jsonl"})  # for finding out what went wrong; they hold no rows and no weights
LEFTOVER_AFTER_SECONDS = 600  # a live run touches its lease every 2 seconds, and a probe is over long before this


def _is_link(path: Path) -> bool:
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def run_directory(root: Path, job_id: str, attempt: int) -> Path:
    try:
        parsed = UUID(job_id)
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("invalid job identifier") from exc
    if parsed.version != 4 or str(parsed) != job_id:
        raise ValueError("job identifier must be a canonical UUIDv4")
    if type(attempt) is not int or attempt < 1:
        raise ValueError("attempt must be a positive integer")
    base = Path(root).resolve()
    parent = base / job_id[:12]
    target = parent / f"attempt_{attempt}"
    for path in (parent, target):
        if _is_link(path):
            raise ValueError("run directory contains a link")
    if not target.resolve().is_relative_to(base):
        raise ValueError("run directory escapes the agent workdir")
    return target


def clear_run_directory(workdir: Path) -> bool:
    """Delete the customer's rows, the checkpoints and the model from a finished run's folder. False if something could not be deleted
    (Windows refuses while a file is still open); `clear_leftovers` tries again."""
    done = True
    try:
        entries = [entry for entry in workdir.iterdir() if entry.name not in KEPT_FILES]
    except FileNotFoundError:
        return True
    for entry in entries:
        try:
            if entry.is_dir() and not _is_link(entry):
                shutil.rmtree(entry)
            else:
                entry.unlink()
        except FileNotFoundError:
            continue
        except OSError as exc:
            done = False
            log.warning("could not delete %s of a finished run: %s", entry.name, type(exc).__name__)
    return done


def clear_leftovers(root: Path, *, keep: Path | None = None, now: float | None = None) -> int:
    """Clear what a crash or a power cut left behind. Only folders this agent's own naming produces, and only those nothing
    has touched for a while: two agents can share a folder, and a run whose agent died lives until its lease runs out."""
    now, cleared = time.time() if now is None else now, 0
    runs = [p for p in root.glob("*/attempt_*") if re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{3}", p.parent.name) and re.fullmatch(r"attempt_[0-9]+", p.name)]
    for folder in [*runs, *(p for p in root.glob("probe_*"))]:
        try:
            if folder == keep or not folder.is_dir() or _is_link(folder) or _is_link(folder.parent):
                continue
            entries = list(folder.iterdir())
            if now - max(p.lstat().st_mtime for p in (folder, *entries)) < LEFTOVER_AFTER_SECONDS or all(p.name in KEPT_FILES for p in entries):
                continue
            cleared += clear_run_directory(folder)
        except OSError as exc:
            log.warning("could not look at a leftover run: %s", type(exc).__name__)
    return cleared
