"""Runs one generation job (distill-gen/v1) on a device. `ekido_runtime.run` starts it when the job's template says so.

The same files as a training run connect it to the agent: `config.json` in, `events.jsonl` out, and the lease. Besides, for this job:
  seed-progress.json      after each seed: what is written so far. The agent sends it on, so that another device can go on from there.
  generated.jsonl, generation_report.json      the result, when every seed is done

The seed rows are a stranger's text: they come inside the config, are checked against the spec's hash, and never reach an event or a log.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ekido_core import distill_contract

from . import distill, distill_gen

PROGRESS_FILE = "seed-progress.json"
MAX_RESULT_BYTES = 1_000_000  # it travels to the Coordinator in one message
LEASE_TIMEOUT = 15.0


def code_revision() -> str:
    """Names the code that writes the rows. Another version starts again instead of going on with half a file of this one."""
    files = (distill.__file__, distill_gen.__file__)
    return hashlib.sha256(b"".join(Path(f).read_bytes().replace(b"\r\n", b"\n") for f in files)).hexdigest()[:40]


def read_seeds(spec: dict, seeds_jsonl: object) -> list[dict]:
    problems = distill_contract.spec_problems(spec)
    if problems:
        raise ValueError("the spec is not acceptable: " + "; ".join(problems[:3]))
    data = seeds_jsonl.encode("utf-8") if isinstance(seeds_jsonl, str) else b""
    if len(data) != spec["seeds"]["bytes"] or hashlib.sha256(data).hexdigest() != spec["seeds"]["sha256"]:
        raise ValueError("the seed rows do not match the spec")
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line]


def load_teacher(spec: dict, device: str):
    from .llm import load_model, load_tokenizer

    teacher = spec["teacher"]
    return load_model(teacher["id"], teacher["revision"], device=device, load_in_4bit=True), load_tokenizer(teacher["id"], teacher["revision"])


def run(config: dict, *, teacher=load_teacher, make=None, set_seed=None) -> int:
    """`teacher`, `make` and `set_seed` are for tests, which have no 7B model."""
    from .run import EXIT_ERROR, EXIT_OK, EXIT_OOM, Events, start_lease_watchdog

    import torch

    workdir = Path(config["workdir"])
    events = Events(workdir / "events.jsonl")
    lease = config.get("lease_file")
    if lease:
        start_lease_watchdog(Path(lease), config.get("lease_timeout", LEASE_TIMEOUT), events)
    try:
        spec = config["spec"]
        seeds = read_seeds(spec, config.get("seeds_jsonl"))
        device = config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        make = make or (lambda *a, **k: distill.generate_rows(*a, **k, prompt_for=distill.data_prompt))
        settings = dict(job_id=config["job_id"], recipe_id=spec["recipe_id"], seed_rows=seeds, test_input_sha256=spec["test_input_sha256"], out_dir=workdir,
                        teacher_id=spec["teacher"]["id"], teacher_revision=spec["teacher"]["revision"], generator_revision=code_revision(),
                        per_seed=spec["per_seed"], generation_seed=spec["generation_seed"], max_new_tokens=spec["max_new_tokens"],
                        attempts=spec["attempts"], device=device, generate=make, set_seed=set_seed)
        if isinstance(config.get("gen_progress"), str):
            (workdir / PROGRESS_FILE).write_text(config["gen_progress"], encoding="utf-8", newline="\n")
        events.emit("run.starting", attempt=config["attempt"], fencing_token=config["fencing_token"], device=device)
        model, tokenizer = teacher(spec, device)
        events.emit("run.started", start_step=0, total_steps=len(seeds))
        settings.update(teacher_model=model, teacher_tokenizer=tokenizer, on_progress=lambda n, total: events.emit("gen.progress", step=n, total_steps=total))
        try:
            report = distill_gen.run_seed_generation(**settings)
        except distill_gen.BadProgress:  # another device's file, of other code or damaged: start from the first seed
            (workdir / PROGRESS_FILE).unlink(missing_ok=True)
            report = distill_gen.run_seed_generation(**settings)
        if report["generated_bytes"] > MAX_RESULT_BYTES:
            raise ValueError("the generated rows are too large to send")
        events.emit("gen.ready", rows=report["generated_rows"])
        events.emit("run.exited", reason="FINISHED", step=len(seeds))
        return EXIT_OK
    except torch.cuda.OutOfMemoryError:
        events.emit("run.exited", reason="OOM")
        return EXIT_OOM
    except Exception as exc:  # the type only: a message could quote the customer's rows
        events.emit("run.exited", reason="ERROR", detail=type(exc).__name__)
        return EXIT_ERROR
    finally:
        if not lease:
            events.close()
