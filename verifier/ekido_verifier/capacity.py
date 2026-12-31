"""Live opt-in for a verifier running alongside an enrolled provider agent."""

from pathlib import Path


def available_ram():
    import psutil

    free = psutil.virtual_memory().available
    # A container may see the host's RAM even when it has a lower limit.
    group = Path("/sys/fs/cgroup")
    if (group / "memory.max").exists():
        limit = (group / "memory.max").read_text().strip()
        if limit != "max":
            free = min(free, int(limit) - int((group / "memory.current").read_text()))
    return free


def claim_body(address, provider_id, device):
    body = {"address": address}
    if not provider_id:
        return body
    try:
        if device == "cpu":
            free = available_ram()
            kind = "cpu"
        elif device == "cuda" or device.startswith("cuda:"):
            import torch

            free, _ = torch.cuda.mem_get_info(device)
            kind = "cuda"
        else:
            return body
    except (ImportError, OSError, ValueError, RuntimeError, AssertionError):
        return body  # Never substitute a machine's nominal capacity for an unavailable reading.
    if free >= 2**20:
        body.update(provider_id=provider_id, device=kind, free_mib=free // 2**20)
    return body


def is_large_model(spec):
    model = spec.get("model")
    return isinstance(model, dict) and model.get("id") == "Qwen/Qwen2.5-1.5B-Instruct"


def use_half_weights(spec, device):
    return device.startswith("cuda") and is_large_model(spec)


def check_assignment(task, provider_id):
    if task.get("is_final") and is_large_model(task["spec"]):
        if not provider_id or task.get("verification_provider_id") != provider_id:
            raise ValueError("1.5B final checks require an assignment to this provider")
