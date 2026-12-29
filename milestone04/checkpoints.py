"""Lightweight evaluation weights and one rolling checkpoint for interrupted runs."""

import torch

from milestone03.train import write_json


def save(path, data):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def weights(model, config, epoch):
    return {"model": model.state_dict(), "settings": config, "epoch": epoch}


def save_resume(output, model, config, optimizer, scaler, history):
    # Include the matching best weights in case a later, incomplete block improves.
    state = weights(model, config, history[-1]["epoch"])
    state.update(
        optimizer=optimizer.state_dict(),
        scaler=scaler.state_dict(),
        rng=torch.get_rng_state(),
        history=history,
        best=torch.load(
            output / "best.pt", map_location="cpu", weights_only=True, mmap=True
        ),
    )
    if config["device"] == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state()
    save(output / "resume.pt", state)


def load_resume(output, config):
    state = torch.load(
        output / "resume.pt", map_location="cpu", weights_only=True, mmap=True
    )
    old = state["settings"]
    for field in ("variant", "config_sha256", "smoke", "metric_id", "device"):
        if old[field] != config[field]:
            raise ValueError(f"Cannot change {field} when resuming")
    for field in ("microbatch_size", "accumulation_steps", "activation_checkpointing"):
        config[field] = old[field]
    if old["wandb_mode"] == "online" and "run_id" in old:
        config["resume_run_id"] = old["run_id"]
    return state


def restore(state, output, model, optimizer, scaler):
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    save(output / "best.pt", state["best"])
    write_json(output / "history.json", state["history"])
    torch.set_rng_state(state["rng"])
    if "cuda_rng" in state:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["history"]
