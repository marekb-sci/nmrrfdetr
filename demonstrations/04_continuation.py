"""Check the transfer from M04C before any optimizer step, on CPU."""

from pathlib import Path
from time import perf_counter

import torch

from milestone02.density_benchmark import FrozenDensityBenchmark
from milestone03.evaluation import prediction
from milestone03.metrics import SCORE, TOLERANCES, path_metrics, proposal_coverage
from milestone03.train import write_json
from milestone04.config import CONTINUATION, initial_weights, read_config
from milestone04.model import build_detector


@torch.inference_mode()
def measure(config, weights, samples):
    torch.manual_seed(config["model_seed"])
    model, _, _ = build_detector(config, weights)
    model.eval()
    started = perf_counter()
    records = [prediction(model, config, sample)[1] for sample in samples]
    return {
        "tokens": (512 // config["stride_px"]) ** 2,
        "cpu_seconds": perf_counter() - started,
        "proposal": proposal_coverage(records),
        "strict": path_metrics(records, SCORE, TOLERANCES["strict"]),
    }


def main():
    torch.set_num_threads(6)
    config, variants = read_config(CONTINUATION)
    config.update(device="cpu", precision="fp32")
    weights = initial_weights(config)
    samples = [
        sample
        for scene, sample in FrozenDensityBenchmark(config).samples(
            "validation", paired=False
        )
        if scene["layout"] == "hotspots"
    ]
    # G and H start with identical weights.
    results = {}
    for name in ("M04G", "M04I", "M04J"):
        results[name] = measure(config | variants[name], weights, samples)
        print(name, results[name], flush=True)
    output = Path("outputs/04_grid/continuation")
    output.mkdir(exist_ok=True, parents=True)
    write_json(output / "epoch_zero.json", results)


if __name__ == "__main__":
    main()
