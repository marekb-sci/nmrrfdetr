"""Freeze or restore the native 512 px calibration and evaluation inputs."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

from milestone02.data import Spectra
from milestone02.realistic_density import COUNTS, CROP_SIZE, LAYOUTS, draw_scene
from trajectory_acquisition import FRACTIONS, LINEWIDTH, NOISE_STD, REFERENCE, WINDOWS

ARRAY_KEYS = ("images", "truth", "groups", "region", "nearest")
EVAL_SPLITS = ("calibration", "test", "shifted")


def sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def settings(config):
    return {
        "eval_data_id": config["eval_data_id"],
        "crop_size": CROP_SIZE,
        "scene_seed": config["scene_seed"],
        "peak_counts": list(COUNTS),
        "layouts": list(LAYOUTS),
        "scenes_per_level": config["scenes_per_level"],
        "validation_scenes_per_layout": config["validation_scenes_per_layout"],
        "target_fractions": list(FRACTIONS),
    }


def scene_keys(config):
    for split in ("validation", *EVAL_SPLITS):
        validation = split == "validation"
        count_levels = (max(COUNTS),) if validation else COUNTS
        size = config["validation_scenes_per_layout"] if validation else config["scenes_per_level"]
        for layout in LAYOUTS:
            for count in count_levels:
                for index in range(size):
                    yield dict(split=split, layout=layout, count=count, index=index)


class FrozenDensityBenchmark:
    def __init__(self, config):
        self.manifest_path = Path(config["eval_data_manifest"])
        self.directory = Path(config["eval_data_directory"])
        self.digest = sha256(self.manifest_path)
        if config.get("eval_data_sha256", self.digest) != self.digest:
            raise ValueError(f"Manifest digest changed: {self.manifest_path}")
        self.manifest = json.loads(self.manifest_path.read_text())
        if self.manifest["settings"] != settings(config):
            raise ValueError(f"Evaluation config does not match {self.manifest_path}")
        self.scenes = self.manifest["scenes"]
        actual = [
            {key: scene[key] for key in ("split", "layout", "count", "index")}
            for scene in self.scenes
        ]
        if actual != list(scene_keys(config)):
            raise ValueError(f"Scene keys do not match {self.manifest_path}")

    def samples(self, split, *, paired):
        for scene in self.scenes:
            if scene["split"] != split:
                continue
            path = self.directory / scene["file"]
            if not path.is_file() or sha256(path) != scene["sha256"]:
                raise ValueError(f"Frozen scene missing or changed: {path}")
            with np.load(path, allow_pickle=False) as arrays:
                images, *targets = [arrays[key] for key in ARRAY_KEYS]
            yield scene, (images if paired else images[:1], *targets)


def freeze(config, *, create=False):
    manifest_path = Path(config["eval_data_manifest"])
    directory = Path(config["eval_data_directory"])
    spectra = Spectra(crop_size=CROP_SIZE)
    if create:
        if manifest_path.exists():
            raise FileExistsError(manifest_path)
        scenes = list(scene_keys(config))
    else:
        scenes = FrozenDensityBenchmark(config).scenes
    torch.set_num_threads(config["cpu_threads"])
    directory.mkdir(parents=True, exist_ok=True)
    for entry in scenes:
        split, layout, count, index = (entry[key] for key in ("split", "layout", "count", "index"))
        name = f"{split}/{layout}_{count}_{index:03d}.npz"
        path = directory / name
        if not create and path.is_file():
            if sha256(path) != entry["sha256"]:
                raise ValueError(f"Frozen scene changed: {path}")
            continue
        path.parent.mkdir(exist_ok=True)
        scene, region, nearest = draw_scene(spectra, config["scene_seed"], split, index, count, layout)
        images, truth = spectra.render(scene, paired=True)
        with TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            np.savez(staged, **dict(zip(ARRAY_KEYS, (images, truth, scene.groups, region, nearest))))
            digest = sha256(staged)
            if create:
                entry.update(file=name, sha256=digest, noise_seed=scene.noise_seed)
            elif digest != entry["sha256"]:
                raise ValueError(f"Rendered scene differs from the frozen version: {path}")
            if not path.exists():
                staged.replace(path)
            elif sha256(path) != digest:
                raise ValueError(f"Existing scene differs from the frozen version: {path}")
        if (index + 1) % 8 == 0:
            print(f"Prepared {split} {layout} {count} peaks through scene {index + 1}", flush=True)
    if create:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest = {
            "settings": settings(config),
            "acquisition": {
                "reference_yaml_sha256": sha256(REFERENCE),
                "crop_origin_row_col": spectra.origin.tolist(),
                "processed_spectrum_shape": list(spectra.shape),
                "linewidth": LINEWIDTH,
                "fid_noise_std": NOISE_STD,
                "windows": WINDOWS,
                "numpy": np.__version__,
                "torch": str(torch.__version__),
                "threads": config["cpu_threads"],
            },
            "scenes": scenes,
        }
        with manifest_path.open("x") as output:
            json.dump(manifest, output, indent=2)
            output.write("\n")
    print(f"Verified {len(scenes)} frozen scenes for {manifest_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--create-manifest", action="store_true", help="Freeze a new version")
    args = parser.parse_args()
    freeze(yaml.safe_load(args.config.read_text()), create=args.create_manifest)


if __name__ == "__main__":
    main()
