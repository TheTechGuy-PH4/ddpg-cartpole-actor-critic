"""Validate and summarize archived DDPG returns without running training."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def summarize(data_dir):
    fingerprints = {}

    def read(name, length):
        path = data_dir / name
        raw = path.read_bytes()
        fingerprints[name] = hashlib.sha256(raw).hexdigest()
        values = np.load(path, allow_pickle=False)
        if values.shape != (length,) or not np.isfinite(values).all():
            raise ValueError(f"{name}: expected {length} finite episode returns")
        return values

    runs = [read(f"train_returns_seed{seed}.npy", 300) for seed in (0, 1, 2)]
    stacked = np.stack(runs)
    mean = read("train_mean.npy", 300)
    std = read("train_std.npy", 300)
    if not np.allclose(stacked.mean(axis=0), mean):
        raise ValueError("Saved training mean disagrees with individual runs")
    if not np.allclose(stacked.std(axis=0, ddof=0), std):
        raise ValueError("Saved training std disagrees with individual runs")
    evaluation = read("eval_returns_seed10.npy", 10).astype(np.float64)
    return {
        "schema_version": 1,
        "artifact_source_commit": "a3868c38d38b28bb4dff2f00175a5a1f446dfc7d",
        "basis": "Recomputed from archived arrays; no fresh training or evaluation",
        "standard_deviation_ddof": 0,
        "training": [
            {
                "seed": seed,
                "episodes": len(values),
                "first_20_mean": float(values[:20].astype(np.float64).mean()),
                "last_50_mean": float(values[-50:].astype(np.float64).mean()),
                "final_episode_return": float(values[-1]),
            }
            for seed, values in enumerate(runs)
        ],
        "evaluation": {
            "environment_seed": 10,
            "training_seed_inferred_from_main": 2,
            "provenance_note": "main() evaluates the last trained agent; no original run manifest binds these arrays to a checkpoint",
            "episodes": len(evaluation),
            "mean": float(evaluation.mean()),
            "std": float(evaluation.std(ddof=0)),
            "min": float(evaluation.min()),
            "max": float(evaluation.max()),
            "returns": evaluation.tolist(),
        },
        "checks": {"finite_and_expected_shapes": True, "training_mean_matches": True, "training_std_matches": True},
        "artifact_sha256": fingerprints,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "ddpg_results")
    parser.add_argument("--output", type=Path, help="Optional JSON destination; otherwise print to stdout")
    args = parser.parse_args()
    text = json.dumps(summarize(args.data_dir), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
