"""Plot Sacred metrics produced by the training entry point."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=Path("results/sacred"))
    parser.add_argument("--metric", default="return_mean")
    parser.add_argument("--save-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--smoothing-window", type=int, default=1)
    return parser.parse_args()


def load_runs(path: Path, metric: str):
    runs = defaultdict(list)
    for metrics_path in sorted(path.glob("**/metrics.json")):
        config_path = metrics_path.with_name("config.json")
        if not config_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if metric not in metrics:
            continue
        series = metrics[metric]
        key = (config["env"], config["name"])
        runs[key].append((np.asarray(series["steps"]), np.asarray(series["values"])))
    return runs


def smooth(values: np.ndarray, window: int):
    if window <= 1:
        return values
    if window > len(values):
        raise ValueError("smoothing window is longer than the metric series")
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def safe_name(value: str):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("_")


def plot_runs(runs, metric: str, save_dir: Path, smoothing_window: int):
    save_dir.mkdir(parents=True, exist_ok=True)
    environments = sorted({environment for environment, _ in runs})
    outputs = []
    sns.set_theme(style="whitegrid")

    for environment in environments:
        figure, axis = plt.subplots(figsize=(7.2, 4.5))
        algorithms = sorted(algorithm for env, algorithm in runs if env == environment)
        for algorithm in algorithms:
            series = runs[(environment, algorithm)]
            minimum_length = min(len(values) for _, values in series)
            values = np.stack([values[:minimum_length] for _, values in series])
            steps = series[0][0][:minimum_length]
            mean = smooth(values.mean(axis=0), smoothing_window)
            std = smooth(values.std(axis=0), smoothing_window)
            steps = steps[smoothing_window - 1 :]
            axis.plot(steps, mean, label=algorithm)
            axis.fill_between(steps, mean - std, mean + std, alpha=0.2)

        axis.set(title=f"{environment}: {metric}", xlabel="Environment steps", ylabel=metric)
        axis.legend()
        figure.tight_layout()
        stem = safe_name(f"{environment}_{metric}")
        for suffix in ("png", "pdf"):
            output = save_dir / f"{stem}.{suffix}"
            figure.savefig(output, dpi=180)
            outputs.append(output)
        plt.close(figure)
    return outputs


def main():
    args = parse_args()
    runs = load_runs(args.path, args.metric)
    if not runs:
        raise SystemExit(f"No '{args.metric}' metrics found below {args.path}")
    outputs = plot_runs(runs, args.metric, args.save_dir, args.smoothing_window)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
