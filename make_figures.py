import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Create figures from benchmark JSON.")
    parser.add_argument("--results", type=Path, default=Path("results/results.json"))
    parser.add_argument("--outdir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    args.outdir.mkdir(parents=True, exist_ok=True)

    n = [row["n"] for row in results]
    float_ms = [row["float32_median_ms"] for row in results]
    int_ms = [row["int8_to_int32_median_ms"] for row in results]
    slowdown = [row["int_path_over_float32_slowdown"] for row in results]
    error = [row["nmae_percent"] for row in results]

    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(n, float_ms, "o-", label="float32")
    ax.plot(n, int_ms, "o-", label="INT8 -> INT32")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title("Median matrix multiplication time")
    ax.set_xlabel("Matrix size N")
    ax.set_ylabel("Time (ms, log scale)")
    ax.set_xticks(n)
    ax.set_xticklabels([str(value) for value in n])
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(n, slowdown, "o-", color="#d62728")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title("INT path slowdown vs float32")
    ax.set_xlabel("Matrix size N")
    ax.set_ylabel("Slowdown factor (log scale)")
    ax.set_xticks(n)
    ax.set_xticklabels([str(value) for value in n])
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1, 0]
    ax.plot(n, error, "o-", color="#2ca02c")
    ax.set_xscale("log", base=2)
    ax.set_title("Quantization error")
    ax.set_xlabel("Matrix size N")
    ax.set_ylabel("NMAE (%)")
    ax.set_xticks(n)
    ax.set_xticklabels([str(value) for value in n])
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.axis("off")
    table_data = [
        [row["n"], f"{row['float32_median_ms']:.4f}", f"{row['int8_to_int32_median_ms']:.4f}", f"{row['nmae_percent']:.4f}"]
        for row in results
    ]
    table = ax.table(
        cellText=table_data,
        colLabels=["N", "float32 ms", "INT ms", "NMAE %"],
        loc="center",
        cellLoc="right",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.45)
    ax.set_title("Measured medians", pad=12)

    fig.suptitle("INT8 Quantization Matrix Multiplication - CPU/NumPy Results", fontsize=15, fontweight="bold")
    fig.savefig(args.outdir / "results_summary.png", dpi=180, bbox_inches="tight")
    fig.savefig(args.outdir / "results_summary.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
