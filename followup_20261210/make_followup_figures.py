"""후속 실험 results.json으로 그래프를 그린다 (수치는 파일에서만 읽음)."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOR = {
    "numpy_fp32": "#1f77b4",
    "numpy_int32": "#ff7f0e",
    "torch_fp32": "#2ca02c",
    "torch_int8": "#d62728",
    "ort_int8": "#9467bd",
}
LABEL = {
    "numpy_fp32": "NumPy float32 (OpenBLAS)",
    "numpy_int32": "NumPy INT32 loop (8/12 path)",
    "torch_fp32": "PyTorch float32",
    "torch_int8": "PyTorch INT8 (_int_mm)",
    "ort_int8": "ONNX Runtime INT8 (MatMulInteger)",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results/results.json"))
    p.add_argument("--outdir", type=Path, default=Path("results"))
    a = p.parse_args()
    rows = json.loads(a.results.read_text(encoding="utf-8"))
    a.outdir.mkdir(parents=True, exist_ok=True)
    keys = [k for k in LABEL if any(k in r["median_ms"] for r in rows)]

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    for k in keys:
        pts = [(r["n"], r["median_ms"][k]) for r in rows if k in r["median_ms"]]
        ax[0].plot(*zip(*pts), "o-", color=COLOR[k], label=LABEL[k])
    ax[0].set(xscale="log", yscale="log", xlabel="N", ylabel="median time (ms)", title="Matrix multiply time (CPU)")
    ax[0].set_xscale("log", base=2)
    ax[0].legend(fontsize=8)

    for k in keys:
        if k == "numpy_fp32":
            continue
        pts = [(r["n"], r["speed_vs_numpy_fp32"][k]) for r in rows if k in r["speed_vs_numpy_fp32"]]
        ax[1].plot(*zip(*pts), "o-", color=COLOR[k], label=LABEL[k])
    for k, lab in (("torch_int8", "PyTorch INT8 + quantize"), ("ort_int8", "ORT INT8 + quantize")):
        pts = [(r["n"], r[f"{k}_plus_quant_speed_vs_numpy_fp32"]) for r in rows if f"{k}_plus_quant_speed_vs_numpy_fp32" in r]
        if pts:
            ax[1].plot(*zip(*pts), "x--", color=COLOR[k], alpha=0.6, label=lab)
    ax[1].axhline(1, color="gray", lw=1)
    ax[1].set(xscale="log", yscale="log", xlabel="N", ylabel="speed vs NumPy float32 (>1 = faster)", title="Speed ratio")
    ax[1].set_xscale("log", base=2)
    ax[1].legend(fontsize=8)

    n = [r["n"] for r in rows]
    ax[2].plot(n, [r["nmae_per_tensor_percent"] for r in rows], "o-", label="per-tensor")
    ax[2].plot(n, [r["nmae_per_channel_percent"] for r in rows], "o-", label="per-channel")
    ax[2].set(xlabel="N", ylabel="NMAE (%)", title="Quantization error")
    ax[2].set_xscale("log", base=2)
    ax[2].legend()

    fig.savefig(a.outdir / "followup_summary.png", dpi=180)
    print("저장:", a.outdir / "followup_summary.png")


if __name__ == "__main__":
    main()
