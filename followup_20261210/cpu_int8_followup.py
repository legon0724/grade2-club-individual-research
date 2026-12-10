"""동아리 개인탐구 후속 실험: 같은 CPU에서 '최적화된 INT8 경로'를 쓰면 결과가 달라지는가?

8/12 실험(experiment.py)은 NumPy INT32 일반 루프로 정수 행렬곱을 해서 float32보다 최대 1072.77배 느렸다.
이 실험은 같은 PC, 같은 입력(시드 20260812+N, 같은 NumPy 난수 생성기)으로 다음을 비교한다.

  경로                      설명
  numpy_fp32                NumPy float32 (OpenBLAS)  - 8/12 기준 경로
  numpy_int32               NumPy INT32 일반 루프      - 8/12 정수 경로 (작은 N만, 재확인용)
  torch_fp32                PyTorch float32 (CPU)
  torch_int8                PyTorch torch._int_mm (INT8 입력, INT32 출력, CPU)
  ort_int8                  ONNX Runtime MatMulInteger (INT8 입력, INT32 출력, CPU)

추가로 측정: 입력 양자화 시간(per-tensor), per-channel 양자화 NMAE.
각 경로 1회 예열 후, 실행 순서를 매 회 바꿔 가며 반복 측정하고 중앙값을 쓴다.
"""
import argparse
import csv
import json
import os
import platform
import time
import sys
import traceback
from pathlib import Path

import numpy as np

SEED_DEFAULT = 20260812


# ---------------------------------------------------------------- 양자화 / 오차
def quantize_per_tensor(x):
    m = float(np.max(np.abs(x)))
    s = m / 127.0 if m else 1.0
    q = np.clip(np.round(x / s), -127, 127).astype(np.int8)
    return q, s


def quantize_per_channel(x, axis):
    # axis=1: 행마다 스케일(A), axis=0: 열마다 스케일(B)
    m = np.max(np.abs(x), axis=axis, keepdims=True)
    s = np.where(m == 0, 1.0, m / 127.0).astype(np.float32)
    q = np.clip(np.round(x / s), -127, 127).astype(np.int8)
    return q, s


def nmae(ref, est):
    return float(np.mean(np.abs(est - ref)) / np.mean(np.abs(ref)) * 100.0)


def exact_int_matmul(qa, qb):
    # |합| <= N*127^2 < 2^53 이므로 float64 행렬곱은 정수 결과를 정확히 낸다(오차 계산 전용).
    return qa.astype(np.float64) @ qb.astype(np.float64)


# ---------------------------------------------------------------- 경로 준비
def make_paths(a, b, qa, qb, include_numpy_int):
    paths = {}
    errors = {}

    paths["numpy_fp32"] = lambda: a @ b
    if include_numpy_int:
        ia, ib = qa.astype(np.int32), qb.astype(np.int32)
        paths["numpy_int32"] = lambda: ia @ ib

    try:
        import torch

        ta, tb = torch.from_numpy(a), torch.from_numpy(b)
        tqa, tqb = torch.from_numpy(qa), torch.from_numpy(qb)
        paths["torch_fp32"] = lambda: torch.mm(ta, tb)
        try:
            torch._int_mm(tqa, tqb)  # 지원 여부 확인
            paths["torch_int8"] = lambda: torch._int_mm(tqa, tqb)
        except Exception as e:  # noqa: BLE001
            errors["torch_int8"] = repr(e)
    except Exception as e:  # noqa: BLE001
        errors["torch"] = repr(e)

    try:
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper

        n = a.shape[0]
        node = helper.make_node("MatMulInteger", ["A", "B"], ["Y"])
        graph = helper.make_graph(
            [node],
            "mmi",
            [
                helper.make_tensor_value_info("A", TensorProto.INT8, [n, n]),
                helper.make_tensor_value_info("B", TensorProto.INT8, [n, n]),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.INT32, [n, n])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        feed = {"A": qa, "B": qb}
        sess.run(None, feed)
        paths["ort_int8"] = lambda: sess.run(None, feed)[0]
    except Exception as e:  # noqa: BLE001
        errors["ort_int8"] = repr(e)

    return paths, errors


def to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    return x.numpy()


# ---------------------------------------------------------------- 측정
def run_case(n, repeats, seed, numpy_int_max):
    rng = np.random.default_rng(seed + n)  # experiment.py와 같은 입력
    a = rng.standard_normal((n, n), dtype=np.float32)
    b = rng.standard_normal((n, n), dtype=np.float32)

    # 입력 양자화 시간 (A, B 두 행렬, per-tensor)
    qt = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        qa, sa = quantize_per_tensor(a)
        qb, sb = quantize_per_tensor(b)
        qt.append((time.perf_counter() - t0) * 1000)

    paths, errors = make_paths(a, b, qa, qb, n <= numpy_int_max)
    names = list(paths)
    outputs = {k: paths[k]() for k in names}  # 예열 1회
    times = {k: [] for k in names}
    for r in range(repeats):
        order = names[r % len(names):] + names[: r % len(names)]  # 순서 회전
        for k in order:
            t0 = time.perf_counter()
            outputs[k] = paths[k]()
            times[k].append((time.perf_counter() - t0) * 1000)

    ref = to_numpy(outputs["numpy_fp32"]).astype(np.float64)
    exact = exact_int_matmul(qa, qb)
    check = {}
    for k in names:
        if k.endswith("int8") or k.endswith("int32"):
            check[k] = bool(np.array_equal(to_numpy(outputs[k]).astype(np.float64), exact))

    pa, psa = quantize_per_channel(a, axis=1)
    pb, psb = quantize_per_channel(b, axis=0)
    per_channel = exact_int_matmul(pa, pb) * (psa.astype(np.float64) @ psb.astype(np.float64))

    med = {k: float(np.median(v)) for k, v in times.items()}
    base = med["numpy_fp32"]
    row = {
        "n": n,
        "median_ms": med,
        "trials_ms": times,
        "quantize_ms": float(np.median(qt)),
        "speed_vs_numpy_fp32": {k: base / v for k, v in med.items()},
        "int_result_exact": check,
        "nmae_per_tensor_percent": nmae(ref, exact * (sa * sb)),
        "nmae_per_channel_percent": nmae(ref, per_channel),
        "errors": errors,
    }
    for k in ("torch_int8", "ort_int8"):
        if k in med:
            row[f"{k}_plus_quant_ms"] = med[k] + row["quantize_ms"]
            row[f"{k}_plus_quant_speed_vs_numpy_fp32"] = base / row[f"{k}_plus_quant_ms"]
    return row


def environment():
    env = {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
    }
    try:
        cfg = np.show_config(mode="dicts")
        env["numpy_blas"] = cfg.get("Build Dependencies", {}).get("blas", {})
        env["simd_found"] = cfg.get("SIMD Extensions", {}).get("found", [])
    except Exception as e:  # noqa: BLE001
        env["numpy_config_error"] = repr(e)
    try:
        import torch

        env["torch"] = torch.__version__
        env["torch_threads"] = torch.get_num_threads()
        env["torch_cpu_capability"] = torch.backends.cpu.get_cpu_capability()
        env["torch_mkldnn"] = torch.backends.mkldnn.is_available()
    except Exception as e:  # noqa: BLE001
        env["torch_error"] = repr(e)
    try:
        import onnxruntime as ort

        env["onnxruntime"] = ort.__version__
    except Exception as e:  # noqa: BLE001
        env["onnxruntime_error"] = repr(e)
    return env


def save_csv(rows, path):
    keys = sorted({k for r in rows for k in r["median_ms"]})
    cols = ["N"] + [f"{k}_ms" for k in keys] + ["quantize_ms"] + [f"{k}_speed_vs_numpy_fp32" for k in keys] + [
        "torch_int8_plus_quant_ms",
        "ort_int8_plus_quant_ms",
        "nmae_per_tensor_percent",
        "nmae_per_channel_percent",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow(
                [r["n"]]
                + [r["median_ms"].get(k, "") for k in keys]
                + [r["quantize_ms"]]
                + [r["speed_vs_numpy_fp32"].get(k, "") for k in keys]
                + [
                    r.get("torch_int8_plus_quant_ms", ""),
                    r.get("ort_int8_plus_quant_ms", ""),
                    r["nmae_per_tensor_percent"],
                    r["nmae_per_channel_percent"],
                ]
            )


class Tee:
    """화면 출력과 run_log.txt 저장을 동시에 한다."""

    def __init__(self, path):
        self.console = sys.stdout
        self.file = open(path, "w", encoding="utf-8")

    def write(self, text):
        self.console.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.console.flush()
        self.file.flush()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", type=int, default=[256, 512, 1024, 2048, 4096])
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--seed", type=int, default=SEED_DEFAULT)
    p.add_argument("--numpy-int-max", type=int, default=512, help="NumPy INT32 일반 루프를 측정할 최대 N")
    p.add_argument("--outdir", type=Path, default=Path("results"))
    a = p.parse_args()

    a.outdir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(a.outdir / "run_log.txt")
    env = environment()
    env.update({"seed": a.seed, "repeats": a.repeats, "sizes": a.sizes})
    (a.outdir / "environment.json").write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(env, ensure_ascii=False, indent=2))

    rows = []
    for n in a.sizes:
        print(f"N={n} 측정 중...", flush=True)
        try:
            r = run_case(n, a.repeats, a.seed, a.numpy_int_max)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            continue
        rows.append(r)
        (a.outdir / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        line = ", ".join(f"{k}={v:.3f}ms" for k, v in r["median_ms"].items())
        print(f"  {line}, quant={r['quantize_ms']:.3f}ms")
        print(f"  NMAE per-tensor={r['nmae_per_tensor_percent']:.4f}%  per-channel={r['nmae_per_channel_percent']:.4f}%")
        if r["errors"]:
            print(f"  실행 못 한 경로: {r['errors']}")
    save_csv(rows, a.outdir / "results.csv")
    print(f"저장: {a.outdir / 'results.json'}, {a.outdir / 'results.csv'}")


if __name__ == "__main__":
    main()
