import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np


def symmetric_quantize(matrix):
    max_value = float(np.max(np.abs(matrix)))
    if max_value == 0:
        scale = 1.0
    else:
        scale = max_value / 127.0

    quantized = np.round(matrix / scale)
    quantized = np.clip(quantized, -127, 127).astype(np.int8)
    return quantized, scale


def normalized_mean_absolute_error(reference, estimate):
    mean_reference = float(np.mean(np.abs(reference)))
    if mean_reference == 0:
        if np.array_equal(reference, estimate):
            return 0.0
        return float("inf")

    mean_error = float(np.mean(np.abs(estimate - reference)))
    return mean_error / mean_reference * 100.0


def run_test(n, repeats, seed):
    random = np.random.default_rng(seed + n)
    matrix_a = random.standard_normal((n, n), dtype=np.float32)
    matrix_b = random.standard_normal((n, n), dtype=np.float32)

    quantized_a, scale_a = symmetric_quantize(matrix_a)
    quantized_b, scale_b = symmetric_quantize(matrix_b)
    int_a = quantized_a.astype(np.int32)
    int_b = quantized_b.astype(np.int32)

    # 첫 실행은 준비 과정의 영향을 받을 수 있어서 측정값에서 제외한다.
    matrix_a @ matrix_b
    int_a @ int_b

    float_times = []
    int_times = []
    float_result = None
    int_result = None

    for trial in range(repeats):
        # 항상 같은 연산이 먼저 실행되지 않도록 순서를 번갈아 바꿨다.
        if trial % 2 == 0:
            start = time.perf_counter()
            float_result = matrix_a @ matrix_b
            float_times.append((time.perf_counter() - start) * 1000)

            start = time.perf_counter()
            int_result = int_a @ int_b
            int_times.append((time.perf_counter() - start) * 1000)
        else:
            start = time.perf_counter()
            int_result = int_a @ int_b
            int_times.append((time.perf_counter() - start) * 1000)

            start = time.perf_counter()
            float_result = matrix_a @ matrix_b
            float_times.append((time.perf_counter() - start) * 1000)

    dequantized = int_result.astype(np.float32) * (scale_a * scale_b)
    error = normalized_mean_absolute_error(float_result, dequantized)
    float_median = float(np.median(float_times))
    int_median = float(np.median(int_times))

    return {
        "n": n,
        "float32_trials_ms": float_times,
        "int8_to_int32_trials_ms": int_times,
        "float32_median_ms": float_median,
        "int8_to_int32_median_ms": int_median,
        "float32_over_int_path_speed_ratio": float_median / int_median,
        "int_path_over_float32_slowdown": int_median / float_median,
        "nmae_percent": error,
        "scale_a": scale_a,
        "scale_b": scale_b,
    }


def save_csv(results, output_path):
    columns = [
        "N",
        "float32_median_ms",
        "int8_to_int32_median_ms",
        "float32_over_int_path_speed_ratio",
        "int_path_over_float32_slowdown",
        "nmae_percent",
        "float32_trials_ms",
        "int8_to_int32_trials_ms",
    ]

    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for result in results:
            writer.writerow(
                [
                    result["n"],
                    result["float32_median_ms"],
                    result["int8_to_int32_median_ms"],
                    result["float32_over_int_path_speed_ratio"],
                    result["int_path_over_float32_slowdown"],
                    result["nmae_percent"],
                    json.dumps(result["float32_trials_ms"]),
                    json.dumps(result["int8_to_int32_trials_ms"]),
                ]
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[64, 128, 256, 512, 1024, 2048],
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--outdir", type=Path, default=Path("results"))
    args = parser.parse_args()

    if args.repeats < 1 or any(size < 1 for size in args.sizes):
        raise ValueError("행렬 크기와 반복 횟수는 1 이상이어야 합니다.")

    args.outdir.mkdir(parents=True, exist_ok=True)
    environment = {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
    }
    (args.outdir / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    results = []
    for n in args.sizes:
        result = run_test(n, args.repeats, args.seed)
        results.append(result)

        # 큰 행렬에서 시간이 오래 걸려도 끝난 구간까지는 남도록 매번 저장한다.
        (args.outdir / "results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print(
            f"N={n}: float32={result['float32_median_ms']:.4f} ms, "
            f"INT8->INT32={result['int8_to_int32_median_ms']:.4f} ms, "
            f"NMAE={result['nmae_percent']:.4f}%"
        )

    save_csv(results, args.outdir / "results.csv")


if __name__ == "__main__":
    main()
