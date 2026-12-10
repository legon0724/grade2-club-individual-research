# CPU INT8 Follow-up Experiment (follow-up to the club individual research)

[한국어](README.md) | **English** | [日本語](README.ja.md)

## Background (why this follow-up)
- 2026-08-12 experiment: the NumPy INT32 generic-loop path was up to 1072.77× slower than float32. The cause was **inferred** to be "the absence of an optimized execution path for integer matrix multiplication", and the report's "further questions" section listed: "How does the speed relationship change with dedicated INT8 instructions or optimized libraries such as oneDNN?", "How much does per-channel quantization reduce NMAE?", and "Where is the break-even point once quantization and dequantization time are included?"
- 2026-10-26 CoMPaSS DGX measurement: on a GPU with a dedicated INT8 kernel, the result was reversed. However, because the hardware itself was different, it was not possible to separate whether the difference came from hardware or from the software path.
- This follow-up: on **the same PC with the same inputs (seed 20260812+N)**, only the execution path is changed, to test the inference above directly and answer the three open questions. The 8/12 data are preserved as they are (`results_20260812/`, `rerun_20261013/`); this experiment is an additional measurement, not a re-measurement replacing them.

## What is tested
In the 8/12 experiment, integer matrix multiplication was done with a NumPy INT32 generic loop and was up to 1072.77× slower than float32.
This time, on **the same PC with the same inputs** (seed 20260812+N, same NumPy random generator), we check whether the result changes when an optimized INT8 path is used.

| Path | Description |
|---|---|
| numpy_fp32 | NumPy float32 (OpenBLAS), the 8/12 baseline path |
| numpy_int32 | NumPy INT32 generic loop, the 8/12 integer path (N≤512 only, for re-confirmation) |
| torch_fp32 | PyTorch float32 (CPU) |
| torch_int8 | PyTorch `torch._int_mm` (INT8 input, INT32 output) |
| ort_int8 | ONNX Runtime `MatMulInteger` (INT8 input, INT32 output) |

Also measured: input quantization time (per-tensor, A and B), per-tensor vs per-channel NMAE.
Whether each integer result exactly matches the exact integer matrix product (`int_result_exact`) is also recorded.

## Run
Double-click `실험_실행.bat` ("run experiment"). It creates a virtual environment (.venv), installs packages, runs the measurement, and draws the figures automatically.

Manual run:
```
python -m pip install -r requirements.txt
python cpu_int8_followup.py --outdir results
python make_followup_figures.py --results results/results.json --outdir results
```

## Output files (results/)
environment.json, results.json, results.csv, run_log.txt (full console output), followup_summary.png

## Results (2026-12-10 17:04, same Windows 11 PC, AMD, 12 logical CPUs)
Environment: Python 3.12.14, NumPy 2.5.5 (OpenBLAS 0.3.34), PyTorch 2.15.0+cpu (AVX512), ONNX Runtime 1.32.0. Median of 7 runs (ms).

| N | NumPy fp32 | NumPy INT32 loop | PyTorch fp32 | PyTorch INT8 | ORT INT8 | Input quantization | NMAE per-tensor | NMAE per-channel |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.510 | 20.022 | 0.511 | 0.271 | 2.024 | 0.108 | 1.4069% | 0.9900% |
| 512 | 2.322 | 168.772 | 0.933 | 0.237 | 17.752 | 2.004 | 1.5740% | 1.0480% |
| 1024 | 9.616 | – | 9.562 | 1.875 | 104.497 | 8.012 | 1.6798% | 1.1101% |
| 2048 | 47.935 | – | 43.072 | 10.137 | 722.012 | 38.509 | 1.6799% | 1.1638% |
| 4096 | 233.715 | – | 307.257 | 80.271 | 5372.121 | 117.723 | 1.7440% | 1.2238% |

1. **The inputs are confirmed identical to 8/12**: per-tensor NMAE matches the 8/12 original to 4 decimal places (N=256–2048). Every integer path produced exactly the exact integer matrix product (`int_result_exact`).
2. **An optimized INT8 path is fast even on the same CPU**: PyTorch `torch._int_mm` was 1.88–9.80× faster than NumPy float32 and 1.88–5.10× faster than PyTorch's own float32. Meanwhile the NumPy INT32 generic loop was still 39–73× slower. The inference that the 8/12 result was caused by the "execution path" rather than by "integer arithmetic itself" was confirmed on the same hardware.
3. **Including quantization time almost eliminates the benefit**: PyTorch INT8 + input quantization (NumPy) was 0.97–1.35× vs NumPy float32. This is the same trend as in the DGX measurement (CoMPaSS).
4. **The name "INT8" alone does not make it fast**: ONNX Runtime `MatMulInteger` (INT8×INT8) was 4–23× slower than NumPy float32. Even for the same INT8 operation, the result is opposite depending on which kernel is selected. The cause (e.g., whether no optimized kernel exists for this data-type combination) was not confirmed, since no profiling was done.
5. **Per-channel quantization reduced error by about 30%**: 1.41–1.74% → 0.99–1.22%.

Limitations: results from a single run on one PC. At small sizes, threading and measurement variance are large (e.g., PyTorch INT8 at N=512 measured shorter than at N=256). NumPy and OpenBLAS versions differ from 8/12, so NumPy float32 times are not compared directly with the 8/12 values. Quantization was measured only with a single NumPy implementation.
