# CPU INT8 후속 실험 (동아리 개인탐구 후속)

**한국어** | [English](README.en.md) | [日本語](README.ja.md)

## 실험 배경 (왜 후속 실험을 했나)
- 2026-08-12 실험: NumPy INT32 일반 루프 경로가 float32보다 최대 1072.77배 느렸다. 원인은 "정수 행렬곱에 최적화된 실행 경로가 없기 때문"으로 **추정**했고, 보고서의 '더 탐구하고 싶은 점'에 "전용 INT8 명령이나 oneDNN 같은 최적화 라이브러리를 쓰면 속도 관계가 어떻게 달라지는가?", "per-channel 양자화를 적용하면 NMAE가 얼마나 줄어드는가?", "양자화·역양자화 시간을 포함한 손익분기점은?"을 남겼다.
- 2026-10-26 CoMPaSS DGX 측정: INT8 전용 커널이 있는 GPU에서는 결과가 뒤집혔다. 그러나 장비 자체가 달라서, 차이가 하드웨어 때문인지 소프트웨어 경로 때문인지 분리되지 않았다.
- 이 후속 실험: **같은 PC, 같은 입력(시드 20260812+N)**에서 실행 경로만 바꿔, 위 추정을 직접 검증하고 남겨 둔 세 질문에 답한다. 8/12 데이터는 그대로 보존되어 있으며(`results_20260812/`, `rerun_20261013/`), 이 실험은 그것을 대체하는 재측정이 아니라 추가 측정이다.

## 무엇을 확인하나
8/12 실험에서는 NumPy INT32 일반 루프로 정수 행렬곱을 해서 float32보다 최대 1072.77배 느렸다.
이번에는 **같은 PC, 같은 입력**(시드 20260812+N, NumPy 난수 생성기 동일)으로
최적화된 INT8 경로를 쓰면 결과가 달라지는지 확인한다.

| 경로 | 설명 |
|---|---|
| numpy_fp32 | NumPy float32 (OpenBLAS), 8/12 기준 경로 |
| numpy_int32 | NumPy INT32 일반 루프, 8/12 정수 경로 (N≤512만, 재확인용) |
| torch_fp32 | PyTorch float32 (CPU) |
| torch_int8 | PyTorch `torch._int_mm` (INT8 입력, INT32 출력) |
| ort_int8 | ONNX Runtime `MatMulInteger` (INT8 입력, INT32 출력) |

추가 측정: 입력 양자화 시간(per-tensor, A·B), per-tensor vs per-channel NMAE.
정수 결과가 정확한 정수 행렬곱과 일치하는지(`int_result_exact`)도 함께 기록한다.

## 실행
`실험_실행.bat` 더블클릭. 가상환경(.venv) 생성 → 패키지 설치 → 측정 → 그래프 순서로 자동 진행된다.

수동 실행:
```
python -m pip install -r requirements.txt
python cpu_int8_followup.py --outdir results
python make_followup_figures.py --results results/results.json --outdir results
```

## 결과 파일 (results/)
environment.json, results.json, results.csv, run_log.txt(화면 출력 전체), followup_summary.png

## 결과 (2026-12-10 17:04, 같은 Windows 11 PC, AMD 12 논리 CPU)
환경: Python 3.12.14, NumPy 2.5.5(OpenBLAS 0.3.34), PyTorch 2.15.0+cpu(AVX512), ONNX Runtime 1.32.0. 7회 중앙값(ms).

| N | NumPy fp32 | NumPy INT32 루프 | PyTorch fp32 | PyTorch INT8 | ORT INT8 | 입력 양자화 | NMAE per-tensor | NMAE per-channel |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.510 | 20.022 | 0.511 | 0.271 | 2.024 | 0.108 | 1.4069% | 0.9900% |
| 512 | 2.322 | 168.772 | 0.933 | 0.237 | 17.752 | 2.004 | 1.5740% | 1.0480% |
| 1024 | 9.616 | – | 9.562 | 1.875 | 104.497 | 8.012 | 1.6798% | 1.1101% |
| 2048 | 47.935 | – | 43.072 | 10.137 | 722.012 | 38.509 | 1.6799% | 1.1638% |
| 4096 | 233.715 | – | 307.257 | 80.271 | 5372.121 | 117.723 | 1.7440% | 1.2238% |

1. **입력이 8/12과 동일함을 확인**: per-tensor NMAE가 8/12 원본과 소수점 4자리까지 같다(N=256~2048). 정수 결과는 모든 경로에서 정확한 정수 행렬곱과 일치했다(`int_result_exact`).
2. **같은 CPU에서도 최적화된 INT8 경로는 빠르다**: PyTorch `torch._int_mm`은 NumPy float32보다 1.88~9.80배, 같은 PyTorch의 float32보다 1.88~5.10배 빨랐다. 반면 NumPy INT32 일반 루프는 여전히 39~73배 느렸다. 8/12 결과의 원인을 "정수 연산 자체"가 아니라 "실행 경로"로 본 추정이 같은 하드웨어에서 확인되었다.
3. **양자화 시간을 포함하면 이점이 거의 사라진다**: PyTorch INT8 + 입력 양자화(NumPy)는 NumPy float32 대비 0.97~1.35배였다. DGX 측정(CoMPaSS)에서 본 것과 같은 경향이다.
4. **'INT8'이라는 이름만으로는 빠르지 않다**: ONNX Runtime `MatMulInteger`(INT8×INT8)는 NumPy float32보다 4~23배 느렸다. 같은 INT8 연산이라도 어떤 커널이 선택되느냐에 따라 결과가 정반대가 된다. 원인(예: 이 자료형 조합에 최적화 커널이 없는지)은 프로파일링하지 않아 확인하지 못했다.
5. **per-channel 양자화는 오차를 약 30% 줄였다**: 1.41~1.74% → 0.99~1.22%.

한계: 1대의 PC에서 1회 실행한 결과다. N=512에서 PyTorch INT8이 N=256보다 짧게 나오는 등 작은 크기에서는 스레드·측정 변동이 크다. NumPy·OpenBLAS 버전이 8/12과 달라 NumPy float32 시간은 8/12 값과 직접 비교하지 않는다. 양자화는 NumPy 단일 경로로만 측정했다.
