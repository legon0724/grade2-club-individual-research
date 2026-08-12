# 고2 동아리 개인 탐구

## INT8 양자화가 행렬곱 연산 속도와 정확도에 미치는 실제 영향

float32 행렬곱과 **INT8 대칭 양자화 후 INT32 누산 행렬곱**을 범용 CPU에서 직접 실행하여 속도와 정확도를 비교한 탐구입니다.

## 핵심 결과

2026년 8월 12일, Windows 11 / 12 logical CPUs / Python 3.12.13 / NumPy 2.3.5 / OpenBLAS 0.3.30 환경에서 각 조건을 5회 측정하고 중앙값을 사용했습니다.

| N | float32 중앙값 (ms) | INT8→INT32 중앙값 (ms) | 정수 경로의 지연 배율 | NMAE (%) |
|---:|---:|---:|---:|---:|
| 64 | 0.0051 | 0.1089 | 21.35× | 1.1519 |
| 128 | 0.0963 | 1.2468 | 12.95× | 1.2549 |
| 256 | 0.1975 | 11.9700 | 60.61× | 1.4069 |
| 512 | 0.9003 | 167.7405 | 186.32× | 1.5740 |
| 1024 | 4.6790 | 4,154.6555 | 887.94× | 1.6798 |
| 2048 | 36.1914 | 38,825.1318 | 1,072.77× | 1.6799 |

![실험 결과 요약](figures/results_summary.png)

이번 환경에서는 INT8→INT32 경로가 float32보다 빨라지지 않았습니다. float32 행렬곱은 NumPy가 연결된 OpenBLAS의 최적화 경로를 활용하지만, 이 실험의 정수 행렬곱은 같은 수준의 가속을 받지 못한 것으로 해석할 수 있습니다. 따라서 **낮은 비트폭만으로 속도 향상이 자동으로 생기는 것은 아니며, 이를 지원하는 전용 하드웨어와 최적화된 실행 경로가 함께 필요하다**는 결론을 얻었습니다.

이 결론은 “INT8은 항상 느리다”는 뜻이 아닙니다. 위 표는 이 저장소에 기록된 CPU·NumPy 실행 환경에서만 성립합니다.

## 실험 방법

1. 표준정규분포의 float32 행렬 A, B를 고정 시드로 생성합니다.
2. float32 기준 결과 `A @ B`를 계산합니다.
3. 각 입력을 텐서별 대칭 양자화하여 `[-127, 127]` 범위의 INT8로 변환합니다.
4. 오버플로를 피하기 위해 INT32로 형변환한 뒤 행렬곱을 수행합니다.
5. 두 경로를 각각 워밍업한 뒤 5회 교차 측정하여 중앙값을 구합니다.
6. 정확도는 다음 정규화 평균 절대오차(NMAE)로 계산합니다.

```text
NMAE(%) = mean(|역양자화 결과 - float32 결과|)
          / mean(|float32 결과|) × 100
```

N=2048에서도 누산의 이론적 최댓값 `2048 × 127² = 33,032,192`는 INT32 최댓값보다 작아, 이 설정에서는 누산 오버플로가 발생하지 않습니다.

## 실행

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python experiment.py --outdir results
python make_figures.py --results results/results.json --outdir figures
python -m unittest discover -s tests -v
```

전체 기본 실험은 N=2048 정수 행렬곱 때문에 환경에 따라 수 분 이상 걸릴 수 있습니다. 빠른 동작 확인은 다음처럼 실행합니다.

```bash
python experiment.py --sizes 64 128 256 --repeats 3 --outdir quick_results
```

## 저장소 구성

- `experiment.py`: 양자화, 벤치마크, 오차 계산, 환경 기록
- `make_figures.py`: 저장된 JSON 결과로 그래프 생성
- `results/`: 실제 실행의 5회 원자료, 중앙값, 환경 정보
- `figures/`: 실제 결과 그래프
- `report/`: 제출용 탐구 보고서 PDF와 본문
- `tests/`: 양자화 범위와 계산식 검증

## 한계와 후속 탐구

- 하나의 CPU·OS·NumPy 환경에서만 측정했습니다.
- 입력 분포는 표준정규분포이며, 실제 신경망의 가중치·활성값 분포와 다를 수 있습니다.
- 전체 모델 추론, 메모리 사용량, 전력 소비는 측정하지 않았습니다.
- GPU/DGX 결과를 이 CPU 탐구 결과에 섞지 않았습니다.

후속 탐구에서는 PyTorch 또는 TensorRT의 실제 INT8 지원 경로가 있는 GPU에서 별도 대조실험을 하고, `torch.cuda.synchronize()` 등 GPU 측정 조건을 지켜 CPU 결과와 구분해 비교할 수 있습니다.
