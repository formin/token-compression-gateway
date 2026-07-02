# 실제 과제 정확도 측정 (로컬 LLM)

로컬 모델 **google/gemma-3-4b**(LM Studio, OpenAI 호환 API)로 압축 on/off가 실제 정답에 미치는 영향을 측정했다.
유료 API가 아니라 로컬 추론이며, 소형 모델 속도를 고려해 표본을 작게 두었다(방향성·상대 비교 목적).

## 1) GSM8K 정답률 (n=16, temperature=0)

| 조건 | 정답률 | 토큰 절감 |
|---|---:|---:|
| baseline(원문) | 0.438 | 0.00% |
| naive 압축(가드 없음) | 0.062 | 32.73% |
| **가드 압축** | **0.312** | 40.88% |

- 기대: naive 압축은 숫자 파괴로 정답률이 baseline보다 하락, 가드 압축은 숫자 보존으로 baseline에 근접.

## 2) HotpotQA EM/F1 (n=8, keep k=4/10문단, temperature=0)

| 컨텍스트 | EM | F1 | 컨텍스트 토큰 |
|---|---:|---:|---:|
| full(10문단) | 0.500 | 0.571 | 1640 |
| **IG 선별(4문단)** | 0.500 | 0.571 | 863 |

- IG 선별은 컨텍스트 토큰을 **47.4%** 줄이면서 EM/F1을 측정. full 대비 정확도 변화로 보존 여부를 판단한다.

## 재현
```bash
python prototype/benchmark/fetch_datasets.py
# LM Studio에서 모델 로드 후 로컬 서버 실행(http://127.0.0.1:1234)
WORKERS=2 TIMEOUT=600 python prototype/benchmark/accuracy_benchmark.py 16 8
```

## 한계
- 소형 로컬 모델(google/gemma-3-4b)과 작은 표본에 의한 측정으로, 절대 정확도가 아니라 압축 조건 간 상대 비교가 목적이다.
- temperature=0이나 백엔드 비결정성으로 실행 간 미세한 변동이 있을 수 있다. 대형 모델·대표본 확장은 향후 과제.
