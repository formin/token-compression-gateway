# 제2 모델 교차 검증 (google/gemma-4-26b-a4b, reasoning 모델)

주 실험(`accuracy-summary.md`, Gemma 3 4B)의 GSM8K 결론이 더 큰 추론형 모델에서도 성립하는지
확인하는 소표본 교차 검증이다. GSM8K만 측정했다(HotpotQA/MBPP는 미실행).

## GSM8K 정답률 (n=12, temperature=0, MAX_TOKENS_BOOST=6)

| 조건 | 정답률 | 원시 카운트 | 토큰 절감 |
|---|---:|---:|---:|
| baseline(원문) | 0.667 | 8/12 | 0.00% |
| naive 압축(가드 없음) | 0.167 | 2/12 | 32.57% |
| 가드 압축 | 0.167 | 2/12 | 45.87% |

- 해석: 26B 추론형 모델은 기준선 정답률이 4B보다 높지만(0.667 vs 0.500), **압축 시에는 가드 여부와
  무관하게 0.167로 붕괴**한다. 단문 고밀도 추론에서 "필수어 보존만으로는 부족하며 압축 자체를
  후퇴시켜야 한다"는 주 실험의 결론이 **모델 규모·추론 방식과 무관하게 재현**된다.
- 주의: n=12 소표본이며, reasoning 모델은 생성 한도(1,320토큰) 내에서 사고를 마쳐야 하므로
  압축된(비문법적) 입력이 사고 길이를 늘려 한도 초과로 이어졌을 가능성도 배제할 수 없다.
  방향성 확인 목적의 보조 증거로만 사용한다.

## 재현
```bash
# LM Studio에서 google/gemma-4-26b-a4b 로드 후
TAG=26b MODEL=google/gemma-4-26b-a4b MAX_TOKENS_BOOST=6 WORKERS=2 TIMEOUT=1800 \
  python prototype/benchmark/accuracy_benchmark.py 12 0 0
```
