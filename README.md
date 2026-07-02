# Token Compression Gateway — Reproduction Package

성능 보존을 위한 콘텐츠 인지 적응형 다층 토큰 압축 게이트웨이
(A Performance-Preserving, Content-Aware Adaptive Multi-Layer Token Compression Gateway for Large Language Models)

한국정보기술학회논문지(JKIIT) 투고 논문의 실험(4.3~4.6절)을 재현하기 위한 소스 코드와 데이터입니다.

## 환경
- Python 3.11+ (표준 라이브러리만 사용; 외부 LLM API 불필요)
- 4.6절(실제 모델 정확도)만 로컬 LLM 서버 필요 (LM Studio, OpenAI 호환 API, 예: Gemma 3 4B)

## 재현 방법

### 1. 소규모 재현 실험 (논문 4.3절, 표 1)
```bash
python experiments/token_efficiency_sim.py
```
- 고정 입력(fixtures)으로 도구 출력 요약(L1), CCR 컨텍스트 라우팅(L2), 보존 가드 on/off를 비교합니다.
- 결과: `results/experiment-results.json`, `results/summary.md`

### 2. 통합 게이트웨이 프로토타입 (논문 4.4절, 표 2)
```bash
python prototype/run_gateway.py        # 결정론적 데모 (반복 실행 시 동일 결과)
python prototype/tests/test_gateway.py # 7개 불변식 테스트
```
- 직교 4층(L1 입력 압축, L2 컨텍스트 선별, L3 캐시 재사용, L4 출력·라우팅)과
  폐루프 보존 가드, 콘텐츠 라우팅, CCR 가역 저장의 참조 구현입니다.
- 결과: `results/gateway-demo.json`, `results/gateway-summary.md`

### 3. 공개 벤치마크 보존 신호 측정 (논문 4.5절, 표 3)
```bash
python prototype/benchmark/fetch_datasets.py   # GSM8K/MBPP/HotpotQA 표본 다운로드 (HuggingFace datasets-server)
python prototype/benchmark/run_benchmark.py
```
- LLM 채점 없이 정답 근거 보존율(HotpotQA supporting_facts), 숫자 보존율(GSM8K),
  명령어 생존율(MBPP)을 결정론적으로 측정합니다.
- 결과: `results/benchmark-results.json`, `results/benchmark-summary.md`

### 4. 실제 모델 과제 정확도 (논문 4.6절, 표 4)
```bash
# LM Studio에서 OpenAI 호환 서버 구동 후 (기본 http://127.0.0.1:1234)
python prototype/benchmark/accuracy_benchmark.py
```
- GSM8K(n=16) baseline/naive/guarded 정답률, HotpotQA(n=8) full/IG-선별 EM/F1을 측정합니다.
- 로컬 단일 GPU 기준 순차 실행 권장(전체 약 55분). 결과: `results/accuracy-results.json`, `results/accuracy-summary.md`

## 디렉터리 구조
```
experiments/   4.3절 소규모 재현 실험 + 고정 입력(fixtures)
prototype/     게이트웨이 참조 구현(token_gateway/), 테스트, 벤치마크 스크립트
results/       논문에 인용된 전체 실측 결과(JSON/Markdown)
```

## 비고
- 벤치마크 원본 데이터(`prototype/benchmark/data/`)는 저장소에 포함하지 않으며,
  `fetch_datasets.py`로 동일 표본(고정 인덱스)을 재취득할 수 있습니다.
- 본 저장소는 심사 기간 동안 비공개(private)로 유지되며, 게재 확정 시 공개 전환 예정입니다.
