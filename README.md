# Token Compression Gateway — Reproduction Package

보존 신호 기반 콘텐츠 인지 적응형 다층 토큰 압축 게이트웨이
(A Preservation-Signal-Guided, Content-Aware Adaptive Multi-Layer Token Compression Gateway for Large Language Models)

한국정보기술학회논문지(JKIIT) 투고 논문(수정본)의 실험(4.3~4.6절)을 재현하기 위한 소스 코드와 데이터입니다.

## 시연 영상 (Demo Video)

[![Reproduction Demo](https://img.youtube.com/vi/BZYsRWB2yuM/hqdefault.jpg)](https://youtu.be/BZYsRWB2yuM)

- 재현 절차(4.3~4.6절) 전체 시연: https://youtu.be/BZYsRWB2yuM (2분 36초)

## 환경
- Python 3.11+ (표준 라이브러리만 사용; 외부 LLM API 불필요)
- 4.6절(실제 모델 정확도)만 로컬 LLM 서버 필요 (LM Studio, OpenAI 호환 API, 기본 `http://127.0.0.1:1234`)

## 재현 방법

### 1. 소규모 재현 실험 (논문 4.3절, 표 1)
```bash
python experiments/token_efficiency_sim.py
```
- 고정 입력(fixtures)으로 도구 출력 요약(L1), CCR 기반 컨텍스트 선별(L2), 보존 가드 on/off를 비교합니다.
- 결과: `results/experiment-results.json`, `results/summary.md`

### 2. 통합 게이트웨이 프로토타입 (논문 4.4절, 표 2)
```bash
python prototype/run_gateway.py        # 결정론적 데모 (반복 실행 시 동일 결과)
python prototype/tests/test_gateway.py # 7개 불변식 테스트
```
- 기능 분리형 4층(L1 입력 압축, L2 컨텍스트 선별, L3 캐시 재사용, L4 출력·라우팅)과
  보존 제약 기반 적응 가드, 콘텐츠 라우팅, CCR(Compress-Cache-Retrieve) 가역 저장의 참조 구현입니다.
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
# LM Studio에서 모델 로드 후 OpenAI 호환 서버 구동 (기본 http://127.0.0.1:1234)
WORKERS=2 TIMEOUT=600 python prototype/benchmark/accuracy_benchmark.py 48 24 20
```
- GSM8K(n=48) baseline/naive/guarded 정답률, HotpotQA(n=24) full/IG-선별 EM/F1,
  MBPP(n=20) Pass@1(생성 코드를 실제 테스트로 실행 채점)을 측정합니다.
- 위치 인자는 `gsm_n hotpot_n mbpp_n` 표본 수이며, 논문 수치는 48/24/20 기준입니다.
- 환경변수: `BASE_URL`(기본 `http://127.0.0.1:1234`), `MODEL`(기본 `google/gemma-3-4b`),
  `WORKERS`, `TIMEOUT`, `MAX_TOKENS_BOOST`(reasoning 모델용), `TAG`(결과 파일 접미사).
- 결과: `results/accuracy-results.json`, `results/accuracy-summary.md`
- 제2 모델 교차 검증(GSM8K n=12, reasoning 모델):
  `MODEL=google/gemma-4-26b-a4b MAX_TOKENS_BOOST=6 TAG=26b python prototype/benchmark/accuracy_benchmark.py 12 0 0`
  → `results/accuracy-results-26b.json`, `results/accuracy-summary-26b.md`
- CPU 전용 환경에서는 수 시간이 걸릴 수 있습니다(로컬 GPU 권장). 측정 목적은 절대 정확도가
  아니라 압축 조건 간 상대 비교이며, temperature=0이어도 백엔드 비결정성으로 실행 간 미세한
  변동이 있을 수 있습니다.

## 디렉터리 구조
```
experiments/   4.3절 소규모 재현 실험 + 고정 입력(fixtures)
prototype/     게이트웨이 참조 구현(token_gateway/), 테스트, 벤치마크 스크립트
results/       논문에 인용된 전체 실측 결과(JSON/Markdown)
```

## 라이선스
- [MIT License](LICENSE)

## 비고
- 벤치마크 원본 데이터(`prototype/benchmark/data/`)는 저장소에 포함하지 않으며,
  `fetch_datasets.py`로 동일 표본(고정 인덱스)을 재취득할 수 있습니다.
- 실측 결과 요약: naive 압축은 GSM8K 정답률을 붕괴시키고(0.500→0.167) MBPP Pass@1을
  저하시키는(0.700→0.550) 반면, 보존 가드는 MBPP에서 하락분 대부분을 회복하고(0.650)
  GSM8K에서는 가드로도 부족하여 압축 후퇴가 필요함을 보입니다. IG 컨텍스트 선별은
  HotpotQA 컨텍스트를 60.0% 줄이며 EM/F1 소폭 하락(0.500→0.458 / 0.595→0.511)에
  그칩니다. 보존 신호는 압축 위험을 줄이는 제어 변수이며 과제 성능을 무조건 보장하지
  않습니다 — 상세는 `results/accuracy-summary.md` 참조.
