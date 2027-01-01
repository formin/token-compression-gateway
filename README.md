# Token Compression Gateway — Reproduction Package

[![CI](https://github.com/formin/token-compression-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/formin/token-compression-gateway/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Demo Video](https://img.shields.io/badge/demo-YouTube-red)](https://youtu.be/3z4JjBJ-U4o)
[![Paper](https://img.shields.io/badge/JKIIT-accepted-blue)](#논문-및-인용-paper--citation)

보존 신호 기반 콘텐츠 인지 적응형 다층 토큰 압축 게이트웨이
(A Preservation-Signal-Guided, Content-Aware Adaptive Multi-Layer Token Compression Gateway for Large Language Models)

한국정보기술학회논문지(JKIIT) **게재 확정 논문**(2026-07-27 게재가능 판정·최종본 접수)의 실험(4.3~4.6절)을 재현하기 위한 소스 코드와 데이터입니다.
외부 패키지 의존성 없이 Python 표준 라이브러리만으로 동작하며, 모든 실험이 결정론적으로 재현됩니다.
2026 오픈소스 개발자대회(일반부문, 팀 토큰세이버) 출품작이기도 합니다.

## 시연 영상 (Demo Video)

[![Reproduction Demo](https://img.youtube.com/vi/3z4JjBJ-U4o/hqdefault.jpg)](https://youtu.be/3z4JjBJ-U4o)

- 재현 절차(4.3~4.6절) 전체 시연 — 2026-08 재검증판(RTX 5070 실기기 화면 라이브 녹화, 4.6절 라이브 실측·교차 환경 비교 포함): https://youtu.be/3z4JjBJ-U4o (2분 18초)
- 구판(2026-07, 투고 시점 기준): https://youtu.be/BZYsRWB2yuM (2분 36초)
- 오픈소스 개발자대회 시연 영상: https://youtu.be/YUEq6BgdTks

## 논문 및 인용 (Paper & Citation)

- 학회지: 한국정보기술학회논문지 (Journal of KIIT, pISSN 1598-8619, eISSN 2093-7571)
- 상태: **게재 확정** (2026-07-27 3차 심사 게재가능 판정, 최종논문 접수완료; 권·호·쪽수 등 서지 정보는 발행 후 갱신 예정)
- 제목: 보존 신호 기반 콘텐츠 인지 적응형 다층 토큰 압축 게이트웨이
  (A Preservation-Signal-Guided, Content-Aware Adaptive Multi-Layer Token Compression Gateway for Large Language Models)
- 저자: 김경민 (Gyeongmin Kim, [ORCID 0009-0008-7075-1455](https://orcid.org/0009-0008-7075-1455))

## 아키텍처

클라이언트와 LLM 사이에 놓이는 게이트웨이로, 기능 분리형 4층과 보존 제약 기반 적응 가드로 구성됩니다.
핵심은 "항상 압축"이 아니라 **보존 신호(명령어 생존율 Ψ·정보이득 IG·신뢰도)가 허용할 때만 압축**하고,
임계 미만이면 해당 층의 압축을 자동 후퇴시키는 폐루프 제어입니다.

```mermaid
flowchart LR
    C[클라이언트 요청] --> R{콘텐츠 라우터}
    R -->|코드 / JSON / 자연어 / 명령어| L1[L1 입력 압축]
    L1 --> L2["L2 컨텍스트 선별<br/>(정보이득 IG)"]
    L2 --> L3["L3 캐시 재사용<br/>(프리픽스 정렬)"]
    L3 --> L4["L4 출력·라우팅<br/>(난이도 기반)"]
    L4 --> M[LLM]
    G["보존 가드<br/>(Ψ · IG · 신뢰도)"] -. 임계 미만 시 압축 후퇴 .-> L1
    G -.-> L2
    G -.-> L4
    L2 <-. 가지치기 / 원문 복원 .-> S[("CCR 가역 저장")]
```

- **L1 입력 압축**: 세그먼트를 유형별로 분류 후 유형별 압축 정책 적용
- **L2 컨텍스트 선별**: RAG 문단을 단순 유사도가 아닌 생성기 정보이득(IG) 기준으로 선별
- **L3 캐시 재사용**: 반복 프리픽스 정렬로 캐시 적중률 향상 (출력 중립이므로 정확도 무해)
- **L4 출력·라우팅**: 난이도 기반 모델 라우팅과 신뢰도 기반 추론 길이 제어
- **CCR(Compress-Cache-Retrieve)**: 가지치기된 문단을 식별자로 대체 후 필요 시 원문 복원

## 빠른 시작 (라이브러리 사용 예시)

```python
import sys
sys.path.insert(0, "prototype")

from token_gateway.gateway import Gateway, Request, Segment
from token_gateway.layers import Passage

gw = Gateway()
report = gw.process(Request(
    query="summarize the auth login error",
    system_prefix="You are a helpful assistant. " * 8,
    segments=[
        Segment(
            text="please summarize the verbose build log for the user",
            declared_type="natural",
            required_terms=["summarize", "build", "log"],
        ),
    ],
    passages=[
        Passage(id="c1", text="error: NullPointerException in AuthHandler.login", is_risky=True),
        Passage(id="c2", text="the framework was released in 2019", is_risky=False),
    ],
))
print(report.route, report.combined_savings_pct, report.guard_backoffs)
print(gw.retrieve("c2"))  # CCR: 가지치기된 문단의 원문 복원
```

## 로컬 Chat Completions 프록시

이미 도구 호출을 사용하는 클라이언트라면 라이브러리를 직접 연결하지 않아도 된다.
저장소 루트에서 설치하고, 신뢰하는 모델 서버의 **API 기본 주소**와 자연어 검색 결과를
돌려주는 도구 이름을 지정한다. 프록시는 `127.0.0.1`에서만 수신한다.

```bash
python -m pip install .
token-gateway --upstream http://127.0.0.1:1234/v1 --compress-tool lookup --keep Jupiter
```

시스템 프록시를 사용한다면 기존 `NO_PROXY` 목록에 `127.0.0.1,localhost`를 추가한다.
클라이언트의 `base_url`을 `http://127.0.0.1:8080/v1`로 바꾼다. 모델 ID는 기존 값을 유지한다.
`POST /v1/chat/completions`에서 `lookup` 호출 ID와 일치하는 일반 텍스트 결과만
`Gateway.process`의 L1 압축 대상으로 삼는다. 예를 들어 `the result of the search for the name in a report is Jupiter`는
`result search name report Jupiter`가 된다. 사용자 질문, 시스템 지시, 다른 도구의 결과와
멀티모달 배열은 그대로 전송한다. 압축할 도구나 보존할 단어가 여러 개라면 해당 옵션을 반복한다.

외부 서버는 HTTPS를 사용한다. 예를 들어 Deftrouter를 이미 사용 중이라면 위 서버를 종료하고
`--upstream https://api.deftrouter.com/v1`로 다시 실행한다. 클라이언트에서 해당 서버 전용 키와
모델 ID(예: `google-gemini-3-5-flash`)를 지정한다. 프록시는 요청의 `Authorization`을
지정된 서버에 전달하며 `/chat/completions`를 한 번만 붙인다. 모델 호출에는 비용이 발생할 수 있다.
프록시가 리디렉션을 따르거나 재요청하지 않아도 SDK는 재시도할 수 있다. 중복 요청을 피하려면
클라이언트에서 자동 재시도를 끈다(OpenAI Python SDK의 경우 `max_retries=0`).

- 이 어댑터는 개인용 로컬 실험을 위한 것이다. 서버 주소를 확인한 뒤 키를 사용하고 포트를 공개하지 않는다.
  원래 설정으로 돌아가려면 클라이언트의 기본 주소와 키를 원래 값으로 복구한 뒤 프록시를 종료한다.
- 텍스트 분류는 휴리스틱이며 의미 보존을 보장하지 않는다. 코드, 수치, 오류 메시지나 원문이 중요한 도구는
  지정하지 않는다. `--keep`은 기존 보존 가드에 전달된다. 토큰 추정치가 줄지 않으면 원문을 유지한다.
- 일반 응답과 SSE 스트림을 지원한다. 요청은 길이가 명시된 JSON(최대 16 MiB)만 받는다.
  논문 재현 경로는 그대로이며, 실제 모델 응답이나 과금액을 예측하는 기능은 없다.

```bash
python -m unittest discover -s prototype/tests -p test_proxy.py
```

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
- 제2 환경 교차 재현(2026-08-01, RTX 5070 GPU + LM Studio):
  `TAG=rtx5070 python prototype/benchmark/accuracy_benchmark.py 48 24 20`
  → `results/accuracy-results-rtx5070.json`, `results/accuracy-summary-rtx5070.md` —
  MBPP Pass@1(0.700/0.550/0.650)과 HotpotQA IG 선별(EM 0.458/F1 0.511, 컨텍스트 60.0%↓)은
  수치까지 동일 재현, GSM8K는 백엔드 비결정성 범위에서 동일 경향
  (naive 붕괴 0.625→0.125, 가드 0.229 부분 회복) 재현.
- CPU 전용 환경에서는 수 시간이 걸릴 수 있습니다(로컬 GPU 권장). 측정 목적은 절대 정확도가
  아니라 압축 조건 간 상대 비교이며, temperature=0이어도 백엔드 비결정성으로 실행 간 미세한
  변동이 있을 수 있습니다.

### 5. GSM8K 문항별 사례 분석 (붕괴 메커니즘, 보조 자료)
```bash
python prototype/benchmark/gsm8k_case_study.py 16
```
- 4.6절과 동일 슬라이스에서 baseline 정답 문항이 naive 압축 후 오답으로 뒤집히는 과정을
  문항 단위로 기록합니다(삭제된 피연산자 숫자 추적, 증분 저장).
- n=16 실측: baseline 정답 8건 중 6건이 압축 후 오답 전환, 그중 3건은 피연산자 삭제,
  3건은 숫자가 남았는데도 관계어 손실만으로 붕괴 — 상세는 `results/gsm8k-case-study.md`.
- 결과: `results/gsm8k-case-study.json`, `results/gsm8k-case-study.md`

## 디렉터리 구조
```
experiments/   4.3절 소규모 재현 실험 + 고정 입력(fixtures)
prototype/     게이트웨이 참조 구현(token_gateway/), 테스트, 벤치마크 스크립트
results/       논문에 인용된 전체 실측 결과(JSON/Markdown)
```

## 로드맵

- **장문 벤치마크 확장**: LongBench급 장문 요약·QA에서 IG 선별과 가드의 성능 보존 검증
- **RTK·Headroom 연동 어댑터**: 셸 출력 압축(RTK)·컨텍스트 압축(Headroom) 등 기존
  오픈소스 절감 도구의 상위 제어 계층으로 결합
- **블랙박스 신뢰도 신호**: 결정론적 프록시 신호(IG·Ψ)를 모델 logit/신뢰도 기반 신호로 대체
- **API 프록시 패키징**: OpenAI 호환 프록시 서버 형태 배포와 pip 설치형 패키징

자세한 계획과 진행 상황은 [Issues](https://github.com/formin/token-compression-gateway/issues)에서 관리합니다.

## 기여하기

이슈 제보·기능 제안·PR을 환영합니다 — [CONTRIBUTING.md](CONTRIBUTING.md)를 참고해 주세요.
모든 PR은 CI(Python 3.11/3.12/3.13에서 불변식 테스트 + 재현 실험 자동 검증)를 통과해야 합니다.

## 라이선스
- [MIT License](LICENSE)

## 비고
- 벤치마크 원본 데이터(`prototype/benchmark/data/`)는 저장소에 포함하지 않으며,
  `fetch_datasets.py`로 동일 표본(고정 인덱스)을 재취득할 수 있습니다.
- 실측 결과 요약: naive 압축은 GSM8K 정답률을 붕괴시키고(0.500→0.167) MBPP Pass@1을
  저하시키는(0.700→0.550) 반면, 보존 가드는 MBPP에서 하락분 대부분을 회복하고(0.650)
  GSM8K에서는 가드로도 부족하여 압축 후퇴가 필요함을 보입니다. IG 컨텍스트 선별은
  HotpotQA 컨텍스트를 60.02% 줄이며 EM/F1 소폭 하락(0.500→0.458 / 0.595→0.511)에
  그칩니다. 보존 신호는 압축 위험을 줄이는 제어 변수이며 과제 성능을 무조건 보장하지
  않습니다 — 상세는 `results/accuracy-summary.md` 참조.
