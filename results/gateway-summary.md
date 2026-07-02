# 게이트웨이 프로토타입 통합 데모 결과

`prototype/run_gateway.py`가 4층(입력압축·컨텍스트선별·캐시재사용·출력·라우팅) + 보존 가드 + CCR을
하나의 세션에 통합 적용한 결과다. 외부 LLM API 없이 결정론적으로 재현된다.

## 요청별 결합 절감 (입력압축 L1 + 컨텍스트선별 L2 + 출력·라우팅 L4)

| # | 질의(요지) | 라우팅 | 입력 전→후 | 출력 전→후 | 총 절감 | 가드후퇴 | 복원가능chunk |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | summarize the auth login error | small-model | 109→36 | 200→40 | 75.40% | 0 | 4 |
| 2 | prove step by step why the null pointer … | large-model | 98→32 | 200→200 | 22.15% | 0 | 4 |
| 3 | list the deprecated config keys | small-model | 94→55 | 200→40 | 67.69% | 1 | 3 |

## L3 캐시 재사용(세션 내 반복 시스템 프롬프트)

- 반복 프리픽스 정가 청구(naive): 467 토큰
- 캐시 재사용 청구(billed, read 0.1×): 210 토큰
- **L3 절감: 55.03%** (출력 중립이므로 정확도 무해)

## CCR 가역 복원 데모
- 가지치기된 chunk `c2`를 CCR에서 복원: "the framework was released in 2019 and has a large community"

## 해석
- 저난이도 질의는 L4에서 조기종료(small-model)로 라우팅되어 출력 토큰이 크게 준다.
- 고난이도(다단계 추론) 질의는 large-model 전체추론으로 라우팅되어 출력은 보존하되, 입력은 여전히 압축된다.
- 명령어 세그먼트('return only valid json…')는 가드가 필수어를 보존해 명령어 파괴를 차단한다.
- 위험(오류/보안) chunk는 항상 보존되고, 저위험 chunk는 CCR 식별자로 대체되어 필요 시 복원된다.
- 반복 시스템 프롬프트는 L3 캐시로 재계산 없이 재사용된다.

## 재현
```bash
python prototype/run_gateway.py        # 결과 생성
python prototype/tests/test_gateway.py # 불변식 테스트
```
