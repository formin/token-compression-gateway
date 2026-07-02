# 소규모 재현 실험 결과

본 실험은 외부 LLM API 없이 fixture 기반으로 수행한 smoke benchmark다. 목적은 절대 성능 수치가 아니라, 토큰 절감 방식별 보존 가드가 어떤 위험을 차단하는지 재현 가능하게 보이는 것이다.

| Scenario | Method | Before | After | Saved | Quality | Instruction survival | Retrieval |
|---|---:|---:|---:|---:|---|---:|---|
| tool-output | baseline | 222 | 222 | 0.00% | preserved | - | no |
| tool-output | rtk-style | 222 | 108 | 51.35% | preserved | - | no |
| rag-context | baseline | 444 | 444 | 0.00% | preserved | - | no |
| rag-context | headroom-style-ccr | 444 | 257 | 42.12% | preserved | - | yes |
| case-safe-log | baseline | 29 | 29 | 0.00% | preserved | 1.00 | no |
| case-safe-log | naive-prompt-compression | 29 | 22 | 24.14% | risk | 0.67 | no |
| case-safe-log | guarded-prompt-compression | 29 | 29 | 0.00% | preserved | 0.67 | no |
| case-risky-code | baseline | 30 | 30 | 0.00% | preserved | 1.00 | no |
| case-risky-code | naive-prompt-compression | 30 | 24 | 20.00% | risk | 0.67 | no |
| case-risky-code | guarded-prompt-compression | 30 | 30 | 0.00% | preserved | 0.67 | no |

## 해석
- RTK식 tool-output 요약은 실패/경고 중심으로 로그를 줄여 품질 위험 없이 큰 폭의 토큰 절감을 보였다.
- Headroom식 RAG 요약은 오류/위험 chunk를 보존하고 나머지는 CCR로 복원 가능하게 남겨 절감과 복구 경로를 동시에 제공했다.
- guarded prompt compression은 instruction survival이 0.80 미만이면 원문으로 후퇴해, 명령어 파괴형 압축을 차단했다.

## 재현
```bash
uv run experiments/token_efficiency_sim.py
```
