#!/usr/bin/env python
"""게이트웨이 프로토타입 데모 러너(재현 가능).

외부 LLM API 없이, 대표적인 세션(반복 시스템 프롬프트 + 저난이도/고난이도 질의 +
RAG 컨텍스트)을 게이트웨이에 통과시켜 4층 결합 절감·보존 가드·CCR 복원·캐시 재사용을
보인다. 결과를 `results/gateway-demo.json`과 `results/gateway-summary.md`에 고정한다.

실행:
    python prototype/run_gateway.py
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

from token_gateway.gateway import Gateway, Request, Segment
from token_gateway.layers import Passage

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results"

SYSTEM_PREFIX = (
    "You are a senior software engineering assistant. Follow the project conventions, "
    "prefer minimal diffs, cite file paths, and never invent APIs. " * 4
)


def build_session() -> list[Request]:
    rag = [
        Passage(id="c1", text="error: NullPointerException thrown in AuthHandler.login at line 88", is_risky=True),
        Passage(id="c2", text="the framework was released in 2019 and has a large community", is_risky=False),
        Passage(id="c3", text="marketing overview describing the product roadmap for next year", is_risky=False),
        Passage(id="c4", text="warning: deprecated config key 'legacy_mode' will be removed soon", is_risky=False),
        Passage(id="c5", text="generic informational filler paragraph with no query relevance", is_risky=False),
    ]
    return [
        # 저난이도: 요약 → L4 조기종료(small model)
        Request(
            query="summarize the auth login error",
            system_prefix=SYSTEM_PREFIX,
            segments=[
                Segment(
                    text="please summarize the following verbose build and test output for the user",
                    declared_type="natural",
                    required_terms=["summarize", "build", "test", "output"],
                ),
                Segment(
                    text="return only valid json without markdown fences",
                    declared_type="instruction",
                    required_terms=["return", "valid", "json"],
                ),
            ],
            passages=rag,
        ),
        # 고난이도: 다단계 추론 → L4 전체추론(large model), 입력은 여전히 압축
        Request(
            query="prove step by step why the null pointer occurs and compute the fix impact on 3 modules",
            system_prefix=SYSTEM_PREFIX,
            segments=[
                Segment(
                    text="analyze the stack trace carefully and reason about the root cause in detail",
                    declared_type="natural",
                    required_terms=["stack", "trace", "root", "cause"],
                ),
            ],
            passages=rag,
        ),
        # 반복 질의: 동일 시스템 프롬프트 → L3 캐시 재사용
        Request(
            query="list the deprecated config keys",
            system_prefix=SYSTEM_PREFIX,
            segments=[
                Segment(
                    text="show the deprecated configuration keys that will be removed",
                    declared_type="natural",
                    required_terms=["deprecated", "config", "keys"],
                ),
            ],
            passages=rag,
        ),
    ]


def report_to_row(idx: int, report) -> dict:
    return {
        "request": idx,
        "query": report.query,
        "route": report.route,
        "input_before": report.input_tokens_before,
        "input_after": report.input_tokens_after,
        "output_before": report.output_tokens_before,
        "output_after": report.output_tokens_after,
        "total_before": report.total_before,
        "total_after": report.total_after,
        "combined_savings_pct": report.combined_savings_pct,
        "guard_backoffs": report.guard_backoffs,
        "retrievable_chunks": report.retrievable_chunks,
        "segment_policies": report.segment_policies,
    }


def main() -> None:
    gw = Gateway()
    session = build_session()
    rows = [report_to_row(i + 1, gw.process(req)) for i, req in enumerate(session)]

    cache = gw.cache_report()
    # CCR 복원 데모: 첫 요청에서 가지치기된 chunk 하나를 실제로 복원
    restored_example = None
    for pid in ("c2", "c3", "c5"):
        original = gw.retrieve(pid)
        if original is not None:
            restored_example = {"id": pid, "restored_text": original}
            break

    payload = {
        "requests": rows,
        "cache_l3": {
            "naive_tokens": cache.naive_tokens,
            "billed_tokens": cache.billed_tokens,
            "cache_read_ratio": cache.cache_read_ratio,
            "saved_pct": round((cache.naive_tokens - cache.billed_tokens) / cache.naive_tokens * 100, 2),
        },
        "ccr_restore_example": restored_example,
    }

    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / "gateway-demo.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# 게이트웨이 프로토타입 통합 데모 결과",
        "",
        "`prototype/run_gateway.py`가 4층(입력압축·컨텍스트선별·캐시재사용·출력·라우팅) + 보존 가드 + CCR을",
        "하나의 세션에 통합 적용한 결과다. 외부 LLM API 없이 결정론적으로 재현된다.",
        "",
        "## 요청별 결합 절감 (입력압축 L1 + 컨텍스트선별 L2 + 출력·라우팅 L4)",
        "",
        "| # | 질의(요지) | 라우팅 | 입력 전→후 | 출력 전→후 | 총 절감 | 가드후퇴 | 복원가능chunk |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        q = r["query"][:40] + ("…" if len(r["query"]) > 40 else "")
        lines.append(
            f"| {r['request']} | {q} | {r['route']} | "
            f"{r['input_before']}→{r['input_after']} | {r['output_before']}→{r['output_after']} | "
            f"{r['combined_savings_pct']:.2f}% | {r['guard_backoffs']} | {r['retrievable_chunks']} |"
        )
    c = payload["cache_l3"]
    lines += [
        "",
        "## L3 캐시 재사용(세션 내 반복 시스템 프롬프트)",
        "",
        f"- 반복 프리픽스 정가 청구(naive): {c['naive_tokens']} 토큰",
        f"- 캐시 재사용 청구(billed, read {c['cache_read_ratio']}×): {c['billed_tokens']} 토큰",
        f"- **L3 절감: {c['saved_pct']:.2f}%** (출력 중립이므로 정확도 무해)",
        "",
        "## CCR 가역 복원 데모",
    ]
    if restored_example:
        lines.append(
            f"- 가지치기된 chunk `{restored_example['id']}`를 CCR에서 복원: "
            f"\"{restored_example['restored_text']}\""
        )
    else:
        lines.append("- (이번 세션에서는 복원 대상 chunk가 없었다)")
    lines += [
        "",
        "## 해석",
        "- 저난이도 질의는 L4에서 조기종료(small-model)로 라우팅되어 출력 토큰이 크게 준다.",
        "- 고난이도(다단계 추론) 질의는 large-model 전체추론으로 라우팅되어 출력은 보존하되, 입력은 여전히 압축된다.",
        "- 명령어 세그먼트('return only valid json…')는 가드가 필수어를 보존해 명령어 파괴를 차단한다.",
        "- 위험(오류/보안) chunk는 항상 보존되고, 저위험 chunk는 CCR 식별자로 대체되어 필요 시 복원된다.",
        "- 반복 시스템 프롬프트는 L3 캐시로 재계산 없이 재사용된다.",
        "",
        "## 재현",
        "```bash",
        "python prototype/run_gateway.py        # 결과 생성",
        "python prototype/tests/test_gateway.py # 불변식 테스트",
        "```",
        "",
    ]
    (RESULT_DIR / "gateway-summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote results/gateway-demo.json and results/gateway-summary.md")
    for r in rows:
        print(f"  req{r['request']}: {r['route']:>12} total {r['total_before']}→{r['total_after']} ({r['combined_savings_pct']}%)")
    print(f"  L3 cache: {c['naive_tokens']}→{c['billed_tokens']} ({c['saved_pct']}%)")


if __name__ == "__main__":
    main()
