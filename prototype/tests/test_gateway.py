#!/usr/bin/env python
"""게이트웨이 프로토타입 불변식 테스트(의존성 없이 실행 가능).

실행:  python prototype/tests/test_gateway.py
성공 시 "ALL PASSED"를 출력하고 종료코드 0, 실패 시 AssertionError로 비정상 종료.

검증하는 핵심 불변식:
  1. 안전성 하한: 명령어 밀집 세그먼트에서 가드는 Ψ<τ이면 원문으로 후퇴한다.
  2. 가드가 안전한 압축은 허용: 필수어 보존형 압축기에서는 절감이 발생한다.
  3. 보호 규칙: L2는 위험(오류/보안) 문단을 항상 보존한다.
  4. 가역성: 가지치기된 문단은 CCR로 복원 가능하다.
  5. 캐시 절감: 반복 프리픽스는 청구 토큰을 줄인다.
  6. 곱셈적 결합: 전체 게이트웨이 절감 > 단일 층 절감.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from token_gateway.ccr import ReversibleStore
from token_gateway.guard import GuardConfig, apply_with_guard
from token_gateway.layers import (
    Passage,
    importance_compressor,
    l1_input_compression,
    l2_context_selection,
    l3_cache_reuse,
)
from token_gateway.signals import instruction_survival
from token_gateway.gateway import Gateway, Request, Segment


def test_guard_backs_off_on_instruction_destruction() -> None:
    # 모든 단어가 필수인 명령어: 어떤 압축도 Ψ를 떨어뜨리므로 원문 후퇴해야 함
    text = "return only valid json without markdown fences"
    required = text.split()
    res = l1_input_compression(text, required, GuardConfig(threshold=0.8))
    assert res.decision.backed_off, "명령어 파괴 위험 시 후퇴해야 한다"
    assert res.text == text, "후퇴 시 원문을 유지해야 한다"
    assert res.tokens_after == res.tokens_before


def test_guard_fallback_to_original_on_destructive_compressor() -> None:
    # 필수어를 반드시 파괴하는 압축기: 어떤 압축비도 안전하지 않아 원문으로 후퇴해야 함
    def destructive(text: str, ratio: float) -> str:
        if ratio >= 1.0:
            return text
        words = text.split()
        return " ".join(words[: max(1, len(words) // 3)])  # 앞부분만 남겨 필수어(뒤) 파괴

    text = "context here then the mandatory keyword TARGETTOKEN"
    dec = apply_with_guard(
        text, destructive,
        lambda t: instruction_survival(t, ["targettoken"]),
        GuardConfig(threshold=0.8),
    )
    assert dec.backed_off, "안전한 압축이 없으면 원문으로 후퇴해야 한다"
    assert dec.text == text


def test_guard_allows_safe_compression() -> None:
    # 필수어는 소수, 나머지는 불용어/부가어 → 안전한 압축이 가능해야 함
    text = "please carefully compute the total sum of the given numbers 12 and 30"
    required = ["compute", "sum", "12", "30"]
    res = l1_input_compression(text, required, GuardConfig(threshold=0.8))
    assert res.tokens_after < res.tokens_before, "안전 구간에서는 절감이 발생해야 한다"
    assert instruction_survival(res.text, required) >= 0.8, "Ψ 임계 이상 보존"


def test_guard_lower_bound_never_below_threshold() -> None:
    # 가드 선택 결과의 Ψ는 임계 이상이거나(압축), 원문(후퇴)이어야 한다
    comp = importance_compressor(["alpha", "beta"])
    dec = apply_with_guard(
        "alpha beta gamma delta epsilon",
        comp,
        lambda t: instruction_survival(t, ["alpha", "beta"]),
        GuardConfig(threshold=0.8),
    )
    assert dec.signal >= 0.8 or dec.backed_off


def test_l2_protects_risky_and_reversible() -> None:
    store = ReversibleStore()
    passages = [
        Passage(id="p1", text="general overview of the service architecture", is_risky=False),
        Passage(id="p2", text="critical security error null pointer in auth handler", is_risky=True),
        Passage(id="p3", text="unrelated marketing copy about the roadmap", is_risky=False),
        Passage(id="p4", text="another generic description paragraph filler", is_risky=False),
    ]
    res = l2_context_selection(passages, "auth security error", store, max_keep=2)
    kept_ids = {p.id for p in res.kept}
    assert "p2" in kept_ids, "위험 문단은 항상 보존되어야 한다"
    # 가지치기된 문단은 복원 가능
    for pid in res.pruned_ids:
        assert store.retrieve(pid) is not None, "가지치기 문단은 CCR 복원 가능해야 한다"
    assert res.retrievable is (len(res.pruned_ids) > 0)


def test_l3_cache_saves_on_repeated_prefix() -> None:
    prefix = "You are a helpful assistant. " * 20  # 긴 반복 시스템 프롬프트
    reqs = [(prefix, "first question"), (prefix, "second question"), (prefix, "third")]
    res = l3_cache_reuse(reqs)
    assert res.billed_tokens < res.naive_tokens, "반복 프리픽스는 청구 토큰을 줄여야 한다"


def test_gateway_multiplicative_beats_single_layer() -> None:
    gw = Gateway()
    req = Request(
        query="summarize the error logs",  # 저난이도 → L4 조기종료
        system_prefix="SYS " * 30,
        segments=[
            Segment(
                text="please summarize the following verbose build output for the user quickly",
                declared_type="natural",
                required_terms=["summarize", "build", "output"],
            ),
        ],
        passages=[
            Passage(id="c1", text="error: segmentation fault at module loader stage", is_risky=True),
            Passage(id="c2", text="info generic banner text about the framework version", is_risky=False),
            Passage(id="c3", text="info another verbose informational filler line here", is_risky=False),
            Passage(id="c4", text="warning deprecated api used in legacy path somewhere", is_risky=False),
        ],
    )
    report = gw.process(req)
    # 입력 단독 절감
    input_only = (report.input_tokens_before - report.input_tokens_after) / report.input_tokens_before
    # 전체(입력+출력) 절감
    total = report.combined_savings_pct / 100.0
    assert total > input_only, "출력·라우팅 결합 시 전체 절감이 단일 입력층보다 커야 한다"
    assert report.retrievable_chunks >= 1, "저위험 문단은 CCR로 가지치기되어야 한다"
    # 위험 문단 원문은 복원 가능
    assert gw.retrieve("c2") is not None or gw.retrieve("c3") is not None


def main() -> None:
    tests = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for test in tests:
        test()
        print(f"  ok  {test.__name__}")
    print(f"ALL PASSED ({len(tests)} tests)")


if __name__ == "__main__":
    main()
