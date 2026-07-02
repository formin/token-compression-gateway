"""게이트웨이(100) 전체 오케스트레이션.

클라이언트와 LLM 추론엔진 사이의 프록시/라이브러리로서, 콘텐츠 라우팅 → 직교 4층
→ 보존 가드 → 가역 저장을 하나의 파이프라인으로 결합한다. 외부 LLM API를 호출하지
않으며 결정론적으로 동작한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from token_gateway.ccr import ReversibleStore
from token_gateway.guard import GuardConfig
from token_gateway.layers import (
    L1Result,
    L2Result,
    L4Result,
    Passage,
    l1_input_compression,
    l2_context_selection,
    l3_cache_reuse,
    l4_output_routing,
)
from token_gateway.router import ContentType, classify, policy_for
from token_gateway.tokens import estimate_tokens


@dataclass
class Segment:
    text: str
    declared_type: str | None = None
    required_terms: list[str] = field(default_factory=list)


@dataclass
class Request:
    query: str
    system_prefix: str = ""
    segments: list[Segment] = field(default_factory=list)
    passages: list[Passage] = field(default_factory=list)


@dataclass
class GatewayReport:
    query: str
    input_tokens_before: int
    input_tokens_after: int
    output_tokens_before: int
    output_tokens_after: int
    total_before: int
    total_after: int
    combined_savings_pct: float
    guard_backoffs: int
    retrievable_chunks: int
    segment_policies: list[str]
    route: str
    l1: list[L1Result] = field(default_factory=list)
    l2: L2Result | None = None
    l4: L4Result | None = None


@dataclass
class Gateway:
    """세션 상태(가역 저장부·프리픽스 캐시)를 유지하는 게이트웨이."""

    config: GuardConfig = field(default_factory=GuardConfig)
    store: ReversibleStore = field(default_factory=ReversibleStore)
    max_keep_passages: int = 3
    _prefix_bodies: list[tuple[str, str]] = field(default_factory=list)

    def process(self, request: Request) -> GatewayReport:
        # L1: 세그먼트별 콘텐츠 라우팅 + 입력 압축(명령어는 가드로 보호)
        l1_results: list[L1Result] = []
        policies: list[str] = []
        input_before = 0
        input_after = 0
        backoffs = 0
        for seg in request.segments:
            ctype = classify(seg.text, seg.declared_type)
            policies.append(policy_for(ctype))
            if ctype == ContentType.INSTRUCTION and not seg.required_terms:
                # 명령어인데 필수어 미지정 → 전체를 필수로 간주(압축 금지 성향)
                required = seg.text.split()
            else:
                required = seg.required_terms
            res = l1_input_compression(seg.text, required, self.config)
            l1_results.append(res)
            input_before += res.tokens_before
            input_after += res.tokens_after
            if res.decision.backed_off:
                backoffs += 1

        # L2: 컨텍스트 선별(IG) + CCR 가지치기
        l2_result: L2Result | None = None
        if request.passages:
            l2_result = l2_context_selection(
                request.passages, request.query, self.store,
                max_keep=self.max_keep_passages,
            )
            input_before += l2_result.tokens_before
            input_after += l2_result.tokens_after

        # L3: 세션 단위 프리픽스 캐시(과금은 cache_report에서 집계)
        if request.system_prefix:
            self._prefix_bodies.append((request.system_prefix, request.query))

        # L4: 출력·라우팅
        l4_result = l4_output_routing(request.query)
        output_before = l4_result.output_tokens_before
        output_after = l4_result.output_tokens_after

        total_before = input_before + output_before
        total_after = input_after + output_after
        savings = round((total_before - total_after) / total_before * 100, 2) if total_before else 0.0

        return GatewayReport(
            query=request.query,
            input_tokens_before=input_before,
            input_tokens_after=input_after,
            output_tokens_before=output_before,
            output_tokens_after=output_after,
            total_before=total_before,
            total_after=total_after,
            combined_savings_pct=savings,
            guard_backoffs=backoffs,
            retrievable_chunks=(len(l2_result.pruned_ids) if l2_result else 0),
            segment_policies=policies,
            route=l4_result.route,
            l1=l1_results,
            l2=l2_result,
            l4=l4_result,
        )

    def cache_report(self):
        """세션 동안 누적된 프리픽스에 대한 L3 캐시 재사용 절감."""
        return l3_cache_reuse(self._prefix_bodies)

    def retrieve(self, identifier: str) -> str | None:
        """가지치기된 원문을 CCR에서 복원."""
        return self.store.retrieve(identifier)
