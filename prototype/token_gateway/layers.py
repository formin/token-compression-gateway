"""직교 4층 압축부(120/130/140/150).

각 층은 독립적으로 on/off·강도 조절이 가능하며, 절감은 곱셈적으로 결합된다.
L1 입력압축 · L2 컨텍스트선별 · L3 캐시재사용 · L4 출력·라우팅.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from token_gateway.ccr import ReversibleStore
from token_gateway.guard import GuardConfig, GuardDecision, apply_with_guard
from token_gateway.signals import (
    _STOPWORDS,
    information_gain,
    instruction_survival,
    normalize_terms,
    output_confidence,
)
from token_gateway.tokens import estimate_tokens, tokenize_words

_WORD = re.compile(r"[A-Za-z0-9_]+")


# ─────────────────────────────── L1: 입력 압축 ───────────────────────────────
def _token_importance(word: str, required: set[str]) -> float:
    """토큰 중요도: 필수어·식별자·숫자·대문자 포함어를 높게, 불용어를 낮게."""
    norm = word.lower().strip(".,:;()[]{}\"'`")
    if norm in required:
        return 100.0
    if norm in _STOPWORDS:
        return 0.1
    score = 1.0
    if any(ch.isdigit() for ch in word):
        score += 2.0
    if any(ch.isupper() for ch in word[1:]):  # CamelCase 식별자
        score += 1.5
    if "_" in word or "(" in word or ")" in word:
        score += 1.0
    return score


def importance_compressor(required_terms: list[str]):
    """keep_ratio에 따라 중요도 낮은 토큰부터 제거하는 압축기 팩토리.

    필수어는 항상 보존하므로, 가드가 안전한 압축비를 찾을 수 있다(naive 대비 대조).
    """
    required = {t.lower() for t in required_terms}

    def compress(text: str, keep_ratio: float) -> str:
        words = tokenize_words(text)
        if not words or keep_ratio >= 1.0:
            return text
        target = max(1, round(len(words) * keep_ratio))
        ranked = sorted(
            range(len(words)),
            key=lambda i: _token_importance(words[i], required),
            reverse=True,
        )
        keep_idx = set(ranked[:target])
        # 필수어는 무조건 포함
        for i, w in enumerate(words):
            if w.lower().strip(".,:;()[]{}\"'`") in required:
                keep_idx.add(i)
        return " ".join(words[i] for i in sorted(keep_idx))

    return compress


@dataclass
class L1Result:
    text: str
    tokens_before: int
    tokens_after: int
    decision: GuardDecision


def l1_input_compression(
    text: str,
    required_terms: list[str],
    config: GuardConfig = GuardConfig(),
) -> L1Result:
    """자연어/도구 세그먼트를 중요도 기반으로 압축하되 Ψ 가드로 보호."""
    compressor = importance_compressor(required_terms)

    def psi(compressed: str) -> float:
        return instruction_survival(compressed, required_terms)

    decision = apply_with_guard(text, compressor, psi, config)
    return L1Result(
        text=decision.text,
        tokens_before=estimate_tokens(text),
        tokens_after=estimate_tokens(decision.text),
        decision=decision,
    )


# ─────────────────────────── L2: 컨텍스트 선별(RAG) ──────────────────────────
@dataclass
class Passage:
    id: str
    text: str
    is_risky: bool = False


@dataclass
class L2Result:
    kept: list[Passage]
    pruned_ids: list[str]
    tokens_before: int
    tokens_after: int
    retrievable: bool


def l2_context_selection(
    passages: list[Passage],
    query: str,
    store: ReversibleStore,
    *,
    max_keep: int = 3,
) -> L2Result:
    """생성기 정보이득(IG) 기반 문단 선별. 위험 문단은 보호, 나머지는 CCR로 가지치기."""
    before = sum(estimate_tokens(p.text) for p in passages)
    covered: set[str] = set()
    kept: list[Passage] = []
    # 위험 문단 우선 보존
    ordered = sorted(passages, key=lambda p: (not p.is_risky))
    remaining = list(ordered)

    while remaining and len(kept) < max_keep:
        best = max(
            remaining,
            key=lambda p: information_gain(p.text, query, covered, is_risky=p.is_risky),
        )
        gain = information_gain(best.text, query, covered, is_risky=best.is_risky)
        if gain <= 0 and not best.is_risky:
            break
        kept.append(best)
        covered |= (normalize_terms(best.text) - _STOPWORDS)
        remaining.remove(best)

    pruned = [p for p in passages if p.id not in {k.id for k in kept}]
    for p in pruned:
        store.stash(p.id, p.text)

    after = sum(estimate_tokens(p.text) for p in kept)
    if pruned:
        after += estimate_tokens(f"[CCR: {len(pruned)} chunks retrievable by id]")
    return L2Result(
        kept=kept,
        pruned_ids=[p.id for p in pruned],
        tokens_before=before,
        tokens_after=after,
        retrievable=bool(pruned),
    )


# ─────────────────────────── L3: 캐시 재사용 ─────────────────────────────────
@dataclass
class L3Result:
    billed_tokens: int
    naive_tokens: int
    cache_read_ratio: float


def l3_cache_reuse(
    requests_prefix_and_body: list[tuple[str, str]],
    *,
    cache_read_ratio: float = 0.1,
) -> L3Result:
    """반복되는 프리픽스(시스템 프롬프트 등)의 캐시 재사용 과금 모델.

    첫 등장 프리픽스는 정가, 이후 동일 프리픽스는 cache_read_ratio(기본 0.1×)로 과금.
    출력 중립이므로 정확도에 무해하다(특허 [0025], 청구항 1의 제3 층).
    """
    seen: set[str] = set()
    billed = 0.0
    naive = 0
    for prefix, body in requests_prefix_and_body:
        p_tok = estimate_tokens(prefix)
        b_tok = estimate_tokens(body)
        naive += p_tok + b_tok
        if prefix in seen:
            billed += p_tok * cache_read_ratio + b_tok
        else:
            billed += p_tok + b_tok
            seen.add(prefix)
    return L3Result(
        billed_tokens=round(billed),
        naive_tokens=naive,
        cache_read_ratio=cache_read_ratio,
    )


# ─────────────────────────── L4: 출력·라우팅 ────────────────────────────────
@dataclass
class L4Result:
    route: str
    output_tokens_before: int
    output_tokens_after: int
    early_stopped: bool
    confidence: float


def l4_output_routing(
    query: str,
    *,
    full_cot_tokens: int = 200,
    draft_tokens: int = 40,
    confidence_threshold: float = 0.6,
) -> L4Result:
    """신뢰도 기반 적응형 추론 길이(CoD/CAR) + 난이도 기반 모델 라우팅(RouteLLM).

    - 신뢰도가 임계 이상이면 초안(Chain-of-Draft) 수준으로 조기 종료.
    - 난이도가 낮으면 저비용 모델 경로로 라우팅.
    """
    confidence = output_confidence(query)
    early = confidence >= confidence_threshold
    route = "small-model" if early else "large-model"
    after = draft_tokens if early else full_cot_tokens
    return L4Result(
        route=route,
        output_tokens_before=full_cot_tokens,
        output_tokens_after=after,
        early_stopped=early,
        confidence=confidence,
    )
