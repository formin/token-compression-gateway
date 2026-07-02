"""보존 신호(preservation signals).

논문 명제 1의 신호 s에 해당하는 결정론적 프록시 구현.
- 명령어 생존율 Ψ (instruction_survival): 압축 후 필수 명령어 토큰의 잔존 비율.
- 정보이득 IG (information_gain): 문단을 컨텍스트에 포함할 때 생성기의
  출력 불확실성 감소를 근사. 여기서는 '질의 용어 신규 커버리지 + 오류/위험 가중'
  으로 결정론적으로 근사한다(실제 시스템에서는 블랙박스 logit로 대체 가능).
- 신뢰도/난이도 (confidence, difficulty): 출력측 조기종료·라우팅 결정을 위한 프록시.

이 값들은 절대 정확도가 아니라 '무엇을 버려도 되는가'를 측정하는 가드용 신호다.
"""

from __future__ import annotations

import re

from token_gateway.tokens import tokenize_words

_WORD = re.compile(r"[A-Za-z0-9_]+")

_STOPWORDS: frozenset[str] = frozenset(
    """a an the of to in on for and or but if then else with without is are was were be been being
    this that these those it its as at by from into over under again more most such very can will
    just do does did done have has had having you your we our they their he she them his her
    를 을 이 가 은 는 에 의 에서 으로 로 와 과 도 만 및 그 이 저 것 수 등 때 및""".split()
)


def normalize_terms(text: str) -> set[str]:
    """비교용 정규화 토큰 집합(소문자, 단어 경계 기준)."""
    return {m.group(0).lower() for m in _WORD.finditer(text)}


def instruction_survival(compressed: str, required_terms: list[str]) -> float:
    """Ψ: 필수 명령어 토큰이 압축 후에도 보존된 비율. 필수 항목이 없으면 1.0."""
    if not required_terms:
        return 1.0
    present = normalize_terms(compressed)
    kept = sum(1 for term in required_terms if term.lower() in present)
    return kept / len(required_terms)


def information_gain(
    passage_text: str,
    query: str,
    already_covered: set[str],
    *,
    is_risky: bool = False,
) -> float:
    """IG 프록시: (질의 용어 중 아직 커버되지 않은 신규 용어 수) + 위험 가중.

    관련도(단순 유사도)가 아니라 '생성기 효용'을 근사한다: 이미 커버된 정보를
    반복하는 문단은 IG가 낮고, 오류/보안 등 위험 정보를 담은 문단은 가중된다.
    """
    query_terms = normalize_terms(query) - _STOPWORDS
    passage_terms = normalize_terms(passage_text) - _STOPWORDS
    new_terms = (query_terms & passage_terms) - already_covered
    gain = float(len(new_terms))
    if is_risky:
        gain += 5.0  # 오류·보안 등 위험 정보는 보호적으로 우선 보존
    return gain


def difficulty(query: str) -> float:
    """질의 난이도 프록시 [0,1]. 높을수록 강모델/전체추론이 필요."""
    terms = normalize_terms(query)
    hard_markers = {
        "prove", "derive", "why", "step", "steps", "calculate", "compute",
        "reason", "analyze", "explain", "증명", "유도", "계산", "분석", "이유",
    }
    hits = len(terms & hard_markers)
    has_digit = any(ch.isdigit() for ch in query)
    length_factor = min(len(tokenize_words(query)) / 40.0, 1.0)
    score = 0.5 * min(hits / 2.0, 1.0) + 0.3 * length_factor + (0.2 if has_digit else 0.0)
    return round(min(score, 1.0), 4)


def output_confidence(query: str) -> float:
    """출력 신뢰도 프록시 [0,1]. 난이도가 낮을수록 신뢰도가 높아 조기종료 가능."""
    return round(1.0 - difficulty(query), 4)
