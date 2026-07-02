"""토큰 추정 유틸.

기존 실험(`experiments/token_efficiency_sim.py`)과 동일한 휴리스틱(문자수/4)을
사용하여 재현 실험과 프로토타입 결과가 같은 척도를 쓰도록 한다. 절대 토큰 수가
아니라 방법 간 상대 비교가 목적이다.
"""

from __future__ import annotations


def estimate_tokens(text: str) -> int:
    """문자 길이 기반 토큰 추정(len/4, 최소 1). 결정론적."""
    return max(1, round(len(text) / 4))


def tokenize_words(text: str) -> list[str]:
    return [w for w in text.replace("\n", " ").split(" ") if w]
