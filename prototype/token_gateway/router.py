"""콘텐츠 라우팅부(110).

세그먼트를 코드 / 구조화(JSON) / 자연어 / 명령어 유형으로 분류하고, 유형별 최적
압축 정책을 선택한다. 명시적 type이 주어지면 이를 신뢰하고, 없으면 휴리스틱으로
추정한다(Headroom ContentRouter의 일반화).
"""

from __future__ import annotations

import json
from enum import Enum


class ContentType(str, Enum):
    CODE = "code"
    STRUCTURED = "structured"  # JSON 등
    NATURAL = "natural"
    INSTRUCTION = "instruction"
    TOOL_OUTPUT = "tool_output"


_CODE_MARKERS = ("def ", "class ", "function ", "import ", "return ", "();", "{", "};", "=>")
_INSTRUCTION_MARKERS = (
    "must", "do not", "should", "you are", "return only", "respond", "step 1",
    "반드시", "하지 마", "해야", "하시오", "출력하라", "지켜",
)


def _looks_like_json(text: str) -> bool:
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return False
    try:
        json.loads(stripped)
    except (ValueError, TypeError):
        return False
    return True


def classify(text: str, declared: str | None = None) -> ContentType:
    """세그먼트 유형 분류. declared가 유효하면 우선한다."""
    if declared:
        try:
            return ContentType(declared)
        except ValueError:
            pass

    lowered = text.lower()
    if _looks_like_json(text):
        return ContentType.STRUCTURED
    if any(marker in lowered for marker in _INSTRUCTION_MARKERS):
        return ContentType.INSTRUCTION
    if any(marker in text for marker in _CODE_MARKERS):
        return ContentType.CODE
    return ContentType.NATURAL


def policy_for(content_type: ContentType) -> str:
    """유형별 압축 정책 라벨(특허 청구항 4 대응)."""
    return {
        ContentType.CODE: "ast-preserving",
        ContentType.STRUCTURED: "schema-aware",
        ContentType.NATURAL: "importance-based",
        ContentType.INSTRUCTION: "no-compress+cache",
        ContentType.TOOL_OUTPUT: "failure-centric-summary",
    }[content_type]
