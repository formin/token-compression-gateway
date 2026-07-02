"""토큰 압축 게이트웨이 프로토타입 (성능 보존형).

논문 `paper/KIIT-paper-draft.md` III장과 특허 `patent/patent-specification.md`
【발명을 실시하기 위한 구체적인 내용】의 참조 구현이다.

- 외부 LLM API를 호출하지 않는 결정론적 구현으로, 재현성을 보장한다.
- 구성:
    router.py   : 콘텐츠 라우팅부(110) — 세그먼트 유형 분류
    layers.py   : 직교 4층(120/130/140/150)
    guard.py    : 보존 가드부(160) — 보존 신호 기반 폐루프 압축강도 제어
    ccr.py      : 가역 저장부(170) — 원문 보관·복원(CCR)
    signals.py  : 보존 신호(명령어 생존율 Ψ, 정보이득 IG, 신뢰도)
    gateway.py  : 전체 오케스트레이션
"""

from token_gateway.gateway import Gateway, GatewayReport, Request, Segment
from token_gateway.ccr import ReversibleStore

__all__ = [
    "Gateway",
    "GatewayReport",
    "Request",
    "Segment",
    "ReversibleStore",
]
