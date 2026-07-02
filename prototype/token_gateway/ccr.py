"""가역 저장부(170) — CCR(reversible compression).

압축·가지치기로 제거되는 원문을 식별자와 함께 로컬에 보관하고, 모델(또는 다운스트림)
요청 시 원문을 복원한다. 이로써 손실이 발생해도 복구 경로가 보장된다(특허 청구항 5).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ReversibleStore:
    """식별자 → 원문 매핑. retrieve로 복원."""

    _store: dict[str, str] = field(default_factory=dict)

    def stash(self, identifier: str, original: str) -> str:
        """원문을 보관하고 식별자를 반환. 동일 식별자는 최초 원문을 유지."""
        self._store.setdefault(identifier, original)
        return identifier

    def retrieve(self, identifier: str) -> str | None:
        """식별자에 대응하는 원문을 복원. 없으면 None."""
        return self._store.get(identifier)

    def __contains__(self, identifier: str) -> bool:
        return identifier in self._store

    def __len__(self) -> int:
        return len(self._store)
