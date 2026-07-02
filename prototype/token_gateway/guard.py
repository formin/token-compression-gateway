"""보존 가드부(160) — 폐루프 압축강도 제어(핵심 신규성).

각 층·각 세그먼트에 대해:
  1) 보존 신호 s를 만족하는 제약 하에서 압축을 최대화하고,
  2) 예측 품질저하가 정확도 예산 ε를 초과하면 압축강도를 후퇴(back-off)시키며,
  3) 필요 시 압축강도를 0으로 하여(원문 유지) 정확도 하한을 보장한다.

압축기는 keep_ratio(1.0=무압축 … 낮을수록 강한 압축)를 받아 압축 결과를 낸다.
가드는 여러 keep_ratio 후보를 강→약 순으로 시도하여, 보존 신호가 임계값을 만족하는
가장 공격적인 압축을 선택한다. 만족하는 후보가 없으면 원문으로 후퇴한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class GuardConfig:
    threshold: float = 0.8   # 보존 신호 임계값 τ
    epsilon: float = 0.2     # 정확도 예산 ε(예측 품질저하 허용 상한)
    ratios: tuple[float, ...] = (0.4, 0.55, 0.7, 0.85, 1.0)  # 강→약


@dataclass(frozen=True)
class GuardDecision:
    text: str
    keep_ratio: float
    signal: float
    backed_off: bool


# compressor: (original_text, keep_ratio) -> compressed_text
# signal_fn: (compressed_text) -> float   (예: Ψ, 정규화 IG 등 [0,1])
Compressor = Callable[[str, float], str]
SignalFn = Callable[[str], float]


def apply_with_guard(
    original: str,
    compressor: Compressor,
    signal_fn: SignalFn,
    config: GuardConfig = GuardConfig(),
) -> GuardDecision:
    """보존 신호를 만족하는 가장 공격적인 압축을 선택. 없으면 원문 후퇴."""
    for ratio in sorted(config.ratios):  # 강한 압축(작은 ratio)부터
        candidate = compressor(original, ratio)
        signal = signal_fn(candidate)
        predicted_quality_drop = 1.0 - signal
        if signal >= config.threshold and predicted_quality_drop <= config.epsilon:
            # backed_off = 실제로 토큰이 제거되지 않았는가(명령어 밀집 입력의 안전 하한).
            return GuardDecision(
                text=candidate,
                keep_ratio=ratio,
                signal=round(signal, 4),
                backed_off=(candidate == original),
            )
    # 어떤 압축도 안전하지 않음 → 원문 후퇴(정확도 하한 보장)
    return GuardDecision(
        text=original,
        keep_ratio=1.0,
        signal=round(signal_fn(original), 4),
        backed_off=True,
    )
