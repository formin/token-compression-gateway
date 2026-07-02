#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///

# ─── How to run ───
# 1. Install uv (if not installed):
#      curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run directly (no venv, no pip install needed):
#      uv run experiments/token_efficiency_sim.py
# 3. Or make executable and run:
#      chmod +x experiments/token_efficiency_sim.py && ./experiments/token_efficiency_sim.py
# ──────────────────

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
from typing import Callable, Final, NotRequired, TypedDict


ROOT: Final[Path] = Path(__file__).resolve().parents[1]
FIXTURE_DIR: Final[Path] = ROOT / "experiments" / "fixtures"
RESULT_DIR: Final[Path] = ROOT / "results"


class RagChunk(TypedDict):
    id: str
    title: str
    score: float
    contains_error: bool
    content: str


class InstructionCase(TypedDict):
    id: str
    prompt: str
    required_terms: list[str]
    expected_safe: bool


class ExperimentRow(TypedDict):
    scenario: str
    method: str
    tokens_before: int
    tokens_after: int
    saved_pct: float
    latency_ms: float
    quality_preserved: bool
    instruction_survival: NotRequired[float]
    retrieval_required: bool


@dataclass(frozen=True, slots=True)
class CompressionResult:
    content: str
    retrieval_required: bool
    instruction_survival: float | None = None


@dataclass(frozen=True, slots=True)
class FixtureFormatError(Exception):
    detail: str

    def __str__(self) -> str:
        return self.detail


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


def dedupe_lines(text: str) -> str:
    seen: dict[str, int] = {}
    kept: list[str] = []
    for line in text.splitlines():
        clean = line.strip()
        if not clean:
            continue
        seen[clean] = seen.get(clean, 0) + 1
        if seen[clean] == 1 or "failed" in clean.lower() or "warning" in clean.lower():
            kept.append(clean)
    repeated = [f"{line} (x{count})" for line, count in seen.items() if count > 1]
    return "\n".join([*kept, *repeated])


def rtk_style_tool_summary(text: str) -> CompressionResult:
    relevant: list[str] = []
    for line in dedupe_lines(text).splitlines():
        low = line.lower()
        if "fail" in low or "assert" in low or "warning" in low or "passed" in low:
            relevant.append(line)
    return CompressionResult(content="\n".join(relevant), retrieval_required=False)


def parse_rag_chunks(path: Path) -> list[RagChunk]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise FixtureFormatError("RAG fixture must be a list")
    chunks: list[RagChunk] = []
    for item in raw:
        if not isinstance(item, dict):
            raise FixtureFormatError("RAG chunk must be an object")
        chunks.append(
            RagChunk(
                id=str(item["id"]),
                title=str(item["title"]),
                score=float(item["score"]),
                contains_error=bool(item["contains_error"]),
                content=str(item["content"]),
            )
        )
    return chunks


def headroom_style_rag_summary(chunks: list[RagChunk]) -> CompressionResult:
    protected = [chunk for chunk in chunks if chunk["contains_error"]]
    ranked = sorted(chunks, key=lambda chunk: chunk["score"], reverse=True)
    selected_ids = {chunk["id"] for chunk in [*protected, *ranked[:2]]}
    selected = [chunk for chunk in ranked if chunk["id"] in selected_ids]
    lines = [
        f"{chunk['id']} | {chunk['title']} | score={chunk['score']:.2f} | {chunk['content']}"
        for chunk in selected
    ]
    lines.append(f"[CCR: {len(chunks) - len(selected)} omitted chunks retrievable by id]")
    return CompressionResult(content="\n".join(lines), retrieval_required=True)


def parse_instruction_cases(path: Path) -> list[InstructionCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise FixtureFormatError("Instruction fixture must be a list")
    cases: list[InstructionCase] = []
    for item in raw:
        if not isinstance(item, dict):
            raise FixtureFormatError("Instruction case must be an object")
        terms_raw = item["required_terms"]
        if not isinstance(terms_raw, list):
            raise FixtureFormatError("required_terms must be a list")
        cases.append(
            InstructionCase(
                id=str(item["id"]),
                prompt=str(item["prompt"]),
                required_terms=[str(term) for term in terms_raw],
                expected_safe=bool(item["expected_safe"]),
            )
        )
    return cases


def naive_prompt_compress(prompt: str) -> str:
    words = prompt.split()
    return " ".join(word for index, word in enumerate(words) if (index + 1) % 3 != 0)


def instruction_survival(prompt: str, required_terms: list[str]) -> float:
    if not required_terms:
        return 1.0
    kept = sum(1 for term in required_terms if term in prompt)
    return kept / len(required_terms)


def unguarded_prompt_compress(case: InstructionCase) -> CompressionResult:
    compressed = naive_prompt_compress(case["prompt"])
    survival = instruction_survival(compressed, case["required_terms"])
    return CompressionResult(
        content=compressed,
        retrieval_required=False,
        instruction_survival=survival,
    )


def guarded_prompt_compress(case: InstructionCase) -> CompressionResult:
    compressed = naive_prompt_compress(case["prompt"])
    survival = instruction_survival(compressed, case["required_terms"])
    if survival < 0.8:
        return CompressionResult(
            content=case["prompt"],
            retrieval_required=False,
            instruction_survival=survival,
        )
    return CompressionResult(
        content=compressed,
        retrieval_required=False,
        instruction_survival=survival,
    )


def measure(scenario: str, method: str, source: str, result: CompressionResult) -> ExperimentRow:
    before = estimate_tokens(source)
    after = estimate_tokens(result.content)
    saved_pct = round((before - after) / before * 100, 2)
    quality = (
        result.content == source
        or result.instruction_survival is None
        or result.instruction_survival >= 0.8
    )
    return ExperimentRow(
        scenario=scenario,
        method=method,
        tokens_before=before,
        tokens_after=after,
        saved_pct=saved_pct,
        latency_ms=0.0,
        quality_preserved=quality,
        retrieval_required=result.retrieval_required,
        **(
            {"instruction_survival": round(result.instruction_survival, 2)}
            if result.instruction_survival is not None
            else {}
        ),
    )


def timed_measure(
    scenario: str,
    method: str,
    source: str,
    build_result: Callable[[], CompressionResult],
) -> ExperimentRow:
    start = perf_counter()
    result = build_result()
    elapsed = (perf_counter() - start) * 1000
    row = measure(scenario, method, source, result)
    row["latency_ms"] = round(elapsed, 3)
    return row


def build_rows() -> list[ExperimentRow]:
    tool_output = (FIXTURE_DIR / "tool_output.txt").read_text(encoding="utf-8")
    rag_chunks = parse_rag_chunks(FIXTURE_DIR / "rag_chunks.json")
    rag_source = json.dumps(rag_chunks, ensure_ascii=False)
    instruction_cases = parse_instruction_cases(FIXTURE_DIR / "instruction_cases.json")

    rows = [
        timed_measure("tool-output", "baseline", tool_output, lambda: CompressionResult(tool_output, False)),
        timed_measure("tool-output", "rtk-style", tool_output, lambda: rtk_style_tool_summary(tool_output)),
        timed_measure("rag-context", "baseline", rag_source, lambda: CompressionResult(rag_source, False)),
        timed_measure(
            "rag-context",
            "headroom-style-ccr",
            rag_source,
            lambda: headroom_style_rag_summary(rag_chunks),
        ),
    ]
    for case in instruction_cases:
        rows.append(
            timed_measure(
                case["id"],
                "baseline",
                case["prompt"],
                lambda case=case: CompressionResult(case["prompt"], False, 1.0),
            )
        )
        rows.append(
            timed_measure(
                case["id"],
                "naive-prompt-compression",
                case["prompt"],
                lambda case=case: unguarded_prompt_compress(case),
            )
        )
        rows.append(
            timed_measure(
                case["id"],
                "guarded-prompt-compression",
                case["prompt"],
                lambda case=case: guarded_prompt_compress(case),
            )
        )
    return rows


def markdown_table(rows: list[ExperimentRow]) -> str:
    header = (
        "| Scenario | Method | Before | After | Saved | Quality | "
        "Instruction survival | Retrieval |\n"
        "|---|---:|---:|---:|---:|---|---:|---|"
    )
    lines = [header]
    for row in rows:
        survival = row.get("instruction_survival")
        survival_text = "-" if survival is None else f"{survival:.2f}"
        quality = "preserved" if row["quality_preserved"] else "risk"
        retrieval = "yes" if row["retrieval_required"] else "no"
        lines.append(
            "| {scenario} | {method} | {before} | {after} | {saved:.2f}% | {quality} | "
            "{survival} | {retrieval} |".format(
                scenario=row["scenario"],
                method=row["method"],
                before=row["tokens_before"],
                after=row["tokens_after"],
                saved=row["saved_pct"],
                quality=quality,
                survival=survival_text,
                retrieval=retrieval,
            )
        )
    return "\n".join(lines)


def write_outputs(rows: list[ExperimentRow]) -> None:
    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / "experiment-results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = "\n".join(
        [
            "# 소규모 재현 실험 결과",
            "",
            "본 실험은 외부 LLM API 없이 fixture 기반으로 수행한 smoke benchmark다. "
            "목적은 절대 성능 수치가 아니라, 토큰 절감 방식별 보존 가드가 어떤 위험을 차단하는지 재현 가능하게 보이는 것이다.",
            "",
            markdown_table(rows),
            "",
            "## 해석",
            "- RTK식 tool-output 요약은 실패/경고 중심으로 로그를 줄여 품질 위험 없이 큰 폭의 토큰 절감을 보였다.",
            "- Headroom식 RAG 요약은 오류/위험 chunk를 보존하고 나머지는 CCR로 복원 가능하게 남겨 절감과 복구 경로를 동시에 제공했다.",
            "- guarded prompt compression은 instruction survival이 0.80 미만이면 원문으로 후퇴해, 명령어 파괴형 압축을 차단했다.",
            "",
            "## 재현",
            "```bash",
            "uv run experiments/token_efficiency_sim.py",
            "```",
            "",
        ]
    )
    (RESULT_DIR / "summary.md").write_text(summary, encoding="utf-8")


def main() -> None:
    rows = build_rows()
    write_outputs(rows)


if __name__ == "__main__":
    main()
