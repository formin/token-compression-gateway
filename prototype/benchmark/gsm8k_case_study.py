#!/usr/bin/env python
"""GSM8K 문항별 사례 분석 — 4.6절과 동일 조건(gemma-3-4b, temperature=0), baseline vs naive.

목적: 집계 정답률(0.500 vs 0.167)의 배후 메커니즘을 문항 단위로 확인한다.
원문(baseline)으로는 정답이지만 단순 압축(naive, 매 3번째 단어 제거) 후 오답으로
뒤집힌 문항을 찾고, 그 문항에서 파괴된 숫자(피연산자)를 기록한다. 논문 서론의
메커니즘 설명(소수 필수 토큰 의존·임계점 급락)을 뒷받침하는 보조 자료이며,
본 실험(accuracy_benchmark.py)의 집계는 바꾸지 않는다.

실행:
  python prototype/benchmark/gsm8k_case_study.py        # 기본 16문항
  python prototype/benchmark/gsm8k_case_study.py 48     # 문항 수 지정

문항별 결과를 results/gsm8k-case-study.json에 즉시 누적 저장한다(중단 내성).
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_benchmark import naive_compress  # noqa: E402
from accuracy_benchmark import _NUM, gsm8k_gold, solve_gsm8k  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
RESULT_DIR = Path(__file__).resolve().parents[2] / "results"
OUT = RESULT_DIR / "gsm8k-case-study.json"


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    rows = json.loads((DATA_DIR / "gsm8k.json").read_text(encoding="utf-8"))
    items: list[dict] = []
    used = 0
    t0 = time.time()
    summary: dict = {}
    for r in rows:
        if used >= n:
            break
        gold = gsm8k_gold(r["answer"])
        if gold is None:
            continue
        q = r["question"]
        naive = naive_compress(q)
        destroyed = list((Counter(_NUM.findall(q)) - Counter(_NUM.findall(naive))).elements())
        pb = solve_gsm8k(q)
        pn = solve_gsm8k(naive)
        items.append({
            "idx": used, "gold": gold, "destroyed_numbers": destroyed,
            "pred_baseline": pb, "pred_naive": pn,
            "correct_baseline": bool(pb is not None and abs(pb - gold) < 1e-6),
            "correct_naive": bool(pn is not None and abs(pn - gold) < 1e-6),
            "question": q,
        })
        used += 1
        flips = [x for x in items if x["correct_baseline"] and not x["correct_naive"]]
        summary = {
            "model": "google/gemma-3-4b", "n": used,
            "baseline_correct": sum(x["correct_baseline"] for x in items),
            "naive_correct": sum(x["correct_naive"] for x in items),
            "flips_baseline_correct_naive_wrong": len(flips),
            "flips_with_destroyed_numbers": sum(1 for x in flips if x["destroyed_numbers"]),
            "items_with_destroyed_numbers": sum(1 for x in items if x["destroyed_numbers"]),
            "elapsed_s": round(time.time() - t0),
        }
        RESULT_DIR.mkdir(exist_ok=True)
        OUT.write_text(json.dumps({"summary": summary, "items": items}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        it = items[-1]
        print(f"[{used}/{n}] base={it['correct_baseline']} naive={it['correct_naive']} "
              f"destroyed={len(destroyed)} elapsed={summary['elapsed_s']}s", flush=True)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
