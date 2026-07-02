#!/usr/bin/env python
"""실제 과제 정확도 측정 — 로컬 LLM(LM Studio, OpenAI 호환) 기반.

압축 on/off가 **실제 정답률**에 미치는 영향을 측정하여, "가드 압축은 정확도를 보존하고
naive 압축은 저하시킨다"는 논문/특허의 핵심 주장을 최종 과제 지표로 검증한다. 유료 API가
아니라 사용자의 로컬 모델(예: google/gemma-3-4b @ http://127.0.0.1:1234)을 사용한다.

측정:
  - GSM8K   : 최종 숫자 정답률. baseline(원문) vs naive 압축 vs 가드 압축.
  - HotpotQA: 답변 EM/F1. full 컨텍스트(10문단) vs IG 선별(4문단).

실행:
  python prototype/benchmark/accuracy_benchmark.py            # 기본 표본
  python prototype/benchmark/accuracy_benchmark.py 30 15      # gsm_n hotpot_n
  BASE_URL=http://127.0.0.1:1234 MODEL=google/gemma-3-4b python .../accuracy_benchmark.py

주의: 로컬 모델 생성은 temperature=0(그리디)이나 백엔드에 따라 미세한 비결정성이 있을 수 있다.
표본 수는 소형 모델 속도를 고려해 작게 둔다(정확도의 방향성·상대 비교가 목적).
"""

from __future__ import annotations

import json
import os
import re
import string
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_benchmark import _greedy_ig_select, guarded_compress, naive_compress  # noqa: E402
from token_gateway.tokens import estimate_tokens  # noqa: E402

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:1234").rstrip("/")
MODEL = os.environ.get("MODEL", "google/gemma-3-4b")
WORKERS = int(os.environ.get("WORKERS", "2"))  # 단일 GPU에서는 과도한 동시성이 요청당 지연을 키움
TIMEOUT = int(os.environ.get("TIMEOUT", "600"))
DATA_DIR = Path(__file__).resolve().parent / "data"
RESULT_DIR = Path(__file__).resolve().parents[2] / "results"
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def call_model(messages: list[dict], max_tokens: int, retries: int = 1) -> str:
    body = json.dumps(
        {"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    ).encode()
    last_err: Exception | None = None
    for _ in range(retries + 1):
        try:
            req = urllib.request.Request(
                BASE_URL + "/v1/chat/completions", data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1.0)
    raise RuntimeError(f"model call failed: {last_err}")


# ─────────────────────────── GSM8K 정답률 ───────────────────────────────────
def _to_number(s: str) -> float | None:
    m = _NUM.findall(s)
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def gsm8k_gold(answer: str) -> float | None:
    if "####" in answer:
        return _to_number(answer.split("####")[-1])
    return _to_number(answer)


def solve_gsm8k(question: str) -> float | None:
    try:
        out = call_model(
            [
                {"role": "system", "content": "You are a careful math solver."},
                {"role": "user", "content": f"Solve this problem. Show brief steps, then on the last line write 'Answer: N' (N = a number).\n\n{question}"},
            ],
            max_tokens=220,
        )
    except Exception:  # noqa: BLE001 — 개별 호출 실패는 오답 처리(전체 중단 방지)
        return None
    tail = out.split("Answer:")[-1] if "Answer:" in out else out
    return _to_number(tail)


def run_gsm8k_accuracy(rows: list[dict], n: int) -> dict:
    tasks: list[tuple[str, str, int, float]] = []  # (condition, text, before_tokens, gold)
    used = 0
    for r in rows:
        if used >= n:
            break
        gold = gsm8k_gold(r["answer"])
        if gold is None:
            continue
        q = r["question"]
        numbers = _NUM.findall(q)
        before = estimate_tokens(q)
        for name, text in {
            "baseline": q,
            "naive": naive_compress(q),
            "guarded": guarded_compress(q, [x.replace(",", "") for x in numbers]),
        }.items():
            tasks.append((name, text, before, gold))
        used += 1

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        preds = list(ex.map(lambda t: solve_gsm8k(t[1]), tasks))

    correct: dict[str, list[float]] = defaultdict(list)
    sav: dict[str, list[float]] = defaultdict(list)
    for (name, text, before, gold), pred in zip(tasks, preds):
        correct[name].append(1.0 if (pred is not None and abs(pred - gold) < 1e-6) else 0.0)
        if name != "baseline":
            sav[name].append((before - estimate_tokens(text)) / before * 100)

    def acc(name: str) -> float:
        xs = correct[name]
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    def savg(name: str) -> float:
        xs = sav[name]
        return round(sum(xs) / len(xs), 2) if xs else 0.0

    return {
        "n": used,
        "accuracy_baseline": acc("baseline"),
        "accuracy_naive": acc("naive"),
        "accuracy_guarded": acc("guarded"),
        "token_savings_naive_pct": savg("naive"),
        "token_savings_guarded_pct": savg("guarded"),
    }


# ─────────────────────────── HotpotQA EM/F1 ─────────────────────────────────
def _normalize(text: str) -> list[str]:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    tokens = [t for t in text.split() if t not in {"a", "an", "the"}]
    return tokens


def em_score(pred: str, gold: str) -> float:
    return 1.0 if _normalize(pred) == _normalize(gold) else 0.0


def f1_score(pred: str, gold: str) -> float:
    p, g = _normalize(pred), _normalize(gold)
    if not p or not g:
        return 1.0 if p == g else 0.0
    common = 0
    gcopy = list(g)
    for tok in p:
        if tok in gcopy:
            common += 1
            gcopy.remove(tok)
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def answer_hotpot(question: str, context: str) -> str:
    try:
        out = call_model(
            [
                {"role": "system", "content": "Answer the question using only the context. Reply with the short answer only, no explanation."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\nShort answer:"},
            ],
            max_tokens=48,
        )
    except Exception:  # noqa: BLE001 — 개별 호출 실패는 빈 답 처리(전체 중단 방지)
        return ""
    return out.strip().split("\n")[0]


def run_hotpotqa_accuracy(rows: list[dict], n: int, keep_k: int = 4) -> dict:
    tasks: list[tuple[str, str, str, str]] = []  # (kind, question, context, gold)
    used = 0
    for r in rows:
        if used >= n:
            break
        titles = r["context"]["title"]
        sents = r["context"]["sentences"]
        paragraphs = [(t, t + " " + " ".join(s)) for t, s in zip(titles, sents)]
        gold = r["answer"]
        q = r["question"]
        full_ctx = "\n\n".join(txt for _, txt in paragraphs)
        chosen = set(_greedy_ig_select(paragraphs, q, keep_k))
        ig_ctx = "\n\n".join(txt for t, txt in paragraphs if t in chosen)
        tasks.append(("full", q, full_ctx, gold))
        tasks.append(("ig", q, ig_ctx, gold))
        used += 1

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        preds = list(ex.map(lambda t: answer_hotpot(t[1], t[2]), tasks))

    full = {"em": [], "f1": [], "ctx_tokens": []}
    igsel = {"em": [], "f1": [], "ctx_tokens": []}
    for (kind, q, ctx, gold), pred in zip(tasks, preds):
        bucket = full if kind == "full" else igsel
        bucket["em"].append(em_score(pred, gold))
        bucket["f1"].append(f1_score(pred, gold))
        bucket["ctx_tokens"].append(estimate_tokens(ctx))

    def agg(b: dict) -> dict:
        m = len(b["em"]) or 1
        return {
            "EM": round(sum(b["em"]) / m, 4),
            "F1": round(sum(b["f1"]) / m, 4),
            "ctx_tokens_mean": round(sum(b["ctx_tokens"]) / m, 1),
        }

    fa, ia = agg(full), agg(igsel)
    ctx_cut = round((fa["ctx_tokens_mean"] - ia["ctx_tokens_mean"]) / fa["ctx_tokens_mean"] * 100, 2) if fa["ctx_tokens_mean"] else 0.0
    return {"n": used, "keep_k": keep_k, "full_context": fa, "ig_selected": ia, "context_token_cut_pct": ctx_cut}


def main() -> None:
    gsm_n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    hot_n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    print(f"model={MODEL} base={BASE_URL}  gsm_n={gsm_n} hotpot_n={hot_n}")

    t0 = time.time()
    gsm = run_gsm8k_accuracy(json.loads((DATA_DIR / "gsm8k.json").read_text(encoding="utf-8")), gsm_n)
    print(f"  GSM8K done ({time.time()-t0:.0f}s): base={gsm['accuracy_baseline']} naive={gsm['accuracy_naive']} guarded={gsm['accuracy_guarded']}")
    t1 = time.time()
    hot = run_hotpotqa_accuracy(json.loads((DATA_DIR / "hotpotqa.json").read_text(encoding="utf-8")), hot_n)
    print(f"  HotpotQA done ({time.time()-t1:.0f}s): full F1={hot['full_context']['F1']} ig F1={hot['ig_selected']['F1']}")

    results = {"model": MODEL, "gsm8k": gsm, "hotpotqa": hot}
    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / "accuracy-results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# 실제 과제 정확도 측정 (로컬 LLM)",
        "",
        f"로컬 모델 **{MODEL}**(LM Studio, OpenAI 호환 API)로 압축 on/off가 실제 정답에 미치는 영향을 측정했다.",
        "유료 API가 아니라 로컬 추론이며, 소형 모델 속도를 고려해 표본을 작게 두었다(방향성·상대 비교 목적).",
        "",
        f"## 1) GSM8K 정답률 (n={gsm['n']}, temperature=0)",
        "",
        "| 조건 | 정답률 | 토큰 절감 |",
        "|---|---:|---:|",
        f"| baseline(원문) | {gsm['accuracy_baseline']:.3f} | 0.00% |",
        f"| naive 압축(가드 없음) | {gsm['accuracy_naive']:.3f} | {gsm['token_savings_naive_pct']:.2f}% |",
        f"| **가드 압축** | **{gsm['accuracy_guarded']:.3f}** | {gsm['token_savings_guarded_pct']:.2f}% |",
        "",
        "- 기대: naive 압축은 숫자 파괴로 정답률이 baseline보다 하락, 가드 압축은 숫자 보존으로 baseline에 근접.",
        "",
        f"## 2) HotpotQA EM/F1 (n={hot['n']}, keep k={hot['keep_k']}/10문단, temperature=0)",
        "",
        "| 컨텍스트 | EM | F1 | 컨텍스트 토큰 |",
        "|---|---:|---:|---:|",
        f"| full(10문단) | {hot['full_context']['EM']:.3f} | {hot['full_context']['F1']:.3f} | {hot['full_context']['ctx_tokens_mean']:.0f} |",
        f"| **IG 선별(4문단)** | {hot['ig_selected']['EM']:.3f} | {hot['ig_selected']['F1']:.3f} | {hot['ig_selected']['ctx_tokens_mean']:.0f} |",
        "",
        f"- IG 선별은 컨텍스트 토큰을 **{hot['context_token_cut_pct']:.1f}%** 줄이면서 EM/F1을 측정. full 대비 정확도 변화로 보존 여부를 판단한다.",
        "",
        "## 재현",
        "```bash",
        "python prototype/benchmark/fetch_datasets.py",
        "# LM Studio에서 모델 로드 후 로컬 서버 실행(http://127.0.0.1:1234)",
        f"WORKERS=2 TIMEOUT=600 python prototype/benchmark/accuracy_benchmark.py {gsm_n} {hot_n}",
        "```",
        "",
        "## 한계",
        f"- 소형 로컬 모델({MODEL})과 작은 표본에 의한 측정으로, 절대 정확도가 아니라 압축 조건 간 상대 비교가 목적이다.",
        "- temperature=0이나 백엔드 비결정성으로 실행 간 미세한 변동이 있을 수 있다. 대형 모델·대표본 확장은 향후 과제.",
        "",
    ]
    (RESULT_DIR / "accuracy-summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote results/accuracy-results.json and results/accuracy-summary.md")


if __name__ == "__main__":
    main()
