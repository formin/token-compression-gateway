#!/usr/bin/env python
"""실제 벤치마크 데이터 다운로더(HuggingFace datasets-server REST API).

외부 API 키 없이 공개 데이터셋의 표본 행을 받아 로컬에 캐시한다. 고정 offset/length로
결정론적이며, 이미 캐시가 있으면 재다운로드하지 않는다.

- GSM8K   : 단문·고밀도 수리추론(§7 반례: 압축이 해로운 입력)
- MBPP    : 명령어(코드 생성) 프롬프트(§7 반례: 명령어 파괴 시 붕괴)
- HotpotQA: 다중문서 RAG. supporting_facts(정답 근거) 라벨로 '근거 보존율' 실측 가능.

실행:  python prototype/benchmark/fetch_datasets.py
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
BASE = "https://datasets-server.huggingface.co/rows"

# (파일명, dataset, config, split, 개수)  — datasets-server는 요청당 length<=100
SPECS = [
    ("gsm8k.json", "openai/gsm8k", "main", "test", 100),
    ("mbpp.json", "google-research-datasets/mbpp", "full", "test", 100),
    ("hotpotqa.json", "hotpotqa/hotpot_qa", "distractor", "validation", 50),
]


def fetch_rows(dataset: str, config: str, split: str, length: int) -> list[dict]:
    q = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": 0, "length": length}
    )
    req = urllib.request.Request(f"{BASE}?{q}", headers={"User-Agent": "token-gateway-benchmark"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read())
    return [item["row"] for item in payload.get("rows", [])]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for fname, dataset, config, split, length in SPECS:
        out = DATA_DIR / fname
        if out.exists():
            print(f"cached  {fname} ({len(json.loads(out.read_text(encoding='utf-8')))} rows)")
            continue
        rows = fetch_rows(dataset, config, split, length)
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"saved   {fname} ({len(rows)} rows) from {dataset}[{config}/{split}]")


if __name__ == "__main__":
    main()
