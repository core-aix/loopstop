"""Fetch the four question-answering benchmarks from the Hugging Face hub and build the
samples that the loops read (README, Section 4.8).

    python harness/tools/fetch_qa_data.py gpqa supergpqa scibench theoremqa

    gpqa       Idavidrein/gpqa, gpqa_diamond.csv -> data/gpqa/gpqa_diamond.csv.
               The dataset is gated: accept its terms on the hub and log in first
               (``huggingface-cli login`` or HF_TOKEN).
    supergpqa  m-a-p/SuperGPQA, SuperGPQA-all.jsonl, then ``question_answering.supergpqa.build``
               -> data/supergpqa/supergpqa_700.jsonl
    scibench   xw27/scibench, the ten textbook files, then ``question_answering.scibench.build``
               -> data/scibench/scibench_all.jsonl
    theoremqa  TIGER-Lab/TheoremQA, the test split, converted to JSON lines, then
               ``question_answering.theoremqa.build`` -> data/theoremqa/theoremqa_all.jsonl

Every build applies the selection rule stated in its module and checks its counts (700,
580 and 688 questions). Needs ``huggingface_hub``, and ``pandas`` with ``pyarrow`` for the
TheoremQA parquet file. Run from the root of the repository.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _get(repo: str, name: str) -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, name, repo_type="dataset")


def gpqa() -> None:
    out = ROOT / "data" / "gpqa" / "gpqa_diamond.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_get("Idavidrein/gpqa", "gpqa_diamond.csv"), out)
    from harness.benchmarks.question_answering import gpqa as G
    print(f"wrote {out}: {len(G.load_problems())} GPQA Diamond questions")


def supergpqa() -> None:
    from harness.benchmarks.question_answering import supergpqa as S
    S.build(_get("m-a-p/SuperGPQA", "SuperGPQA-all.jsonl"))


def scibench() -> None:
    from harness.benchmarks.question_answering import scibench as S
    with tempfile.TemporaryDirectory() as d:
        for name in S.FILES:
            shutil.copyfile(_get("xw27/scibench", f"{name}.json"), Path(d) / f"{name}.json")
        S.build(d)


def theoremqa() -> None:
    import pandas as pd
    from harness.benchmarks.question_answering import theoremqa as T
    df = pd.read_parquet(_get("TIGER-Lab/TheoremQA", "data/test-00000-of-00001.parquet"))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "test.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for _, r in df.iterrows():
                pic = r.get("Picture")
                # the build reads whether a question comes with a picture, not the picture
                has_picture = pic is not None and not (isinstance(pic, float) and pic != pic)
                f.write(json.dumps(dict(Question=r["Question"], Answer=str(r["Answer"]),
                                        Answer_type=r["Answer_type"],
                                        Picture=1 if has_picture else None)) + "\n")
        T.build(str(path))


if __name__ == "__main__":
    steps = {"gpqa": gpqa, "supergpqa": supergpqa, "scibench": scibench, "theoremqa": theoremqa}
    names = sys.argv[1:] or list(steps)
    for n in names:
        if n not in steps:
            sys.exit(f"unknown benchmark {n!r}; choose from {sorted(steps)}")
        steps[n]()
