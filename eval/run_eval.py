"""
run_eval.py - Score the agent on eval/gold.jsonl. Run from the repo root:

    python eval/run_eval.py

Metrics (the first one is the meaningful, hard-to-game one):
    Answer correctness  : an LLM judge grades each answer CORRECT / PARTIAL / WRONG
                          against the retrieved passages (strict = CORRECT only).
    Retrieval source acc: did a chunk from the expected company rank top-3 (sanity check).
    Abstention accuracy : for unanswerable Qs, did the agent correctly refuse?

The judge is the same local model, so treat the correctness number as indicative, not exact.
Paste the printed numbers into the README and the resume bullet.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from graph import ask, _llm  # noqa: E402
from langchain_core.messages import SystemMessage, HumanMessage  # noqa: E402

GOLD = os.path.join(os.path.dirname(__file__), "gold.jsonl")

JUDGE_SYS = (
    "You are a strict grader for a retrieval-augmented QA system over SEC 10-K filings. "
    "Given the QUESTION, the retrieved PASSAGES, and the ANSWER, reply with ONE word:\n"
    "CORRECT  - the answer is accurate, specific, and clearly supported by the passages\n"
    "PARTIAL  - the answer is vague, incomplete, or only partly supported\n"
    "WRONG    - the answer is unsupported, off-topic, or inaccurate\n"
    "Be demanding: generic or hedged answers are PARTIAL, not CORRECT."
)


def judge(question: str, passages: str, answer: str) -> str:
    msg = [
        SystemMessage(content=JUDGE_SYS),
        HumanMessage(content=f"QUESTION: {question}\n\nPASSAGES:\n{passages[:6000]}\n\nANSWER:\n{answer}"),
    ]
    v = _llm.invoke(msg).content.strip().upper()
    if "PARTIAL" in v:
        return "PARTIAL"
    if "CORRECT" in v and "INCORRECT" not in v:
        return "CORRECT"
    return "WRONG"


def main():
    rows = [json.loads(l) for l in open(GOLD, encoding="utf-8") if l.strip()]
    correct = partial = wrong = ans_total = 0
    src_hit = src_total = 0
    abst_ok = abst_total = 0

    for r in rows:
        res = ask(r["question"])
        ans = res["answer"]
        abstained = "do not cover" in ans.lower()

        if r["answerable"]:
            ans_total += 1
            src_total += 1
            if any(s.split("#")[0] == r["expected_source"] for s in res["sources"]):
                src_hit += 1
            if abstained:
                verdict = "WRONG"   # refused an answerable question
                wrong += 1
            else:
                verdict = judge(r["question"], res["context"], ans)
                if verdict == "CORRECT":
                    correct += 1
                elif verdict == "PARTIAL":
                    partial += 1
                else:
                    wrong += 1
            print(f"[{verdict:8}] {r['question'][:58]}")
        else:
            abst_total += 1
            if abstained:
                abst_ok += 1
            print(f"[{'ABSTAIN' if abstained else 'ANSWERED':8}] {r['question'][:58]}")

    print("\n==================== RESULTS ====================")
    print(f"Answer correctness (CORRECT only) : {correct}/{ans_total} = {pct(correct, ans_total)}")
    print(f"Answer quality (CORRECT or PARTIAL): {correct + partial}/{ans_total} = {pct(correct + partial, ans_total)}")
    print(f"Retrieval source accuracy         : {src_hit}/{src_total} = {pct(src_hit, src_total)}")
    print(f"Abstention accuracy               : {abst_ok}/{abst_total} = {pct(abst_ok, abst_total)}")
    print("================================================")


def pct(a, b):
    return f"{(100 * a / b):.0f}%" if b else "n/a"


if __name__ == "__main__":
    main()
