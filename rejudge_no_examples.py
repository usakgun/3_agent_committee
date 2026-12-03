"""Committee variant asked by the advisor: the judge does NOT see the in-context examples.

Agent A's and Agent B's answers are NOT asked again: they are read from the committee run that already exists
(committee_<mode>_<ds>.csv, --examples, default consensus), and only the judge is called again, with the same record and the same two
answers but without the examples block. So the only difference from the original run is the judge's input.

Output: <out>/committee_<mode>_judge_noex_<ds>.csv and ..._calls.jsonl (full prompt and answer of every call).
One judge call per record: with gpt-6-luna roughly 0.3 $ for the three datasets (500 records each).
Resumable, cost cap (--max-usd), --dry for a free test with a fake judge.

Uses the same --model / --effort options as icl_experiments.py and reads that model's committee run.

Colab (from the code2 folder):
  !python rejudge_no_examples.py --uci ../data/UCI_Credit_Card.csv --paysim ../data/paysim.csv --ieee ../data/train_transaction.csv --show 1
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import data_prep as dp
import icl_experiments as ix
import prompts


def run(ds, path, a, judge):
    src = os.path.join(a.out, f"committee_{a.examples}_{ds}.csv")
    if not os.path.exists(src):
        print(f"\n{ds}: {src} not found, skipped")
        return
    print(f"\n=== judge without examples | {ds} ===")
    _, ev, tc, schema = ix.load_data(ds, path, a.random_ids)
    com = pd.read_csv(src).set_index("row_id")
    com = com[(com["a_ok"] == 1) & (com["b_ok"] == 1)]
    dst, log = (os.path.join(a.out, f"committee_{a.examples}_judge_noex_{ds}{x}") for x in (".csv", "_calls.jsonl"))
    done = set(pd.read_csv(dst)["row_id"]) if os.path.exists(dst) else set()
    todo = [rid for rid in com.index if rid not in done][: (a.limit or None)]
    print(f"    {len(com)} committee records, already re-judged {len(done)}, to do {len(todo)}")

    def answer(r, who):
        return {"decision": bool(r[f"{who}_decision"]), "risk_score": float(r[f"{who}_score"]),
                "justification": str(r[f"{who}_justification"])}

    def work(rid):
        r = com.loc[rid]
        record = dp.clean_row_dict(ev.loc[rid], tc)
        prompt = ix.judge_prompt(ds, schema, record, answer(r, "a"), answer(r, "b"), examples_block="")
        return rid, ix.call(judge, prompt, "judge_no_examples")

    shown, consecutive, stop = 0, 0, None
    chunk = 4 * a.workers   # submit a few calls at a time, so the cost cap and the failure stop really stop it
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for start in range(0, len(todo), chunk):
            for rid, c in pool.map(work, todo[start:start + chunk]):
                a.spent[0] += c["cost"]
                with open(log, "a") as fh:
                    fh.write(json.dumps({"row_id": int(rid), **c}, ensure_ascii=False, default=str) + "\n")
                if c["infra"] or c["parsed"] is None:
                    print(f"    record {rid}: no usable answer, not saved ({c['error'][:100]})")
                    consecutive = consecutive + 1 if c["infra"] else 0
                    if consecutive >= prompts.MAX_CONSECUTIVE_INFRA_ERRORS:
                        stop = "too many API failures in a row: check the key / balance and re-run (progress is kept)"
                    continue
                consecutive = 0
                r = com.loc[rid]
                w = c["parsed"]["winner"]
                pd.DataFrame([{
                    "row_id": rid, "true": int(r["true"]), "winner_no_examples": w,
                    "winner_with_examples": r["winner"],
                    "final_decision": int(r[f"{w.lower()}_decision"]), "final_score": float(r[f"{w.lower()}_score"]),
                    "judge_justification": c["parsed"]["justification"], "cost_usd": c["cost"],
                    "prompt_tokens": c["in"], "completion_tokens": c["out"], "model_name": c["model"],
                }]).to_csv(dst, mode="a", header=not os.path.exists(dst), index=False)
                if shown < a.show:
                    print(f"\n--- PROMPT to judge (no examples), record {rid} ---\n{c['prompt']}\n--- ANSWER ---\n"
                          f"{json.dumps(c['parsed'], ensure_ascii=False, indent=1)}")
                    shown += 1
                if a.spent[0] > a.max_usd:
                    stop = f"cost cap {a.max_usd} $ reached; re-run to continue"
            if stop:
                print(f"    STOPPED: {stop}")
                break

    d = pd.read_csv(dst) if os.path.exists(dst) else None
    if d is not None and d["true"].nunique() == 2:
        same = (d["winner_no_examples"] == d["winner_with_examples"]).mean()
        orig = com.loc[d["row_id"], "final_score"].to_numpy()
        print(f"    RESULT ({len(d)} records): judge picks B {100 * (d['winner_no_examples'] == 'B').mean():.0f}% "
              f"(with examples it was {100 * (d['winner_with_examples'] == 'B').mean():.0f}%) | same winner as "
              f"with examples on {100 * same:.0f}% | PR-AUC {average_precision_score(d['true'], d['final_score']):.3f} "
              f"(with examples {average_precision_score(d['true'], orig):.3f}) | final decisions changed: "
              f"{int((d['final_decision'] != com.loc[d['row_id'], 'final_decision'].to_numpy()).sum())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uci")
    ap.add_argument("--paysim")
    ap.add_argument("--ieee")
    ap.add_argument("--max-usd", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--show", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    ix.add_model_args(ap)
    ap.add_argument("--out", default=None, help="folder of the committee run; default: that model's own folder")
    ap.add_argument("--examples", choices=["random", "consensus", "aggregation"], default="consensus",
                    help="which committee run to re-judge")
    ap.add_argument("--random-ids", default=ix.RANDOM_IDS)
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    if a.cache:
        dp.CACHE_DIR = a.cache
    ix.set_model(a)
    a.out = a.out or ix.default_out(ix.MODEL, ix.EFFORT)
    _, _, judge = ix.make_llms(a.dry)
    a.spent = [0.0]
    for ds, path in (("uci", a.uci), ("paysim", a.paysim), ("ieee", a.ieee)):
        if path:
            run(ds, path, a, judge)
    print(f"\nCost of this run: {a.spent[0]:.4f} $ before VAT ({1.2 * a.spent[0]:.4f} $ with 20% VAT)")


if __name__ == "__main__":
    main()
