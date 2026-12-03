"""Analysis of the in-context-learning runs. NO API calls, no cost. Reads the runs folder (--out, default the
version-2 gpt-6-luna folder) and the classic-model results; writes only <out>/analysis_summary.csv.

Sections
  [1] integrity: every run has the same records (balanced); committee rows made all 3 calls
  [2] PR-AUC of every system next to the classic models (same records)
  [3] paired differences: same records, same bootstrap resamples for both systems -> is the difference real?
      (few-shot vs zero-shot; trained example selection vs untrained; committee vs the single agent)
  [4] copying: how often B gives A's decision, compared with how often two agents that do NOT see each other
      agree (Agent A vs the single few-shot agent: same examples, same example order, nearly the same prompt)
  [5] judge: whom it picks, and whether it simply prefers the higher score or the longer justification
  [4] and [5] are printed for each committee run (random, consensus, aggregation examples, and the consensus
      run where B does NOT see A). [5] also reports, on the records where A and B disagree, how often the judge
      picks the analyst whose decision is correct.
  [6] PaySim only (needs --paysim): how often each system says "fraud" per transaction type
  [7] if the folder is version 2 and --v1 is given: the old gpt-4o-mini results next to the new ones on the 300
      records both versions share

Colab (from the code2 folder):
  !python analyze_icl.py --paysim ../data/paysim.csv
  (the old gpt-4o-mini analysis: add --out <BASE_DIR>/runs_icl_v1 --classic <BASE_DIR>/classic_baselines_v1/classic_results.csv --v1 "")
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import icl_experiments as ix
import prompts

MODES = ["random", "consensus", "aggregation"]
SYSTEMS = ([("zeroshot_none", "zero-shot")]
           + [(f"zeroshot_{m}", f"few-shot, {m} examples") for m in MODES]
           + [(f"committee_{m}", f"committee, {m} examples") for m in MODES]
           + [("committee_consensus_independent", "committee, consensus, B NOT seeing A")])
# committee runs: (file key, label, matching single-agent run, does B see A?)
COMMITTEES = ([(f"committee_{m}", f"{m} examples", f"zeroshot_{m}", True) for m in MODES]
              + [("committee_consensus_independent", "consensus examples, B does NOT see A", "zeroshot_consensus", False)])
PAIRS = ([(f"zeroshot_{m}", "zeroshot_none") for m in MODES]
         + [("zeroshot_consensus", "zeroshot_random"), ("zeroshot_aggregation", "zeroshot_random"),
            ("zeroshot_aggregation", "zeroshot_consensus")]
         + [(f"committee_{m}", f"zeroshot_{m}") for m in MODES]
         + [("committee_consensus_independent", "zeroshot_consensus"),
            ("committee_consensus_independent", "committee_consensus")])
N_BOOT, SEED = 2000, 42


def load(out, ds):
    runs = {}
    for key, _ in SYSTEMS:
        f = os.path.join(out, f"{key}_{ds}.csv")
        if os.path.exists(f):
            runs[key] = pd.read_csv(f).set_index("row_id").sort_index()
    return runs


def integrity(ds, runs):
    ok = True
    ids = None
    for key, d in runs.items():
        good = d.index.is_unique and len(d) == 2 * int(d["true"].sum())
        same = ids is None or set(d.index) == ids
        ids = ids or set(d.index)
        extra = ""
        if key.startswith("committee_"):
            extra = (f" | rows with all 3 calls: {int((d['n_calls'] == 3).sum())} | judge skipped: "
                     f"{int(d['judge_skipped'].sum())}")
        print(f"    {key:22s} records {len(d)}, positive {int(d['true'].sum())}, unique {d.index.is_unique}, "
              f"same records as the others {same}, fallback {int(d['fallback'].sum())}{extra}")
        ok = ok and good and same
    print(f"    -> {'OK' if ok else 'PROBLEM: the runs are not on the same balanced set of records'}")
    return ok


def paired(y, s1, s2, rng):
    diffs = []
    n = len(y)
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        diffs.append(average_precision_score(y[i], s1[i]) - average_precision_score(y[i], s2[i]))
    diffs = np.array(diffs)
    return (average_precision_score(y, s1) - average_precision_score(y, s2),
            np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), float((diffs <= 0).mean()))


def agreement(d1, d2):
    obs = float((d1 == d2).mean())
    p1, p2 = d1.mean(), d2.mean()
    chance = float(p1 * p2 + (1 - p1) * (1 - p2))   # agreement expected if they decided independently
    return obs, chance


def analyse(ds, runs, classic, rng, summary):
    print(f"\n{'=' * 30} {ds} {'=' * 30}")
    print("[1] integrity")
    if not integrity(ds, runs):
        return
    y = next(iter(runs.values()))["true"].to_numpy()

    print(f"[2] PR-AUC on the same {len(y)} records (chance 0.50)")
    for key, name in SYSTEMS:
        if key in runs:
            ap = average_precision_score(y, runs[key]["final_score"].to_numpy())
            says = runs[key]["final_decision"].mean()
            print(f"    {name:34s} {ap:.3f}   (says 'true' on {100 * says:.0f}%)")
            summary.append({"dataset": ds, "system": name, "pr_auc": ap, "says_true": says})
    if classic is not None:
        c = classic[(classic["dataset"] == ds) & (classic["eval_set"] == "random")]
        for _, r in c.iterrows():
            print(f"    {'classic: ' + r['model']:34s} {r['pr_auc']:.3f}")

    print("[3] paired differences (same records, same resamples; 'P(diff<=0)' small = difference is real)")
    for a, b in PAIRS:
        if a in runs and b in runs:
            d, lo, hi, p = paired(y, runs[a]["final_score"].to_numpy(), runs[b]["final_score"].to_numpy(), rng)
            name_a, name_b = dict(SYSTEMS)[a], dict(SYSTEMS)[b]
            verdict = "real" if lo > 0 or hi < 0 else "not distinguishable from noise"
            print(f"    {name_a} minus {name_b}: {d:+.3f}  [95% CI {lo:+.3f} to {hi:+.3f}]  "
                  f"P(diff<=0) {p:.3f}  -> {verdict}")

    for key, label, single, b_sees_a in COMMITTEES:
        if key not in runs:
            continue
        c = runs[key]
        both = c[(c["a_ok"] == 1) & (c["b_ok"] == 1)]
        print(f"[4] committee, {label} -- does B just take A's decision?")
        obs, ch = agreement(both["a_decision"], both["b_decision"])
        who = "B (sees A)" if b_sees_a else "B (does NOT see A)"
        print(f"    {who} vs A: same decision {100 * obs:.1f}% (chance level {100 * ch:.1f}%)")
        if single in runs:
            z = runs[single].loc[both.index, "final_decision"]
            obs2, ch2 = agreement(both["a_decision"], z)
            print(f"    single few-shot agent (does NOT see A) vs A: same decision {100 * obs2:.1f}% "
                  f"(chance level {100 * ch2:.1f}%)")
            if b_sees_a:
                print(f"    -> agreement rises from {100 * obs2:.1f}% to {100 * obs:.1f}% when the second agent sees the first")
        if not b_sees_a and "committee_consensus" in runs:
            s = runs["committee_consensus"]
            s = s[(s["a_ok"] == 1) & (s["b_ok"] == 1)]
            common = s.index.intersection(both.index)
            obs3, _ = agreement(s.loc[common, "a_decision"], s.loc[common, "b_decision"])
            print(f"    -> B agrees with A on {100 * obs3:.1f}% when it sees A and on "
                  f"{100 * agreement(both.loc[common, 'a_decision'], both.loc[common, 'b_decision'])[0]:.1f}% "
                  f"when it does not ({len(common)} records)")
        shift = both["b_score"] - both["a_score"]
        toward = np.where(both["a_decision"] == 1, shift > 0, shift < 0)
        print(f"    B's score vs A's: mean change {shift.mean():+.3f}; B moves further in A's own direction on "
              f"{100 * toward.mean():.0f}% of records, the other way on "
              f"{100 * (np.where(both['a_decision'] == 1, shift < 0, shift > 0)).mean():.0f}%")

        print(f"[5] committee, {label} -- judge")
        w = c["winner"].value_counts()
        note = "B always answers second and has seen A" if b_sees_a else "B has NOT seen A"
        print(f"    picks A {int(w.get('A', 0))}, B {int(w.get('B', 0))} ({note})")
        diff = both[both["a_score"] != both["b_score"]]
        if len(diff):
            higher = np.where(diff["b_score"] > diff["a_score"], "B", "A")
            print(f"    when the scores differ ({len(diff)} records) it picks the HIGHER score "
                  f"{100 * (diff['winner'].to_numpy() == higher).mean():.0f}% of the time")
        la, lb = both["a_justification"].str.len(), both["b_justification"].str.len()
        longer = np.where(lb > la, "B", np.where(la > lb, "A", ""))
        has_longer = longer != ""
        if has_longer.any():
            print(f"    it picks the LONGER justification "
                  f"{100 * (both['winner'].to_numpy()[has_longer] == longer[has_longer]).mean():.0f}% "
                  f"of the time (B is longer on {100 * (lb > la).mean():.0f}% of records)")
        dis = both[(both["a_decision"] != both["b_decision"]) & (both["winner"].isin(["A", "B"]))]
        print(f"    records where A and B disagree, so the judge could change the decision: {len(dis)}")
        if len(dis):
            right = np.where(dis["winner"] == "A", dis["a_decision"], dis["b_decision"]) == dis["true"]
            print(f"    on those records the judge picks the CORRECT analyst {int(right.sum())} of {len(dis)} times "
                  f"({100 * right.mean():.0f}%; picking at random would give about 50%)")
            summary.append({"dataset": ds, "system": f"committee, {label}", "disagreements": len(dis),
                            "judge_correct_on_disagreements": float(right.mean())})


def paysim_types(out, path):
    print(f"\n{'=' * 30} PaySim: share of records called fraud, per transaction type {'=' * 30}")
    df = pd.read_csv(path, nrows=2_500_000, usecols=["step", "type"])
    df = df.sort_values("step", kind="stable").reset_index(drop=True)   # same order as data_prep
    rows = []
    for key, name in SYSTEMS:
        f = os.path.join(out, f"{key}_paysim.csv")
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        d["type"] = df.loc[d["row_id"], "type"].to_numpy()
        g = d.groupby(["type", "true"])["final_decision"].agg(["mean", "count"])
        g.columns = [name, "n"]
        rows.append(g[[name]])
        if key == "zeroshot_none":
            n_records = g["n"]
    if rows:
        t = pd.concat(rows, axis=1)
        t.insert(0, "records", n_records)
        print("    (true = 1 rows are real frauds; fraud only exists in TRANSFER and CASH_OUT)")
        print((t.round(2)).to_string())
        z = os.path.join(out, "zeroshot_none_paysim.csv")
        if os.path.exists(z):
            d = pd.read_csv(z)
            d["type"] = df.loc[d["row_id"], "type"].to_numpy()
            print("\n    zero-shot, three legitimate transactions it called fraud, with its justification:")
            for _, r in d[(d["true"] == 0) & (d["final_decision"] == 1)].head(3).iterrows():
                print(f"    - {r['type']}, score {r['final_score']:.2f}: {r['justification']}")


def compare_v1(out, v1, summary):
    """Old (gpt-4o-mini, 2 + 2 examples) vs new results, PR-AUC on the 300 records both evaluation sets share."""
    print(f"\n{'=' * 30} version 1 (runs_icl_v1) vs this folder, on the 300 shared records {'=' * 30}")
    for ds in ("uci", "paysim", "ieee"):
        for key, name in SYSTEMS:
            f_old, f_new = os.path.join(v1, f"{key}_{ds}.csv"), os.path.join(out, f"{key}_{ds}.csv")
            if not (os.path.exists(f_old) and os.path.exists(f_new)):
                continue
            o, n = pd.read_csv(f_old).set_index("row_id"), pd.read_csv(f_new).set_index("row_id")
            common = o.index.intersection(n.index)
            if len(common) < 2 or o.loc[common, "true"].nunique() < 2:
                continue
            y = o.loc[common, "true"].to_numpy()
            a_old = average_precision_score(y, o.loc[common, "final_score"])
            a_new = average_precision_score(y, n.loc[common, "final_score"])
            print(f"    {ds:7s} {name:34s} old {a_old:.3f} | new {a_new:.3f}  ({len(common)} records)")
            summary.append({"dataset": ds, "system": name, "pr_auc_v1_on_shared": a_old,
                            "pr_auc_v2_on_shared": a_new, "n_shared": len(common)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=ix.default_out("gpt-6-luna", "none"))
    ap.add_argument("--classic", default=f"{prompts.BASE_DIR}/classic_baselines_v2/classic_results.csv")
    ap.add_argument("--v1", default=f"{prompts.BASE_DIR}/runs_icl_v1",
                    help="version-1 folder for section [7]; only read")
    ap.add_argument("--paysim", default=None, help="PaySim CSV, for the per-type breakdown")
    a = ap.parse_args()
    classic = pd.read_csv(a.classic) if os.path.exists(a.classic) else None
    rng, summary = np.random.default_rng(SEED), []
    for ds in ("uci", "paysim", "ieee"):
        runs = load(a.out, ds)
        if runs:
            analyse(ds, runs, classic, rng, summary)
    if a.paysim:
        paysim_types(a.out, a.paysim)
    if a.v1 and os.path.isdir(a.v1) and os.path.abspath(a.v1) != os.path.abspath(a.out):
        compare_v1(a.out, a.v1, summary)
    if summary:
        f = os.path.join(a.out, "analysis_summary.csv")
        pd.DataFrame(summary).to_csv(f, index=False)
        print(f"\nSaved: {f}")


if __name__ == "__main__":
    main()
