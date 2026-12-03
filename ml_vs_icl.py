"""Classic models vs the LLM runs on the SAME evaluation records (500 in version 2). NO API calls, no cost.

Sections
  [A] all metrics for every LLM run (PR-AUC, ROC-AUC, F1, precision, recall, precision at the real class ratio)
  [B] classic models trained on the full training part: per-record probabilities on the evaluation records,
      their mean (ensemble = model aggregation), and the same metrics
  [C] classic models trained ONLY on the 6 in-context examples the LLM saw (random, consensus and aggregation
      sets), i.e. the same information the LLM gets. XGBoost / LightGBM get small-data settings (with their
      defaults a leaf needs more records than 6, so they could not split at all); a 1-nearest-neighbour row is
      added because it is the natural "learn from a few examples" baseline.
  [D] LLM committee aggregation (per example mode): mean of Agent A's and B's scores instead of the judge's pick
  [E] PaySim: share of the evaluation records called fraud (probability / score >= 0.5) per transaction type,
      for the classic models next to the LLM runs

Writes only <out>/ml_vs_icl_results.csv (and nothing else).

Colab (from the code2 folder):
  !python ml_vs_icl.py --uci ../data/UCI_Credit_Card.csv --paysim ../data/paysim.csv --ieee ../data/train_transaction.csv
  (PaySim trains the four models on 1.75 million rows again: several minutes)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score, precision_score, recall_score,
                             confusion_matrix)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import data_prep as dp
import icl_experiments as ix
import prompts

MODES = ["random", "consensus", "aggregation"]
LLM_RUNS = ([("zeroshot_none", "LLM zero-shot")]
            + [(f"zeroshot_{m}", f"LLM few-shot, {m} examples") for m in MODES]
            + [(f"committee_{m}", f"LLM committee, {m} examples") for m in MODES]
            + [("committee_consensus_independent", "LLM committee, consensus, B not seeing A")])


def metrics(y, s, decision=None, prior=None):
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    pred = (s >= 0.5).astype(int) if decision is None else np.asarray(decision).astype(int)
    out = {"pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s) if len(np.unique(s)) > 1 else 0.5,
           "f1": f1_score(y, pred, zero_division=0), "precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred, zero_division=0), "says_true": pred.mean()}
    if prior is not None:
        out["precision_real_ratio"] = ix._reweighted_precision(y, pred, prior)
    return out


def show(rows, title):
    print(f"  {title}")
    print(f"    {'system':46s} {'PR-AUC':>7s} {'ROC-AUC':>8s} {'F1':>6s} {'prec':>6s} {'recall':>7s} "
          f"{'prec@real':>9s} {'says true':>9s}")
    for r in rows:
        print(f"    {r['system']:46s} {r['pr_auc']:7.3f} {r['roc_auc']:8.3f} {r['f1']:6.3f} {r['precision']:6.3f} "
              f"{r['recall']:7.3f} {r.get('precision_real_ratio', np.nan):9.3f} {100 * r['says_true']:8.0f}%")


def full_models():
    m = {"RandomForest": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
         "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))}
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist",
                                     eval_metric="logloss", random_state=42, n_jobs=-1)
    except ImportError:
        print("    xgboost not installed: skipped")
    try:
        from lightgbm import LGBMClassifier
        m["LightGBM"] = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42,
                                       n_jobs=-1, verbose=-1)
    except ImportError:
        print("    lightgbm not installed: skipped")
    return m


def few_example_models():
    m = {"RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
         "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
         "1-nearest-neighbour": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))}
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.3, min_child_weight=0,
                                     tree_method="exact", eval_metric="logloss", random_state=42)
    except ImportError:
        print("    WARNING: xgboost not installed, its row is missing")
    try:
        from lightgbm import LGBMClassifier
        m["LightGBM"] = LGBMClassifier(n_estimators=50, learning_rate=0.3, num_leaves=4, min_child_samples=1,
                                       min_data_in_bin=1, min_sum_hessian_in_leaf=0, random_state=42, verbose=-1)
    except ImportError:
        print("    WARNING: lightgbm not installed, its row is missing")
    return m


def run(ds, path, out, random_ids, summary):
    print(f"\n{'=' * 40} {ds} {'=' * 40}")
    train, ev, tc, schema = ix.load_data(ds, path, random_ids)
    feats = train.drop(columns=[tc]).select_dtypes(include=[np.number, "bool"]).columns.tolist()
    X_tr, y_tr = train[feats].fillna(0).to_numpy(float), train[tc].astype(int).to_numpy()
    X_ev, y = ev[feats].fillna(0).to_numpy(float), ev[tc].astype(int).to_numpy()
    prior = ix.PRIORS[ds]

    # [A] LLM runs
    rows_a, llm = [], {}
    for key, name in LLM_RUNS:
        f = os.path.join(out, f"{key}_{ds}.csv")
        if os.path.exists(f):
            d = pd.read_csv(f).set_index("row_id").loc[ev.index]
            llm[key] = d
            rows_a.append({"system": name, **metrics(y, d["final_score"], d["final_decision"], prior)})
    if rows_a:
        show(rows_a, "[A] LLM runs (decision = the model's own true/false)")

    # [B] classic models on the full training part, and their mean
    probs, rows_b = {}, []
    for name, model in full_models().items():
        model.fit(X_tr, y_tr)
        probs[name] = model.predict_proba(X_ev)[:, 1]
        rows_b.append({"system": f"{name} (full training part)", **metrics(y, probs[name], prior=prior)})
    if probs:
        ens = np.mean(list(probs.values()), axis=0)
        rows_b.append({"system": f"mean of the {len(probs)} classic models", **metrics(y, ens, prior=prior)})
    show(rows_b, "[B] classic models trained on the full training part (decision = probability >= 0.5)")
    print("    note: these models learned the REAL (low) positive rate, so at 0.5 they say 'true' rarely on this")
    print("    balanced set; their F1 / precision / recall are not comparable to the LLM's. Compare PR-AUC and ROC-AUC,")
    print("    which do not depend on a threshold.")

    # [C] classic models trained only on the in-context examples
    rows_c = []
    for mode in MODES:
        f = os.path.join(out, f"examples_{mode}_{ds}.json")
        if not os.path.exists(f):
            print(f"    {f} not found: run icl_experiments.py with --examples {mode} first")
            continue
        ex = json.load(open(f))
        Xk = train.loc[ex["ids"], feats].fillna(0).to_numpy(float)
        yk = np.asarray(ex["labels"])
        k = len(yk)
        assert yk.sum() * 2 == k and not set(ex["ids"]) & set(ev.index)
        for name, model in few_example_models().items():
            model.fit(Xk, yk)
            p = model.predict_proba(X_ev)[:, 1]
            rows_c.append({"system": f"{name}, {k} {mode} examples", **metrics(y, p, prior=prior)})
    if rows_c:
        show(rows_c, "[C] classic models trained ONLY on the same examples the LLM saw")

    # [D] committee: mean of A and B instead of the judge
    rows_d = []
    for m in MODES + ["consensus_independent"]:
        if f"committee_{m}" not in llm:
            continue
        c = llm[f"committee_{m}"]
        s = c[["a_score", "b_score"]].mean(axis=1)
        rows_d.append({"system": f"committee {m}: judge's pick (as run)",
                       **metrics(y, c["final_score"], c["final_decision"], prior)})
        rows_d.append({"system": f"committee {m}: mean of A and B", **metrics(y, s, prior=prior)})
        rows_d.append({"system": f"committee {m}: Agent A only", **metrics(y, c["a_score"], c["a_decision"], prior)})
        rows_d.append({"system": f"committee {m}: Agent B only", **metrics(y, c["b_score"], c["b_decision"], prior)})
    if rows_d:
        show(rows_d, "[D] committee aggregation")

    for section, rows in (("A", rows_a), ("B", rows_b), ("C", rows_c), ("D", rows_d)):
        for r in rows:
            summary.append({"dataset": ds, "section": section, **r})

    # [E] PaySim per transaction type
    if ds == "paysim":
        types = [c for c in feats if c.startswith("type_")]
        t = pd.Series(np.array(types)[ev[types].to_numpy().argmax(axis=1)], index=ev.index).str.replace("type_", "")
        cols = {"records": pd.Series(1, index=ev.index)}
        for name, p in probs.items():
            cols[name] = pd.Series((p >= 0.5).astype(int), index=ev.index)
        for key, name in LLM_RUNS:
            if key in llm:
                cols[name.replace("LLM ", "")] = llm[key]["final_decision"]
        df = pd.DataFrame(cols).assign(type=t, true=y)
        g = df.groupby(["type", "true"]).agg({k: ("sum" if k == "records" else "mean") for k in cols})
        print("\n  [E] PaySim: share of records called fraud, per transaction type and true label "
              "(fraud only exists in TRANSFER and CASH_OUT)")
        print("      classic models: probability >= 0.5; LLM runs: their own true/false decision")
        print(g.round(2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uci")
    ap.add_argument("--paysim")
    ap.add_argument("--ieee")
    ap.add_argument("--out", default=ix.default_out("gpt-6-luna", "none"), help="folder of the LLM runs")
    ap.add_argument("--random-ids", default=ix.RANDOM_IDS)
    ap.add_argument("--cache", default=None, help="override data_prep.CACHE_DIR (testing only)")
    a = ap.parse_args()
    if a.cache:
        dp.CACHE_DIR = a.cache
    summary = []
    for ds, path in (("uci", a.uci), ("paysim", a.paysim), ("ieee", a.ieee)):
        if path:
            run(ds, path, a.out, a.random_ids, summary)
    if summary:
        f = os.path.join(a.out, "ml_vs_icl_results.csv")
        pd.DataFrame(summary).to_csv(f, index=False)
        print(f"\nSaved: {f}")


if __name__ == "__main__":
    main()
