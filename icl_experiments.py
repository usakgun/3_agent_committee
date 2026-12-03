"""In-context-learning experiments on the fixed RANDOM evaluation set (advisor's plan, Nov 2026).

Version 2 (24 Nov 2026): 500 evaluation records per dataset (250 positive / 250 negative; the 300 records of
version 1 are kept inside them), 3 positive + 3 negative examples, model gpt-6-luna by default. Results go to
a new folder; the version-1 results (runs_icl_v1/, gpt-4o-mini, 300 records, 2 + 2 examples) are never touched.

Systems
  zeroshot   one LLM call per record. --examples none | random | consensus | aggregation
             (none = plain zero-shot; the others = few-shot ICL with 3 positive + 3 negative labelled examples)
  committee  three agents per record:
               Agent A  sees the examples and the record -> justification, decision (true/false), risk_score
               Agent B  same, and also sees Agent A's full answer (use --independent to hide it); B samples with
                        its own seed (SEED_B), so without A's answer it is a real second opinion, not a near-copy
               Judge    sees the same examples (same order), the record and both answers -> justification,
                        winner (A or B); it has the same information as the agents it judges
             The final decision and score are the winner's, so the judge cannot invent a third answer.

Examples (in-context learning), chosen only from the TRAINING part, never from the evaluated records:
  random       ("untrained") 3 positives and 3 negatives drawn at random (fixed seed); no classic model involved.
  consensus    ("trained") clear cases: training records that ALL four classic models (Random Forest, XGBoost,
               LightGBM, logistic regression; out-of-fold predictions, so a model never scores a record it was
               trained on) put on the correct side of 0.5; drawn at random among them.
  aggregation  ("trained, model aggregation") the four models' probabilities are averaged (soft voting); the
               records this averaged model is most sure about, on the correct side, are taken.
  In PaySim, consensus and aggregation take examples only from TRANSFER and CASH_OUT, with at least one of each
  per class, so the transaction type alone cannot explain the label (fraud only occurs in those two types).
  The chosen examples are saved once per dataset and mode and re-used by every system, so the few-shot and
  the committee runs see exactly the same examples. Their order in the prompt is shuffled per record (seed from
  the record id), because a fixed order would put the same label last everywhere and models tend to repeat the
  last example's label; the same record gets the same order in every system.

Every prompt (all systems, with or without examples) also explains what the columns mean, from the data owners'
own descriptions (e.g. UCI's repayment-status codes). It says what a column is, never which values mean fraud.

Model: --model (default gpt-6-luna) and --effort (reasoning level of gpt-5/6 models; default none = no hidden
reasoning, temperature 0.3 as before). Each model writes to its own folder runs_icl_v2_<model>[_effort-<effort>].

Everything is logged: <out>/<system>_<mode>_<ds>.csv (one row per record) and <out>/<system>_<mode>_<ds>_calls.jsonl
(one line per model call, with the FULL prompt text and the full answer). --show N prints the first N records'
prompts and answers to the screen.

Safety
  - Reads the data CSVs and cached_splits_random_v2/ (made by classic_baselines.py). Writes only to --out.
    Refuses to write into runs_v4/, runs_icl_v1/ or any cache folder.
  - Resumable: re-running skips records already saved. Rows from a different version of this code are refused.
  - Hard cost cap per run (--max-usd), and it stops after 5 API failures in a row.
  - --dry uses a fake model: no API, no cost.

Colab (from the code2 folder; API key from Colab Secrets as usual):
  pilot:  !python icl_experiments.py --system zeroshot --examples consensus --uci ../data/UCI_Credit_Card.csv --limit 20 --show 1
  full:   !python icl_experiments.py --system committee --examples consensus --uci ../data/UCI_Credit_Card.csv --paysim ../data/paysim.csv --ieee ../data/train_transaction.csv --show 1
"""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score, roc_auc_score,
                             confusion_matrix)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import data_prep as dp
import prompts

SEED = 42

# ---- Model (19 Nov 2026: the advisor asked to move from gpt-4o-mini to a newer, still cheap model).
# $ per 1M tokens: input, cached input, output. OpenAI pricing page, standard tier, checked 2026-11-19.
# Reasoning models bill their hidden reasoning tokens as output tokens; they are counted in "out" below.
PRICES = {
    "gpt-4o-mini-2024-07-18": (0.15, 0.075, 0.60),
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6-sol": (2.00, 0.20, 10.00),
    "gpt-6.1-sol": (2.00, 0.10, 10.00),
}
NO_EFFORT_NONE = {"gpt-6.1-sol"}           # reasoning cannot be switched off on these
MODEL, EFFORT = prompts.MODEL_NAME, "none"  # set by main() from --model / --effort


def is_reasoning(model):
    return model.startswith(("gpt-5", "gpt-6"))


def default_out(model, effort):
    """Every model (and reasoning level) gets its own results folder, so runs never mix.
    The gpt-4o-mini results of 18-19 Nov (300 records, 2 + 2 examples) stay in runs_icl_v1/, never written to again."""
    tag = model + (f"_effort-{effort}" if is_reasoning(model) else "")
    return f"{prompts.BASE_DIR}/runs_icl_v2_{tag}"   # v2 = 500-record set, 3 + 3 examples


SEED_B = SEED + 1   # Agent B samples with its own seed: with B not seeing A, A and B would otherwise get an almost
                    # identical prompt AND the same seed, i.e. a near-copy of A instead of a second opinion
RANDOM_IDS = f"{prompts.BASE_DIR}/cached_splits_random_v2"   # 500 records (250 / 250), contains the old 300
N_EX_PER_CLASS = 3   # 3 positive + 3 negative in-context examples (24 Nov 2026; was 2 + 2 in runs_icl_v1)
PRIORS = {"uci": 0.2212, "paysim": 0.0013, "ieee": 0.0350}   # natural positive rates, as in data_prep
STRATA = {"paysim": ["type_TRANSFER", "type_CASH_OUT"]}       # PaySim examples: at least one per class from each type
QUESTION = {
    "uci": ("Predict whether this credit card client will DEFAULT on next month's payment. "
            "Answer true if the client will NOT pay (default), false if the client will pay."),
    "paysim": "Predict whether this mobile money transaction is FRAUD. Answer true if it is fraud, false if it is legitimate.",
    "ieee": "Predict whether this e-commerce card transaction is FRAUD. Answer true if it is fraud, false if it is legitimate.",
}


# ------------------------------------------------------------------------------------------------ output schemas
class Assessment(BaseModel):
    justification: str = Field(description="2-4 sentences that cite specific feature values of the record")
    decision: bool = Field(description="true = positive class (fraud / will default), false = negative class")
    risk_score: float = Field(ge=0.0, le=1.0, description="your probability that the answer is true")


class JudgeVerdict(BaseModel):
    justification: str = Field(description="2-4 sentences on why the chosen analyst's assessment is more correct")
    winner: Literal["A", "B"]


# ------------------------------------------------------------------------------------------------ data
def load_data(ds, path, random_ids_dir):
    """Labelled training part (same split as the agents' df_ref) and the saved random evaluation set."""
    builders = {"uci": dp.prepare_cc_default, "paysim": dp.prepare_paysim, "ieee": dp.prepare_ieee_cis}
    cap = {}

    def _capture(df_train, df_pool, target_col, n_pos=150, n_neg=150):
        cap["train"], cap["pool"] = df_train, df_pool
        return df_pool.groupby(target_col, group_keys=False).head(150)   # cheap stand-in; hard set not needed

    original = dp.select_hard_instances
    dp.select_hard_instances = _capture
    try:
        df_ref, _, target_col, _, _ = builders[ds](path)
    finally:
        dp.select_hard_instances = original
    train, pool = cap["train"], cap["pool"]
    assert train.index.equals(df_ref.index), "training rows differ from the agents' df_ref"
    f = os.path.join(random_ids_dir, f"{ds}_random_eval_ids.npy")
    if not os.path.exists(f):
        raise SystemExit(f"{f} not found: run classic_baselines.py first (it creates the random evaluation set).")
    ev = pool.loc[np.load(f, allow_pickle=True)]
    assert ev.index.is_unique and len(ev) == 2 * int(ev[target_col].sum()), "evaluation set is not balanced"
    assert not set(ev.index) & set(train.index), "evaluated records overlap the training part"
    return train, ev, target_col, df_ref.columns.tolist()


def _classic_models():
    models = {"RandomForest": dp.RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
              "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))}
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist",
                                          eval_metric="logloss", random_state=42, n_jobs=-1)
    except ImportError:
        _missing_model("xgboost")
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42,
                                            n_jobs=-1, verbose=-1)
    except ImportError:
        _missing_model("lightgbm")
    return models


def _missing_model(name):
    """The trained example selection is defined with all four models; never change it silently."""
    if os.environ.get("ICL_ALLOW_MISSING_MODELS") == "1":    # offline tests only
        print(f"    {name} not installed: TEST MODE, selection uses the other models")
        return
    raise SystemExit(f"{name} is not installed; the trained example selection needs all four classic models "
                     f"(in Colab: !pip install {name})")


def _consensus_candidates(train, target_col):
    """Out-of-fold probabilities of the classic models on a candidate pool from the training part."""
    rng = np.random.RandomState(SEED)
    pos = train[train[target_col] == 1]
    neg = train[train[target_col] == 0]
    pos = pos.sample(min(len(pos), 3000), random_state=rng)
    neg = neg.sample(min(len(neg), 10000), random_state=rng)
    cand = pd.concat([pos, neg])
    feats = cand.drop(columns=[target_col]).select_dtypes(include=[np.number, "bool"]).columns
    X, y = cand[feats].fillna(0).to_numpy(dtype=float), cand[target_col].astype(int).to_numpy()
    probs = {}
    for name, model in _classic_models().items():
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(3, shuffle=True, random_state=SEED).split(X, y):
            model.fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        probs[name] = oof
    P = pd.DataFrame(probs, index=cand.index)
    correct = np.where(y[:, None] == 1, P.to_numpy() > 0.5, P.to_numpy() < 0.5)
    cand = cand.assign(_all_correct=correct.all(axis=1), _mean_prob=P.mean(axis=1))
    return cand, list(probs)


def _pick(df, n, target_label, rng):
    """consensus: n records at random among 'all four models correct', else the most typical by mean probability."""
    clear = df[df["_all_correct"]]
    if len(clear) >= n:
        return clear.sample(n, random_state=rng).index.tolist(), "all models correct"
    ranked = df.sort_values("_mean_prob", ascending=(target_label == 0))
    return ranked.index[:n].tolist(), "fallback: most typical by mean probability (too few clear cases)"


def _pick_aggregated(df, n, target_label, rng):
    """aggregation: average the four models' probabilities (soft voting) and take the n records the averaged
    model is MOST sure about, on the correct side (highest mean for positives, lowest for negatives).
    Ties (e.g. many records at ~1.0) are broken at random with the fixed seed."""
    ok = df[(df["_mean_prob"] > 0.5) if target_label == 1 else (df["_mean_prob"] < 0.5)]
    if len(ok) < n:
        ok = df
    shuffled = ok.loc[rng.permutation(ok.index)]
    ranked = shuffled.sort_values("_mean_prob", ascending=(target_label == 0), kind="stable")
    return ranked.index[:n].tolist(), "most confident records of the averaged model"


def choose_examples(ds, mode, train, target_col, out_dir, examples_from=None):
    if mode == "none":
        return [], []
    f = os.path.join(out_dir, f"examples_{mode}_{ds}.json")
    src = os.path.join(examples_from, f"examples_{mode}_{ds}.json") if examples_from else None
    if not os.path.exists(f) and src and os.path.exists(src):
        # Another model must see exactly the same examples: copy them, never re-draw.
        with open(src) as fi, open(f, "w") as fo:
            fo.write(fi.read())
        print(f"    examples copied from {src}")
    if os.path.exists(f):
        saved = json.load(open(f))
        if len(saved["ids"]) != 2 * N_EX_PER_CLASS:
            raise SystemExit(f"{f} holds {len(saved['ids'])} examples, this code uses {2 * N_EX_PER_CLASS}")
        print(f"    examples re-used from {f}")
        return saved["ids"], saved["labels"]
    rng = np.random.RandomState(SEED)
    if mode == "random":
        p = train[train[target_col] == 1].sample(N_EX_PER_CLASS, random_state=rng).index.tolist()
        n = train[train[target_col] == 0].sample(N_EX_PER_CLASS, random_state=rng).index.tolist()
        note, used = "uniform random from the training part", []
    else:
        pick = _pick if mode == "consensus" else _pick_aggregated
        cand, used = _consensus_candidates(train, target_col)
        p, n, notes = [], [], []
        strata = STRATA.get(ds)
        for label, bucket in ((1, p), (0, n)):
            part = cand[cand[target_col] == label]
            if strata:
                # PaySim: only TRANSFER / CASH_OUT, at least one of each per class, the rest from either type
                part = part[part[strata].any(axis=1)]
                for col in strata:
                    ids, why = pick(part[part[col] == 1], 1, label, rng)
                    bucket += ids
                    notes.append(f"label {label}, {col}: {why}")
                rest = N_EX_PER_CLASS - len(strata)
                if rest > 0:
                    ids, why = pick(part.drop(index=bucket), rest, label, rng)
                    bucket += ids
                    notes.append(f"label {label}, either type: {why}")
            else:
                ids, why = pick(part, N_EX_PER_CLASS, label, rng)
                bucket += ids
                notes.append(f"label {label}: {why}")
        note = "; ".join(notes)
    ids = [x for pair in zip(p, n) for x in pair]   # stored order p,n,p,n,...; prompt order is shuffled per record
    labels = [int(train.loc[i, target_col]) for i in ids]
    assert labels == [1, 0] * N_EX_PER_CLASS and len(set(ids)) == len(ids)
    json.dump({"dataset": ds, "mode": mode, "ids": [int(i) for i in ids], "labels": labels,
               "models_used": used, "selection": note}, open(f, "w"), indent=1)
    print(f"    examples chosen ({note}); saved to {f}")
    return ids, labels


# ------------------------------------------------------------------------------------------------ prompts
def example_order(row_id, n):
    """Order of the examples for one evaluated record. A fixed order would put the same label last in every
    prompt, and models tend to repeat the last example's label (recency bias). So the order is shuffled per
    record, with a seed taken from the record id: reproducible, and identical across systems for the same record."""
    if n == 0:
        return []
    return np.random.RandomState((SEED * 1_000_003 + int(row_id)) % (2 ** 32)).permutation(n).tolist()


def _examples_block(train, target_col, ex_ids, ex_labels, order):
    if not ex_ids:
        return ""
    lines = ["Labelled examples from past records (for reference):"]
    for k, j in enumerate(order, 1):
        lines.append(f"Example {k}: {dp.clean_row_dict(train.loc[ex_ids[j]], target_col)}")
        lines.append(f"decision: {'true' if ex_labels[j] == 1 else 'false'}")
    return "\n".join(lines) + "\n\n"


# Column meanings, from the data owners' own descriptions (UCI repository / Yeh & Lien 2009; PaySim Kaggle page;
# IEEE-CIS Kaggle data description by Vesta). They state what a column IS, never which values mean fraud.
_UCI_MEANINGS = [
    "LIMIT_BAL: amount of credit given, in NT dollars (individual and family credit)",
    "SEX: 1 = male, 2 = female",
    "EDUCATION: 1 = graduate school, 2 = university, 3 = high school, 4 = others; 0, 5, 6 = unknown",
    "MARRIAGE: 1 = married, 2 = single, 3 = others; 0 = unknown",
    "AGE: age in years",
    "PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6: repayment status in September, August, July, June, May and April "
    "2005 (PAY_0 is the most recent month). -1 = paid duly; 1 = payment delayed by one month; 2 = delayed by two "
    "months; ...; 8 = eight months; 9 = nine months or more. The values -2 and 0 also occur but are not documented "
    "by the data owner (they are commonly read as -2 = no credit used, 0 = revolving credit, minimum paid)",
    "BILL_AMT1 ... BILL_AMT6: bill statement amount in NT dollars in September ... April 2005 (BILL_AMT1 is the most recent)",
    "PAY_AMT1 ... PAY_AMT6: amount paid in NT dollars in September ... April 2005 (PAY_AMT1 is the most recent)",
]
_PAYSIM_MEANINGS = [
    "amount: amount of the transaction, in local currency",
    "oldbalanceOrg, newbalanceOrig: balance of the customer who started the transaction, before and after it",
    "oldbalanceDest, newbalanceDest: balance of the recipient before and after the transaction "
    "(0 when the recipient is a merchant, for whom no balance is recorded)",
    "type_CASH_IN, type_CASH_OUT, type_DEBIT, type_PAYMENT, type_TRANSFER: transaction type; the column of the "
    "transaction's type is 1, the others are 0",
]
_IEEE_GROUPS = [   # (pattern, meaning); only groups that occur among the dataset's selected columns are listed
    (r"^TransactionAmt$", "transaction payment amount in USD"),
    (r"^card\d$", "payment card information (e.g. card type, category, issuing bank, country), encoded as numbers"),
    (r"^addr\d$", "address (billing region and billing country), encoded as numbers"),
    (r"^dist\d$", "distances, e.g. between billing address and other addresses; exact meaning not disclosed"),
    (r"^C\d+$", "counting features, e.g. how many addresses are associated with the payment card; exact meaning masked"),
    (r"^D\d+$", "time deltas, e.g. days between the card's previous transactions; exact meaning masked"),
    (r"^M\d$", "match flags, e.g. whether names on card and address match"),
    (r"^V\d+$", "features engineered by the data provider (ranking, counting, entity relations); meaning not disclosed"),
]


def column_meanings(ds, schema):
    if ds == "uci":
        lines = _UCI_MEANINGS
    elif ds == "paysim":
        lines = _PAYSIM_MEANINGS
    else:
        import re
        lines = []
        for pat, meaning in _IEEE_GROUPS:
            cols = [c for c in schema if re.match(pat, c)]
            if cols:
                lines.append(f"{', '.join(cols)}: {meaning}")
        other = [c for c in schema if not any(re.match(p, c) for p, _ in _IEEE_GROUPS)]
        if other:
            lines.append(f"{', '.join(other)}: meaning not disclosed by the data provider")
        lines.append("Most column meanings in this dataset are masked by the data provider for privacy")
    return "Column meanings:\n" + "\n".join(f"- {x}" for x in lines) + "\n"


def _header(ds, schema):
    return (f"Task: {QUESTION[ds]}\n"
            f"Columns: {schema}\n"
            f"{column_meanings(ds, schema)}"
            f"Missing values are shown as None.\n\n")


ANSWER_RULES = ("Return a justification (2-4 sentences citing specific feature values of the record), a decision "
                "(true or false) and a risk_score in [0, 1]: your probability that the answer is true.")


def agent_prompt(ds, schema, record, examples_block, role=None, other=None):
    who = f"You are {role}, an analyst in a two-analyst review.\n" if role else ""
    peer = ""
    if other is not None:
        peer = ("Agent A has already assessed the same record:\n"
                f"  decision: {str(other['decision']).lower()}, risk_score: {other['risk_score']:.2f}\n"
                f"  justification: {other['justification']}\n"
                "Review Agent A's assessment and give your own assessment.\n\n")
    return (_header(ds, schema) + who + examples_block + f"Record to assess: {record}\n\n" + peer + ANSWER_RULES)


def judge_prompt(ds, schema, record, a, b, examples_block):
    def fmt(x):
        return (f"  decision: {str(x['decision']).lower()}, risk_score: {x['risk_score']:.2f}\n"
                f"  justification: {x['justification']}\n")
    return (_header(ds, schema) + examples_block + f"Record: {record}\n\n"
            "Two analysts assessed this record.\nAgent A:\n" + fmt(a) + "Agent B:\n" + fmt(b) +
            "\nYou are the judge. Decide whose assessment is more correct for this record. "
            "Return a justification (2-4 sentences) and the winner ('A' or 'B').")


# ------------------------------------------------------------------------------------------------ model calls
def _usage(raw):
    u = getattr(raw, "usage_metadata", None) or {}
    meta = getattr(raw, "response_metadata", None) or {}
    cached = int((u.get("input_token_details") or {}).get("cache_read", 0))
    reasoning = int((u.get("output_token_details") or {}).get("reasoning", 0))   # already inside output_tokens
    return (int(u.get("input_tokens", 0)), cached, int(u.get("output_tokens", 0)),
            str(meta.get("model_name", "")), str(meta.get("system_fingerprint", "")), reasoning)


def _cost(i, c, o):
    p_in, p_cached, p_out = PRICES[MODEL]
    return (max(0, i - c) * p_in + c * p_cached + o * p_out) / 1e6


def call(llm, prompt, role):
    """One model call. Returns parsed answer (or None), and everything needed for the log."""
    t0 = time.time()
    try:
        res = llm.invoke(prompt)
    except Exception as e:   # raised only after the client's own retries: treated as an infrastructure failure
        return {"role": role, "prompt": prompt, "parsed": None, "infra": True, "error": str(e)[:300],
                "in": 0, "cached": 0, "out": 0, "reasoning": 0, "cost": 0.0, "model": "", "fp": "",
                "secs": time.time() - t0}
    parsed, raw = res.get("parsed"), res.get("raw")
    i, c, o, m, fp, rs = _usage(raw) if raw is not None else (0, 0, 0, "dry", "", 0)
    err = "" if parsed is not None else str(res.get("parsing_error") or "no parsed output")[:300]
    return {"role": role, "prompt": prompt, "parsed": parsed.model_dump() if parsed is not None else None,
            "raw_text": "" if parsed is not None or raw is None else str(getattr(raw, "content", ""))[:2000],
            "infra": False, "error": err, "in": i, "cached": c, "out": o, "reasoning": rs, "cost": _cost(i, c, o),
            "model": m, "fp": fp, "secs": time.time() - t0}


def make_llm(schema, seed=SEED):
    """gpt-4o-mini: exactly the client of the earlier runs (prompts.make_llm). Newer models are reasoning models:
    temperature is accepted only when reasoning is switched off (effort none), so it is sent only then; the answer
    format is enforced with OpenAI structured outputs (json_schema), which works at every reasoning level."""
    if MODEL == prompts.MODEL_NAME:
        return prompts.make_llm(schema, seed=seed)
    from langchain_openai import ChatOpenAI
    kw = dict(model=MODEL, seed=seed, max_retries=prompts.MAX_RETRIES, reasoning_effort=EFFORT)
    if EFFORT == "none":
        kw["temperature"] = prompts.TEMPERATURE
    return ChatOpenAI(**kw).with_structured_output(schema, method="json_schema", include_raw=True)


def make_llms(dry):
    """(single agent / Agent A, Agent B, judge). Agent B differs from A only in its sampling seed."""
    if not dry:
        prompts.require_api_key()
        return make_llm(Assessment), make_llm(Assessment, seed=SEED_B), make_llm(JudgeVerdict)

    class _FakeAgent:   # offline test only: random answers, zero tokens
        def __init__(self):
            self.rng = np.random.default_rng(0)

        def invoke(self, prompt):
            s = float(self.rng.uniform())
            if "Agent A has already" in prompt and self.rng.uniform() < 0.8:   # imitate copying
                s = float(prompt.split("risk_score: ")[1][:4])
            return {"parsed": Assessment(justification="dry run", decision=s >= 0.5, risk_score=s), "raw": None}

    class _FakeJudge:
        def __init__(self):
            self.rng = np.random.default_rng(1)

        def invoke(self, prompt):
            return {"parsed": JudgeVerdict(justification="dry run", winner="A" if self.rng.uniform() < 0.5 else "B"),
                    "raw": None}
    fake = _FakeAgent()
    return fake, fake, _FakeJudge()


# ------------------------------------------------------------------------------------------------ one record
def run_zeroshot_row(llm, ds, schema, row_id, record, ex_block, true):
    r = call(llm, agent_prompt(ds, schema, record, ex_block), "single")
    if r["infra"]:      # API failure (no answer at all): not saved, so a re-run retries this record
        return None, [r]
    ok = r["parsed"] is not None
    row = {"row_id": row_id, "true": true,
           "final_decision": int(r["parsed"]["decision"]) if ok else 0,
           "final_score": float(r["parsed"]["risk_score"]) if ok else 0.5,
           "justification": r["parsed"]["justification"] if ok else "", "fallback": int(not ok),
           "error": r["error"]}
    return row, [r]


def run_committee_row(agent, agent_b, judge, ds, schema, row_id, record, ex_block, true, independent):
    a = call(agent, agent_prompt(ds, schema, record, ex_block, role="Agent A"), "agent_A")
    if a["infra"]:
        return None, [a]
    b = call(agent_b, agent_prompt(ds, schema, record, ex_block, role="Agent B",
                                 other=None if independent or a["parsed"] is None else a["parsed"]), "agent_B")
    if b["infra"]:
        return None, [a, b]
    calls, A, B = [a, b], a["parsed"], b["parsed"]
    winner, judge_just, judge_skipped = "", "", 1
    if A is not None and B is not None:
        j = call(judge, judge_prompt(ds, schema, record, A, B, ex_block), "judge")
        calls.append(j)
        if j["infra"]:
            return None, calls
        judge_skipped = 0
        if j["parsed"] is not None:
            winner, judge_just = j["parsed"]["winner"], j["parsed"]["justification"]
    if winner:
        fin, fb = (A if winner == "A" else B), 0
    elif A is not None and B is not None:      # judge answer unusable: mean score, flagged
        s = (A["risk_score"] + B["risk_score"]) / 2
        fin, fb = {"decision": s >= 0.5, "risk_score": s}, 1
    elif A is not None or B is not None:       # one agent failed: the other one decides, flagged
        fin, fb = (A or B), 1
    else:
        fin, fb = {"decision": False, "risk_score": 0.5}, 1
    g = lambda x, k, d: (x[k] if x is not None else d)
    row = {"row_id": row_id, "true": true, "final_decision": int(fin["decision"]),
           "final_score": float(fin["risk_score"]), "winner": winner, "fallback": fb, "judge_skipped": judge_skipped,
           "a_decision": int(g(A, "decision", 0)), "a_score": g(A, "risk_score", np.nan),
           "b_decision": int(g(B, "decision", 0)), "b_score": g(B, "risk_score", np.nan),
           "a_ok": int(A is not None), "b_ok": int(B is not None),
           "a_justification": g(A, "justification", ""), "b_justification": g(B, "justification", ""),
           "judge_justification": judge_just,
           "error": " | ".join(c["error"] for c in calls if c["error"])}
    return row, calls


# ------------------------------------------------------------------------------------------------ runner
def code_version():
    h = hashlib.sha256()
    for f in sorted([__file__, dp.__file__, prompts.__file__]):
        h.update(open(f, "rb").read())
    h.update(f"{MODEL}|{EFFORT}".encode())
    return h.hexdigest()[:12]


def show(row_id, calls):
    print(f"\n{'=' * 100}\nRECORD {row_id}")
    for c in calls:
        print(f"\n--- PROMPT to {c['role']} ---\n{c['prompt']}")
        print(f"--- ANSWER from {c['role']} ---\n{json.dumps(c['parsed'], ensure_ascii=False, indent=1) if c['parsed'] else c['error']}")
    print("=" * 100)


def run(system, mode, ds, path, a):
    print(f"\n=== {system} | examples: {mode} | {ds} ===")
    train, ev, target_col, schema = load_data(ds, path, a.random_ids)
    ex_ids, ex_labels = choose_examples(ds, mode, train, target_col, a.out, a.examples_from)
    assert not set(ex_ids) & set(ev.index), "an example is also an evaluated record"

    tag = f"{system}_{mode}{'_independent' if system == 'committee' and a.independent else ''}_{ds}"
    csv_path, log_path = os.path.join(a.out, f"{tag}.csv"), os.path.join(a.out, f"{tag}_calls.jsonl")
    cv = code_version()
    done = set()
    if os.path.exists(csv_path):
        old = pd.read_csv(csv_path)
        if set(old["code_version"]) != {cv}:
            raise SystemExit(f"{csv_path} holds rows from another version of this code; use a new --out folder.")
        done = set(old["row_id"])
    todo = [(rid, r) for rid, r in ev.iterrows() if rid not in done]
    print(f"    {len(ev)} records, already done {len(done)}, to do {len(todo)} | results: {csv_path}")
    if a.limit:
        todo = todo[:a.limit]
    agent, agent_b, judge = a.llms

    def work(rid, r):
        rec, true = dp.clean_row_dict(r, target_col), int(r[target_col])
        ex_block = _examples_block(train, target_col, ex_ids, ex_labels, example_order(rid, len(ex_ids)))
        if system == "zeroshot":
            return rid, *run_zeroshot_row(agent, ds, schema, rid, rec, ex_block, true)
        return rid, *run_committee_row(agent, agent_b, judge, ds, schema, rid, rec, ex_block, true, a.independent)

    shown, consecutive, stop = 0, 0, None
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        it, running = iter(todo), set()
        while True:
            while stop is None and len(running) < a.workers:
                nxt = next(it, None)
                if nxt is None:
                    break
                if a.spent[0] > a.max_usd:
                    stop = f"cost cap {a.max_usd} $ reached (spent {a.spent[0]:.4f} $)"
                    break
                running.add(pool.submit(work, *nxt))
            if not running:
                break
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for fut in finished:
                rid, row, calls = fut.result()
                a.spent[0] += sum(c["cost"] for c in calls)
                with open(log_path, "a") as fh:      # every call is logged, also failed ones
                    for c in calls:
                        fh.write(json.dumps({"row_id": int(rid), "system": system, "examples": mode, **c},
                                            ensure_ascii=False, default=str) + "\n")
                if row is None:
                    consecutive += 1
                    print(f"    record {rid}: API failure, not saved ({calls[-1]['error'][:120]})")
                    if consecutive >= prompts.MAX_CONSECUTIVE_INFRA_ERRORS:
                        stop = "too many API failures in a row: check the key / balance and re-run (progress is kept)"
                    continue
                consecutive = 0
                order = example_order(rid, len(ex_ids))
                row.update({"examples_mode": mode,
                            "example_ids_in_prompt_order": json.dumps([int(ex_ids[j]) for j in order]),
                            "example_labels_in_prompt_order": json.dumps([int(ex_labels[j]) for j in order]),
                            "prompt_tokens": sum(c["in"] for c in calls), "cached_tokens": sum(c["cached"] for c in calls),
                            "completion_tokens": sum(c["out"] for c in calls),
                            "reasoning_tokens": sum(c.get("reasoning", 0) for c in calls),
                            "cost_usd": sum(c["cost"] for c in calls), "model_requested": MODEL,
                            "reasoning_effort": EFFORT if is_reasoning(MODEL) else "",
                            "n_calls": len(calls), "model_name": ";".join(sorted({c["model"] for c in calls})),
                            "system_fingerprint": ";".join(sorted({c["fp"] for c in calls})), "code_version": cv})
                if system == "committee":
                    row["b_sees_a"] = int(not a.independent)
                pd.DataFrame([row]).to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)
                if shown < a.show:
                    show(rid, calls)
                    shown += 1
    if stop:
        print(f"    STOPPED: {stop}")
    summarize(system, csv_path, ds)


def _boot_ci(y, s, n=1000):
    rng, out = np.random.default_rng(SEED), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            out.append(average_precision_score(y[i], s[i]))
    return np.percentile(out, [2.5, 97.5]) if out else (np.nan, np.nan)


def _reweighted_precision(y, pred, prior):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    tpr, fpr = tp / max(1, tp + fn), fp / max(1, fp + tn)
    d = tpr * prior + fpr * (1 - prior)
    return tpr * prior / d if d > 0 else 0.0


def summarize(system, csv_path, ds):
    if not os.path.exists(csv_path):
        return
    d = pd.read_csv(csv_path)
    if d["true"].nunique() < 2:
        return
    y, s, pred = d["true"].to_numpy(), d["final_score"].to_numpy(), d["final_decision"].to_numpy()
    lo, hi = _boot_ci(y, s)
    print(f"\n    RESULT {system} {ds} ({len(d)} records): PR-AUC {average_precision_score(y, s):.3f} "
          f"[95% CI {lo:.2f}-{hi:.2f}; chance 0.50] | ROC-AUC {roc_auc_score(y, s):.3f} | "
          f"F1 {f1_score(y, pred, zero_division=0):.3f} | precision {precision_score(y, pred, zero_division=0):.3f} "
          f"(at the real class ratio {_reweighted_precision(y, pred, PRIORS[ds]):.3f}) | "
          f"recall {recall_score(y, pred, zero_division=0):.3f}")
    print(f"    says 'true' on {100 * pred.mean():.0f}% of records | fallback {int(d['fallback'].sum())} | "
          f"decision and score disagree (true with score<0.5 or false with score>=0.5) on "
          f"{100 * ((s >= 0.5).astype(int) != pred).mean():.0f}% | cost {d['cost_usd'].sum():.4f} $ "
          f"({1000 * d['cost_usd'].mean():.3f} $ per 1000 records)")
    if system == "committee":
        both = d[(d["a_ok"] == 1) & (d["b_ok"] == 1)]
        if len(both):
            agree = (both["a_decision"] == both["b_decision"]).mean()
            close = ((both["a_score"] - both["b_score"]).abs() <= 0.02).mean()
            print(f"    A and B: same decision {100 * agree:.1f}% | scores within 0.02 {100 * close:.1f}% "
                  f"(B sees A: {bool(d['b_sees_a'].iloc[0])})")
            dis = both[both["a_decision"] != both["b_decision"]]
            dis = dis[dis["winner"].isin(["A", "B"])]
            if len(dis):
                right = np.where(dis["winner"] == "A", dis["a_decision"], dis["b_decision"]) == dis["true"]
                print(f"    when A and B disagree ({len(dis)} records) the judge picks the correct one "
                      f"{100 * right.mean():.0f}% of the time")
            w = d["winner"].value_counts()
            print(f"    judge winner: A {int(w.get('A', 0))}, B {int(w.get('B', 0))}")


def add_model_args(ap):
    ap.add_argument("--model", default="gpt-6-luna", choices=sorted(PRICES))
    ap.add_argument("--effort", default="none", choices=["none", "low", "medium", "high"],
                    help="reasoning effort of gpt-5/6 models (none = no hidden reasoning, temperature 0.3 is kept)")
    ap.add_argument("--examples-from", default=None,
                    help="copy the in-context examples from another model's folder, so both see the same examples")


def set_model(a):
    global MODEL, EFFORT
    MODEL, EFFORT = a.model, a.effort
    if not is_reasoning(MODEL) and EFFORT != "none":
        raise SystemExit(f"{MODEL} has no reasoning effort; leave --effort out")
    if MODEL in NO_EFFORT_NONE and EFFORT == "none":
        raise SystemExit(f"{MODEL} cannot switch reasoning off; use --effort low or higher")
    print(f"Model: {MODEL}" + (f", reasoning effort: {EFFORT}" if is_reasoning(MODEL) else "")
          + f" | prices $/1M tokens (input, cached, output): {PRICES[MODEL]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["zeroshot", "committee"], required=True)
    ap.add_argument("--examples", choices=["none", "random", "consensus", "aggregation"], required=True)
    ap.add_argument("--independent", action="store_true", help="committee only: Agent B does not see Agent A")
    ap.add_argument("--uci")
    ap.add_argument("--paysim")
    ap.add_argument("--ieee")
    ap.add_argument("--max-usd", type=float, default=2.5, help="stop when this run's cost passes this (before VAT)")
    ap.add_argument("--workers", type=int, default=4, help="records processed at the same time")
    ap.add_argument("--show", type=int, default=1, help="print prompts and answers of the first N records")
    ap.add_argument("--limit", type=int, default=0, help="only the next N records per dataset (pilot)")
    ap.add_argument("--dry", action="store_true", help="fake model, no API, no cost")
    add_model_args(ap)
    ap.add_argument("--out", default=None, help="default: runs_icl_<model>[_effort-<effort>] (own folder per model)")
    ap.add_argument("--random-ids", default=RANDOM_IDS)
    ap.add_argument("--cache", default=None, help="override data_prep.CACHE_DIR (testing only)")
    a = ap.parse_args()
    if a.cache:
        dp.CACHE_DIR = a.cache
    set_model(a)
    a.out = a.out or default_out(MODEL, EFFORT) + ("_dry" if a.dry else "")
    forbidden = {os.path.abspath(p) for p in (prompts.OUT_DIR, dp.CACHE_DIR, a.random_ids,
                                              f"{prompts.BASE_DIR}/runs_icl_v1",
                                              f"{prompts.BASE_DIR}/cached_splits_random_v1")}
    if os.path.abspath(a.out) in forbidden:
        raise SystemExit(f"Refusing to write into {a.out}")
    if a.system == "zeroshot" and a.independent:
        raise SystemExit("--independent only applies to --system committee")
    os.makedirs(a.out, exist_ok=True)
    a.llms, a.spent = make_llms(a.dry), [0.0]
    for ds, path in (("uci", a.uci), ("paysim", a.paysim), ("ieee", a.ieee)):
        if path:
            run(a.system, a.examples, ds, path, a)
    print(f"\nCost of this run: {a.spent[0]:.4f} $ before VAT ({1.2 * a.spent[0]:.4f} $ with 20% VAT)")


if __name__ == "__main__":
    main()
