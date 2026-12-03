import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# New cache folder: the split logic changed (PaySim one-hot, UCI split), so a cache written by the
# previous version of this file must not be reused. Delete this folder whenever you change prepare_*().
CACHE_DIR = "/content/drive/MyDrive/cg_doc_thesis/cached_splits_v2"

def select_hard_instances(df_train: pd.DataFrame, df_pool: pd.DataFrame, target_col: str, n_pos: int = 150, n_neg: int = 150) -> pd.DataFrame:
    feature_cols = [c for c in df_train.columns if c != target_col]
    X_train = df_train[feature_cols].select_dtypes(include=[np.number, "bool"]).fillna(0)
    y_train = df_train[target_col].astype(int)

    valid_cols = X_train.columns.tolist()
    X_pool = df_pool[valid_cols].fillna(0)

    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    probs = rf.predict_proba(X_pool)[:, 1]
    df_pool_copy = df_pool.copy()
    df_pool_copy["_uncertainty_dist"] = np.abs(probs - 0.5)

    pos_pool = df_pool_copy[df_pool_copy[target_col] == 1].sort_values("_uncertainty_dist", kind="stable")
    neg_pool = df_pool_copy[df_pool_copy[target_col] == 0].sort_values("_uncertainty_dist", kind="stable")

    hard_pos = pos_pool.head(n_pos)
    hard_neg = neg_pool.head(n_neg)

    assert len(hard_pos) == n_pos and len(hard_neg) == n_neg, f"Insufficient instances: pos={len(hard_pos)}, neg={len(hard_neg)}"

    df_eval = pd.concat([hard_pos, hard_neg], axis=0).drop(columns=["_uncertainty_dist"])
    df_eval = df_eval.sample(frac=1.0, random_state=42)
    return df_eval

def prepare_cc_default(csv_path: str):
    df = pd.read_csv(csv_path)
    for id_col in ["ID", "id", "Unnamed: 0"]:
        if id_col in df.columns:
            df = df.drop(columns=[id_col])

    target_col = "default.payment.next.month" if "default.payment.next.month" in df.columns else "Y"
    if target_col != "default.payment.next.month":
        df = df.rename(columns={target_col: "default.payment.next.month"})
        target_col = "default.payment.next.month"

    # UCI has no time axis (one row per client), so a positional "first 70%" split is arbitrary;
    # a stratified random split with a fixed seed is the neutral choice.
    df_train, df_pool = train_test_split(df, test_size=0.30, stratify=df[target_col], random_state=42)
    df_train = df_train.copy()
    df_pool = df_pool.copy()

    df_eval = select_hard_instances(df_train, df_pool, target_col, 150, 150)
    df_ref = df_train.drop(columns=[target_col]).copy()
    return df_ref, df_eval, target_col, 0.2212, "uci"

def prepare_paysim(csv_path: str):
    df = pd.read_csv(csv_path, nrows=2_500_000)
    df = df.sort_values("step", kind="stable").reset_index(drop=True)

    drop_cols = [c for c in ["isFlaggedFraud", "nameOrig", "nameDest", "step"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    if "type" in df.columns:
        # drop_first=False: with True, CASH_IN becomes "all four type_* columns are 0", which the LLM cannot
        # read and which breaks the report's "same transaction type" slices for that type.
        df = pd.get_dummies(df, columns=["type"], drop_first=False, dtype=int)

    target_col = "isFraud"
    split_idx = int(len(df) * 0.70)
    df_train = df.iloc[:split_idx].copy()
    df_pool = df.iloc[split_idx:].copy()

    df_eval = select_hard_instances(df_train, df_pool, target_col, 150, 150)
    df_ref = df_train.drop(columns=[target_col]).copy()
    return df_ref, df_eval, target_col, 0.0013, "paysim"

def prepare_ieee_cis(csv_path: str):
    df = pd.read_csv(csv_path, nrows=100_000)
    if "TransactionDT" in df.columns:
        df = df.sort_values("TransactionDT", kind="stable").reset_index(drop=True)

    target_col = "isFraud"
    drop_cols = [c for c in ["TransactionID", "TransactionDT"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    split_idx = int(len(df) * 0.70)
    df_train_full = df.iloc[:split_idx].copy()
    df_pool_full = df.iloc[split_idx:].copy()

    num_cols = [c for c in df_train_full.select_dtypes(include=[np.number, "bool"]).columns if c != target_col]
    X_fs = df_train_full[num_cols].fillna(0)
    y_fs = df_train_full[target_col].astype(int)

    rf_fs = RandomForestClassifier(n_estimators=50, max_depth=6, random_state=42, n_jobs=-1)
    rf_fs.fit(X_fs, y_fs)

    importances = pd.Series(rf_fs.feature_importances_, index=num_cols)
    top_20_cols = importances.nlargest(20).index.tolist()

    keep_cols = top_20_cols + [target_col]
    df_train = df_train_full[keep_cols].copy()
    df_pool = df_pool_full[keep_cols].copy()

    df_eval = select_hard_instances(df_train, df_pool, target_col, 150, 150)
    df_ref = df_train.drop(columns=[target_col]).copy()
    return df_ref, df_eval, target_col, 0.0350, "ieee"

def infer_dataset(csv_path: str) -> str:
    """Dataset key from the FILE NAME only. Matching on the whole path made every file in a folder whose path
    contains 'uci' or 'credit' load as UCI."""
    name = os.path.basename(csv_path).lower()
    if "paysim" in name:
        return "paysim"
    if "transaction" in name or "ieee" in name:
        return "ieee"
    if "uci" in name or "credit" in name:
        return "uci"
    raise ValueError(f"Cannot infer dataset from file name: {csv_path}")

# One column (or the column count) that only the right dataset has: checked after every load, so a wrong
# file or a stale cache can never be used silently.
_SIGNATURE = {"uci": lambda r: "LIMIT_BAL" in r.columns,
              "paysim": lambda r: "amount" in r.columns and "type_TRANSFER" in r.columns,
              "ieee": lambda r: r.shape[1] == 20 and "LIMIT_BAL" not in r.columns and "amount" not in r.columns}

def get_or_create_split(csv_path: str, dataset_name: str = None):
    os.makedirs(CACHE_DIR, exist_ok=True)
    name = (dataset_name or infer_dataset(csv_path)).lower()
    if "uci" in name or "credit" in name:
        ds_key, target_col, prior = "uci", "default.payment.next.month", 0.2212
        builder = prepare_cc_default
    elif "paysim" in name:
        ds_key, target_col, prior = "paysim", "isFraud", 0.0013
        builder = prepare_paysim
    elif "transaction" in name or "ieee" in name:
        ds_key, target_col, prior = "ieee", "isFraud", 0.0350
        builder = prepare_ieee_cis
    else:
        raise ValueError(f"Cannot infer dataset from: {csv_path}")

    ref_cache = os.path.join(CACHE_DIR, f"{ds_key}_ref.pkl")
    eval_cache = os.path.join(CACHE_DIR, f"{ds_key}_eval.pkl")
    ids_cache = os.path.join(CACHE_DIR, f"{ds_key}_eval_ids.npy")

    if os.path.exists(ref_cache) and os.path.exists(eval_cache) and os.path.exists(ids_cache):
        df_ref = pd.read_pickle(ref_cache)
        df_eval = pd.read_pickle(eval_cache)
        saved_ids = np.load(ids_cache, allow_pickle=True)
        assert np.array_equal(df_eval.index.to_numpy(), saved_ids), "Cached eval row_ids mismatch!"
    else:
        df_ref, df_eval, target_col, prior, ds_key = builder(csv_path)
        df_ref.to_pickle(ref_cache)
        df_eval.to_pickle(eval_cache)
        np.save(ids_cache, df_eval.index.to_numpy())

    assert _SIGNATURE[ds_key](df_ref), f"{csv_path} was resolved as '{ds_key}' but its columns do not match: {list(df_ref.columns)[:6]}"
    assert len(df_eval) == 300, f"Expected 300 eval rows, got {len(df_eval)}"
    assert int((df_eval[target_col] == 1).sum()) == 150, "Expected 150 positive instances"
    assert int((df_eval[target_col] == 0).sum()) == 150, "Expected 150 negative instances"
    assert target_col not in df_ref.columns, "Target column leaked into df_ref!"
    assert len(set(df_ref.index) & set(df_eval.index)) == 0, "Eval rows overlap the reference set!"
    return df_ref, df_eval, target_col, ds_key, prior

def clean_row_dict(row: pd.Series, target_col: str) -> dict:
    d = row.drop(labels=[target_col], errors="ignore").to_dict()
    cleaned = {}
    for k, v in d.items():
        if pd.isna(v):
            cleaned[k] = None
        elif isinstance(v, (np.integer, int)):
            cleaned[k] = int(v)
        elif isinstance(v, (np.floating, float)):
            cleaned[k] = round(float(v), 6)
        elif isinstance(v, (np.bool_, bool)):
            cleaned[k] = bool(v)
        else:
            cleaned[k] = v
    return cleaned
