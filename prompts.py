import os

MODEL_NAME = "gpt-4o-mini-2024-07-18"

# One sampling temperature for every system. At 0.0 the three committee repetitions would be
# near-identical (std ~ 0) and the 3x cost would buy nothing; 0.3 keeps outputs stable but lets reps differ.
TEMPERATURE = 0.3

BASE_DIR = "/content/drive/MyDrive/cg_doc_thesis"
# New results folder: files in BASE_DIR and runs_v2/ were written by earlier versions of the code (different
# prompts / sandbox) and must not be mixed with new rows. Every row also carries a `code_version` hash, and
# resume refuses a file whose rows came from different code.
OUT_DIR = f"{BASE_DIR}/runs_v4"

# If this many rows in a row fail because of the API (bad key, quota, outage), stop instead of saving garbage.
MAX_CONSECUTIVE_INFRA_ERRORS = 5

# Client-side retries with exponential backoff for 429 / 5xx / connection errors (openai SDK), before an
# error ever reaches the experiment code.
MAX_RETRIES = 6


def make_llm(schema, seed: int):
    """The ONE place every system builds its model client: same snapshot, temperature and retry policy.
    `seed` is passed as an explicit argument (passing it through model_kwargs warns or raises, depending on
    the langchain-openai version)."""
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=MODEL_NAME, temperature=TEMPERATURE, seed=seed, max_retries=MAX_RETRIES
    ).with_structured_output(schema, include_raw=True)


def require_api_key():
    """The key must come from the environment (Colab: Secrets -> userdata). Never hard-code it."""
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. In Colab: "
            "from google.colab import userdata; os.environ['OPENAI_API_KEY'] = userdata.get('OPENAI_API_KEY')"
        )


TASK_DEFINITION = (
    "Task: Financial tabular risk assessment (fraud or credit default detection).\n"
    "Label Direction: 1 = positive class (fraud / default / high_risk), 0 = negative class (legitimate / non-default / low_risk).\n"
    "Note: Missing values in the Target Row are represented as None."
)

SANDBOX_ENV_RULES = (
    "Sandbox Environment Rules:\n"
    "1. Pre-loaded variables: `df_ref` (unlabeled historical reference DataFrame), `pd` (pandas), `np` (numpy).\n"
    "2. Do NOT use any `import` statements, file I/O, or undefined variables like `target_dict`.\n"
    "3. Hardcode the literal feature values from the Target Row directly into your script.\n"
    "4. Always apply `.dropna()` on columns before computing statistics.\n"
    "5. Your script MUST assign three variables:\n"
    "   - `ref_slice`: the relevant DataFrame or Series subset of `df_ref` used as the reference group (must have at least 1 row).\n"
    "   - `stat`: a float summary statistic computed from `ref_slice` / `df_ref` (e.g., z-score, percentile in [0, 1], or relative ratio).\n"
    "   - `delta`: a float non-negative magnitude of deviation from the reference baseline (e.g., `abs(stat)` for z-score).\n"
    "   (The sample size `n = len(ref_slice)` is computed by the sandbox; do not assign a variable named `n`.)"
)

SCORER_CALIBRATION_RULES = (
    "Scoring Instructions:\n"
    "1. Formulate a concise `claim` anchored directly on the observed execution outputs (`stat`, `n`, `delta`).\n"
    "2. Select `verdict` as 'high_risk' if the evidence indicates class 1 (fraud/default), otherwise 'low_risk'.\n"
    "3. Provide a calibrated `risk_score` in [0.0, 1.0] representing the probability of class 1 (1 = fraud/default). "
    "Avoid defaulting to 0.50 unless evidence is completely uninformative."
)

def build_zeroshot_prompt(schema_info: list, target_dict: dict) -> str:
    return (
        f"{TASK_DEFINITION}\n"
        f"Schema: {schema_info}\n"
        f"Target Row: {target_dict}\n"
        f"Analyze the feature values step-by-step in `reasoning`, select `verdict` ('high_risk' or 'low_risk'), "
        f"and output a calibrated `risk_score` in [0.0, 1.0] for class 1."
    )

def build_code_prompt(role_instruction: str, schema_info: list, target_dict: dict, extra_context: str = "") -> str:
    ctx = f"\n{extra_context}\n" if extra_context else "\n"
    return (
        f"{TASK_DEFINITION}\n"
        f"Role: {role_instruction}{ctx}"
        f"Schema: {schema_info}\n"
        f"Target Row: {target_dict}\n\n"
        f"{SANDBOX_ENV_RULES}"
    )

def build_retry_prompt(base_code_prompt: str, thought: str, script: str, error: str) -> str:
    """Observe step after a failed execution: the agent sees its own previous thought, script and the error."""
    return (
        f"{base_code_prompt}\n"
        f"Previous Thought:\n{thought}\n"
        f"Previous Script:\n{script}\n"
        f"Sandbox Error: {error}\n"
        f"Fix the script and ensure `ref_slice`, `stat`, and `delta` are properly assigned."
    )

def build_score_prompt(role_instruction: str, schema_info: list, target_dict: dict, thought: str, script: str, exec_result: dict, extra_context: str = "") -> str:
    """Final step of the plan-act-observe trace: the agent's own plan (thought), the script it ran and the
    verified observation, then the verdict / score."""
    ctx = f"\n{extra_context}\n" if extra_context else "\n"
    return (
        f"{TASK_DEFINITION}\n"
        f"Role: {role_instruction}{ctx}"
        f"Schema: {schema_info}\n"
        f"Target Row: {target_dict}\n"
        f"Your Plan (thought):\n{thought}\n"
        f"Executed Script:\n{script}\n"
        f"Verified Execution Output: stat={exec_result['stat']:.6f}, n={exec_result['n']}, delta={exec_result['delta']:.6f}\n\n"
        f"{SCORER_CALIBRATION_RULES}"
    )
