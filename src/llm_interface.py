"""The LLM layer: plain English in -> model inputs -> trained model -> plain-English answer.

Flow for each user message:
1. parse_patient: the LLM pulls patient details out of the text as JSON
2. check_patient: plain Python checks for missing, impossible or out-of-range values
3. predict_risk + key_factors: the trained model makes the prediction
4. explain: the LLM turns the numbers into a clear answer with caveats
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from src.preprocess import FEATURES, NUMERIC_FEATURES, clean_data

BASELINE_RISK = 0.153  # share of patients in the data who died during follow-up

# What the LLM should extract, and how each value should look
FIELDS = {
    "age": "age in years (number)",
    "tumor_size_mm": "tumor size in millimetres (number; convert cm to mm)",
    "grade": "tumor grade 1, 2, 3 or 4 (number; anaplastic or undifferentiated = 4)",
    "nodes_positive": "number of lymph nodes that contained cancer (number)",
    "nodes_examined": "number of lymph nodes examined (number)",
    "t_stage": 'T stage: "T0", "T1", "T2", "T3" or "T4"',
    "n_stage": 'N stage: "N0", "N1", "N2" or "N3"',
    "a_stage": '"Regional" or "Distant" (Distant = spread to far-away organs)',
    "estrogen_status": '"Positive" or "Negative"',
    "progesterone_status": '"Positive" or "Negative"',
    "race": '"White", "Black" or "Other"',
    "marital_status": '"Married", "Single", "Divorced", "Widowed" or "Separated"',
}
REQUIRED = ["age", "tumor_size_mm", "grade", "nodes_positive"]
WHY_NEEDED = {
    "age": "Age is part of every estimate the model makes.",
    "tumor_size_mm": "Tumor size is one of the main drivers of risk. It's on the pathology report, "
                     "usually in mm or cm.",
    "grade": "Grade (how abnormal the cancer cells look, 1 to 4) is one of the strongest risk "
             "factors. It's on the pathology report.",
    "nodes_positive": "The number of lymph nodes with cancer is one of the strongest risk factors. "
                      "It's on the pathology report, often written like \"3/14 nodes positive\".",
}
LABELS = {
    "age": "age",
    "tumor_size_mm": "tumor size (mm)",
    "grade": "tumor grade (1–4)",
    "nodes_positive": "number of lymph nodes with cancer",
    "nodes_examined": "number of lymph nodes examined",
    "t_stage": "T stage",
    "n_stage": "N stage",
    "a_stage": "spread (regional or distant)",
    "estrogen_status": "estrogen receptor status",
    "progesterone_status": "progesterone receptor status",
    "race": "race",
    "marital_status": "marital status",
}
CHOICES = {
    "t_stage": {"T0", "T1", "T2", "T3", "T4"},
    "n_stage": {"N0", "N1", "N2", "N3"},
    "a_stage": {"Regional", "Distant"},
    "estrogen_status": {"Positive", "Negative"},
    "progesterone_status": {"Positive", "Negative"},
    "race": {"White", "Black", "Other"},
    "marital_status": {"Married", "Single", "Divorced", "Widowed", "Separated"},
}
# Ranges seen in the training data; outside them the model is guessing
RANGES = {
    "age": (30, 69),
    "tumor_size_mm": (1, 140),
    "grade": (1, 4),
    "nodes_positive": (1, 46),
    "nodes_examined": (1, 61),
}

PARSE_PROMPT = """You extract patient details from a user's message for a breast cancer risk model.
Every user of this app is asking about breast cancer patients, so assume the patient is a woman
with breast cancer unless the message clearly says otherwise.

Return ONLY a JSON object with these keys:
{fields}
- "unknown_fields": list of the keys above that the user says they don't know or don't have
  (for example "tumor size unknown" -> ["tumor_size_mm"]; "I don't know" in reply to a question
  about specific details -> those details). Empty list if none.
- "in_scope": false ONLY if the message is clearly not about a breast cancer patient: an
  unrelated topic, a different cancer, or a male patient. Partial details, follow-up answers,
  corrections and "I don't know" are all in scope (true).
- "scope_reason": if in_scope is false, one short sentence saying why; otherwise null

Rules:
- Use null for anything the user did not state. Never guess or fill in typical values.
- Details already known about this patient (the user may be adding to them): {known}
- Details the app is currently asking the user for: {asking_for}
"""

EXPLAIN_PROMPT = """You explain the output of a statistical model to a non-expert. Be clear, warm and honest.

The model is a logistic regression trained on 4,024 US women with breast cancer (SEER program,
diagnosed 2006-2010, ages 30-69, all with cancer in at least one lymph node). It estimates the
chance that the patient died (from any cause) during follow-up of up to about 9 years.
Its ability to rank patients by risk is moderate (ROC AUC about 0.73).

Write 120-200 words that:
1. State the estimated risk as a whole-number percentage and compare it with the 15% average
   in the data.
2. Explain the main factors listed below in plain words (use only these; do not invent others).
   Each factor compares THIS patient with an AVERAGE patient in the data. Keep that framing,
   for example "she has fewer positive lymph nodes than the average patient, which lowers her
   estimate". Never say that a factor such as having positive lymph nodes lowers risk in general.
3. Mention any assumed values exactly as listed below. A stage worked out from another value is
   not the same as a value filled in with the most common one.
4. End with a short caveat: this is an educational tool based on historical data, not medical
   advice, and it cannot account for treatment or many personal factors; a care team can give
   a real assessment.
Do not give any number that is not provided below.
"""


FEATURE_SOURCE = {
    "Age": "age", "Tumor Size": "tumor_size_mm", "Regional Node Examined": "nodes_examined",
    "Regional Node Positive": "nodes_positive", "T Stage": "t_stage", "N Stage": "n_stage",
    "Grade": "grade", "A Stage": "a_stage", "Estrogen Status": "estrogen_status",
    "Progesterone Status": "progesterone_status",
}


# ---------- setup ----------

def get_client(base_url: str) -> OpenAI:
    """Create the LLM client. The key comes from the LLM_API_KEY environment variable (or .env)."""
    load_dotenv()
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        raise RuntimeError("LLM_API_KEY is not set. Copy .env.example to .env and add your key.")
    return OpenAI(api_key=api_key, base_url=base_url)


def load_model(path: str):
    return joblib.load(path)


def ask_llm(client, model_name: str, system: str, user: str, json_mode: bool = False) -> str:
    extra = {"response_format": {"type": "json_object"}} if json_mode else {}
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0 if json_mode else 0.3,
        **extra,
    )
    return response.choices[0].message.content


# ---------- step 1: parse ----------

def _to_number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def normalize(data: dict) -> dict:
    """Tidy the LLM's JSON: numbers become numbers, categories get standard spelling, junk becomes None."""
    out = {}
    for key in ("age", "tumor_size_mm", "grade", "nodes_positive", "nodes_examined"):
        out[key] = _to_number(data.get(key))
    for key, allowed in CHOICES.items():
        value = data.get(key)
        if value is None:
            out[key] = None
            continue
        text = str(value).strip()
        if key in ("t_stage", "n_stage"):
            text = text.upper()
            if text.isdigit():
                text = key[0].upper() + text
        else:
            text = text.capitalize()
        out[key] = text if text in allowed else None
    return out


def parse_patient(text: str, client, model_name: str, known: dict | None = None):
    """Ask the LLM to extract patient details.
    Returns (fields, in_scope, scope_reason, unknown_fields)."""
    known = known or {}
    fields_text = "\n".join(f'- "{k}": {v}' for k, v in FIELDS.items())
    asking_for = [f for f in REQUIRED if known.get(f) is None] if known else []
    system = PARSE_PROMPT.format(
        fields=fields_text, known=json.dumps(known), asking_for=json.dumps(asking_for)
    )
    raw = ask_llm(client, model_name, system, text, json_mode=True)
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        data = {}
    in_scope = data.get("in_scope", True) is not False
    unknown = [f for f in (data.get("unknown_fields") or []) if f in FIELDS]
    return normalize(data), in_scope, data.get("scope_reason"), unknown


def merge(known: dict, new: dict) -> dict:
    """New values fill in or replace old ones; values the user didn't mention are kept."""
    merged = dict(known)
    merged.update({k: v for k, v in new.items() if v is not None})
    return merged


# ---------- step 2: check ----------

def fill_stages(patient: dict) -> tuple[dict, list[str]]:
    """Work out T and N stage from tumor size and node count when the user didn't give them."""
    patient = dict(patient)
    notes = []
    size, nodes = patient.get("tumor_size_mm"), patient.get("nodes_positive")
    if patient.get("t_stage") is None and size is not None:
        patient["t_stage"] = "T1" if size <= 20 else "T2" if size <= 50 else "T3"
        notes.append(f"T stage worked out from the tumor size: {patient['t_stage']}")
    if patient.get("n_stage") is None and nodes is not None and nodes >= 1:
        patient["n_stage"] = "N1" if nodes <= 3 else "N2" if nodes <= 9 else "N3"
        notes.append(f"N stage worked out from the number of positive nodes: {patient['n_stage']}")
    return patient, notes


def check_patient(patient: dict) -> tuple[list[str], list[str]]:
    """Return (missing required fields, problems that make a prediction unreliable)."""
    missing = [f for f in REQUIRED if patient.get(f) is None]
    problems = []
    for field, (low, high) in RANGES.items():
        value = patient.get(field)
        if field == "nodes_positive" and value == 0:
            continue  # covered by the clearer node-negative message below
        if value is not None and not low <= value <= high:
            problems.append(f"{LABELS[field]} of {value:g} is outside the range the model learned from ({low}–{high})")
    if patient.get("nodes_positive") == 0 or patient.get("n_stage") == "N0":
        problems.append("every patient in the training data had cancer in at least one lymph node, "
                        "so the model can't assess node-negative (N0) cases")
    if patient.get("t_stage") == "T0":
        problems.append("the training data has no T0 cases")
    examined, positive = patient.get("nodes_examined"), patient.get("nodes_positive")
    if examined is not None and positive is not None and positive > examined:
        problems.append("more lymph nodes are positive than were examined, which isn't possible")
    return missing, problems


# ---------- step 3: predict ----------

def to_model_row(patient: dict) -> pd.DataFrame:
    """Turn the patient into one row shaped like the training data. Unknown optional values stay
    missing, and the model's own preprocessing fills them in with typical values."""
    grade = patient.get("grade")
    row = {
        "Age": patient["age"],
        "Race": patient.get("race"),
        "Marital Status": patient.get("marital_status"),
        "T Stage": patient.get("t_stage"),
        "N Stage": patient.get("n_stage"),
        "Grade": None if grade is None else str(int(grade)),
        "A Stage": patient.get("a_stage"),
        "Tumor Size": patient["tumor_size_mm"],
        "Estrogen Status": patient.get("estrogen_status"),
        "Progesterone Status": patient.get("progesterone_status"),
        "Regional Node Examined": patient.get("nodes_examined"),
        "Regional Node Positive": patient["nodes_positive"],
    }
    df = pd.DataFrame([row]).astype(object).fillna(value=np.nan)
    return clean_data(df)[FEATURES]


def predict_risk(ml_model, patient: dict) -> float:
    return float(ml_model.predict_proba(to_model_row(patient))[0, 1])


def key_factors(ml_model, patient: dict, top: int = 3) -> list[str]:
    """For logistic regression: which of this patient's known clinical values push her estimate
    up or down the most, compared with an AVERAGE patient in the data. Each line says how her
    value compares with that average, so the explanation can't suggest that (for example)
    having positive lymph nodes lowers risk in general."""
    clf = ml_model.named_steps["model"]
    if not hasattr(clf, "coef_"):
        return []
    preprocess = ml_model.named_steps["preprocess"]
    n = len(NUMERIC_FEATURES)
    x = preprocess.transform(to_model_row(patient))[0][:n]
    averages = preprocess.named_transformers_["num"].named_steps["scale"].mean_
    effects = clf.coef_[0][:n] * x

    lines = []
    for i in sorted(range(n), key=lambda i: abs(effects[i]), reverse=True):
        feature = NUMERIC_FEATURES[i]
        key = FEATURE_SOURCE[feature]
        value = patient.get(key)
        if value is None:
            continue
        if feature in ("Age", "Tumor Size", "Regional Node Examined", "Regional Node Positive"):
            unit = " mm" if feature == "Tumor Size" else ""
            relation = "higher" if x[i] > 0 else "lower"
            desc = (f"{LABELS[key]}: {value:g}{unit}, {relation} than the average of "
                    f"{averages[i]:.0f}{unit} in the data")
        elif feature in ("T Stage", "N Stage", "Grade"):
            shown = f"grade {value:g}" if feature == "Grade" else value
            relation = "more advanced" if x[i] > 0 else "less advanced"
            desc = f"{LABELS[key]}: {shown}, {relation} than the average patient in the data"
        else:
            desc = f"{LABELS[key]}: {value}"
        direction = "raises" if effects[i] > 0 else "lowers"
        lines.append(f"{desc}. Compared with an average patient, this {direction} her estimate")
        if len(lines) == top:
            break
    return lines


# ---------- step 4: explain ----------

def explain(client, model_name: str, risk: float, factors: list[str], assumptions: list[str]) -> str:
    facts = (
        f"Estimated risk: {risk:.0%}\n"
        f"Average in the data: {BASELINE_RISK:.0%}\n"
        f"Main factors for this patient: {'; '.join(factors) or 'not available'}\n"
        f"Assumed values: {'; '.join(assumptions) or 'none'}"
    )
    return ask_llm(client, model_name, EXPLAIN_PROMPT, facts)


# ---------- the whole flow ----------

def handle_message(text: str, client, model_name: str, ml_model, known: dict | None = None) -> dict:
    """Process one user message. Returns reply, status, updated patient details and the risk (if any)."""
    known = known or {}
    new, in_scope, reason, unknown = parse_patient(text, client, model_name, known)

    if not in_scope:
        return {
            "status": "out_of_scope",
            "patient": known,
            "risk": None,
            "reply": (
                f"I can only estimate outcomes for women with breast cancer, using a model trained on "
                f"US cancer registry data. {reason or ''}\n\n"
                "To get an estimate, give at least the patient's **age**, **tumor size**, **tumor grade** "
                "and **number of lymph nodes with cancer**, for example: *62-year-old woman, 35 mm tumor, "
                "grade 3, 4 positive lymph nodes, estrogen positive.*"
            ).strip(),
        }

    patient = merge(known, new)
    patient, stage_notes = fill_stages(patient)
    missing, problems = check_patient(patient)

    if problems:
        return {
            "status": "out_of_range",
            "patient": patient,
            "risk": None,
            "reply": "I can't give a reliable estimate for this patient because:\n\n"
                     + "\n".join(f"- {p}" for p in problems)
                     + "\n\nYou can correct a detail, or start a new patient.",
        }

    if missing:
        unknown_missing = [m for m in missing if m in unknown]
        still_to_ask = [m for m in missing if m not in unknown]
        if unknown_missing:
            needed = " and ".join(f"**{LABELS[m]}**" for m in unknown_missing)
            needed = needed[:2] + needed[2].upper() + needed[3:]  # capital letter to start the sentence
            verb = "is" if len(unknown_missing) == 1 else "are"
            reply = (
                f"{needed} {verb} required to make a prediction, so I can't give an estimate for this "
                f"patient. " + " ".join(WHY_NEEDED[m] for m in unknown_missing)
                + "\n\nPlease find this information and come back later."
            )
            if still_to_ask:
                reply += " You'll also need: " + ", ".join(f"**{LABELS[m]}**" for m in still_to_ask) + "."
        else:
            reply = (
                "To estimate the risk I still need: "
                + ", ".join(f"**{LABELS[m]}**" for m in still_to_ask)
                + ". Could you tell me " + ("that?" if len(still_to_ask) == 1 else "those?")
            )
        return {"status": "missing", "patient": patient, "risk": None, "reply": reply}

    risk = predict_risk(ml_model, patient)
    optional = [f for f in FIELDS if f not in REQUIRED and f not in ("t_stage", "n_stage")]
    assumed = [f"{LABELS[f]} not given, so the model filled in the most common value in the data"
               for f in optional if patient.get(f) is None]
    reply = explain(client, model_name, risk, key_factors(ml_model, patient), stage_notes + assumed)
    return {"status": "prediction", "patient": patient, "risk": risk, "reply": reply}
