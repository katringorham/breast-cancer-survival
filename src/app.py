"""Streamlit chat app.  Run from the project folder:  streamlit run src/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets "src." imports work

import streamlit as st
import yaml

from src.llm_interface import LABELS, get_client, handle_message, load_model

st.set_page_config(page_title="Breast Cancer Outcome Explorer", page_icon="🎗️")
with open("configs/config.yaml") as f:
    config = yaml.safe_load(f)


@st.cache_resource
def load_resources():
    return get_client(config["llm"]["base_url"]), load_model(config["best_model_path"])


try:
    client, ml_model = load_resources()
except Exception as err:
    st.error(f"Setup problem: {err}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.patient = {}

st.title("🎗️ Breast Cancer Outcome Explorer")
st.caption(
    "Estimates the chance that a woman with breast cancer died during follow-up (up to about 9 years), "
    "using a model trained on 4,024 patients from the US SEER cancer registry (diagnosed 2006–2010). "
    "Type the patient's details in your own words and an AI explains the result. "
    "**Educational tool only: not medical advice.**"
)

with st.container(border=True):
    st.markdown(
        "**Required for an estimate** (all usually on the pathology report)\n"
        "- **Age**: 30 to 69\n"
        "- **Tumor size**: in mm or cm\n"
        "- **Tumor grade**: 1, 2, 3 or 4\n"
        "- **Number of lymph nodes with cancer**: 1 or more\n\n"
        "**Optional, makes the estimate more precise:** number of lymph nodes examined, T and N stage, "
        "whether the cancer has spread to distant organs, estrogen and progesterone receptor status, "
        "race, marital status.\n\n"
        "*Example: 58-year-old woman, 3 cm tumor, grade 2, 2 of 15 lymph nodes positive, "
        "estrogen and progesterone positive.*"
    )

with st.sidebar:
    st.header("Patient details so far")
    known = {LABELS[k]: v for k, v in st.session_state.patient.items() if v is not None}
    if known:
        st.table({"Detail": list(known), "Value": [f"{v:g}" if isinstance(v, float) else v for v in known.values()]})
    else:
        st.write("Nothing yet.")
    if st.button("Start a new patient"):
        st.session_state.messages = []
        st.session_state.patient = {}
        st.rerun()
    st.markdown(
        "**Things to try:**\n"
        "- A full description, like the example\n"
        "- Part of one, such as *She's 64 with a grade 3 tumor*, then answer the follow-up question\n"
        "- A detail you don't have, such as *tumor size unknown*\n"
        "- A patient outside the data, such as *a 75-year-old*\n"
        "- Something unrelated, such as *What's the weather today?*"
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Age, tumor size, grade, lymph nodes with cancer..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    try:
        result = handle_message(
            prompt, client, config["llm"]["model"], ml_model, st.session_state.patient
        )
        st.session_state.patient = result["patient"]
        reply = result["reply"]
    except Exception as err:
        reply = f"Sorry, something went wrong talking to the language model: {err}"
    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()
