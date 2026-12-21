"""Tests for the LLM interface. A fake LLM stands in for the real one, so these run
without an API key and give the same answer every time."""

import json
import os

import pytest
from dotenv import load_dotenv

from src.llm_interface import get_client, handle_message, load_model, parse_patient
from src.train import load_config

load_dotenv()  # so the real-LLM test can see a key stored in .env


class FakeLLM:
    """Pretends to be the OpenAI client: returns prepared replies, in order."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        content = self.replies.pop(0)
        message = type("Message", (), {"content": content})
        choice = type("Choice", (), {"message": message})
        return type("Response", (), {"choices": [choice]})


def llm_json(**fields):
    base = {"in_scope": True, "scope_reason": None}
    return json.dumps({**base, **fields})


FULL_PATIENT = llm_json(
    age=58, tumor_size_mm="30", grade="2", nodes_positive=2, nodes_examined=15,
    t_stage="t2", estrogen_status="positive", progesterone_status="Positive",
)


@pytest.fixture(scope="module")
def ml_model():
    return load_model(load_config()["best_model_path"])


def test_parse_extracts_and_tidies_values():
    patient, in_scope, _, _ = parse_patient("58, 3 cm tumor, grade 2, 2 of 15 nodes, ER+ PR+",
                                         FakeLLM(FULL_PATIENT), "fake-model")
    assert in_scope
    assert patient["age"] == 58
    assert patient["tumor_size_mm"] == 30.0      # text "30" became a number
    assert patient["grade"] == 2.0
    assert patient["t_stage"] == "T2"            # "t2" became "T2"
    assert patient["estrogen_status"] == "Positive"
    assert patient["race"] is None               # not mentioned, so not guessed


def test_full_description_gives_prediction(ml_model):
    llm = FakeLLM(FULL_PATIENT, "Here is the explanation.")
    result = handle_message("...", llm, "fake-model", ml_model)
    assert result["status"] == "prediction"
    assert 0 < result["risk"] < 1
    assert result["reply"] == "Here is the explanation."


def test_missing_details_get_a_question_not_a_prediction():
    llm = FakeLLM(llm_json(age=64, grade=3))
    result = handle_message("She's 64 with a grade 3 tumor", llm, "fake-model", ml_model=None)
    assert result["status"] == "missing"
    assert result["risk"] is None
    assert "tumor size" in result["reply"]
    assert "lymph nodes" in result["reply"]


def test_follow_up_answer_completes_the_patient(ml_model):
    known = {"age": 64.0, "grade": 3.0}
    llm = FakeLLM(llm_json(tumor_size_mm=45, nodes_positive=5), "Explanation.")
    result = handle_message("45 mm, 5 positive nodes", llm, "fake-model", ml_model, known)
    assert result["status"] == "prediction"
    assert result["patient"]["age"] == 64.0
    assert result["patient"]["n_stage"] == "N2"  # worked out from 5 positive nodes


def test_unknown_detail_is_explained_not_refused():
    known = {"age": 40.0, "grade": 3.0}
    llm = FakeLLM(llm_json(unknown_fields=["tumor_size_mm", "nodes_positive"]))
    result = handle_message("I don't know", llm, "fake-model", ml_model=None, known=known)
    assert result["status"] == "missing"
    assert "required to make a prediction" in result["reply"]
    assert "come back later" in result["reply"]
    assert "pathology report" in result["reply"]
    assert result["patient"]["age"] == 40.0       # earlier details are kept


def test_off_topic_question_is_declined():
    llm = FakeLLM(json.dumps({"in_scope": False, "scope_reason": "This is about the weather."}))
    result = handle_message("What's the weather?", llm, "fake-model", ml_model=None)
    assert result["status"] == "out_of_scope"
    assert "weather" in result["reply"]


def test_age_outside_training_range_is_refused():
    llm = FakeLLM(llm_json(age=80, tumor_size_mm=20, grade=2, nodes_positive=1))
    result = handle_message("80-year-old...", llm, "fake-model", ml_model=None)
    assert result["status"] == "out_of_range"
    assert "age" in result["reply"]


def test_node_negative_patient_is_refused():
    llm = FakeLLM(llm_json(age=50, tumor_size_mm=20, grade=2, nodes_positive=0))
    result = handle_message("no positive nodes", llm, "fake-model", ml_model=None)
    assert result["status"] == "out_of_range"
    assert "N0" in result["reply"]


def test_broken_llm_output_does_not_crash():
    result = handle_message("hello", FakeLLM("this is not JSON"), "fake-model", ml_model=None)
    assert result["status"] == "missing"


@pytest.mark.skipif(not os.getenv("LLM_API_KEY"), reason="needs LLM_API_KEY to call the real LLM")
def test_real_llm_parses_a_description():
    config = load_config()
    client = get_client(config["llm"]["base_url"])
    patient, in_scope, _, _ = parse_patient(
        "A 58-year-old woman with a 3 cm grade 2 tumor; 2 of 15 lymph nodes were positive.",
        client, config["llm"]["model"],
    )
    assert in_scope
    assert patient["age"] == 58
    assert patient["tumor_size_mm"] == 30
    assert patient["grade"] == 2
    assert patient["nodes_positive"] == 2
    assert patient["nodes_examined"] == 15
