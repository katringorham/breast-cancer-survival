# Breast Cancer Outcome Explorer

An app that answers plain-English questions about breast cancer patients with a trained machine learning model. You describe a patient in your own words ("58-year-old woman, 3 cm tumor, grade 2, 2 of 15 lymph nodes positive"). A large language model (LLM) pulls out the details, a classifier trained on US cancer registry data estimates the chance of death during follow-up, and the LLM explains the result, the main factors behind it and its limits.

**Who it's for:** students, educators and anyone curious about how clinical factors such as tumor size, grade and lymph node involvement relate to breast cancer outcomes. It shows how an ML model and an LLM can work together in one product, with the LLM handling language and the model handling the prediction.

> **Educational project only. This is not medical advice** and must not be used for decisions about anyone's care. The model is trained on historical data (diagnoses from 2006–2010) and can't account for treatment or many personal factors.

---

## Data

**SEER Breast Cancer dataset**, from [Kaggle (reihanenamdari/breast-cancer)](https://www.kaggle.com/datasets/reihanenamdari/breast-cancer), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dataset by Reihaneh Namdari, drawn from the November 2017 update of the National Cancer Institute's SEER Program.

- 4,024 women diagnosed with infiltrating duct or lobular carcinoma between 2006 and 2010, ages 30–69
- 16 columns: age, race, marital status, T/N/6th stage, grade, regional/distant spread, tumor size, estrogen and progesterone status, lymph nodes examined and positive, survival months, and status
- **Prediction task:** binary classification of `Status` (Alive / Dead at the end of follow-up). The classes are imbalanced: 84.7% Alive, 15.3% Dead.

The data isn't stored in Git. It's versioned with DVC, and its storage folder (`dvc-storage/`) is in the repo, so `dvc pull` restores the exact file.

---

## Architecture

```mermaid
flowchart LR
    U[User types a description] --> P[1. Parse<br/>LLM extracts details as JSON]
    P --> C[2. Check<br/>Python: missing? out of range? off-topic?]
    C -- problem --> Q[Ask for missing details,<br/>or explain why no estimate]
    C -- ok --> M[3. Predict<br/>trained scikit-learn pipeline]
    M --> E[4. Explain<br/>LLM writes the answer]
    E --> A[Risk vs 15% average,<br/>key factors, caveats]
```

| Step | Who does it | What happens |
|---|---|---|
| 1. Parse | LLM | Extracts patient details from free text into structured JSON. Anything not stated stays empty; the LLM is told never to guess. It also flags details the user says they don't know, and messages that aren't about a breast cancer patient |
| 2. Check | Plain Python | Deterministic checks: required details present (age, tumor size, grade, positive lymph nodes), values inside the ranges the model was trained on, no impossible combinations. T and N stage are worked out from tumor size and node count when not given |
| 3. Predict | Trained model | The saved scikit-learn pipeline (preprocessing + logistic regression) returns the risk. The model's coefficients show which of the patient's details push the estimate up or down the most |
| 4. Explain | LLM | Turns the numbers into a short answer: the risk compared with the 15% average, the main factors, any assumed values, and caveats. It is given the numbers and told not to invent any |

**Design choice:** the LLM only translates in and out of plain English. It never produces the prediction, and the safety checks are plain code rather than LLM judgement, because code is reliable and testable.

**Edge cases handled**

- Missing required details → the app asks for them and remembers what it was already told
- A required detail the user doesn't have → explains why it's needed, where to find it (the pathology report), and asks them to come back later
- Patient outside the training data (for example age 75, or no positive lymph nodes, since every training patient had at least one) → refuses and explains why
- Impossible input (more positive nodes than nodes examined) → refuses
- Off-topic messages (another cancer, a male patient, unrelated questions) → declines and shows what to type
- LLM returns invalid JSON → treated as "no details found" instead of crashing

**LLM provider:** [Groq](https://console.groq.com) (free tier, model `openai/gpt-oss-120b`), called through the OpenAI Python client. The brief suggested Nebius Token Factory, but it requires a bank card to create an API key. Any OpenAI-compatible provider works by changing `llm.base_url` and `llm.model` in `configs/config.yaml`; no code changes are needed.

---

## Setup

Requires Python 3.14 (tested in GitHub Codespaces) and Git.

1. **Clone and install**
   ```bash
   git clone https://github.com/katringorham/breast-cancer-survival.git
   cd breast-cancer-survival
   pip install -r requirements.txt
   ```
2. **Get the data and the trained model** (both versioned with DVC)
   ```bash
   dvc pull
   ```
3. **Add an LLM API key.** Create a free key at [console.groq.com](https://console.groq.com), then:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and replace `paste-your-key-here` with your key. `.env` is in `.gitignore` and `.dockerignore`, so the key never reaches GitHub or the Docker image.

---

## Usage

**Run the app**
```bash
streamlit run src/app.py
```
Then open http://localhost:8501 (in Codespaces, use the pop-up or the Ports tab). The page lists the required and optional details, and the sidebar suggests things to try, including edge cases.

**Run the app with Docker** (after `dvc pull`, so the model is in `models/`)
```bash
docker build -t breast-cancer-app .
docker run -p 8501:8501 --env-file .env breast-cancer-app
```
The API key is passed in when the container starts; it is never built into the image.

**Retrain and compare models**
```bash
python -m src.train
python -m src.compare_experiments
```
`train` runs every experiment in `configs/config.yaml` and logs each to MLflow. `compare_experiments` uses `mlflow.search_runs()` to rank the runs, tags the best one, and saves it to `models/`. After retraining, run `dvc add models` and `dvc push` to version the new model.

**View experiments in MLflow**
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

**Run the tests**
```bash
pytest tests/ -v
```
20 tests: 6 for preprocessing, 4 for the model and 10 for the LLM interface. Nine of the interface tests use a fake LLM, so they run without an API key and give the same result every time. The tenth calls the real LLM, and is skipped when no key is set.

---

## Results

### Exploration findings
- The death rate rises steadily with each step of disease severity: T stage T1→T4 (10% → 39%), N stage N1→N3 (10% → 38%), grade 1→4 (7% → 47%; grade 4 has only 19 patients), and regional vs distant spread (15% → 38%).
- Patients who died tended to have larger tumors (median about 30 mm vs 23 mm), but the groups overlap heavily, so no single feature separates them.

### Preprocessing decisions
- **Dropped `Survival Months`:** it describes the outcome itself, so using it would be data leakage.
- **Dropped `differentiate`:** an exact duplicate of `Grade` (counts 2351 / 1111 / 543 / 19).
- **Dropped `6th Stage`:** it's derived from T stage and N stage.
- **Ordinal encoding** for T stage, N stage and grade, because they are ordered and the death rate rises with each step. Grade's text value "anaplastic; Grade IV" becomes 4.
- **0/1 encoding** for spread, estrogen status and progesterone status. **One-hot encoding** for race and marital status, which have no order.
- **Median / most-frequent imputation** for missing values (the training file has none, but app inputs can), and **standard scaling** for numeric columns.
- Fixed a trailing space in the `'T Stage '` column name and the misspelled `Reginol Node Positive`.
- **Stratified 80/20 train/test split**, keeping the 85/15 mix in both parts.

### Model comparison

Six configurations across three algorithms. Models are **chosen by 5-fold cross-validation on the training rows**; the test set is used only to report results. Metrics are for the "Dead" class.

| Run | CV ROC AUC | CV recall | CV precision | CV F1 | Test ROC AUC | Test recall |
|---|---|---|---|---|---|---|
| **logreg_baseline** | **0.750** | 0.158 | 0.618 | 0.250 | **0.725** | 0.154 |
| logreg_balanced | 0.749 | 0.651 | 0.312 | 0.421 | 0.725 | 0.626 |
| random_forest | 0.739 | 0.107 | 0.679 | 0.185 | 0.720 | 0.065 |
| random_forest_balanced | 0.733 | 0.544 | 0.307 | 0.391 | 0.719 | 0.577 |
| gradient_boosting | 0.728 | 0.183 | 0.566 | 0.275 | 0.724 | 0.146 |
| gradient_boosting_slow_deep | 0.724 | 0.201 | 0.568 | 0.296 | 0.725 | 0.163 |

**Best model: `logreg_baseline`** (logistic regression). Test set: ROC AUC 0.725, accuracy 0.857, precision 0.633, recall 0.154, F1 0.248.

**Why this model**
1. **Highest cross-validated ROC AUC.** ROC AUC is the ranking metric because the classes are imbalanced: always guessing "Alive" would score 84.7% accuracy.
2. **Its probabilities are realistic.** On the test set its average predicted risk is 15.4%, against a real death rate of 15.3%. The `class_weight="balanced"` models catch far more deaths at the default 50% cutoff (recall 0.65 vs 0.16), with the same ROC AUC, but their probabilities are inflated (an average of 43%). Since the app reports a percentage to the user, realistic probabilities matter more than the yes/no cutoff, so the app never shows a yes/no answer. It shows the risk next to the 15% average instead.
3. **It's interpretable.** Each feature has one weight, which lets the app explain which details raise or lower a patient's estimate.

**Interesting findings**
- All six models land within 0.03 ROC AUC of each other, and the simplest model is best. That matches the exploration: risk rises steadily with stage, grade and node count, a pattern a linear model captures well.
- Class balancing didn't make any model better at ranking patients (same AUC). It only moved the decision cutoff, trading precision for recall.
- Performance is moderate (AUC about 0.73). Outcomes depend heavily on things this data doesn't include, such as treatment.

### Limitations
- "Alive" means alive at the end of each patient's follow-up, which varies from 1 to 107 months. This is really a time-to-event (survival analysis) problem, simplified here to classification.
- Training data covers only women aged 30–69, diagnosed 2006–2010, with at least one positive lymph node. The app refuses cases outside these limits.
- Status counts deaths from any cause, not only breast cancer.

---

## Reflection

*(Draft: edit into your own words.)*

**What I learned.** How the pieces of an ML system connect: DVC versions the data and the model, MLflow records every experiment so that choosing a model is a query rather than a memory, pytest turns my assumptions into checks that run every time, and Docker makes the app run the same everywhere. The biggest lesson from the LLM part was to decide what the LLM should and shouldn't do. It's good at turning messy text into structured data and numbers into clear explanations, but the prediction and the safety checks belong in plain code, where they're reliable and testable. On the modelling side, I learned that balancing classes doesn't make a model better at ranking risk. It only moves the cutoff, and it can make the probabilities misleading, which matters when users see a percentage.

**What was challenging.** Choosing what the outcome really means: the data looks like a yes/no problem, but follow-up times differ, so it's really survival analysis. Spotting leakage (`Survival Months`) and duplicate columns before they distorted results. Practical setup issues: a duplicate Python environment that didn't have my packages, and finding an LLM provider with a free API key.

**What I'd improve with more time.**
- Model the outcome properly with survival analysis (for example a Cox proportional hazards model), using `Survival Months` as follow-up time instead of discarding it.
- Add a calibration plot and test probability calibration across risk groups, not just on average.
- Build a larger evaluation set of real-world phrasings to measure how accurately the LLM extracts details.
- Deploy the app publicly (for example on Streamlit Community Cloud) with rate limiting.

---

## Demo

*(Add the link to your recording here.)*

The demo shows a full description getting an estimate, a partial description followed by a follow-up question, an unknown required detail, a patient outside the training data, and an off-topic question.

---

## Repository structure

```
breast-cancer-survival/
├── README.md
├── requirements.txt          # everything: app, training, tracking, tests, notebook
├── requirements-app.txt      # only what the app needs (used by Docker)
├── Dockerfile
├── .dockerignore
├── .env.example              # template for the API key (the real .env is never committed)
├── pytest.ini
├── configs/
│   └── config.yaml           # data, split, experiments, MLflow and LLM settings
├── src/
│   ├── preprocess.py         # cleaning, encoding, imputation, scaling
│   ├── train.py              # trains each experiment, logs to MLflow
│   ├── evaluate.py           # metrics and cross-validation
│   ├── compare_experiments.py# mlflow.search_runs() ranking, saves the best model
│   ├── llm_interface.py      # parse → check → predict → explain
│   └── app.py                # Streamlit chat app
├── tests/
│   ├── test_preprocess.py
│   ├── test_model.py
│   └── test_interface.py
├── notebooks/
│   └── exploration.ipynb     # EDA
├── data/                     # Breast_Cancer.csv, tracked with DVC
├── models.dvc                # DVC pointer to the trained model
└── dvc-storage/              # DVC storage for data and model
```
