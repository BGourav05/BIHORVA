# BIHORVA

**Intelligent Industrial Operations & Predictive Maintenance Platform**

BIHORVA is a research prototype for exploring machine condition monitoring, machine-failure prediction, anomaly detection, and model explanations using the UCI AI4I 2020 Predictive Maintenance dataset.

The current web application uses a **Next.js frontend** connected to a **FastAPI backend**. The API loads the dataset and trained model artifacts, computes monitoring statistics, and serves predictions and explanations.

## Architecture

- **Frontend:** Next.js 16, React 19, TypeScript, and Tailwind CSS. Its dashboard, machine health, failure analysis, anomaly detection, and explainability views are under `frontend/src/app/`.
- **Backend:** FastAPI and Pydantic, served with Uvicorn from `api/main.py`. The frontend calls the API through `frontend/src/lib/api.ts`.
- **Data and models:** Pandas/NumPy load and process the dataset; scikit-learn, XGBoost, and SHAP provide the model and explanation workflows. Joblib model artifacts and evaluation reports are stored under `models/` and `reports/`.
- **Older UI:** `app/` contains the earlier Streamlit interface; the current web UI is the Next.js application.

## Dataset

The project uses the **UCI AI4I 2020 Predictive Maintenance** dataset: 10,000 rows and 14 columns, including five machine sensor measurements. The target is `Machine failure`.

| Class | Records | Share |
|---|---:|---:|
| No failure | 9,661 | 96.61% |
| Failure | 339 | 3.39% |

The five sensor inputs are air temperature [K], process temperature [K], rotational speed [rpm], torque [Nm], and tool wear [min]. The failure-subtype flags `TWF`, `HDF`, `PWF`, `OSF`, and `RNF`, along with identifiers and product type, are excluded from model inputs to prevent leakage.

The dataset is synthetic and is not a continuous industrial sensor stream. See [docs/dataset_description.md](docs/dataset_description.md) for the dataset notes.

## Feature Engineering

Experiment A uses the five raw sensors. Experiment B adds four physics-informed features:

| Feature | Definition |
|---|---|
| `temp_diff` | Process temperature minus air temperature |
| `mechanical_power_kw` | Torque × rotational speed × 2π / 60,000 |
| `torque_wear_interaction` | Torque × tool wear |
| `wear_per_torque` | Tool wear / torque; zero when torque is zero or near zero |

The selected Experiment B model therefore uses nine features. Feature generation and leakage-safe feature selection are implemented in `src/features/build_features.py`.

## Failure Prediction and Evaluation

Logistic Regression, Random Forest, and XGBoost were compared on the stratified 80/20 split (8,000 training rows and 2,000 held-out test rows; random state 42). Model selection uses **5-fold Stratified CV PR-AUC (Average Precision) on the training split only**. The held-out test scores are reported for evaluation and are not used to select the model.

**Selected failure model: Experiment B Random Forest.** Its training 5-fold CV PR-AUC was 0.8693, the highest among the candidates. The validation-selected classification threshold is 0.60.

| Experiment B model | Training CV PR-AUC | Held-out test PR-AUC | Held-out test ROC-AUC |
|---|---:|---:|---:|
| Random Forest (selected) | **0.8693** | 0.8416 | 0.9721 |
| XGBoost | 0.8258 | **0.8805** | **0.9870** |
| Logistic Regression | 0.4438 | 0.4487 | 0.9376 |

XGBoost achieved the higher held-out test PR-AUC, but was **not selected**: the pre-defined model-selection rule is highest training-only 5-fold Stratified CV PR-AUC, on which Random Forest scored higher. The selected Random Forest has test F1 of 0.8421 at threshold 0.50 and 0.8438 at the validation-selected threshold 0.60. Additional results are in [docs/model_evaluation.md](docs/model_evaluation.md).

## Anomaly Detection and Explainability

- **Anomaly detection:** An Isolation Forest pipeline with standardization is trained on normal training observations only. Experiment B (nine features) is the pre-selected configuration; the model uses 200 trees, `contamination="auto"`, and random state 42. On the held-out test set it achieved a 0.8235 failure-detection rate, 0.2443 false-alarm rate, and 0.8854 ROC-AUC. An anomaly flag indicates an unusual sensor pattern, not a confirmed machine failure.
- **Explainability:** SHAP `TreeExplainer` provides per-prediction feature contributions for the selected Random Forest. The API also returns global Random Forest feature importances and can serve the generated SHAP summary and waterfall plots.

## API

Base URL: `http://localhost:8000`

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | API information and status |
| `GET` | `/health` | Dataset and model-artifact readiness |
| `GET` | `/api/dataset/summary` | Dataset size, class balance, and sensor list |
| `GET` | `/api/eda/monitoring` | Sensor statistics, distributions, comparisons, and correlations |
| `GET` | `/api/models/status` | Selected model metadata and evaluation results |
| `GET` | `/api/anomaly/overview` | Isolation Forest scores and anomaly evaluation |
| `POST` | `/api/predict` | Failure probability, threshold, prediction, and anomaly score |
| `GET` | `/api/explain/global` | Global feature importance |
| `POST` | `/api/explain/predict` | Prediction with local SHAP contributions |
| `GET` | `/api/figures/{figure_name}` | Allowlisted PNG figures from `reports/figures/` |

The prediction and local explanation POST routes accept five required numeric fields: `air_temperature`, `process_temperature`, `rotational_speed`, `torque`, and `tool_wear`. Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

## Installation and Execution

The commands below are for a Linux or WSL shell, run from the project root. Prerequisites are Python 3.12, Node.js 20.9 or later, and npm.

### 1. Install backend dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Prepare data and model artifacts

The raw dataset, generated features, and model files are local data/artifacts rather than source code. If they are not already present, download the [UCI AI4I 2020 dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) and place its CSV at `data/raw/ai4i2020.csv`. Then, from the project root with the virtual environment active:

```bash
python -c "from src.data.loader import load_dataset; from src.features.build_features import build_features, save_engineered_features; save_engineered_features(build_features(load_dataset('data/raw/ai4i2020.csv')))"
python scripts/train_models.py
python -c "import pandas as pd; from src.models.train_anomaly_model import run_anomaly_experiments; run_anomaly_experiments(pd.read_parquet('data/processed/engineered_features.parquet'))"
```

These steps create the selected failure model, Isolation Forest model, metadata, and evaluation reports required by the API. The project `.gitignore` excludes local datasets, model binaries, and generated reports; keep or regenerate them in the expected paths.

### 3. Start the FastAPI backend

In a terminal at the project root:

```bash
source .venv/bin/activate
python -m uvicorn api.main:app --reload --port 8000
```

### 4. Install and start the Next.js frontend

In a second terminal:

```bash
cd frontend
npm ci
cp .env.example .env.local
npm run dev
```

The supplied `.env.example` sets `NEXT_PUBLIC_API_URL=http://localhost:8000`. Open the app at `http://localhost:3000`; the API is at `http://localhost:8000` and its docs at `http://localhost:8000/docs`.

For a frontend production build, run `npm run build` and then `npm run start` from `frontend/`. Useful checks are `pytest -q` from the project root and `npm run lint` from `frontend/`.

## Project Structure

```text
BIHORVA/
├── api/
│   ├── __init__.py
│   └── main.py
├── app/                         # Earlier Streamlit UI
├── config/
│   └── config.yaml
├── data/
│   ├── raw/
│   │   └── ai4i2020.csv
│   ├── processed/
│   │   └── engineered_features.parquet
│   └── database/
├── docs/
├── frontend/
│   ├── src/
│   │   ├── app/                 # dashboard, machine-health, failure-analysis,
│   │   │                        # anomaly-detection, explainable-ai
│   │   ├── components/
│   │   └── lib/                 # API client and TypeScript types
│   ├── .env.example
│   ├── package.json
│   └── package-lock.json
├── models/                      # Trained model binaries and metadata
├── notebooks/
│   ├── 01_eda_sensor_analysis.ipynb
│   ├── 02_feature_engineering_experiments.ipynb
│   └── 03_model_and_shap_prototyping.ipynb
├── reports/
│   ├── evaluation/
│   └── figures/
├── scripts/
│   └── train_models.py
├── src/
│   ├── analysis/                # EDA and monitoring statistics
│   ├── data/
│   ├── features/
│   ├── models/
│   └── utils/
├── tests/
├── requirements.txt
└── README.md
```

## Limitations

BIHORVA is an experimental research prototype, not a certified safety or autonomous maintenance system. AI4I 2020 is synthetic and does not model continuous real-world telemetry, sensor drift, or every industrial failure mode. Validate on representative plant data before operational use.
