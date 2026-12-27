# Credit Scoring Prediction

## Project overview

This project was developed as part of the OpenClassrooms Data Scientist training program (Project 6). It explores machine learning methods to estimate the risk of credit default using the Home Credit Default Risk dataset.

The objective is to support credit decisions by identifying applicants who may have difficulty repaying a loan. The project focuses on an imbalanced binary classification problem, where the target variable indicates whether a client experienced payment difficulties.

## Dataset

The project uses the [Home Credit Default Risk dataset](https://www.kaggle.com/competitions/home-credit-default-risk/data).

- `TARGET = 0`: no payment difficulties recorded.
- `TARGET = 1`: payment difficulties recorded.

The target is imbalanced, with approximately 8% positive cases in the training data.

**Data access:** The original dataset files are not included in this repository. Download them from the Kaggle competition and place the required CSV files in the project's `data/` directory. Do not commit private, restricted, or large raw datasets to GitHub.

## Project workflow

The analysis is organized into notebooks covering the main stages of the machine learning workflow:

1. Data preparation and quality checks.
2. Exploratory data analysis.
3. Feature engineering and model preparation.
4. Baseline model training and comparison.
5. Model optimization and evaluation.

The project investigates models including Logistic Regression, Random Forest, MLP, LightGBM and XGBoost. It also explores strategies for handling class imbalance, including class weights and SMOTE.

## Evaluation strategy

Because the positive class is a minority, accuracy alone is not sufficient to evaluate model quality.

The project uses:

- **ROC-AUC** to assess the model's ability to rank applicants.
- **Recall** to measure how many actual defaults are identified.
- **Precision** to measure how reliable positive predictions are.
- **F1-score** to balance precision and recall.
- **Business cost analysis** to reflect the higher impact assigned to false negatives.

The business-cost scenario used in the project assigns a cost of 10 to a false negative and 1 to a false positive.

## Experiment tracking and model registry

Experiments are tracked with [MLflow](https://mlflow.org/).

- Experiment name: `Credit Scoring Prediction`
- Registered model: `CreditScoringLightGBM`
- Registered model version: `1`

The MLflow tracking URI can be configured through the environment. See `.env.example` for the expected variables. The current local configuration in `mlflow_config.py` uses a SQLite tracking database; environment-variable loading must be enabled in that configuration before `.env` values are applied automatically.

To start a local MLflow tracking server, configure the backend database and artifact storage for your own machine, then run the server using your local paths. Do not commit the MLflow database, artifact store, or machine-specific paths.

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)

Install the project dependencies:

```bash
uv sync
```

The notebooks also use the following modeling libraries: LightGBM, XGBoost and imbalanced-learn. If they are not yet listed in `pyproject.toml`, add them to the project before running the full workflow:

```bash
uv add lightgbm xgboost imbalanced-learn
```

Activate the project environment if needed:

```bash
.venv\Scripts\activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Start Jupyter:

```bash
uv run jupyter lab
```

## Environment configuration

Create a local `.env` file from the example:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Update the values for your local setup. Never commit `.env` or credentials to GitHub.

**Note:** The current `mlflow_config.py` still configures the SQLite URI directly in Python. The `.env` variables become active only after the configuration module is updated to load them.

## Repository structure

The repository is organized around data, notebooks, models, reports and presentation materials. A typical structure is:

```text
credit-scoring-prediction/
├── data/                 # Local datasets (not committed)
├── models/               # Saved model files, if applicable
├── notebooks/            # Data preparation, exploration and modeling notebooks
├── presentation/         # Project presentation and supporting material
├── reports/              # Results, metrics and analysis outputs
├── .env.example          # Example environment configuration
├── .gitignore
├── pyproject.toml        # Project metadata and dependencies
├── uv.lock               # Locked dependency versions (if committed)
└── README.md
```

The exact contents may evolve as the project is finalized.

## Reproducibility and data considerations

- Use the dependency versions recorded in `uv.lock` when available.
- Keep raw datasets, local databases, model artifacts and secrets out of version control unless there is a clear reason and permission to publish them.
- Some notebooks may require the original Kaggle dataset files and a local MLflow tracking server.

## Author

**Rafael Domingos**  
GitHub: [@rafadmgs](https://github.com/rafadmgs)
