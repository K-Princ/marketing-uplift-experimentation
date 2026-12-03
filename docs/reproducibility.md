# Reproducibility Guide

## 1. Purpose

This document explains how to recreate the development environment, acquire the dataset, train the final uplift model, run the prediction API, launch the interactive dashboard, and execute the automated test suite.

The goal is to make the project reproducible for another developer using the repository.

### Project repository

https://github.com/K-Princ/marketing-uplift-experimentation

## 2. Environment Requirements

| Requirement | Version / Tool |
|---|---|
| Operating system | Windows (PowerShell instructions provided) |
| Python | 3.11 or later |
| Git | Installed and configured |
| IDE | Visual Studio Code (recommended) |
| Package manager | pip |
| Virtual environment | Python venv |

The project uses a setuptools-based `src` layout.

The package configuration is defined in `pyproject.toml`.

## 3. Clone the Repository

Open PowerShell and run:

```powershell
git clone https://github.com/K-Princ/marketing-uplift-experimentation.git

cd marketing-uplift-experimentation
```

Verify the repository:

```powershell
git status
```

## 4. Create the Python Environment

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script activation, run:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate the environment again.

Verify Python:

```powershell
python --version
```

The intended development version is Python 3.11.

Verify the executable location:

```powershell
where.exe python
```

The first Python executable should point to the project's `.venv` directory.

## 5. Install Dependencies

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install the pinned dependencies:

```powershell
pip install -r requirements.txt
```

Install the project in editable mode:

```powershell
pip install -e .
```

The editable installation allows Python to import the `uplift_marketing` package directly from the project's `src` directory.

Verify the installation:

```powershell
python -c "import uplift_marketing; print('Package import successful')"
```

### Dependency note

`requirements.txt` contains pinned dependencies from the development environment, including machine learning, statistical analysis, notebook, API, and testing packages.

For a different operating system or Python version, some environment-specific dependencies may require adjustment.

The editable Git reference in the requirements file is tied to a particular repository commit. The local editable installation command above ensures that the checked-out project is also installed.

## 6. Acquire the Dataset

The project uses the Hillstrom Email Marketing Dataset.

The raw dataset is not committed to Git.

Create the raw data directory:

```powershell
New-Item -ItemType Directory -Force -Path data/raw
```

Download the dataset:

```powershell
Invoke-WebRequest `
  -Uri "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv" `
  -OutFile "data/raw/hillstrom.csv"
```

The expected file location is:

```text
data/raw/hillstrom.csv
```

### Dataset validation

The downloaded file was previously verified against the recorded SHA256 checksum:

```text
0E5893329D8B93CEFECC571777672028290AB69865718020C78C7284F291AECE
```

To verify the file locally:

```powershell
Get-FileHash data/raw/hillstrom.csv -Algorithm SHA256
```

Compare the resulting hash with the expected value above.

For additional dataset information, see:

- `data/README.md`
- `docs/data_dictionary.md`

## 7. Train the Final Model

The final training pipeline is located at:

```text
src/uplift_marketing/modeling/train_final_model.py
```

From the repository root, run:

```powershell
python -m uplift_marketing.modeling.train_final_model
```

The pipeline:

1. Loads the raw dataset.
2. Selects the Mens E-Mail treatment and No E-Mail control groups.
3. Prepares customer features and treatment labels.
4. Fits the preprocessing pipeline.
5. Trains the Random Forest T-Learner.
6. Saves the inference artifacts.
7. Generates model metadata.

### Generated artifacts

```text
models/
├── final_preprocessor.joblib
├── final_rf_t_learner.joblib
└── final_model_metadata.json
```

The `.joblib` files are excluded from Git through `.gitignore`.

The metadata JSON is tracked by Git.

### Important training distinction

The final training pipeline fits the model on all eligible observations to create the inference artifacts.

This is separate from the earlier train/test evaluation experiments.

Do not interpret the final full-data training step as an independent estimate of model generalization performance.

## 8. Run the FastAPI Service

After generating the model artifacts, start the API:

```powershell
uvicorn uplift_marketing.api.main:app --reload
```

The default local address is:

```text
http://127.0.0.1:8000
```

### API documentation

Open:

```text
http://127.0.0.1:8000/docs
```

### Available endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks service and model status |
| GET | `/model-info` | Returns model metadata |
| POST | `/predict` | Generates uplift predictions |

### Health verification

Open:

```text
http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

The API must be able to locate the generated model artifacts.

## 9. Run the Streamlit Dashboard

Open a second terminal from the project root.

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Launch the dashboard:

```powershell
streamlit run app/streamlit_app.py
```

The default local address is:

```text
http://localhost:8501
```

### Dashboard pages

The application includes five pages:

1. Project Overview
2. Single Customer Prediction
3. Batch Customer Prediction
4. Business Impact Analysis
5. Model Information

### Sample batch prediction

The repository includes:

```text
data/sample_customers.csv
```

Upload this file through the Batch Customer Prediction page to explore the batch inference workflow.

The sample data is intended for application demonstration, not as a validated representation of a real customer population.

## 10. Run Automated Tests

The automated test suite uses Pytest.

From the repository root, with the virtual environment activated, run:

```powershell
pytest -v
```

The verified project test suite has produced:

```text
204 passed
```

The tests cover:

- Dataset validation
- Feature preprocessing
- Logistic Regression T-Learner
- Random Forest T-Learner
- Uplift evaluation metrics
- Baseline effect estimation
- Policy benchmarking
- Bootstrap policy uncertainty
- Ranking stability
- Training stability
- Final model training
- Inference validation
- FastAPI endpoints
- Batch CSV prediction
- Targeting strategy comparison

A successful test run verifies the tested software behavior. It does not prove that the uplift model will generalize to future marketing campaigns.

## 11. Reproducing the Analysis

The project contains notebooks, evaluation scripts, and reports.

Important locations:

| Directory | Purpose |
|---|---|
| `notebooks/` | Exploratory data analysis |
| `src/uplift_marketing/data/` | Data inspection and preparation |
| `src/uplift_marketing/modeling/` | Model training and inference |
| `src/uplift_marketing/evaluation/` | Statistical and uplift evaluation |
| `reports/` | Analysis results and experiment reports |
| `tests/` | Automated validation |

The project uses fixed random seeds in several experiments to support repeatability.

However, results can vary with:

- Different training samples
- Different train/test splits
- Model random seeds
- Library versions
- Hardware and numerical execution differences

The reliability experiments documented in `reports/` demonstrate that the model's targeting results can be sensitive to training data.

## 12. Common Troubleshooting

### Problem: Python cannot import `uplift_marketing`

Verify that the virtual environment is activated.

Then run:

```powershell
pip install -e .
```

### Problem: Model artifact not found

Run the final training pipeline:

```powershell
python -m uplift_marketing.modeling.train_final_model
```

Verify that the `.joblib` files exist in `models/`.

### Problem: PowerShell blocks virtual environment activation

Run:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Problem: API cannot start

Verify that dependencies are installed:

```powershell
pip install -r requirements.txt
```

Confirm that model artifacts exist before starting the service.

### Problem: Streamlit cannot start

Verify installation:

```powershell
pip install streamlit
```

Then run:

```powershell
streamlit run app/streamlit_app.py
```

### Problem: Dataset file is missing

Download the dataset again using the acquisition instructions in Section 6.

## 13. Reproducibility and Model Limitations

Reproducing the code and software environment does not guarantee identical business conclusions or future campaign performance.

Important considerations:

- The dataset is historical.
- The model estimates conditional treatment effects rather than observable individual treatment effects.
- The model's targeting performance varies across training samples.
- Bootstrap evaluation conditional on fixed predictions does not capture all model-training uncertainty.
- The final inference model is trained using all eligible observations and should not be evaluated using its own training predictions.
- Prospective randomized experimentation is necessary before using model-driven targeting operationally.

The model should be treated as an experimental portfolio implementation, not a production-approved decision system.

## 14. Quick Start Summary

For a developer who already has the raw dataset available, the essential workflow is:

```powershell
# Activate environment
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Install local package
pip install -e .

# Train final model
python -m uplift_marketing.modeling.train_final_model

# Run automated tests
pytest -v

# Start API
uvicorn uplift_marketing.api.main:app --reload

# Start dashboard in another terminal
streamlit run app/streamlit_app.py
```

---

**Reproducibility status:** Core training, API startup, dashboard startup, and automated tests have been verified in the development environment.