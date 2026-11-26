# HMEQ Credit Default Prediction

A Streamlit web application that trains a Logistic Regression classifier
using the supplied HMEQ dataset and predicts default probabilities for
new records entered through a web form.

## Project files

- `app.py` — complete training, evaluation, and Streamlit application.
- `hmeq.csv` — the supplied HMEQ dataset.
- `requirements.txt` — Python dependencies.
- `hmeq_logistic_regression_pipeline.joblib` — created automatically after training.

## Setup (Windows PowerShell)

1. Open this folder in VS Code.
2. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Start the app:

   ```powershell
   streamlit run app.py
   ```

5. Open the local URL printed by Streamlit, usually http://localhost:8501.

## Model workflow

- Target: `BAD` (0 = no default; 1 = default).
- Predictors: `LOAN`, `MORTDUE`, `VALUE`, `REASON`, `JOB`, `YOJ`,
  `DEROG`, `DELINQ`, `CLAGE`, `NINQ`, `CLNO`, `DEBTINC`.
- Split: 80% training / 20% testing, stratified, random_state=42.
- Numerical missing values: median imputation.
- Categorical missing values: most-frequent imputation.
- Categorical encoding: one-hot encoding.
- Numerical scaling: StandardScaler.
- Classifier: Logistic Regression.
- The full preprocessing + classifier pipeline is saved with joblib.


