# Environment & Software Installation Guide

**Project:** Early Warning of At-Risk Students with a Dynamic Bayesian Network and a Masked LSTM: A Decision Support System on OULAD  
**Course:** IS254.R11 – Decision Support Systems (Faculty of Information Systems, UIT – VNU-HCM)  
**Group 08:** Dang Cong An (`23520002`, Group Leader), Bach Ho Bac (`23520086`)  
**Advisor:** Nguyen Ho Duy Tri

---

## 1. Pre-packaged Data and Models Notice

To keep the submission archive compact and compatible with both Google Classroom and Courses (Moodle), the raw VLE click log `1.Data_collection/data/raw/studentVle.csv` (~433 MB) and other bulky raw CSVs are excluded from the archive. Instead, the package already includes:
- Cleaned assessment dataset and pre-aggregated weekly LMS click features (`2.Data_processing/data/clean_data.csv` and `weekly_clicks.csv`).
- Essential metadata (`1.Data_collection/data/raw/assessments.csv`, `studentInfo.csv`, `studentRegistration.csv`).
- Pre-trained models and validation-tuned thresholds (`4.Model_training/models/`).

Therefore, **both the FastAPI inference service and the Streamlit Dashboard run out of the box** without re-downloading OULAD or retraining models.

---

## 2. Option A — Local Execution (Python 3.10–3.12)

Navigate to the root of the source code folder (`05_SourceCode_and_Data/` if running from the extracted submission zip, or the repository root):

```bash
# 1. (Recommended) Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the FastAPI backend (Terminal 1)
uvicorn main:app --app-dir 5.DSS_system/api --host 127.0.0.1 --port 8000

# 4. Start the Streamlit Advisor Dashboard (Terminal 2)
streamlit run 5.DSS_system/dashboard/app.py
```

* **Swagger API Docs:** `http://127.0.0.1:8000/docs`
* **Streamlit Dashboard:** `http://localhost:8501`
* **Note (Direct Engine Mode):** Even if you launch only `streamlit run 5.DSS_system/dashboard/app.py` without starting FastAPI, the dashboard automatically loads `DSSInferenceEngine` directly in memory.

---

## 3. Option B — Docker Compose Execution

Requires **Docker Desktop** (or Docker Engine + Docker Compose plugin):

```bash
docker compose up --build
```

* **FastAPI Backend (`dss-api`):** `http://localhost:8000/docs`
* **Streamlit Dashboard (`dss-dashboard`):** `http://localhost:8501`

---

## 4. Verification Tests & Full Pipeline Reproduction (Optional)

Run the automated anti-leakage and risk-tier calibration test suite:

```bash
python -m pytest tests -q
```

If you wish to re-download the full 7 raw OULAD CSVs (including `studentVle.csv`) and reproduce the ETL and 5-fold benchmark from scratch:

```bash
python 1.Data_collection/scripts/download_oulad.py
python 2.Data_processing/scripts/etl_pipeline.py
python 4.Model_training/scripts/benchmark.py
python 4.Model_training/scripts/benchmark.py --temporal
```
