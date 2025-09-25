## Liver Disease Classification — Streamlit App

This project provides a Streamlit UI to run predictions using the trained liver disease model saved in `liver_model.pkl` and the `scaler.pkl` from your notebook.

### Prerequisites
- Python 3.11+ (tested on Windows with Python 3.13)
- Files in project root:
  - `liver_model.pkl`
  - `scaler.pkl`
  - `app.py`

### Setup
```bash
python -m venv .venv
.venv\Scripts\activate  # On PowerShell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run
```bash
streamlit run app.py
```
Streamlit will print a Local URL (for example `http://localhost:8501`). Open it in your browser.

### Inputs expected by the model
The UI collects 12 features in the same order used in training:
1) age
2) sex (Male=1, Female=0)
3) albumin
4) alkaline_phosphatase
5) alanine_aminotransferase
6) aspartate_aminotransferase
7) bilirubin
8) cholinesterase
9) cholesterol
10) creatinina
11) gamma_glutamyl_transferase
12) protein

Predictions are mapped back to labels: {0: cirrhosis, 1: fibrosis, 2: hepatitis, 3: no_disease, 4: suspect_disease}.

### Troubleshooting
- If package installation fails on Windows while building wheels, ensure you are using a recent Python version and run: `python -m pip install --upgrade pip`.
- If the app cannot find model files, verify `liver_model.pkl` and `scaler.pkl` are in the same directory as `app.py`.

### Deploying
This repo is ready for Streamlit Community Cloud. Push these files to a Git repository and deploy, setting the entrypoint to `app.py`.


