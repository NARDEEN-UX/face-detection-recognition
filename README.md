# Face Detection and Recognition

Face detection and recognition using PCA (Eigenfaces), Euclidean Distance, and
SVM classification, with performance evaluation and ROC analysis.

## Phase 1 backend setup

The Phase 1 FastAPI backend is in `backend/`. The commands below are for
Windows PowerShell and should be run from the repository root.

### 1. Create and activate a virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
```

### 3. Run the tests

```powershell
Push-Location backend
python -m pytest -q
Pop-Location
```

### 4. Start the API server

```powershell
python -m uvicorn app.main:app --reload --app-dir backend
```

The API will be available at `http://127.0.0.1:8000`.

Useful routes:

- `GET /health`
- `GET /api/v1/phase1/dataset/summary`
- `GET /api/v1/phase1/dataset/sample/{subject}/{img_no}`
- `POST /api/v1/phase1/detect`
- `GET /api/v1/phase1/benchmark`

Interactive API documentation is available at
`http://127.0.0.1:8000/docs`.
