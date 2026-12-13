# Face Detection and Recognition

Face detection and recognition using PCA (Eigenfaces), Euclidean distance, and
performance evaluation with ROC analysis. SVM is currently out of scope.

## Current project status

The website includes interactive studios for Phases 1–4. Phase 6's evaluation
backend is implemented, while its dedicated UI is still planned.

| Phase | Backend / data status | Website status |
| --- | --- | --- |
| 1 — Detection | FastAPI detection and dataset endpoints | Detection studio available |
| 2 — Preprocessing & split | Preprocessing API and saved vectors/splits in `face_detection_dataset\phase2_dataset.npz` | Preprocessing and split studio |
| 3 — PCA / Eigenfaces | PCA API and aligned model/projections in `face_detection_dataset\phase3_pca.npz` | Eigenfaces, reconstruction, and analysis studio |
| 4 — Euclidean 1-NN | Prediction and image-recognition API | Recognition studio available |
| 6 — Evaluation | Metrics, confusion matrices, ROC/AUC, and error endpoints | UI page is still a placeholder |

Phase 3's saved artifact was regenerated from the Phase 2 vectors to ensure
that live-image projections use the same fitted PCA model as the stored
training projections. The command below reproduces that artifact.

The current measured baseline is 79.0% closed-set accuracy on the 200 known
test faces. With the calibrated threshold of 27.0471, 49.5% of known test faces
are accepted, 89.3% of the 75 held-out unknown faces are rejected, and the
open-set AUC is 0.6895. These are dataset measurements, not guaranteed results
for new images.

## Backend setup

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
python -m pip install -r requirements.txt
```

### 3. Run the tests

```powershell
Push-Location backend
python -m pytest -q
Pop-Location
```

### Rebuild the Phase 3 PCA artifact

The Phase 3 model must be fitted from the saved Phase 2 training vectors so
that its mean and components align with the preprocessing used for live images.
From the repository root, run:

```powershell
Push-Location backend
python -m app.core.pca_artifact
Pop-Location
```

This atomically replaces `face_detection_dataset\phase3_pca.npz`, projecting the
training, known-test, and unknown splits with the same 40-component model. Run
the backend tests after regeneration to verify projection alignment.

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

Phase 2 and Phase 3 are registered in the same server:

- `GET /api/v1/phase2/summary`
- `POST /api/v1/phase2/preview`
- `GET /api/v1/phase2/compare-options`
- `POST /api/v1/phase2/split-preview`
- `GET /api/v1/phase3/summary`
- `GET /api/v1/phase3/eigenfaces`
- `POST /api/v1/phase3/reconstruct`
- `GET /api/v1/phase3/k-analysis`

The normal Phase 2/3 path loads `face_detection_dataset\phase2_dataset.npz`
and `phase3_pca.npz`. Custom preprocessing or split values are rebuilt in
memory and do not overwrite those artifacts.

Interactive API documentation is available at
`http://127.0.0.1:8000/docs`.

## Phase 4 and Phase 6 backend

The recognition backend uses the saved `face_detection_dataset\phase3_pca.npz`
model and projections. Phase 4 supports both projection-based prediction and
recognition from an uploaded image.

Phase 4 routes:

- `GET /api/v1/phase4/summary`
- `GET /api/v1/phase4/threshold-options`
- `POST /api/v1/phase4/predict`
- `POST /api/v1/phase4/recognize-image`
- `GET /api/v1/phase4/evaluation`

`POST /api/v1/phase4/predict` expects a JSON object with a `projection` array of
exactly 40 finite values. An optional non-negative `threshold` overrides the
calibrated default.

`POST /api/v1/phase4/recognize-image` expects a multipart `file` upload of at
most 10 MB. It runs calibrated Haar detection, applies the preprocessing
settings saved with the PCA artifact, projects the face, and performs Euclidean
1-NN recognition. An optional non-negative `threshold` overrides the calibrated
default. The response distinguishes an accepted identity, a rejected/unknown
face, and an image where no face was detected.

Phase 6 routes:

- `GET /api/v1/phase6/summary`
- `GET /api/v1/phase6/roc`
- `GET /api/v1/phase6/confusion`
- `GET /api/v1/phase6/errors?limit=50`
- `POST /api/v1/phase6/evaluate`

Phase 6 separates closed-set identity classification from open-set
known-versus-unknown rejection. The default rejection threshold is selected
with Youden's J using leave-one-out training distances and half of the unknown
identities; the other unknown identities are reserved for open-set evaluation.
The identity split is reproducible with seed 42. ROC scores use the negative
nearest-neighbor distance, so higher scores indicate a stronger known-face
match. Pass `force=true` to the GET routes or POST `/evaluate?force=true` to
refresh the in-memory evaluation result.

## Web studio

Open a second PowerShell terminal from the repository root after starting the
backend:

```powershell
Push-Location frontend
npm install
npm run dev
Pop-Location
```

The React studio will be available at `http://127.0.0.1:5173`.

The website has interactive studios for Phases 1–4. Phase 6's backend is
available, while its UI remains a placeholder. Keep both terminals running:
the frontend needs the FastAPI server at the same time as Vite. If the header
says `Backend offline`, make sure the backend terminal is still running and
click `Retry` in the header.

After changing frontend styles or the light/dark theme configuration, stop the
Vite process with `Ctrl+C`, run `npm run dev` again, then hard-refresh the page
with `Ctrl+F5`. The theme button changes the complete page theme, not only the
icon; an old Vite bundle can otherwise make the old dark styles appear stuck.

To point the frontend at another API host, copy `frontend\.env.example` to
`frontend\.env` and change `VITE_API_BASE_URL`.

Frontend verification commands:

```powershell
Push-Location frontend
npm run typecheck
npm run build
Pop-Location
```
