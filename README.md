# Face Detection and Recognition

Face detection and recognition using PCA (Eigenfaces), Euclidean 1-NN, and
selectable scikit-learn classifiers with open-set rejection and ROC evaluation.

## Current project status

The website includes interactive studios for Phases 1–6. The final three
studios combine recognition with selectable detection, train and reuse
configured classifiers, and evaluate a selected saved model.

| Phase | Backend / data status | Website status |
| --- | --- | --- |
| 1 — Detection | FastAPI detection and dataset endpoints | Detection studio available |
| 2 — Preprocessing & split | Preprocessing API and saved vectors/splits in `face_detection_dataset\phase2_dataset.npz` | Preprocessing and split studio |
| 3 — PCA / Eigenfaces | PCA API and aligned model/projections in `face_detection_dataset\phase3_pca.npz` | Eigenfaces, reconstruction, and analysis studio |
| 4 — Recognition | PCA + Euclidean 1-NN baseline or selected classifier; selectable detection method | Recognition and detection studio |
| 5 — Classifiers | SVM, Logistic Regression, KNN, LDA, Random Forest, and Extra Trees; exact-configuration model cache | Training and model-selection studio |
| 6 — Evaluation | Closed/open-set metrics, confusion matrices, ROC/AUC, and error endpoints | Evaluation plots for the selected model |

Auto Hybrid's dataset detection results are saved in
`face_detection_dataset\auto_hybrid_detection_cache.npz` and reused while the
source images, annotations, detector settings, and OpenCV version remain
unchanged. The cache is regenerated automatically when one of those inputs
changes.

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
training, known-test, and unknown splits with the configured component count (207 by default). Run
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
- `POST /api/v1/phase2/split-preview`
- `POST /api/v1/phase2/split/apply`
- `GET /api/v1/phase3/summary`
- `GET /api/v1/phase3/eigenfaces`
- `POST /api/v1/phase3/reconstruct`
- `GET /api/v1/phase3/k-analysis`
- `POST /api/v1/phase3/components`

The canonical Phase 2/3 artifacts use `none` equalization, `scale01` normalization,
an enabled elliptical mask, six unknown identities, 12 training images per known
identity, and 207 PCA components. Applying customized Phase 2 or Phase 3 settings
creates temporary artifacts for the running server session and does not overwrite
those canonical defaults.

Interactive API documentation is available at
`http://127.0.0.1:8000/docs`.

## Phase 4, Phase 5, and Phase 6 backend

The recognition backend uses the saved `face_detection_dataset\phase3_pca.npz`
model and projections. Phase 4 supports both projection-based prediction and
recognition from an uploaded image.

Phase 4 routes:

- `GET /api/v1/phase4/summary`
- `GET /api/v1/phase4/threshold-options`
- `POST /api/v1/phase4/predict`
- `POST /api/v1/phase4/recognize-image`
- `GET /api/v1/phase4/evaluation`

`POST /api/v1/phase4/predict` expects a JSON object with a `projection` array
containing one finite value per saved PCA component. An optional non-negative
`threshold` overrides the calibrated default.

`POST /api/v1/phase4/recognize-image` expects a multipart `file` upload of at
most 10 MB. The route always uses Auto Hybrid detection, applies preprocessing
settings saved with the PCA artifact, and recognizes the
face with the selected saved classifier, or PCA + Euclidean 1-NN when no
`model_id` is provided. An optional `threshold` overrides the calibrated
default. The response distinguishes an accepted identity, a rejected/unknown
face, and an image where no face was detected.

### Phase 5 model training and persistence

Phase 5 trains classifiers using the saved PCA projections. Supported models
are SVM, Logistic Regression, KNN, LDA, Random Forest, and Extra Trees. Model
parameters are validated per estimator. The `AI_models/` directory at the
repository root stores generated model artifacts and is ignored by Git.

Routes:

- `GET /api/v1/phase5/options`
- `GET /api/v1/phase5/models`
- `DELETE /api/v1/phase5/models/{model_id}`
- `POST /api/v1/phase5/train`

Example request:

```json
{
  "model_type": "svm",
  "parameters": { "kernel": "rbf", "C": 1.0, "gamma": "scale" }
}
```

The service reuses a saved artifact only when model type, normalized
parameters, training/calibration data fingerprint, pipeline version, and
scikit-learn version match. Otherwise it trains, calibrates an unknown-face
threshold using out-of-fold known samples plus the calibration unknown
identities, and atomically saves the result. Set `"force": true` to retrain an
exact match. The returned `model_id` identifies the selected artifact.
Saved models can be permanently removed from the Live Training tab or through
the delete route; deleting a model removes both its artifact and metadata.

### Phase 6 evaluation and Phase 4 recognition

Phase 6 routes:

- `GET /api/v1/phase6/summary`
- `GET /api/v1/phase6/roc`
- `GET /api/v1/phase6/confusion`
- `GET /api/v1/phase6/errors?limit=50`
- `POST /api/v1/phase6/evaluate`

Pass a `model_id` to `POST /api/v1/phase6/evaluate` to evaluate a selected
Phase 5 artifact. The Model Evaluation studio selects the newest saved model
by default and lets the user choose another saved model or the 1-NN baseline.
It reports closed-set identity metrics separately from
open-set rejection metrics, with confusion matrices, ROC/AUC, and error cases.
Known calibration scores are out-of-fold; unknown calibration identities and
final unknown evaluation identities are disjoint and selected reproducibly
with seed 42. The ROC score is the maximum predicted class probability, so
higher scores indicate a stronger known-face match. `force=true` refreshes the
in-memory evaluation result.

Pass the same `model_id` to `POST /api/v1/phase4/recognize-image` to use that
saved classifier after face detection and the saved PCA transform. If no model
ID is provided, the existing Euclidean 1-NN baseline remains available.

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

Train or load one model in Live Training, evaluate a saved model in Model
Evaluation, and choose a detector and recognition model in Recognition +
Detection. Keep both terminals running:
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
