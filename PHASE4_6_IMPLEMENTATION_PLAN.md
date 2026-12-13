# Phase 4–6 Implementation Plan

## 1. Goal

Implement:

- **Phase 4 - Method A (Euclidean nearest-neighbor recognition)**.
- **Phase 5 - Method B (selectable classifier training)**.
- **Phase 6 - Evaluation and ROC for the selected method**.

The result supports Euclidean recognition and one selected saved classifier at a time. Classifiers include SVM, Logistic Regression, KNN, LDA, Random Forest, and Extra Trees, with unknown rejection and measurable evaluation through accuracy, confusion matrices, ROC curves, AUC, and error cases.

Classifier artifacts are stored under the repository-root `AI_models/` directory, which is ignored by Git. Exact configurations are reused only when their normalized parameters, training/calibration data, pipeline version, and scikit-learn version match. The selected model is evaluated in Phase 6 and can then be used by Phase 4 recognition. Model comparison is not part of this workflow.

## 2. Current Architecture

### Phase 1 - Detection

- FastAPI routes are registered in `backend/app/main.py`.
- Phase 1 routes are in `backend/app/api/phase1.py`.
- Dataset loading and label parsing are in `backend/app/core/dataset.py`.
- Haar, YCrCb skin segmentation, and benchmark logic are in `backend/app/core/detector.py`.
- API responses are described in `backend/app/schemas.py`.
- The React workspace uses `frontend/src/App.tsx`, `frontend/src/api/phase1Client.ts`, and pages/components under `frontend/src/pages` and `frontend/src/components`.
- Phase 4 provides the Euclidean baseline; Phase 5 classifiers use the same saved PCA projections.

### Dataset and downstream artifacts

The repository already contains these downstream artifacts:

- `face_detection_dataset/phase2_dataset.npz`
  - `X_train`: 400 vectors
  - `X_test`: 200 known identities
  - `X_unk`: 150 unknown identities
  - Image size: 96 x 64
- `face_detection_dataset/phase3_pca.npz`
  - `P_train`: 400 x 40 projections
  - `P_test`: 200 x 40 projections
  - `P_unk`: 150 x 40 projections
  - `y_train`, `y_test`, `y_unk`
  - `K = 40`

These files are the intended handoff between preprocessing, PCA, recognition, and evaluation. For the first implementation, load them directly; do not recalculate PCA from raw pixels at API request time.

The Phase 3 artifact has been regenerated from `phase2_dataset.npz` because its previous saved mean/components did not project the available Phase 2 vectors to the saved Phase 3 training projections. Rebuild it from the repository root with:

```powershell
Push-Location backend
python -m app.core.pca_artifact
Pop-Location
```

The command fits PCA on `X_train` only, projects all three Phase 2 splits, and stores the source SHA-256 plus preprocessing/split metadata. The API continues to load the saved projections; it does not fit PCA per request.

### PCA preprocessing contract

The PCA artifact expects 6144-dimensional, preprocessed grayscale vectors. The live-image route preserves the Phase 2 and Phase 3 pipeline:

1. Use the detected face box.
2. Crop with the configured margin.
3. Resize to 96 rows x 64 columns.
4. Convert to grayscale.
5. Apply the saved preprocessing/equalization settings.
6. Project with `mean` and `components` from `phase3_pca.npz`.
7. Pass the resulting 40-coefficient vector to the classifier.

The preprocessing settings are loaded from the PCA artifact metadata rather than duplicated as API defaults. The route returns a distinct `no_face` result when calibrated Haar detection does not find a face.

## 3. Implementation Design

### Core modules

Add:

- `backend/app/core/euclidean.py`
- `backend/app/core/model_registry.py`
- `backend/app/core/evaluation.py`
- `backend/app/core/recognition_data.py` if loading/saving artifacts becomes shared by multiple routes

Avoid placing model calculations directly inside route functions.

### Euclidean model contract

Use classic 1-nearest-neighbor Euclidean classification against the training projections:

```text
distance(query, reference) = sqrt(sum((query - reference)^2))
nearest_reference = argmin(distance(query, each training projection))
predicted_label = label of nearest_reference
```

Use all 400 training projections as references. Do not substitute class centroids: that would be a different classifier from 1-NN.

Unknown rejection rule:

```text
if minimum_distance <= threshold:
    return known identity
else:
    return UNKNOWN
```

Thresholds must be sweepable and must not be hard-coded in route response construction.

### Recommended result types

Each prediction should contain:

- `predicted_label`: integer identity or `-1` for unknown
- `true_label`: integer identity or `-1` for unknown
- `minimum_distance`
- `known`: boolean
- `threshold`: the threshold used

### Euclidean evaluation contract

```text
predicted identity (or UNKNOWN)
minimum Euclidean distance
known/unknown score for ROC
actual identity / known-unknown status
```

The Phase 6 evaluator consumes Euclidean or selected-classifier predictions and reports:

- known-versus-known closed-set accuracy
- known-versus-known confusion matrix
- known-versus-unknown rejection
- ROC for the known/unknown problem

## 4. Phase 4 Tasks

### 4.1 Load Phase 3 data

- Load `P_train`, `P_test`, `P_unk`, and their label arrays.
- Cache the loaded artifact.
- Validate array dimensions and that `P_train.shape[1] == P_test.shape[1] == P_unk.shape[1]`.
- Validate that every test label is present in `P_train`.
- Validate that every unknown label is absent from training labels.
- Return clear errors if the NPZ file is missing or malformed.

### 4.2 Implement Euclidean 1-NN

Create pure functions that:

- calculate pairwise distances efficiently with broadcasting
- return both nearest index and minimum distance
- support a single query and a batch of queries
- return the training label for the nearest sample

Do not use brute-force Python loops where NumPy matrix operations are sufficient.

### 4.3 Choose and freeze an unknown-rejection threshold

Do not tune the threshold on the same samples used to report final test metrics. The current artifacts provide training, known-test, and unknown-test sets, but no separate threshold-validation split. Establish a reproducible calibration protocol before evaluating:

1. Derive known calibration distances from training data using leave-one-out matching, excluding each sample from its own reference set.
2. Split the sorted unknown identity labels with `numpy.random.default_rng(42)`; use half for threshold calibration and keep the remaining identities untouched for final open-set evaluation.
3. Sweep candidate thresholds on calibration scores and optimize a documented metric, initially Youden's J statistic.
4. Freeze the selected threshold before calculating final test metrics.
5. Include the calibration protocol and selected threshold in the evaluation payload.

The current saved artifact has 10 unknown identities with 15 samples each. The seeded split reserves five identities (75 samples) for calibration and five (75 samples) for final open-set evaluation.

For no-data or degenerate cases, return an explicit error rather than silently choosing zero or infinity.

After rebuilding the PCA artifact from the available Phase 2 vectors, the measured baseline is 79.0% closed-set accuracy on the 200 known test faces. The seeded threshold is 27.0471; calibration achieves Youden's J of 0.3533 (42.0% known acceptance and 6.7% unknown false acceptance). On held-out test data, 49.5% of known test faces are accepted and 89.3% of the 75 unknown faces are rejected; open-set AUC is 0.6895. These measurements supersede the results from the mismatched artifact. They are baselines, not guarantees; Phase 6 should expose the full trade-off and error analysis.

### 4.4 Expose API routes

Add routes under `/api/v1/phase4`:

- `GET /summary`
- `GET /threshold-options`
- `POST /predict`
- `POST /recognize-image`
- `GET /evaluation`

The `predict` route accepts a 40-element projection in JSON for deterministic testing. The `recognize-image` route accepts an image upload, uses calibrated Haar detection, applies the saved Phase 2 preprocessing, and projects with the Phase 3 PCA model. Without a model ID it runs Euclidean 1-NN; with a saved Phase 5 model ID it runs that classifier. Images larger than 10 MB are rejected, invalid image data returns a client error, and a missing face is reported explicitly without attempting classification.

### 4.5 Add focused backend tests

Use existing pytest patterns:

- verify phase 3 data loads correctly
- verify exact training-sample matches produce zero distance
- verify nearest labels are correct
- verify unknown identities are rejected when the threshold is exceeded
- verify malformed or wrong-sized projections return validation errors
- verify image uploads follow the saved preprocessing/PCA transform and can recognize a training face
- verify no-face, invalid-image, and oversized-upload outcomes
- verify known test accuracy and unknown rejection are measurable

## 5. Phase 5 Tasks

### 5.1 Train and persist one selected classifier

- Support SVM, Logistic Regression, KNN, LDA, Random Forest, and Extra Trees using the 40-dimensional PCA projections.
- Expose validated model-specific parameters through the API and UI.
- Build a stable model ID from model type, normalized parameters, training/calibration data fingerprint, pipeline version, and scikit-learn version.
- Reuse an exact saved artifact from `AI_models/`; otherwise train, calibrate, and atomically save it. Support explicit forced retraining.
- Return the model ID, effective parameters, calibrated threshold, calibration metrics, and whether the artifact was reused.

### 5.2 Calibrate unknown rejection

- Use stratified out-of-fold predictions for known training samples and the reserved unknown calibration identities.
- Use maximum class probability as the classifier known-face score, with higher scores indicating stronger known matches.
- Optimize Youden's J and reserve the other unknown identities for final evaluation.
- Use the same persisted classifier and calibrated threshold for Phase 6 evaluation and Phase 4 image/projection recognition.

## 6. Phase 6 Tasks

### 5.1 Implement metrics

Add pure NumPy or existing-library metric functions for:

- accuracy
- precision
- recall
- F1
- specificity
- false-accept rate
- false-reject rate
- confusion matrix
- ROC points
- area under the ROC curve
- threshold summary

Phase 6 should report two views:

1. Closed-set recognition among known identities.
2. Open-set known-versus-unknown classification.

### 5.2 Generate ROC data

The known-face score must be derived consistently:

- Euclidean: lower distance means more likely known, so use `-minimum_distance`.
- Classifiers: use the maximum class probability.

Label positives as known and negatives as unknown. Sweep all unique scores and calculate TPR/FPR. Add the AUC value to the response.

### 5.3 Generate confusion matrices

Use a known-class confusion matrix for closed-set classification, with class labels taken from the artifact rather than assuming a fixed number of identities.

Use a binary known/unknown confusion matrix for open-set rejection:

```text
Rows: actual known / actual unknown
Columns: predicted known / predicted unknown
```

Include unknown samples in their own gallery; do not reuse a known label.

### 5.4 Cache evaluation results

Cache:

- selected-method evaluation payload
- selected threshold
- generated model metadata
- generation timestamp

Follow the existing benchmark cache behavior, but add explicit invalidation or `force=true` support.

### 5.5 Expose API routes

Add routes under `/api/v1/phase6`:

- `GET /summary`
- `GET /roc`
- `GET /confusion`
- `GET /errors`
- `POST /evaluate`

All routes should return JSON data, not image files only.

### 5.6 Add evaluation tests

- test perfect predictions produce accuracy 1.0
- test perfect ROC produces AUC 1.0
- test reversed scores produce low AUC
- test unknown and known confusion matrix totals match sample counts
- test sorted ROC coordinates begin/end correctly

## 7. Frontend Implementation

**Frontend work starts only after all backend acceptance criteria pass.** At that point:

- Expose the Phase 4 threshold, nearest identity, score/distance, and accept/reject result.
- Add Phase 5 model selection, parameters, training/cache status, and saved-model selection.
- Show the selected model's metrics, confusion matrices, ROC/AUC, and error cases in Phase 6.
- Preserve the selected model ID between Phase 5 training, Phase 6 evaluation, and Phase 4 recognition.
- Add frontend types and API client methods for the finalized backend schemas.
- Do not add side-by-side model comparison; only evaluate the explicitly selected model.

## 8. Suggested File Layout

```text
backend/app/core/
  recognition_data.py
  euclidean.py
  model_registry.py
  evaluation.py

backend/app/api/
  phase4.py
  phase5.py
  phase6.py

backend/tests/
  test_euclidean.py
  test_evaluation.py

frontend/src/pages/                 # Phase pages, after backend is complete
frontend/src/components/            # Charts and result views, after backend is complete
frontend/src/types/                 # Recognition API types, after backend is complete
```

## 9. Delivery Order

### Backend completion gate

1. Add and test the Phase 3 artifact loader.
2. Implement Euclidean batch prediction and 1-NN matching.
3. Define a leakage-safe threshold calibration protocol and select/freeze the default threshold.
4. Add Phase 4 API routes and response models.
5. Add Phase 5 model training, calibration, persistence, and exact-configuration reuse.
6. Implement and unit-test the metrics, confusion matrices, and ROC/AUC calculations.
7. Add Phase 6 routes and end-to-end tests for Euclidean and selected classifiers.
8. Run the complete backend test suite and smoke-test all new endpoints.
9. Document model persistence, data splits, calibration, and measured results.

### Frontend phase (only after backend completion gate passes)

10. Add frontend types and API client methods for the stable backend contracts.
11. Implement the Phase 5 training studio and Phase 6 evaluation plots.
12. Connect Phase 4 recognition to the selected saved model.
13. Run frontend typecheck/build and verify the UI against the running backend.

## 10. Acceptance Criteria

- Euclidean prediction uses PCA projections, not raw 6144-pixel vectors.
- Uploaded faces use the saved Phase 2 preprocessing and Phase 3 PCA transform before Euclidean 1-NN.
- Known test samples can be classified across the 40 known identities in the saved PCA artifact.
- Unknown test samples can be rejected at a configurable threshold.
- Closed-set and open-set metrics are separate and clearly labeled.
- ROC uses a consistent known/unknown score.
- AUC is calculated from the same predictions shown in the UI.
- Confusion matrices include exact sample totals.
- Threshold calibration samples are separate from final evaluation samples.
- All backend endpoints and metrics are covered by passing tests before frontend work begins.
- Frontend and API results agree on threshold, labels, and scores after the UI phase is started.
- Model artifacts are stored in `AI_models/`, reused only for exact matching configurations/data, and not committed.
- Phase 5, Phase 6, and Phase 4 use the same explicitly selected model ID; no multi-model comparison is performed.

## 11. Environment Notes

Before implementation verification:

- Create a frontend dependency install with `npm install`.
- Resolve the Python OpenCV environment to a version below 5.0, because `opencv-python-headless<5` is declared and the current cv2 5.0 installation is missing the expected legacy API surface used by this project.
- Keep Phase 1 tests working while adding Phase 4/6 tests.
