# Hybrid Detection of AI-Generated Videos

A multi-modal deepfake and AI-generated video detection framework combining spatial deep representations, temporal sequence dynamics, handcrafted forensic cues, Ledoit-Wolf Mahalanobis distribution matching, and an RBF-SVM fusion classifier, exposed through a FastAPI + React web application.

> **Project Milestone Scope:** The full software engineering architecture, dataset adapters, identity-aware splitting pipeline, preprocessing utilities, model definitions, centralized checkpoint loader, inference engine, evaluation/ablation/robustness scripts, FastAPI API, React UI, and software test suite are implemented. All model checkpoints referenced on disk (`saved_models/`, `models/fusion_classifier/`) remain untouched research artifacts; no new model training or benchmark execution is triggered automatically.

---

## 1. Architecture Overview

The pipeline extracts three complementary feature modalities per video clip, measures statistical divergence from genuine media in the fused feature space, and scores the resulting **576-D** vector with a balanced RBF-SVM:

1. **Semantic Branch (`256-D`)** — `EfficientNet-B0` (`src/features/semantic_extractor.py`) over a single `224×224` MTCNN face crop, projecting `1280-D` pooled features to a `256-D` semantic representation plus `2-class` (`[real, fake]`) logits.
2. **Temporal Branch (`256-D`)** — `ResNet-18 + LSTM` (`src/features/temporal_extractor.py`) over a temporally ordered sequence of `16` RGB face crops (`[B, 16, 3, 224, 224]`). By default (`config/config.yaml` and `saved_models/temporal_checkpoint.pth`), this uses a **1-layer unidirectional LSTM** (`hidden_size=256`, `lstm_num_layers=1`, `bidirectional=False`). Configurable multi-layer and bidirectional topologies automatically project concatenated hidden states back to `256-D`.
   - *Optical Flow Clarification:* Dense Farneback optical flow (`src/preprocessing/optical_flow.py`) is implemented as a modular auxiliary preprocessing utility (`data/processed/optical_flow/`), while the primary `TemporalClassifier` operates directly on ordered RGB face-crop sequences.
3. **Handcrafted Forensic Branch (`63-D`)** — `src/features/forensic_extractor.py` extracts deterministic signal-processing and physiological features:
   - **24-D** SRM high-pass noise residual statistics (6 kernels × 4 summary moments)
   - **21-D** LBP histogram (16 bins) + Shannon entropy + edge/color summary statistics
   - **12-D** 5-point facial landmark motion jitter & velocity statistics across sampled frames
   - **4-D** Green-channel rPPG pulse spectral features (SNR, peak power ratio, band power, variance)
   - **2-D** Explicit availability validity flags (`landmark_valid`, `rppg_valid`) so unavailable cues are explicitly flagged (`0.0`) rather than fabricated (`21 + 2 = 23-D` texture/validity subtotal; `24 + 21 + 12 + 4 + 2 = 63-D` total).
4. **Feature Fusion & Distribution Matching (`575-D -> 576-D`)** — `src/features/fusion.py`:
   - Base concatenated representation: `256 (Semantic) + 256 (Temporal) + 63 (Forensic) = 575-D`
   - Ledoit-Wolf shrinkage covariance `DistributionMatcher` (fit exclusively on genuine `train` embeddings) appends `1-D` Mahalanobis distance -> **`576-D` final feature vector**
   - `BaseDistributionMatcher` and `MaximumMeanDiscrepancyExtension` provide a clean extension interface for future MMD research without renaming or breaking Ledoit-Wolf Mahalanobis artifacts.
5. **Classification & Calibration** — `StandardScaler` + grid-searched `SVC(kernel="rbf", class_weight="balanced", probability=True)` loaded via `src/modeling/checkpoint_loader.py`, with configurable uncertainty margin (`inference.uncertain_margin`, outputting `REAL`, `FAKE`, or `UNCERTAIN`).

---

## 2. Repository Structure

```text
hybrid-deepfake-detector/
├── config/config.yaml                # Master configuration (datasets, storage, model dims, inference)
├── src/
│   ├── config.py                     # Centralized YAML loader & path resolver
│   ├── data/                         # Dataset abstractions, metadata extraction, validation
│   │   ├── adapters/                 # celebdf, dfd, dfdc, faceforensics, fakeavceleb, genvidbench, custom
│   │   ├── base_dataset.py
│   │   ├── metadata.py
│   │   ├── registry.py
│   │   └── validate.py
│   ├── preprocessing/                # Sampling, alignment, flow, splits, storage/cache validation
│   │   ├── frame_sampler.py
│   │   ├── face_detection.py
│   │   ├── optical_flow.py           # Farneback dense flow extractor + optional cache
│   │   ├── storage.py                # Path contracts & corrupt/stale cache validation
│   │   ├── create_splits.py          # Identity-aware union-find GroupKFold + split_manifest.json
│   │   ├── create_cross_dataset_splits.py
│   │   ├── precompute_faces.py
│   │   ├── precompute_temporal.py
│   │   └── precompute_forensic.py
│   ├── features/                     # Branch models & 575/576-D fusion contract
│   │   ├── semantic_extractor.py
│   │   ├── temporal_extractor.py
│   │   ├── forensic_extractor.py
│   │   └── fusion.py
│   ├── modeling/                     # Training, centralized loading, evaluation, ablation, robustness
│   │   ├── checkpoint_loader.py
│   │   ├── evaluation_utils.py
│   │   ├── evaluate_robustness.py
│   │   ├── extract_embeddings.py
│   │   ├── train_semantic.py / test_semantic.py
│   │   ├── train_temporal.py / test_temporal.py
│   │   ├── train_fusion.py   / test_fusion.py
│   │   └── run_ablation.py
│   └── api/                          # FastAPI backend + single-video inference orchestrator
│       ├── app.py
│       └── inference.py
├── frontend/                         # React + Vite SPA + prebuilt frontend/dist/
├── tests/                            # Software-only verification suite (no model training)
├── run_pipeline.py                   # Offline pipeline CLI runner
├── start_web.py                      # Local FastAPI convenience launcher
├── Dockerfile                        # Multi-stage CPU-compatible deployment container
├── render.yaml                       # Render blueprint specification
└── requirements.txt / requirements-dev.txt
```

---

## 3. Dataset Governance & Supported Adapters

All dataset discovery flows through `src/data/registry.py` and `src/data/metadata.py` into `data/metadata/metadata.csv`:

| Adapter | Status | Identity Strategy | Notes |
| --- | --- | --- | --- |
| `celebdf` | Supported & enabled | Regex `id<N>` tokens (`id0,id1`) | Celeb-DF v2 via Kaggle |
| `dfd` | Supported & enabled | Regex `dfd_<N>` namespaced tokens | Google/Jigsaw Deep Fake Detection (distinct from DFDC) |
| `dfdc` | Implemented (disabled) | `original` source clip reference | Gated Kaggle competition (`deepfake-detection-challenge`); never conflated with `dfd` |
| `faceforensics` | Adapter implemented | Pairwise `{src}_{tgt}` tokens + compression tag (`raw`/`c23`/`c40`) | Requires manual TU Munich access approval |
| `fakeavceleb` | Adapter implemented | Path segment `id<N>` | Requires manual DASH Lab approval; visual-only labels |
| `genvidbench` | Adapter implemented | `None` (singleton) | Requires explicit HuggingFace `hf_repo_id` in `config.yaml` |
| `custom` | Supported (disabled) | Optional `<identity>__<name>.mp4` prefix | Reads local `data/raw/custom/{real,fake}/*.mp4` |

Validation (`python -m src.data.validate`) checks missing files, invalid/traversal paths, label validity (`{0,1}`), frame counts, corrupted videos, missing metadata, duplicate rows, and dataset statistics into `data/metadata/validation_report.json`.

Identity-aware splitting (`src/preprocessing/create_splits.py` and `create_cross_dataset_splits.py`) groups shared source/target identities via union-find + `StratifiedGroupKFold`, isolates rows missing identity metadata into per-video singleton groups, verifies zero group/token overlap, and emits `split_manifest.json`.

---

## 4. API Endpoints (`src/api/app.py`)

- `GET /health` — Lightweight liveness check (`{"status": "ok", "version": ..., "device": ...}`).
- `GET /status` — Dynamically inspects checkpoint existence (`saved_models/semantic_checkpoint.pth`, `saved_models/temporal_checkpoint.pth`, `models/fusion_classifier/fusion_model.pkl`). Returns `ready: false` and `error_code: "MODEL_ARTIFACT_MISSING"` when any required file is absent.
- `GET /metrics` — Reads saved evaluation (`saved_models/test_fusion_evaluation_report.json`) and ablation (`saved_models/ablation_report.json`) artifacts when available; returns `ready: false` (`error_code: "METRICS_NOT_AVAILABLE"`) if absent rather than fabricating metrics.
- `POST /predict` — Validates extension (`.mp4`, `.avi`, `.mov`, `.mkv`) and size (<= 200 MB), verifies readiness (`503 MODEL_ARTIFACT_MISSING` if missing), runs full inference, and returns `classification` (`REAL`/`FAKE`/`UNCERTAIN`), probabilities, `confidence`, `branch_scores`, `forensic_signals`, `processing_time_ms`, `warnings`, `errors`, and `video_id`.

---

## 5. Setup & Usage

### Python Environment
```bash
pip install -r requirements-dev.txt
```

### Run Software Tests (No Training Required)
```bash
pytest -v tests
```

### Start Web Application Locally
```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

### Rebuild Frontend UI (after edits in `frontend/src/`)
```bash
cd frontend
npm install
npm run build
```

### Docker Build & Run
```bash
docker build -t hybrid-deepfake-detector .
docker run -p 8000:8000 hybrid-deepfake-detector
```

---

## 6. Offline Training & Evaluation Commands (Not Executed Automatically)

```bash
python run_pipeline.py --stage check
python run_pipeline.py --stage metadata
python run_pipeline.py --stage preprocess
python run_pipeline.py --stage train
python run_pipeline.py --stage fusion
python run_pipeline.py --stage ablation
python run_pipeline.py --stage cross-dataset --train-dataset dfd --test-dataset celebdf
```

To inspect compression robustness on saved artifacts:
```bash
python -m src.modeling.evaluate_robustness --embeddings-npz data/processed/fusion/test.npz
```

---

## 7. Implementation Status & Artifact Notes

- **Implemented & Verified Software:** Configuration loader (`src/config.py`), dataset adapters & validator, identity-aware splits with manifest & overlap verification, preprocessing & Farneback optical flow + cache validation (`src/preprocessing/storage.py`), EfficientNet-B0 / ResNet-18+LSTM / 63-D forensic / 576-D Mahalanobis+SVM modules, centralized checkpoint loader, evaluation + 10-config ablation + robustness scripts, FastAPI API without hardcoded/simulated fallbacks, React UI with video preview and branch diagnostics, Dockerfile, and pytest suite.
- **Previously Saved Local Artifacts (`saved_models/`, `models/fusion_classifier/`):** Present locally (`semantic_checkpoint.pth`, `temporal_checkpoint.pth`, `fusion_model.pkl`, `test_fusion_evaluation_report.json`, `ablation_report.json`, `train_fusion_report.json`) and verified compatible with the centralized loader.
- **Extensible Research Workflows:** Additional dataset adapters (`faceforensics`, `fakeavceleb`, `genvidbench`), the 10-configuration ablation runner, cross-dataset evaluation, and compression-robustness scripts are wired and ready for any future experiments on expanded benchmarks.
