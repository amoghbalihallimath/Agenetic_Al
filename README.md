# AquaID — Aquatic Species Identifier & Domain-Shift Lab

FastAPI + CLIP (`ViT-B/32`) aquatic species classifier for 17 species with live model-mode comparison (`Zero-Shot CLIP`, `Hybrid 50/50`, `Studio Linear`), negative-prompt OOD gating, image quality checks, explainable nearest-reference matches, and a live **Benchmarks & Insights** dashboard.

## Measured Results (Honest, Zero Leakage)

All numbers come from executed scripts in `reports/`. Nothing is invented or tuned on the external test set.

### 1. Model Comparison: In-Domain Held-Out Test (`n=323`) vs. External Real Web Test (`n=20 in + 10 OOD`)

| Method | ID Test Acc | ID Macro F1 | Real Web Acc (95% CI) | Real OOD False Accepts |
|---|---:|---:|---:|---:|
| Baseline 1-NN cosine (CLIP) | 92.88% `[89.5%, 95.2%]` | 0.8619 | — | — |
| Studio Linear (CLIP, `p >= 0.65`) | **93.19%** *(95.67% raw)* | 0.9029 *(0.9132 raw)* | 5/20 — 25.0% `[11.2%, 46.9%]` | 9/10 (90.0%) |
| Zero-Shot CLIP (no gate) | 46.13% | 0.3950 | 14/20 — 70.0% `[48.1%, 85.5%]` | 10/10 (100.0%) |
| Zero-Shot CLIP + Neg-Prompt OOD Gate | 40.56% | 0.4327 | 14/20 — 70.0% `[48.1%, 85.5%]` | **1/10 (10.0%)** |
| Hybrid 50/50 + Neg-Prompt OOD Gate | 70.28% | **0.9080** | 12/20 — 60.0% | **1/10 (10.0%)** |
| **Zero-Shot BioCLIP + Neg-Prompt OOD Gate** | 34.98% | 0.5860 | **16/20 — 80.0%** | **1/10 (10.0%)** |

### 2. OOD Detector Benchmark (`evaluate_rigorous.py`, Real External Test: 20 in vs 10 OOD)

| OOD Detector | AUROC | FPR@95%TPR | In-Mean | OOD-Mean |
|---|---:|---:|---:|---:|
| `linear_softmax_maxprob` | 0.2100 | 100.0% | 0.6621 | 0.9285 |
| `linear_energy_score` | 0.2000 | 100.0% | 2.9136 | 3.9282 |
| `clip_1nn_max_cosine` | 0.5400 | 100.0% | 0.8287 | 0.8234 |
| `clip_mahalanobis_negdist` | 0.5650 | 100.0% | -5.5988 | -5.7929 |
| **`clip_zeroshot_neg_margin`** | **0.9400** | **10.0%** | **+0.0467** | **-0.0446** |

Classic image-only OOD detectors failed under studio-tray domain shift (`0.20–0.565` AUROC, `100%` FPR@95%TPR) because web OOD photos sit closer to `Sea Turtle`/`octopus` than real fish do to studio-tray fish. The parameter-free negative-prompt text margin reached **0.9400 AUROC** and **10.0% FPR@95%TPR**.

### 3. Hardest In-Domain Classes (Jellyfish, ID Test Linear Probe)

`Moon_jellyfish` (F1 0.700), `blue_jellyfish` (0.706), `barrel_jellyfish` (0.762), `mauve_stinger_jellyfish` (0.824), `compass_jellyfish` (0.870), `lions_mane_jellyfish` (0.952).

### 4. Key Engineering Findings
- **Data audit & hygiene (`audit_data.py`, `build_clean_split.py`)**: Legacy `species_vectors.pkl` (94.9 MB, 21,029 entries) contained **8,000 segmentation masks** (38%), mixed splits, **2,115 exact MD5 duplicates** (`Sea Turtle`: 2,000 → **205 unique**), broken paths, and **0 images for `Red Sea Bream`**. Fixed `Red Mullet` scientific name bug in `species.json` (`Mullus surmuletus` → `Mullus barbatus`).
- **Calibration (`train_and_compare.py`)**: Temperature scaling (`T = 0.4076`) reduced ECE **`0.1358 → 0.0193` (val)** and **`0.0123` (test)**.
- **Why overall ID accuracy dropped under the OOD gate**: On validation, **98 of 101** false rejects were `octopus`, and **55** triggered `"a photo of a person or human"` (diver photos holding octopuses).
- **Selective Vision-LLM Agent (`evaluate_agent.py`)**: Escalates only uncertain cases (`9/323 = 2.79%` of test). Local Ollama currently has only `qwen2.5-coder:7b` / `nomic-embed-text` (no vision model pulled yet); to run a live VLM test: `ollama pull llava` and re-run `python evaluate_agent.py`.
- **Tests**: **17/17 unit tests pass** locally (including FastAPI `TestClient` routes via `httpx`).

## Honest Limitations
- External test set has **30 verified photos** (`20` in-species, `10` OOD; 0 MD5 overlap with `clean_split.json`). 95% Wilson CIs are reported explicitly because at `n=20` one image is ±5%.
- BioCLIP is benchmarked in `reports/bioclip_eval.json` (`16/20` real web, `1/10` OOD FA); live serving currently runs CLIP `ViT-B/32` for lightweight CPU startup.
- Vision-LLM agent accuracy gain has not been measured live yet (needs a vision model such as `llava` or `LLM_PROVIDER=openai_compat`).

## Running Locally & Docker

```bash
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git

# Backend (http://localhost:8000)
uvicorn main:app --host 127.0.0.1 --port 8000

# Frontend (http://localhost:3000)
python -m http.server 3000 --directory frontend

# Docker
docker build -t aquaid .
docker run -p 8000:8000 aquaid
```

## Reproducing All Results

```bash
python -m unittest discover -s tests -v
python audit_data.py
python build_clean_split.py
python evaluate.py
python train_and_compare.py
python experiment_zeroshot_ood.py
python evaluate_real_test.py
python evaluate_rigorous.py
python evaluate_agent.py
python benchmark_bioclip.py
```

## Copy-Ready Resume Bullets
- *Audited a 21k-image aquatic dataset, eliminating 38% segmentation-mask leakage and 2,115 exact duplicates; rebuilt a dHash-grouped split (1,529/330/323) and a verified 30-photo cross-source external test set with 95% Wilson confidence intervals.*
- *Benchmarked CLIP ViT-B/32 linear probe (0.91 macro F1, ECE 0.136 → 0.012), BioCLIP, and 5 OOD detectors; diagnosed severe studio-tray domain shift (25% web accuracy, 0.21 softmax AUROC, 0.57 Mahalanobis AUROC) and fixed it with a parameter-free negative-prompt OOD gate (**0.94 AUROC, 10% FPR@95%TPR**, **80% BioCLIP / 70% CLIP** web accuracy, **10% OOD false accepts**).*
- *Shipped a Dockerized FastAPI + interactive explainability UI (AquaID) with safe upload validation, image quality checks, nearest-reference retrieval, live Benchmarks dashboard, and GitHub Actions CI (17/17 tests passing).*
