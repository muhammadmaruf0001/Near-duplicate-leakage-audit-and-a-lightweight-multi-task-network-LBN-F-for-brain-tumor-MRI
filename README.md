# Near-Duplicate Leakage in Brain Tumor MRI Benchmarks — LBN-F

**Near-Duplicate Leakage Inflates Brain Tumor MRI Benchmarks: An Audited Evaluation of a Lightweight Multi-Task Network for Segmentation and Classification**

Md Mahmudul Islam Maruf, Md Junaid, Hajera Sultana, Md Naimul Islam Rafi, Akash Hasnat (corresponding author)

[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-yellow.svg)](LICENSE)
[![Paper: CMPB (submitted)](https://img.shields.io/badge/Paper-CMPB%20(submitted)-blue.svg)](#citation)

---

## What this is

Public brain-tumor MRI slice collections are usually built by merging earlier, overlapping collections. When slices from the same scan end up on both sides of a train/test split — sometimes only as a flipped or rotated copy — reported accuracy can measure memorization rather than generalization.

This repository holds the full experimental pipeline behind the paper above:

1. **A quantified near-duplicate leakage audit** of the BRISC 2025 dataset, including a flip/rotation-invariant re-check that cosine-similarity pruning alone misses.
2. **LBN-F**, a 2.15M-parameter multi-task network that segments the tumor and classifies its type (no tumor / glioma / meningioma / pituitary) from a single contrast-enhanced T1 slice, trained and compared against five tuned baselines (U-Net, Attention U-Net, TransUNet-style, MobileNet-style U-Net) and matched YOLO11 models under one shared training budget and a pre-registered "claim gate" (paired significance + agreement across three seeds).
3. **A duplicate-audited cross-dataset evaluation** on a second, independent collection, BDNeuro-MRI, after applying the same duplicate check to it.
4. **A trust analysis**: robustness to 18 synthetic degradations + 4 artifacts never seen in training, MC-dropout uncertainty, calibration/selective prediction, and six explanation methods scored for localization, faithfulness and sanity — not just shown.

> **Headline numbers** (see [`results/`](results/) and the paper for full statistics):
> - 70.8% of the official BRISC test slices have a direct or mirrored near-duplicate in training; this inflates the same model's Dice by **+4.1 points** on exposed slices.
> - LBN-F: **Dice 0.803**, **accuracy 95.1%**, ahead of every baseline in every seed under the shared budget, with **5.1× fewer** operations than a standard U-Net.
> - On the clean (duplicate-pruned) remainder of BDNeuro-MRI, LBN-F reaches **91.6% zero-shot** accuracy vs. 84.2% for the best baseline.
> - The advantage comes from **joint segmentation training** (+3.9 accuracy points over a classification-only twin), not from the three architectural modules tested, which gave no reliable gain under the claim gate — reported here as a negative result.

## Repository layout

```
.
├── notebooks/     Nine Google Colab notebooks, Part 1-9, run in order (see below)
├── figures/       Final, publication-ready figures (vector PDF + raster PNG)
├── results/       Curated summary tables: leakage audit, claim-gate outcomes,
│                  model comparison, robustness/calibration/XAI summaries,
│                  efficiency, and the full contribution scorecard
├── LICENSE        MIT license for the code in this repository
└── CITATION.cff   Citation metadata
```

### Notebooks (`notebooks/`)

The pipeline is split into nine notebooks that reproduce one single underlying
notebook (v10.4) section by section — splitting keeps each part inside a free
Colab session's time limit. Run them **in order**; each resumes from the
checkpoints and manifests the previous part wrote to Google Drive.

| # | Notebook | What it does |
|---|---|---|
| 1 | `part1_setup_data_audit_split_models.ipynb` | Environment setup, dataset extraction, image/mask validation, the leakage-controlled train/test split, the contamination audit, and model/loss definitions. |
| 2 | `part2_training_all_variants_and_baselines.ipynb` | Trains LBN-F, its ablations, every tuned baseline, and the official-split (leaked) comparison model, across all three seeds. |
| 3 | `part3_test_evaluation_classification_statistics.ipynb` | Evaluates every trained model once on the held-out test split, computes seed-aware statistics and the claim gate, the similarity-exposure analysis, and the leak table. |
| 4 | `part4_robustness_uncertainty_calibration_xai_efficiency.ipynb` | Robustness to 6 degradation types × 3 severities, MC-dropout uncertainty, calibration/selective prediction, publication figures, Grad-CAM++ sanity checks, and the parameter/MAC/latency table. |
| 5 | `part5_yolo_segmentation_baselines_comparison.ipynb` | Trains and evaluates single-class YOLO11n-seg baselines (matched, degradation-aware, COCO-pretrained reference) and compares them with LBN-F. |
| 6 | `part6_tumor_type_yolo_baselines_optional_external_seg.ipynb` | Trains 4-class YOLO11n-seg and YOLO11n-cls baselines; optional external segmentation cross-check. |
| 7 | `part7_external_validation_bdneuro_mri_remedies_advanced_xai.ipynb` | Zero-shot tumor-type classification on the duplicate-audited external dataset (all / clean / strict subsets), test-time remedies (AdaBN, class gate, augmentation), and advanced explainability (6 methods, in-domain and external, ours vs. every baseline). |
| 8 | `part8_transfer_yolo_external_set_export_scorecard.ipynb` | Supervised transfer to the external dataset, YOLO zero-shot comparison, export of all results, the contribution scorecard, and the claims audit. |
| 9 | `part9_reviewer_fixes_robustness_selection_budget_audit.ipynb` | Addresses reviewer-grade objections: robustness to artifacts never used in training, validation-based model selection with an honest ablation table, GPU/CPU efficiency, a fair-budget re-check of the baselines, prevalence-corrected metrics, and the leakage finding packaged as paper tables/figures. |

**To run:** open a notebook in Google Colab, set *Runtime → Change runtime type → T4 GPU*, mount Google Drive when prompted, then *Runtime → Run all*. Long parts (2, 7, 8) are designed to stop cleanly before any step that would not finish in one session — just re-run the same part to resume; completed runs are skipped automatically via a config-signature check (`done.json`).

## Figures

Final figures exactly as used in the manuscript (model names only — no internal
experiment codes). Each is also available as a vector PDF in [`figures/`](figures/)
for print-quality reuse.

### Study overview

<img src="figures/fig0_concept.png" width="850" alt="Study overview: leakage, audit, claim-gated comparison, cross-dataset test">

*Fig. 1 — The story of this study: public collections are merged from earlier ones, so near-identical slices can end up on both sides of a split; leakage is audited and removed, competitors share the same budget, and the model is tested on a de-duplicated second collection.*

### Workflow and architecture

<p>
<img src="figures/fig1_workflow.png" width="420" alt="End-to-end data and evaluation workflow">
<img src="figures/fig2_architecture.png" width="420" alt="LBN-F network architecture">
</p>

*Fig. 2 — End-to-end workflow (left) and the LBN-F architecture (right): a shared encoder with a segmentation decoder and a classification head that derives tumor presence from the predicted mask.*

### The leakage audit

<img src="figures/fig3_leakage.png" width="850" alt="Near-duplicate leakage audit: exposure, Dice inflation, no-learning floor">

*Fig. 3 — Near-duplicate exposure in the official BRISC split, the Dice/accuracy inflation this causes on exposed test slices, and a no-learning copy-nearest-neighbor floor as a sanity check.*

### Segmentation results

<p>
<img src="figures/fig4_training_curves.png" width="420" alt="Training and validation curves">
<img src="figures/fig5_efficiency.png" width="420" alt="Parameters, MACs and latency vs. baselines">
</p>

<img src="figures/fig6_qualitative.png" width="850" alt="Qualitative segmentation examples, evenly spaced by Dice difference, including failures">

*Fig. 4–6 — Training curves, efficiency (parameters/MACs/latency) against every baseline, and qualitative segmentation at evenly spaced ranks of the Dice difference between LBN-F and its degradation-aware variant, including failure cases (green: true positive; red: false positive; blue: missed tumor).*

### Classification, robustness and calibration

<p>
<img src="figures/fig7_cls_confusion.png" width="420" alt="Tumor-type classification confusion matrix">
<img src="figures/fig8_robustness.png" width="420" alt="Dice and accuracy retention under 18 synthetic degradations">
</p>

<img src="figures/fig9_cls_trust.png" width="850" alt="Reliability diagram, risk-coverage curve, and entropy vs. error under degradation">

*Fig. 7–9 — Tumor-type confusion matrix, robustness to 18 synthetic degradations (6 types × 3 severities), and trust diagnostics of the tumor-type head: calibration, selective prediction, and uncertainty vs. error rate under degradation.*

### Explainability

<img src="figures/fig10_uncertainty_maps.png" width="850" alt="MC-dropout uncertainty maps">

<p>
<img src="figures/fig11_xai_scores.png" width="420" alt="Explanation localization and faithfulness scores">
<img src="figures/fig11a_xai_examples.png" width="420" alt="Example explanation maps from six methods">
</p>

*Fig. 10–11 — MC-dropout uncertainty maps, and six explanation methods (Grad-CAM++, HiResCAM, LayerCAM, Score-CAM, Integrated Gradients, Occlusion) scored for localization and faithfulness, with example maps.*

### Cross-dataset evaluation

<img src="figures/fig_external.png" width="850" alt="Cross-dataset evaluation on BDNeuro-MRI">

*Fig. 12 — Near-duplicate overlap of BDNeuro-MRI with BRISC, and zero-shot tumor-type accuracy / false-mask rate on the clean remainder.*

### Degradation examples

<img src="figures/fig_degradation_examples.png" width="850" alt="Example images under each synthetic degradation">

*Fig. 13 — Example slices under each of the 6 synthetic degradation types used for the robustness evaluation.*

## Results (`results/`)

Curated, summary-level outputs (not the full per-slice/per-seed dump, which is
several GB) that back the numbers in the paper:

- `leak_inflation.csv` / `.json` — the core leakage experiment (Dice/accuracy inflation on exposed vs. unexposed test slices).
- `claims_gate.json`, `cls_claims_gate.json` — which claims passed the pre-registered three-seed significance + agreement gate.
- `contribution_scorecard.csv` / `.md` — a plain-language status (`SUPPORTED` / `NOT SUPPORTED` / `MEASURED` / `PARTLY`) for every claim in the paper, with the exact numbers and comparator models.
- `model_comparison.csv`, `model_summary_mean_std.csv`, `seed_aware_statistics_with_yolo.csv`, `test_summary.csv` — head-to-head model results across seeds.
- `robustness_summary.csv`, `confidence_calibration.csv` — degradation robustness and calibration/selective-prediction numbers.
- `efficiency.csv` — parameters, MACs, latency, memory.
- `external_fixes.csv`, `xcls_zero_shot.csv` — cross-dataset (BDNeuro-MRI) zero-shot results and test-time remedies.

## Data

This repository contains **code and results only** — it does not redistribute
MRI images. The pipeline uses two public collections:

- **BRISC 2025** — the primary training/test dataset.
- **BDNeuro-MRI** — the independent external dataset used for the duplicate-audited cross-dataset evaluation.

Obtain both from their original sources under their own licenses/terms and
point the paths in `notebooks/part1_setup_data_audit_split_models.ipynb` to
your local copies.

## Reproducing the paper's numbers

1. Run notebooks 1 → 9 in order (see table above), pointing each at the same Google Drive working folder so checkpoints and manifests carry over.
2. Final tables/figures are exported by Part 8 and Part 9 into the working folder's `results/` and `figures/` directories — these are what `results/` and `figures/` here are curated from.
3. Compare against the summary CSVs already in `results/` to verify your run reproduces the reported numbers (seed-level variation aside).

## Citation

If you use this code, please cite the paper:

```bibtex
@article{maruf2026leakage,
  title   = {Near-Duplicate Leakage Inflates Brain Tumor MRI Benchmarks: An Audited Evaluation of a Lightweight Multi-Task Network for Segmentation and Classification},
  author  = {Maruf, Md Mahmudul Islam and Junaid, Md and Sultana, Hajera and Rafi, Md Naimul Islam and Hasnat, Akash},
  journal = {Computer Methods and Programs in Biomedicine (submitted)},
  year    = {2026}
}
```

See also [`CITATION.cff`](CITATION.cff).

## License

The code in this repository is released under the [MIT License](LICENSE).
This does not cover the MRI datasets (BRISC 2025, BDNeuro-MRI), which remain
under their own original licenses, or the manuscript text/figures, which are
© the authors.
