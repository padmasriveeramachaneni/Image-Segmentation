# Does online hard pixel mining improve five-class semantic segmentation?

Veeramachaneni Padma Sri (24073859). Semantic segmentation of the mixed ADE20K and COCO dataset into five classes: 0 background, 1 person, 2 car, 3 chair, 4 clock.

## Research question and controlled arms

`PadmaSri-hard-pixel-mining.ipynb` tests whether restricting the cross-entropy backward pass to the hardest pixels in each training batch improves segmentation of small, boundary-heavy classes (clock and chair) compared with averaging over all labelled pixels. Hardness is defined as the per-pixel weighted cross-entropy value detached from the computation graph, with a floor of at least 20,000 kept pixels per batch.

| Arm | Keep fraction | Minimum kept pixels per batch | Seeds |
|---|---:|---:|---|
| `plain_all` | 1.00 | all labelled pixels | 3501, 3502, 3503 |
| `mine_50` | 0.50 | 20,000 | 3501, 3502, 3503 |
| `mine_25` | 0.25 | 20,000 | 3501, 3502, 3503 |

Everything else is held fixed across all nine runs: a `resnext50_32x4d` ImageNet encoder with an FPN semantic head (lateral 1x1 convolutions, top-down summation, 3x3 smoothing blocks summed at stride 4), input side 352, SGD with momentum 0.9, Nesterov acceleration, weight decay 1e-4, a one-cycle learning rate schedule (linear warm-up for 12% of updates then cosine decay), ENet class weights `1 / ln(1.02 + f)` fitted on training pixels only, clock-image repeats (factor 3), rarest-class crop anchoring, and deterministic per-sample crop streams keyed on `(seed, epoch, sample_index)`.

Near-duplicates are screened with a 16x16 difference hash (dHash) followed by a pixel-level check on shortlisted pairs. The 70/15/15 split (seed 3590) keeps duplicate groups together, places the single largest clock-mass group in training, and greedily balances clock pixel mass and class presence across splits. A pretrained `openmmlab/upernet-swin-tiny` (ADE20K) model is evaluated on the same test split as an external reference.

## Project files

| File | Role |
|---|---|
| `PadmaSri-hard-pixel-mining.ipynb` | Complete experiment, diagnostics, evaluation, and packaging |
| `requirements.txt` | Python packages imported by the notebook |
| `README.md` | Setup, run order, and reproduction guide |

## Data placement

Place `RMDS_segmentation_dataset_semA_2026.zip` (or an extracted folder containing `annotations.json` and `images/`) in the working directory (on Colab, `/content`). Place the qualitative Gemini test images in `gemini/` (`01.png` to `10.png` plus `prompts.txt`) or zipped flat as `Gemini-images.zip` beside the dataset.

## Running on Google Colab

1. Open `PadmaSri-hard-pixel-mining.ipynb` in Colab and choose Runtime, Change runtime type, T4 GPU.
2. Upload `RMDS_segmentation_dataset_semA_2026.zip` and `Gemini-images.zip` to `/content` using the Files pane. If either is missing, Section 2 opens an upload prompt (you may cancel the optional Gemini prompt to skip Section 17's Gemini block while the rest completes).
3. Choose Runtime, Run all.
4. Check the Section 11 timing pilot output. If the projected runtime exceeds the 115-minute budget, lower `epochs` in `RAW_SETTINGS_JSON` (Section 1) to the printed recommendation and run again.
5. When Section 18 finishes, `padmasri_ohem.zip` downloads automatically. Save both `padmasri_ohem.zip` and the executed notebook (File, Download, .ipynb) before the Colab runtime idles out.

`FRESH_SESSION = True` in Section 1 deletes earlier `padmasri_ohem/` and `padmasri_cache/` folders for a fresh run. If a session disconnects during training, set `FRESH_SESSION = False` and run all cells again: completed runs whose resume key (settings hash plus split hash) matches are reused automatically. Any JSON setting can also be overridden via `VP_<KEY>` environment variables (for example `VP_EPOCHS=2` or `VP_WORKERS=0`) for a quick local check.

## Run order

| Section | Step(s) | Purpose |
|---|---|---|
| 1 | startup | JSON configuration, `VP_` overrides, `STEPS` registry, `bmh` + Dark2 style |
| 2 | `locate_inputs` | Dataset and optional Gemini image discovery (with Colab upload prompts) |
| 3 | `build_masks`, `plot_decode_samples` | Five-class label maps at original size, format audit, overlap stats, sample figure |
| 4 | `screen_duplicates` | Exact SHA-256 check, 16x16 dHash Hamming screen, pixel-level confirmation |
| 5 | `make_split` | Greedy clock-balanced 70/15/15 split, manifest CSV, split hash, class table |
| 6 | `run_train_eda` | Training-only class balance, ENet weights, 3-px boundary shares, size bands, co-occurrence |
| 7 | `preview_crops` | Rarest-class anchored 352x352 crop pipeline and alignment preview |
| 8 | `inspect_model` | ResNeXt50-32x4d encoder + FPN semantic head parameter and shape check |
| 9 | `verify_loss_and_metrics` | OHEM weighted cross-entropy, 5x5 confusion metrics, and unit verification |
| 10 | protocol | Pre-stated selection and hypothesis decision rules |
| 11 | `timing_pilot` | Warmed-up timing pilot and session budget projection |
| 12 | `train_all_runs` | Nine training runs (3 arms x 3 seeds) with resume support and clock warnings |
| 13 | `plot_mining_diagnostics` | Kept vs all-pixel loss curves, kept-pixel class shares, early/late kept-pixel masks |
| 14 | `select_on_val` | Validation-only arm selection and `deployed_model.pt` export |
| 15 | `evaluate_test_all`, `bootstrap_and_cases` | Held-out test scores, deltas, size-band recall, confusion matrices, bootstrap, case gallery |
| 16 | `run_comparator` | Pretrained `openmmlab/upernet-swin-tiny` (ADE20K) reference on the test split |
| 17 | `verify_reload_and_gemini` | Checkpoint reload check, `segment_photo`, and Gemini qualitative predictions |
| 18 | `package_evidence` | Environment record and `padmasri_ohem.zip` export |

## Runtime

The full run was made on Google Colab with a Tesla T4 GPU and mixed precision. The Section 11 pilot measured 0.226 s per update and 3.60 s per validation pass and projected 84.4 minutes against the 115-minute budget, so `epochs` stayed at 28. The nine training runs took 63.62 minutes in total (7.03 to 7.12 minutes each, validation passes included), and Section 18 printed a total notebook runtime of 66.68 minutes. The evidence zip holds 89 files and is 168.18 MB.

## Outputs written

All artefacts are written under `padmasri_ohem/` and zipped to `padmasri_ohem.zip`:

| Path | Content |
|---|---|
| `settings.json`, `environment.json`, `run_trace.log` | Settings and hash, package versions, step timings |
| `decoding_audit.json`, `duplicate_screen.json` | Annotation format, overlap, crowd, and duplicate statistics |
| `split_manifest.csv`, `split_summary.json` | Fixed split assignment, duplicate groups, split hash |
| `train_fitted_stats.json` | Training pixel shares, ENet weights, boundary shares, size-band cutoffs |
| `timing_pilot.json` | Measured update/validation timings and budget projection |
| `runs/<run_id>.json` | Per-epoch kept/all loss, kept-pixel class shares, validation trajectory |
| `confusion/val_<run>.npz`, `confusion/test_<run>.npz` | Per-image 5x5 confusion matrices (plus `test_comparator.npz`) |
| `selection.json`, `bootstrap_decision.json`, `comparator.json` | Validation selection, bootstrap CIs and verdict, comparator mapping and scores |
| `deployed_model.pt` | Selected validation checkpoint |
| `tables/*.csv`, `figures/*.png` | Printed tables and numbered figures (`fig01` to `fig11`) |
| `inference/`, `gemini/` | Label maps (`0..4`) and colour overlays |

## Segmenting a new image

After running the notebook in the same session:

```python
pred, rgb, overlay = segment_photo("path/to/photo.jpg")
```

This returns the `(H, W)` uint8 label map (`0` to `4`) at the photograph's original dimensions and writes `<stem>_labels.png` and `<stem>_overlay.png` into `padmasri_ohem/inference/`.

## Reproducibility

The split, epoch shuffle order, crop anchors, scale jitter, flips, and bootstrap resamples are controlled by fixed seeds (`3590` for the split; `3501`, `3502`, `3503` for the three runs per arm). Minor fourth-decimal variation can still occur across GPU sessions due to floating-point reduction order and mixed-precision scaling, which the three-seed design captures explicitly.
