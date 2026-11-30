# Revised Kon Tum water-level experiment

This directory replaces the **experimental protocol**, not the original measurements or their historical record. `experiments/` remains the September 2024 pilot. Its results must not be mixed with this benchmark: source, cadence, period, and target population differ.

## Question and outputs

Predict actual manual gauge levels at +6, +12, and +24 hours using observations available at the issue time. This is station-level regression, not inundation mapping or an operational flood-warning classifier. Absolute gauge datum alignment with official Vietnamese alarm thresholds remains unresolved.

## Inputs

- Gauge: 28 six-hour steps, each containing level in meters, observed/missing mask, and hours since the last valid reading.
- Rain: 28 six-hour rainfall accumulation images. Each accumulation uses 12 half-hour IMERG Early rates, multiplied by 0.5 hours and summed. The final block ends four hours before the issue time, modeling an assumed release lag.
- Spatial support: native 0.1-degree cells, a 12-by-5 crop containing a HydroBASINS upstream union. A fractional catchment mask supplies the second image channel. This is a containing-subbasin outlet approximation, not an exact gauge-snapped catchment.
- Calendar: sine/cosine of annual phase and UTC hour, known at issue time.

Targets are observed readings at exact future timestamps. No target interpolation is used. Inputs use causal forward fill, with gaps beyond 24 hours excluded. Source nonpositive anomalies are excluded. Artificial terminal gauge outages of 0, 6, 12, and 24 hours are applied consistently to every method.

## Data protocol

Training: January 2023–September 2024 (2,516 origins). Final validation: October–December 2024 (324 origins). Locked test: July–September 2025 (360 origins). The two learning-rate selection folds validate on October–December 2023 and October–December 2024; their training data precede each validation period. Target timestamps do not cross partition boundaries. Overlapping histories and forecast targets within each partition remain correlated.

The old September 2024 test is explicitly retired into development data. No old test result is treated as unseen evidence. Telemetry coverage in the new test period was insufficient, so the source/cadence amendment was recorded before new test values or scores were inspected. One manual series is used consistently throughout.

## Training and selection

Every neural architecture uses the same three-rate grid (0.001, 0.0003, 0.0001), maximum 120 epochs, patience 20, AdamW, batch size 64, and validation-driven learning-rate reduction. Select by mean validation MSE over horizons and outage conditions across both folds. Epoch zero is eligible. Early checkpoint selection is reported rather than suppressed. The final output layer is nonzero initialized; predictions are direct normalized future levels without a forced persistence skip.

After selecting hyperparameters, train seeds 42, 43, and 44 using the fixed training and validation partitions. `SELECTION_LOCK.json` and `FINAL_TRAINING_COMPLETE.json` record choices, source hashes, and checkpoint hashes before test evaluation. The test does not control architecture, learning rate, checkpoint, or stopping.

## Models

Training mean; latest-value persistence; fixed previous-day persistence; validation-selected recent mean; gauge ridge; gauge-and-rain ridge; XGBoost; gauge TCN; regional-rain TCN; CNN–TCN concatenation; plain cross-attention; horizon-conditioned attention; availability-conditioned attention without a gate; availability-conditioned attention with a gate.

The proposed network has 17,897 parameters. Its attention operates on 168 rainfall tokens with 32 features. It is a research hypothesis; inclusion in the comparison does not imply superiority.

## Reproduction

Create a dedicated Python environment in this directory and install `requirements.txt`. The original environment metadata is retained in `environment.json`.

1. `build_gauge.py`: rebuild timestamp-aligned gauge samples from retained public responses.
2. `collect_rain.py`: collect catalog records and scientific TIFF exports; validate geometry, NoData, sparse arrays, and six-hour aggregation.
3. `build_catchment.py`, then `join_rain.py`: construct fractional masks and pair images with histories.
4. `test_contracts.py`: check causality, outage values/masks/ages, gradients, and train-only normalization.
5. `tune_neural.py --fold 1` and `--fold 2`; `classical.py --fold 1` and `--fold 2`.
6. `finalize_training.py`: seal validation choices and fit final checkpoints.
7. `check_validation_branches.py`: inspect development-only rainfall interventions before opening the test.
8. `evaluate_locked.py`: evaluate the locked test once. Do not remove its marker to permit test-driven tuning.
9. `verify_test.py`: independently check labels, metric arithmetic, and reloaded neural predictions.
10. `frozen_diagnostics.py`, `plot_results.py`: post-selection rainfall interventions, paired temporal-block intervals, and complete-period figures.

The two orchestration scripts coordinate steps 2–6 without scoring the test. Training uses CPU with four threads per process after an isolated actual-model timing comparison; at most two training processes run together.

## Interpretation

Report every baseline and seed. MAE and RMSE are in centimeters; source water levels are in meters. NSE is computed separately for each horizon. Overall RMSE is the average of horizon-specific RMSE values, not a pooled RMSE. Neural summaries average metrics of separately evaluated seeds, not metrics of an ensemble. A high-water subset uses the training-target 95th percentile; it is not an official flood threshold. Temporal bootstrap intervals are exploratory and do not establish generalization across independent floods or stations.

A model is not successful merely because its selected epoch is later. It needs useful held-out skill and evidence that rainfall contributes. Correct negative findings must remain visible.

## Additional pre-test staged candidate

The original joint-attention candidate selected epoch zero in one validation configuration. Before any test scoring, `staged_plan.json` registered a gauge-first alternative. `models_staged.py` retains the learned gauge-only forecast, freezes its encoder/head in evaluation mode, and learns a rainfall-attention correction. This is a correction to a **trained forecast**, not a fixed persistence skip. It has 19,180 total parameters and 12,585 trainable parameters during stage two.

`run_staged.py` waits for the original final fits, evaluates its own three-rate grid on the two development folds, seals a separate selection, and trains three final correction models. Original jointly trained results remain in the comparison. Report base and correction checkpoint epochs separately; extra pretraining work must not be hidden. If the correction stays near zero or fails to improve on the gauge model, this is a negative result for the image contribution.

## Final candidate selection and verification

Before test evaluation, run `run_staged.py`, then `run_no_rain.py`, then `apply_staged_fallback.py` and `pretest_review.py`. The matched no-rain variant removes dynamic rainfall but retains architecture and training budget. The fallback rule requires an actually trained correction checkpoint and lower validation MSE than the exact gauge base. All final staged seeds failed that criterion; the delivered model therefore **does not use rainfall**. Raw correction checkpoints remain in `checkpoints/raw_correction_candidates/`.

The test has now been evaluated and must not become a tuning set. To reproduce existing numbers without fitting or removing locks, run `verify_test.py`. It reloads all 27 neural checkpoints, verifies 1,080 source targets and recomputes all 408 metric rows. The supplied PDF is a scientific account of a negative multimodal result, not evidence of an attention advantage.

The lowest complete-input test MAE is gauge-only ridge: 15.3877 cm versus 16.6713 cm for persistence. The staged fallback equals gauge TCN at 16.3149 cm. CNN–TCN concatenation is 16.9744 cm, and jointly trained attention + gate is 19.0881 cm. Overall skill does not imply high-water-event skill: consult the reported high-water subset and limitations.

`build_paper.py` reads the bundled article template and verified result files. The editable XeLaTeX source and fonts are in `paper_latex_v2/`. For the web, run `prepare_web.py`, `add_model_picker.py`, and `export_web.py`; these stage the revised interface under `flood-demo/revised-dist/`. The data and code package excludes the private voice recording and cloned narration.

## GitHub package and quick verification

This repository includes all training/model scripts, prepared development and test arrays, baseline and neural checkpoints, saved predictions, result tables, figures, and the manual observations used for independent label verification. Large raw satellite caches and the HydroBASINS archive are excluded; the collection scripts download them when rebuilding inputs. No virtual environment is committed.

From the repository root:

```bash
python3 -m venv experiments_v2/.venv
experiments_v2/.venv/bin/python -m pip install -r experiments_v2/requirements.txt
experiments_v2/.venv/bin/python experiments_v2/test_contracts.py
experiments_v2/.venv/bin/python experiments_v2/verify_test.py
```

`requirements.txt` records the original CUDA-enabled PyTorch build; running the experiments on CPU does not require a GPU. Package availability depends on the Python version and platform.

The committed benchmark is already evaluated and its locks are intentional. `verify_test.py` reproduces predictions from saved neural checkpoints and recomputes saved metrics without retraining. For a new training experiment, use a separate copy with its own results/checkpoint directories and new validation selection; retain this locked benchmark and do not tune on its test results. Follow the Reproduction and Final candidate selection sections for the full original training order.

Report-generation and website-packaging helpers from the original workspace are not included here. The finished report and website are under `../dist/`; those original-workspace paths mentioned above are provenance notes, not required training dependencies.
