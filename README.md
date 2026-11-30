# FloodLens — Water-Level Forecasting Demo

An interactive, fully English research demo for multimodal water-level forecasting in Kon Tum, Vietnam. It replays the locked July–September 2025 experiment locally in your browser. It is not a live or official flood-warning service.

## Run locally

Requires Python 3. No npm installation or build step is needed.

```bash
git clone https://github.com/ngducmanh21/Flood_Detection.git
cd Flood_Detection
python3 -m http.server 8765 --directory dist
```

Open http://localhost:8765 in a browser. Use presentation mode for a guided walkthrough.

## Inputs and outputs

- **Image branch:** 28 six-hour rainfall frames from NASA IMERG Early V07, cropped to a 12 × 5 grid. Rainfall and the fractional catchment mask form a **28 × 2 × 12 × 5** tensor.
- **Time-series branch:** 28 six-hour manual gauge readings, with observation masks and ages: **28 × 3**. Calendar features are provided separately.
- **Output:** predicted station water levels in metres at **+6, +12 and +24 hours**.
- Configurable alert thresholds illustrate how forecasts could be interpreted. They are not official station warning thresholds.

## Explore the demo

- Inspect rainfall maps and gauge history.
- Follow the CNN–TCN and attention pipeline.
- Compare forecasts with observations and choose different models, seeds and gauge outages.
- Review all 16 methods and inspect overall and high-water performance.
- Read the included English research report.

The default forecast is gauge-only ridge, selected using development validation folds before test evaluation. The bundled replay includes 360 test origins, three neural seeds and four gauge-outage conditions.

The staged multimodal candidate did not improve its frozen gauge base under the final validation rule. Its image correction is disabled for all three delivered seeds, so its predictions equal the gauge-only TCN fallback. The diagram shows the candidate architecture, not demonstrated image benefit. The browser displays saved predictions; it does not train models or run live model inference.

## Validation

Python 3 and Node.js are required for these checks:

```bash
python3 verify_data.py
node --check dist/app.js
node --check dist/alerts.js
node test_alerts.cjs
```

The data check recomputes per-horizon and overall MAE from 146,880 stored predictions. Alert tests cover threshold boundaries, first exceedance, and invalid input handling.

## Repository contents

```text
dist/
  index.html          Main page
  style.css           Responsive styles
  app.js              Interactive visualizations and replay
  alerts.js           Illustrative threshold logic
  assets/data.js      Locked experiment inputs, predictions and metrics
  assets/report.pdf   English research report
  assets/utc.png      University logo
verify_data.py        Prediction and metric consistency checks
test_alerts.cjs       Alert logic tests
```

Serve `dist/` with any static web server. All application assets are included. Training code, prepared datasets, checkpoints and results are included in `experiments_v2/`. Large raw satellite downloads and private narration recordings are not included.

## Data sources

- [NASA IMERG documentation](https://gpm.nasa.gov/resources/documents/imerg-v07-technical-documentation)
- [Mekong River Commission data services](https://www.mrcmekong.org/data-and-information-systems-and-services/)
- [HydroBASINS](https://www.hydrosheds.org/products/hydrobasins)

Data provenance, preprocessing, evaluation details and limitations are documented in `dist/assets/report.pdf`.

## Training code and experimental results

See [experiments_v2/README.md](experiments_v2/README.md) for reproduction and verification instructions. Main files:

- `models.py`, `training.py`: neural architectures and training loop.
- `models_staged.py`, `training_staged.py`, `run_staged.py`: staged multimodal candidate.
- `classical.py`: classical baseline fitting and validation.
- `data/`: prepared inputs and observed targets.
- `checkpoints/`: trained models, including retained raw correction candidates.
- `results/`: per-run metrics, predictions, selection locks and verification reports.
- `verify_test.py`: independent label, metric and checkpoint verification.
