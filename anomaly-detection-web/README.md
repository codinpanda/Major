# Antigravity Health: Real-Time Stress Anomaly Detection from Wearable Signals

A browser-based health monitoring dashboard that detects stress anomalies from wearable sensor data using a hybrid LSTM-GRU model. Inference runs on the user's device with ONNX Runtime Web, so no health data has to leave the browser.

**Live demo:** https://anomaly-detection-web.vercel.app

<!-- Add 2-3 screenshots here: docs/screenshots/home.png, vitals.png, alert.png -->

## What it does

- Streams (simulated or live) physiological signals into a dashboard and flags stress anomalies in real time.
- Runs the trained model in the browser via ONNX Runtime Web (`public/model/hybrid_model.onnx`).
- Shows vitals, trends, history, sleep quality and a calendar view, with guidance (breathing exercises) when an anomaly is flagged.
- Supports a simulator and a WebSocket relay (`scripts/`) for feeding data from a smartwatch app.
- Dark and light themes, mobile-first layout, PDF and chart export.

## Model

| | |
|---|---|
| Task | Binary stress vs. baseline detection on windowed sensor data |
| Dataset | WESAD (chest ECG, EDA, respiration, accelerometer; wrist BVP) |
| Architecture | Stacked hybrid: 2-layer LSTM (64 units) followed by 2-layer GRU (64 units), dense head |
| Loss | Focal loss |
| Training | Subjects S2-S6, with noise, channel dropout and time-warp augmentation |
| Evaluation | Subject S7, not used to fit the weights (729 windows) |

**Results on subject S7** (from `notebooks/model_training.ipynb`):

| Metric | Value |
|---|---|
| Accuracy | 0.93 |
| AUC-ROC | 0.98 |
| Average precision | 0.97 |
| Stress class precision / recall / F1 | 0.87 / 0.94 / 0.90 |
| Baseline class precision / recall / F1 | 0.96 / 0.93 / 0.94 |

These numbers are probably optimistic: S7 is a single subject, and it was also used for early stopping and for choosing the decision threshold. Treat them as a proof of concept rather than a clinical claim. Leave-one-subject-out evaluation across all WESAD subjects, with a separate validation subject, is the natural next step.

## Tech stack

React, TypeScript, Vite, Tailwind CSS, Chart.js and Recharts for charts, ONNX Runtime Web for in-browser inference, PyTorch for training, Zod for schema validation.

## Getting started

Requires Node.js 18 or newer.

```bash
git clone https://github.com/codinpanda/Major.git
cd Major/anomaly-detection-web
npm install
npm run dev        # http://localhost:5173
```

Other scripts: `npm run build`, `npm run preview`, `npm run lint`.

### Retraining the model

Open `notebooks/model_training.ipynb`, point it at a local copy of the WESAD dataset, and run all cells. The last cell exports `public/model/hybrid_model.onnx`.

## Project structure

```
anomaly-detection-web/
├── src/
│   ├── components/   # VitalsCard, RealTimeChart, GuidanceOverlay, ...
│   ├── engine/       # InferenceEngine, SignalProcessor, GuidanceEngine
│   ├── pages/        # LiveMonitor, Vitals, History, SleepQuality, Guidance, Settings
│   ├── simulation/   # data simulator
│   └── contexts/     # theme state
├── public/model/     # ONNX model
├── notebooks/        # model training and evaluation
├── scripts/          # simulator and WebSocket relay
└── docs/             # project report, component and development guides
```

## Documentation

See `docs/` for the project report, component reference and development guide.

## Limitations

- The dashboard uses simulated data by default; live smartwatch input needs the WebSocket relay and a companion app (see `docs/WATCH_CONNECTIVITY_GUIDE.md`).
- Evaluated on one subject of a lab-collected dataset; real-world performance may differ.
- This is a research prototype, not a medical device.

## Author

Priyanshu Saini - [LinkedIn](https://linkedin.com/in/priyanshu-saini-9a5b702a2) - [GitHub](https://github.com/codinpanda)

## Acknowledgments

WESAD dataset: Schmidt et al., "Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection", ICMI 2018.
