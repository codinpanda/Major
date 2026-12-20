# Wearable Stress Detection

A hybrid LSTM-GRU model that detects stress from wearable sensor signals, running entirely in the browser.

**[Live demo](https://anomaly-detection-web.vercel.app)** · [Training notebook](anomaly-detection-web/notebooks/model_training.ipynb) · [Full documentation](anomaly-detection-web/README.md)

![Loss curve, confusion matrix and ROC curve for subject S7](anomaly-detection-web/public/results/final_evaluation.png)

## Overview

- **Data:** [WESAD](https://doi.org/10.1145/3242969.3242985), using ECG, EDA, respiration, accelerometer and blood volume pulse signals.
- **Features:** RMSSD, energy, spectral entropy and dominant frequency for each of 7 channels, giving 28 features per frame and 19 frames per window.
- **Model:** 2-layer LSTM followed by a 2-layer GRU in PyTorch, trained with focal loss and data augmentation.
- **Deployment:** exported to ONNX and run on the user's device with ONNX Runtime Web, inside a React and TypeScript dashboard.

## Results

Trained on five subjects (S2 to S6) and evaluated on a sixth (S7, 729 windows):

| Accuracy | AUC-ROC | Average precision | Stress precision | Stress recall | Stress F1 |
|---|---|---|---|---|---|
| 0.93 | 0.98 | 0.97 | 0.87 | 0.94 | 0.90 |

**These numbers are probably optimistic.** S7 was not used to fit the weights, but it was also used for early stopping and for choosing the decision threshold, and it is only one person. The next step is leave-one-subject-out evaluation with a separate validation subject.

## Run it

Requires Node.js 18 or newer.

```bash
git clone https://github.com/codinpanda/Major.git
cd Major/anomaly-detection-web
npm install
npm run dev
```

The dashboard uses simulated data by default. This is a research prototype, not a medical device.

## Author

Priyanshu Saini - [LinkedIn](https://linkedin.com/in/priyanshu-saini-9a5b702a2) - [GitHub](https://github.com/codinpanda)

Licensed under the [MIT License](LICENSE).
