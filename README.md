# ❤️ Heart Attack Predict

An interactive **Heart Attack Risk Predictor** web app built with **Streamlit** and **Scikit-learn**, powered by a trained Logistic Regression model (`88.52%` test accuracy) using 13 clinical indicators.

## ✨ Features

- **Live Risk Prediction:** Instant prediction updates as you adjust any of the 13 clinical inputs.
- **Quick Presets with Active Highlighting:** One-click **Low Risk**, **High Risk**, and **Reset** buttons that visually highlight based on the active prediction result.
- **Responsive Design:** Clean layout optimized for both desktop (PC) and mobile screens, with live animated cardiac visuals (beating heart, ECG waveform, and stethoscope).
- **Model Insights Tab:** Benchmark comparison chart and Logistic Regression feature coefficients.
- **Dataset Preview Tab:** Read-only view of the training dataset (`303` records).

## 📊 Model Benchmark

Trained and evaluated on an 80/20 train-test split (`random_state=42`):

| Model | Test Accuracy |
| :--- | :---: |
| **Logistic Regression** ⭐ | **88.52%** |
| Random Forest | 83.61% |
| Decision Tree | 75.41% |
| K-Nearest Neighbors (KNN) | 68.85% |

## 🗂️ Clinical Inputs (13 Features)

- **Demographics & Vitals:** `age`, `sex`, `trestbps` (Resting BP), `chol` (Cholesterol), `thalach` (Max Heart Rate), `fbs` (Fasting Blood Sugar > 120 mg/dL)
- **Symptoms & ECG:** `cp` (Chest Pain Type), `restecg` (Resting ECG), `exang` (Exercise-Induced Angina), `oldpeak` (ST Depression)
- **Angiography & Thalassemia:** `slope` (ST Slope), `ca` (Major Vessels), `thal` (Thalassemia)

> **Label mapping note:** In this UCI Cleveland dataset copy (`Heart Attack Data Set.csv`), `target = 0` corresponds to **higher heart attack risk** and `target = 1` corresponds to **lower heart attack risk**.

## 📁 Project Files

```text
├── app.py                      # Streamlit web interface
├── best_model.pkl              # Trained Logistic Regression model
├── Heart Attack Data Set.csv   # Training dataset (303 rows)
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

## 🚀 Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 🌐 Live Demo

*(Paste your Streamlit Community Cloud URL here after deploying.)*

## Note

Predictions are statistical estimates based on dataset patterns (`88.52%` test accuracy) and should be interpreted alongside professional medical advice.

---

**Developed by Arpit Patidar** · For more information: [arpitptdr250@gmail.com](mailto:arpitptdr250@gmail.com)
