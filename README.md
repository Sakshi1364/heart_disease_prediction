# 🩺 Heart Disease Prediction — ML Project

A full-stack Machine Learning project that predicts heart disease using a **Random Forest Classifier** trained on the UCI Cleveland Heart Disease dataset. Includes a Flask-based web application with a modern UI for real-time predictions.

> **BTech CSE-AIML | Final Year Project**

---

## 📌 Features

- **Random Forest Classifier** with optional GridSearchCV hyperparameter tuning
- **Exploratory Data Analysis (EDA)** with auto-generated visualizations
- **Flask REST API** for serving predictions
- **Modern Web UI** — responsive, animated interface for patient data input
- **Risk Assessment** — Low / Moderate / High risk classification
- **Sample Patients** — preloaded high-risk and low-risk demo data
- **10-Fold Cross Validation** for model reliability

---

## 🗂️ Project Structure

```
heart_disease_prediction/
├── backend/
│   └── app.py                          # Flask API server
├── data/
│   ├── heart.csv                       # UCI Cleveland dataset
│   └── download_data.py                # Dataset downloader script
├── frontend/
│   ├── static/
│   │   ├── css/style.css               # UI styling
│   │   └── js/main.js                  # Frontend logic
│   └── templates/
│       └── index.html                  # Web interface
├── models/
│   └── rf_model.pkl                    # Trained Random Forest model
├── results/                            # EDA & evaluation plots
│   ├── eda_age_distribution.png
│   ├── eda_boxplots.png
│   ├── eda_correlation_heatmap.png
│   ├── eda_target_distribution.png
│   ├── rf_feature_importance.png
│   ├── Random_Forest_confusion_matrix.png
│   └── Random_Forest_roc_curve.png
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py           # Data loading, EDA, scaling
│   ├── random_forest_model.py          # RF training & evaluation
│   └── utils.py                        # Shared helper functions
├── main.py                             # ML pipeline entry point
├── requirements.txt                    # Python dependencies
└── README.md
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.9+
- pip

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/heart_disease_prediction.git
cd heart_disease_prediction
```

### 2. Create Virtual Environment
```bash
python -m venv .venv
```

### 3. Activate Virtual Environment

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### Option 1: Run the ML Pipeline (Train & Evaluate)

```bash
python main.py
```

**CLI Flags:**
| Flag | Description |
|------|-------------|
| `--tune` | Enable GridSearchCV hyperparameter tuning |
| `--no-eda` | Skip EDA plots for faster execution |

**Examples:**
```bash
python main.py --tune        # Train with hyperparameter tuning
python main.py --no-eda      # Skip EDA visualizations
```

### Option 2: Run the Web Application

```bash
python backend/app.py
```

Then open your browser at: **http://localhost:5000**

---

## 📊 Dataset

- **Source:** [UCI Heart Disease Dataset (Cleveland)](https://archive.ics.uci.edu/ml/datasets/heart+disease)
- **Samples:** 303 patients
- **Features:** 13 medical attributes
- **Target:** Binary (0 = No Disease, 1 = Disease)

### Input Features

| Feature | Description | Range |
|---------|-------------|-------|
| `age` | Age in years | 20–80 |
| `sex` | Sex (0 = Female, 1 = Male) | 0–1 |
| `cp` | Chest pain type | 0–3 |
| `trestbps` | Resting blood pressure (mm Hg) | 90–200 |
| `chol` | Serum cholesterol (mg/dl) | 100–600 |
| `fbs` | Fasting blood sugar > 120 mg/dl | 0–1 |
| `restecg` | Resting ECG results | 0–2 |
| `thalach` | Maximum heart rate achieved | 60–220 |
| `exang` | Exercise induced angina | 0–1 |
| `oldpeak` | ST depression induced by exercise | 0–6.2 |
| `slope` | Slope of peak exercise ST segment | 0–2 |
| `ca` | Number of major vessels (fluoroscopy) | 0–3 |
| `thal` | Thalassemia | 1–3 |

---

## 🧠 Model Details

### Random Forest Classifier
- **Algorithm:** Ensemble of 200 decision trees
- **Evaluation Metrics:** Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Cross Validation:** 10-fold CV for robust performance estimation
- **Feature Scaling:** StandardScaler normalization
- **Optional Tuning:** GridSearchCV with 5-fold CV across multiple hyperparameters

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web UI |
| `POST` | `/api/predict` | Get prediction (JSON body with 13 features) |
| `GET` | `/api/feature-info` | Feature metadata |
| `GET` | `/api/model-status` | Check if model & data are available |
| `GET` | `/api/sample?type=high_risk` | Sample patient data |

### Example API Request
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"age":63,"sex":1,"cp":3,"trestbps":145,"chol":233,"fbs":1,"restecg":0,"thalach":150,"exang":0,"oldpeak":2.3,"slope":0,"ca":0,"thal":1}'
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| ML Model | scikit-learn (Random Forest) |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Backend | Flask, Flask-CORS |
| Frontend | HTML5, CSS3, JavaScript |
| Model Persistence | Joblib |

---

## ⚠️ Disclaimer

This tool is for **educational and research purposes only**. It is not a substitute for professional medical diagnosis. Always consult a qualified healthcare professional for medical advice.

---

## 📄 License

This project is developed as part of an academic curriculum (BTech CSE-AIML).
