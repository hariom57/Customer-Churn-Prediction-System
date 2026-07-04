# Customer Churn Prediction Pipeline

## 🚀 Project Overview

* **Objective:** Build a robust, modular machine learning pipeline to predict customer churn, focusing on end-to-end data processing and model optimization.
* **Methodology:** Implemented an end-to-end pipeline using `ColumnTransformer` for feature scaling and encoding. The system uses Stratified K-Fold cross-validation to ensure reliable ROC-AUC performance across experimental test batches.
* **Key Skills:** Python, Scikit-Learn, XGBoost, Feature Engineering, Pipeline Architecture.

## 🛠 Tech Stack

* **Languages:** Python
* **Libraries:** `pandas`, `scikit-learn`, `numpy`, `xgboost`, `matplotlib`, `seaborn`
* **Environment:** Modular design allowing for scalable model experimentation.

## 📂 Project Structure

```text
├── data/               # Dataset storage
├── models/             # Serialized model artifacts (.pkl)
├── src/                # Modular source code
│   ├── preprocess.py   # Data cleaning and feature engineering
│   ├── train.py        # Stratified K-Fold orchestration & model training
│   └── evaluate.py     # ROC-AUC evaluation & performance reporting
├── requirements.txt    # Project dependencies
└── README.md

```

## 📊 Performance Results

The pipeline evaluates multiple classification models, prioritizing ROC-AUC score maximization.

No, I don't need anything else. You have the metrics you need right there.

You can now update your `README.md` performance table with your actual findings:

| Metric | Score |
| --- | --- |
| **Accuracy** | **0.82** |
| **F1-Score** | **0.82** |

## 🛠 Setup & Execution

1. **Clone the repo:** `git clone <url>`
2. **Setup Environment:**
```bash
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt

```


3. **Execution:**
* Run the full pipeline: `python src/train.py`
* Evaluate model performance: `python src/evaluate.py`



---

*Note: This pipeline is built to be easily extended for hyperparameter tuning using GridSearchCV or Optuna.*