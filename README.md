# Customer Churn Prediction for Telecom

Predict which telecom customers are likely to leave (churn).

This project implements a **machine learning–based customer churn prediction system** that analyzes customer behavior and service usage patterns to predict whether a customer is likely to churn. The system is designed to help organizations identify at-risk customers and take proactive retention measures.

The project includes data preprocessing, model training, evaluation, and performance comparison using multiple machine learning algorithms.

---

## Technology Stack

- Python 3.8+
- Machine Learning (Scikit-learn)
- Pandas, NumPy
- Matplotlib / Seaborn (optional for visualization)
- Git

---

## Project Structure

```text
customer-churn-prediction/
│
├── README.md
├── .gitignore
├── requirements.txt
│
├── config.py                  # Configuration parameters
├── data_prep.py               # Data loading and preprocessing
├── churn_model.py             # Model definitions
├── train_models.py            # Model training pipeline
├── evaluate_models.py         # Model evaluation and comparison
└── utils.py                   # Helper functions


Install Dependencies
pip install --upgrade pip
pip install -r requirements.txt

Running the Project
Data Preprocessing
python data_prep.py

Train Machine Learning Models
python train_models.py

Evaluate Trained Models
python evaluate_models.py