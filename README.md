# 🏥 Healthcare Prediction App

A Streamlit web app that predicts:
- **Length of Stay (LOS)** category
- **Billing Amount** for hospital patients

## Features
- Predicts LOS category using patient data
- Estimates billing based on predicted LOS
- Interactive UI built with Streamlit

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure
```
├── app.py                  # Main Streamlit app
├── billing_model.pkl       # Trained billing model
├── los_model.pkl           # Trained LOS model
├── los_encoder.pkl         # Label encoder for LOS
├── dataset_updated.csv     # Dataset
├── EDA.ipynb               # Exploratory Data Analysis
├── Model Prediction.ipynb  # Model training notebook
├── requirements.txt
└── README.md
```