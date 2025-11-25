@echo off
echo Installing required packages...
pip install -r requirements.txt

echo Starting Heart Disease Prediction App...
streamlit run heart_disease_app.py

