# Freight Rate Prediction Challenge - Spotter ML Assessment

End-to-end machine learning pipeline for predicting spot freight rates (posted_rate) across U.S. lanes and generating December 2025 fixed-lane rate forecasts.

## Setup and Run Instructions
1. python3 -m venv .venv && source .venv/bin/activate
2. pip install -r requirements.txt
3. python src/train_and_predict.py
4. python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
