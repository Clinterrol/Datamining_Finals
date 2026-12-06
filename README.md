# E-Commerce Customer Satisfaction Classifier

Streamlit app for the Data Mining final project. It predicts whether a customer is
**Satisfied** or **Not Satisfied** from a review, delivery time, price, and payment type.

## Run it

```
pip install -r requirements.txt
python -m streamlit run app.py
```

Then open the link shown in the terminal (usually http://localhost:8501).

## Pages

- **Home:** project summary and key numbers
- **Predict:** single prediction (with sample buttons and an explanation chart) and batch prediction from a CSV
- **Data Insights:** class distribution, sentiment by class, correlation heatmap, data dictionary
- **Model Performance:** model comparison table, confusion matrices, feature importance

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit interface |
| `predictor.py` | Scaling, payment mapping, VADER sentiment, and prediction (no Streamlit code) |
| `model.joblib` | Trained Logistic Regression (2 classes) from `train_models.py` |
| `data/final_cleaned_dataset.csv` | Final preprocessed dataset (2,583 records) |
| `outputs/` | Graphs and `model_comparison.csv` from `train_models.py` |

## How an input becomes a prediction

1. The review is scored with VADER (`sentiment_score`, -1 to +1). Reviews should be in English.
2. `delivery_days` and `price` are standardized with the same mean and standard deviation used in training (see `predictor.py`).
3. `payment_type` is encoded: credit card 0, boleto 1, voucher 2, debit card 3.
4. The four features go into the model, which returns Satisfied or Not Satisfied with a probability.

## Notes

- If you retrain the model, replace `model.joblib` and the files in `outputs/`.
- Keep the same scikit-learn version that was used to train the model, or retrain on the new version.
- Prices are in Brazilian reais (R$) because the data comes from Olist.
