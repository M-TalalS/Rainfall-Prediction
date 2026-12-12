# Climate Intelligence Hub: Rainfall Prediction for Sindh & Balochistan

Predicts whether a day will be **rainy or dry** for 10 cities in southern Pakistan, using 35 years of daily weather data. It covers the full ML pipeline, from data cleaning through training and comparing **10 classification models**, and ends with an interactive **Streamlit** web app.

**Tech:** Python · pandas · NumPy · scikit-learn · XGBoost · imbalanced-learn (SMOTE) · Matplotlib · Seaborn · Plotly · Streamlit · joblib

---

## Results

| Model | Accuracy | Precision (rainy) |
|---|---|---|
| **Extra Trees** (best) | **93.3%** | **0.76** |
| Random Forest | 93.0% | 0.74 |
| XGBoost | 88.0% | 0.58 |
| Decision Tree | 88.0% | 0.58 |
| Hist Gradient Boosting | 86.4% | 0.54 |
| KNN | 85.2% | 0.51 |
| Logistic Regression | 80.2% | 0.43 |
| AdaBoost | 79.7% | 0.42 |
| Linear SVM (SGD) | 79.2% | 0.41 |
| Naive Bayes | 66.2% | 0.28 |

![Model accuracy comparison](images/model_accuracy.png)

> **Note on metrics:** only ~16% of days are rainy, so a model that always says "dry" would already score ~84% accuracy. That's why precision for the rainy class is reported alongside accuracy, and why the training data was balanced with SMOTE. The tree ensembles (Extra Trees, Random Forest) are the only models that clearly beat that baseline.

![Confusion matrix of the best model](images/confusion_matrix_best.png)

---

## Data

- **130,230 daily records** (1990–2025) for 10 locations: Karachi, Hyderabad, Jamshoro, Thatta, Gharo, Larkana, Nawabshah, Mirpur Khas, Lasbela and Quetta
- 21 weather features, including temperature (avg/min/max/range), dew point, humidity, wind speed, UV index, solar radiation and precipitation

![Yearly temperature trend](images/temperature_trend.png)

## Pipeline

1. **Cleaning:** replaced the `-999` missing-value code with NaN, dropped columns with >80% missing data, filled the rest with column medians (more robust than means for weather outliers)
2. **EDA:** yearly trend charts per city for temperature, precipitation, humidity, wind and UV
3. **Target:** `Rain_Target = 1` if corrected precipitation > 0.1 mm, else 0
4. **Features:** location label-encoded, day-of-year and year kept as seasonal signals
5. **Imbalance:** train/test split *first*, then **SMOTE** applied only to the training set (87,882 dry vs 16,302 rainy → balanced), so no synthetic data leaks into the test set
6. **Scaling:** `StandardScaler` fitted on training data only
7. **Training and evaluation:** 10 models compared on accuracy, precision and confusion matrices
8. **Export:** models, scaler, encoder and metrics saved with joblib for the app

## Streamlit app

Three tabs:
- **Analytics:** interactive climate trend charts by city
- **Predict Rain:** enter weather values, pick a model, get a rain/no-rain prediction
- **Model Comparison:** accuracy and metrics for all models

## Run it

```bash
# 1. Run the notebook (Google Colab recommended): Runtime → Run all
#    It generates cleaned_lac_data.csv and a streamlit_assets/ folder (models + metrics)

# 2. Install dependencies
pip install streamlit pandas numpy plotly scikit-learn xgboost joblib

# 3. Put app.py, cleaned_lac_data.csv and streamlit_assets/ in the same folder, then:
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Project structure

```
├── Analysis of Rainfall Prediction.ipynb   # cleaning, EDA, training, evaluation
├── app.py                                  # Streamlit web app
├── lac data.csv                            # raw dataset
└── images/                                 # charts used in this README
```
