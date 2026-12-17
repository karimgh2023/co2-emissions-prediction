# 🚗 Predicting car CO2 emissions from specifications

Can we estimate how much CO2 a car emits **before it is tested**, from its specifications only (engine, class, transmission, fuel)?

Using the official Canadian fuel consumption ratings (≈11,400 cars, model years 2015-2026), a Random Forest predicts the CO2 of **unseen 2026 models within ±11 g/km on average (R² = 0.94)**, against ±54 g/km for a naive baseline.

This project follows my internship at GILE (2026), where I built a dashboard analysing the CO2 emissions of employee transport: there I *measured* emissions, here I *predict* them.

![Predicted vs actual](reports/figures/pred_vs_actual_specs.png)

## Results

Test set = **all 2026 models** (613 cars the model never saw). Models are selected on 5-fold cross-validation over 2015-2025, never on the test set.

| Features | Model | CV MAE (g/km) | 2026 test MAE (g/km) | 2026 test R² |
|---|---|---|---|---|
| Specs only | Ridge (linear) | 18.2 | 23.4 | 0.783 |
| Specs only | **Random Forest** | **10.1** | **11.0** | **0.935** |
| Specs only | Gradient Boosting | 10.9 | 13.3 | 0.920 |
| Specs + fuel consumption | Random Forest | 1.0 | 0.9 | 0.998 |
| Baseline: always predict the mean | | | 54.4 | |

![Model comparison](reports/figures/model_comparison.png)

## Key findings

- **CO2 is physically tied to fuel consumption**: every litre per 100 km adds ≈23.4 g/km for gasoline, ≈26.9 for diesel and ≈16.4 for E85. With consumption as input, the problem is trivial (R² 0.998), so the real task is predicting from **specs only**.
- **Engine size is by far the main driver**, then transmission type, vehicle class and make.
- **Non-linear models win**: Random Forest halves the error of the linear model, because effects interact (e.g. a big engine matters more in a pickup than in a compact).
- The average CO2 of new models **rose from 247 g/km (2015) to 260 g/km (2022)** before slowly falling, in line with the shift to larger vehicles.
- Errors are largest for **subcompacts (≈20 g/km)** and **standard pickup trucks (≈14 g/km)**, two classes that mix very different cars (city cars and sports cars; work trucks and heavy-duty engines), and smallest for minicompacts and small pickups (≈4-5 g/km).

![Error by class](reports/figures/error_by_class_specs.png)

![Feature importance](reports/figures/feature_importance_specs.png)

> Note: `model_year` shows zero importance only because every test car is from 2026 (a constant in the test set).

## Project structure

```
├── data/raw/                 Official CSV files (Natural Resources Canada)
├── notebooks/
│   └── 01_exploration.ipynb  Data exploration with charts
├── src/
│   ├── data.py               Loading, cleaning, feature engineering
│   └── train.py              Cross-validation, model comparison, 2026 test, figures
├── app.py                    Streamlit demo: enter specs, get predicted CO2
├── reports/                  metrics.json and figures
└── models/                   Trained models (created by train.py, not in git)
```

## Method

1. **Cleaning**: merged the yearly files, removed duplicates and the single natural-gas car.
2. **Feature engineering**: split transmission codes into type and number of gears (`AS8` → automatic with select shift, 8 gears; `AV` → continuously variable, 0 gears).
3. **Validation**: time-based split (train 2015-2025, test 2026) to mimic real use on new models, plus 5-fold cross-validation for model selection.
4. **Models**: Ridge regression (one-hot + scaling), Random Forest, Histogram Gradient Boosting, all in scikit-learn pipelines.
5. **Interpretation**: permutation importance on the test set, error by vehicle class.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python src/train.py             # ≈1 min: trains, evaluates, saves models and figures
streamlit run app.py            # opens the demo in the browser
```

## Data

[Fuel consumption ratings](https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64), Natural Resources Canada. Contains information licensed under the Open Government Licence – Canada.

## Author

Mohamed Karim Ghammam · Data Science & AI engineering student · [LinkedIn](https://www.linkedin.com/in/ghammam-med-karim/)
