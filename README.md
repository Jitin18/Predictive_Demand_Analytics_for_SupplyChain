# Supply Chain Demand Forecasting (Streamlit)

Lightweight, local-first demand forecasting workspace. Upload one or more CSV files, compare several models and
visualize the best forecast in Streamlit.

## Quick start

```bash
git clone https://github.com/Jitin18/Predictive_Demand_Analytics_for_SupplyChain.git
cd Predictive_Demand_Analytics_for_SupplyChain

# The app imports its modules from a `src` package, so move them there once
mkdir src
mv __init__.py data.py evaluation.py features.py models.py utils.py src/

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## CSV format

- Required: one date column (daily, weekly, etc.) and one numeric demand column. You pick both in the app.
- Other columns are ignored.

Example:

```csv
date,demand
2025-01-01,120
2025-01-02,135
2025-01-03,128
```

The dataset needs more rows than the holdout horizon (default: 14 periods). Use a considerably longer history so the
lag-based and Prophet models have enough data to train on.

When you upload several files, you can combine them in one of two ways:

- **Concatenate:** stack rows, for files with the same columns (for example, different time periods).
- **Merge by date:** join columns, for files with different metrics on the same dates.

## Models

- Naive last-value baseline
- Moving average baseline (configurable window)
- XGBoost regressor with lag and calendar features
- Prophet (can be switched off in the sidebar)

Each model is evaluated on a holdout of the last N periods. The app shows MAE and MAPE (as a fraction) for each,
picks the best model by MAE and plots its forecast against the actual values.

## Project layout

Files as stored in this repository (Quick start moves the modules into `src/`):

- `app.py`: Streamlit UI
- `data.py`: CSV loading and merging
- `features.py`: calendar and lag feature builders
- `models.py`: model wrappers
- `evaluation.py`: model evaluation and selection
- `utils.py`: date handling, train/test split and MAPE
- `requirements.txt`: Python dependencies

## License

[GNU GPL v3](LICENSE)
