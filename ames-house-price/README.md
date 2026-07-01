# Ames House Price Predictor

A machine-learning project that predicts house sale prices from the [Ames, Iowa housing dataset](https://www.kaggle.com/datasets/prevek18/ames-housing-dataset), wrapped in an interactive desktop app.

The model is a Gradient Boosting regressor achieving **Test R² ≈ 0.94** (typical error ~$15,000). Because the Ames data covers 2006–2010 sales, predictions are also scaled by a ×1.94 FHFA House Price Index factor to approximate present-day values.

## What's inside

| File | What it is |
|------|-----------|
| `house_price_app.py` | The desktop app (two modes — see below) |
| `Ames_Regression_Project.ipynb` | The full analysis notebook: cleaning, feature engineering, model comparison, cross-validation, and model export |
| `AmesHousing.csv` | The raw dataset |
| `requirements.txt` | Python dependencies |

## The app has two modes

**🏠 Estimate My Home** — set sliders for square footage, quality, age, neighborhood, etc., and get a predicted price with an honest confidence range.

**🎯 Guess the Price** — the app shows a real house from the held-out test set; you guess its price and get scored, then see whether you beat the model's own prediction.

## How to run it

You need **Python 3.9 or newer**. Then:

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/ames-house-price.git
cd ames-house-price

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
python house_price_app.py
```

A window will open. On first launch it trains the model (~10–15 seconds) and caches it to `ames_model.joblib`, so every launch after that starts instantly.

### Linux note

If you get `ModuleNotFoundError: No module named 'tkinter'`, install it with:

```bash
sudo apt-get install python3-tk
```

(tkinter ships with Python on Windows and macOS, so this is only needed on some Linux setups.)

## The notebook

Open `Ames_Regression_Project.ipynb` in Jupyter or VS Code to see the full analysis — data cleaning, the math behind ordinary least squares, model comparison across five algorithms, 5-fold cross-validation, feature importance, and the price-inflation adjustment.

## Tech stack

Python · scikit-learn · pandas · NumPy · tkinter · joblib
