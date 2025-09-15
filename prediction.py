# pip install yfinance scikit-learn numpy pandas art

import yfinance as yf
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import numpy as np
import pandas as pd
from art import text2art

# --------------------- Data Download ---------------------
print("Downloading hourly BTC-USD data (~2 years)...")
bitcoin = yf.download(
    "BTC-USD",
    period="730d",     # ~2 роки даних (обмеження Yahoo для 1h)
    interval="1h",     # погодинні свічки
    auto_adjust=True,  # для крипти не критично, але ок
    progress=False
)

if bitcoin.empty or len(bitcoin) < 400:
    raise RuntimeError("Недостатньо даних для тренування. Збільш period або перевір з'єднання.")

print(f"Downloaded {len(bitcoin)} rows. Last ts: {bitcoin.index[-1]}")
print("Training...\n")

# --------------------- Helper: train one LR model ---------------------
def train_one_target(df_base: pd.DataFrame, target_col: str, shift_steps: int = -1):
    """
    Готує датафрейм, зміщує ціль на shift_steps (за замовчуванням -1 год),
    розділяє на train/test (без перемішування), навчає LinearRegression,
    повертає (df_with_pred, model, test_metrics_dict).
    """
    df = df_base.copy()
    df["Prediction"] = df[target_col].shift(-1)  # прогноз наступної години
    df = df.dropna()

    X = np.array(df.drop(columns=["Prediction"]))
    y = np.array(df["Prediction"])

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = LinearRegression()
    model.fit(x_train, y_train)

    # In-sample predictions for convenience
    df[f"Predicted_{target_col}"] = model.predict(np.array(df.drop(columns=["Prediction"])))

    # Metrics on chronological test
    y_pred_test = model.predict(x_test)
    mae = metrics.mean_absolute_error(y_test, y_pred_test)
    mse = metrics.mean_squared_error(y_test, y_pred_test)
    rmse = mse ** 0.5  # без параметра squared
    r2 = metrics.r2_score(y_test, y_pred_test)

    metrics_dict = {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}
    return df, model, metrics_dict

# --------------------- Train three models: Close, High, Low ---------------------
base = bitcoin.copy().dropna()

df_close, model_close, met_close = train_one_target(base, "Close")
df_high,  model_high,  met_high  = train_one_target(base, "High")
df_low,   model_low,   met_low   = train_one_target(base, "Low")

# --------------------- Print metrics ---------------------
def print_metrics(title, m):
    print(f"{title} metrics (chronological test):")
    print(f"  MAE : {m['MAE']:,.2f}")
    print(f"  MSE : {m['MSE']:,.2f}")
    print(f"  RMSE: {m['RMSE']:,.2f}")
    print(f"  R^2 : {m['R2']:.4f}\n")

print_metrics("CLOSE", met_close)
print_metrics("HIGH ", met_high)
print_metrics("LOW  ", met_low)

# --------------------- Next-hour predictions ---------------------
# Беремо останнє in-sample значення для кожної цілі — це прогноз на наступну годину
pred_close_1h = df_close["Predicted_Close"].iloc[-1]
pred_high_1h  = df_high["Predicted_High"].iloc[-1]
pred_low_1h   = df_low["Predicted_Low"].iloc[-1]

print("============== NEXT HOUR PREDICTIONS ==============")
print(f"Predicted CLOSE (t+1h): {pred_close_1h:,.2f} USD")
print(f"Predicted HIGH  (t+1h): {pred_high_1h:,.2f} USD  ← верхня межа")
print(f"Predicted LOW   (t+1h): {pred_low_1h:,.2f} USD  ← нижня межа")
print("===================================================")

# (опціонально) також можна показати 7h/24h для CLOSE:
try:
    pred_close_7h  = df_close["Predicted_Close"].iloc[-7]
    pred_close_24h = df_close["Predicted_Close"].iloc[-24]
    print(f"\nExtra (from in-sample series):")
    print(f"Predicted CLOSE in 7h : {pred_close_7h:,.2f} USD")
    print(f"Predicted CLOSE in 24h: {pred_close_24h:,.2f} USD")
except IndexError:
    pass

input("\nPress ENTER to exit")
