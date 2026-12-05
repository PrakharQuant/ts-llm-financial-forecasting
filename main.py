"""
End-to-end runner: fetch data → fit/forecast with all models → evaluate → plot.

Usage:
    python main.py
"""

import pandas as pd
import numpy as np
from src.data_loader import fetch_or_load_prices, chronological_split
from src.models import RidgeBaseline, ChronosForecaster, LLMTimeForecaster
from src.evaluate import evaluate_forecasts, plot_forecasts


def main(ticker: str = "SPY", test_horizon: int = 60, run_llm: bool = True):
    print("=" * 60)
    print("TS-LLM Financial Forecasting Demo")
    print("Built by Prakhar Gupta")
    print("=" * 60)

    # 1. Data
    prices = fetch_or_load_prices(ticker=ticker)
    train, test = chronological_split(prices, test_size=test_horizon)
    last_train_value = train.iloc[-1]

    forecasts = {}

    # 2. Baseline
    print("\n[1/3] Fitting Ridge baseline...")
    ridge = RidgeBaseline(lags=20)
    ridge.fit(train)
    forecasts["Ridge Regression"] = ridge.predict(train, test_horizon)

    # 3. Chronos
    print("\n[2/3] Running Chronos-T5-Tiny (zero-shot)...")
    try:
        chronos = ChronosForecaster(model_name="amazon/chronos-t5-tiny")
        forecasts["Chronos-T5-Tiny"] = chronos.predict(train, test_horizon)
    except Exception as e:
        print(f"[Chronos] Failed: {e}")
        forecasts["Chronos-T5-Tiny"] = np.full(test_horizon, last_train_value)  # fallback

    # 4. LLMTime-style
    if run_llm:
        print("\n[3/3] Running LLMTime-style (GPT-2 text continuation)...")
        try:
            llm = LLMTimeForecaster(model_name="gpt2")
            forecasts["LLMTime (GPT-2)"] = llm.predict(train, test_horizon)
        except Exception as e:
            print(f"[LLMTime] Failed: {e}")
            forecasts["LLMTime (GPT-2)"] = np.full(test_horizon, last_train_value)
    else:
        print("\n[3/3] Skipping LLMTime (set run_llm=True to enable)")

    # 5. Evaluate
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    results = evaluate_forecasts(test, forecasts)
    # Fix directional accuracy to use true last train value
    for i, name in enumerate(results["Model"]):
        y_true = test.values
        y_pred = forecasts[name]
        true_dir = np.sign(y_true - last_train_value)
        pred_dir = np.sign(y_pred - last_train_value)
        da = np.mean(true_dir == pred_dir) * 100
        results.loc[i, "Directional Accuracy (%)"] = round(da, 2)

    print(results.to_string(index=False))

    # 6. Plot
    plot_forecasts(
        train,
        test,
        forecasts,
        title=f"{ticker} Forecast Comparison (last {test_horizon} trading days)",
    )

    print("\nDone. See assets/forecast_comparison.png and the table above.")
    return results


if __name__ == "__main__":
    main()
