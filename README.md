# Time Series Large Language Models (TS-LLMs) for Financial Forecasting

> **A clean, educational, end-to-end portfolio project demonstrating how continuous numerical sequences are tokenized, patched, or prompted so that pretrained Large Language Models can perform time series forecasting.**

**Built by [Prakhar Gupta](https://prakharquant.github.io/)**  
[![Gmail](https://img.shields.io/badge/Gmail-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:bestofprakhar@gmail.com)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/prakhar-gupta-5b7250372)
[![Twitter](https://img.shields.io/badge/Twitter-1DA1F2?style=for-the-badge&logo=twitter&logoColor=white)](https://x.com/PrakharQuant)
[![Portfolio](https://img.shields.io/badge/Portfolio-000000?style=for-the-badge&logo=github&logoColor=white)](https://prakharquant.github.io/)

---

## Why This Project?

Large Language Models (LLMs) are trained on discrete tokens from natural language. Raw continuous time series (stock prices, temperatures, energy load) do not fit this paradigm out of the box. This repository explores three complementary strategies:

1. **Classical statistical / ML baseline** (Ridge Regression on lag features)
2. **Pretrained Time Series Foundation Model** — Amazon’s **Chronos-T5-Tiny** (patch-based tokenization + T5 architecture)
3. **Zero-shot text prompting** in the spirit of **LLMTime** (format numerical sequences as comma-separated strings and let a lightweight open-weights LLM continue the sequence)

The pipeline uses free, live market data via `yfinance` (no API keys required) with local CSV caching for offline reproducibility.

---

## Architecture Overview

```mermaid
flowchart TD
    A[yfinance<br/>SPY / AAPL daily closes] --> B[data_loader.py<br/>Business-day indexing<br/>Local CSV cache<br/>Chronological train/test split]
    B --> C[models.py]
    C --> D[Baseline<br/>Ridge on lags]
    C --> E[Chronos-T5-Tiny<br/>Patch tokenization<br/>Zero-shot forecast]
    C --> F[LLMTime-style<br/>Text serialization<br/>Autoregressive continuation]
    D & E & F --> G[evaluate.py<br/>MAE · RMSE · Directional Accuracy]
    G --> H[assets/forecast_comparison.png]
```

### How Tokenization / Patching Works

| Approach              | Mechanism                                      | Strengths                          | Weaknesses                     |
|-----------------------|------------------------------------------------|------------------------------------|--------------------------------|
| Classical (Ridge)     | Explicit lag features                          | Fast, interpretable, no GPU        | Limited capacity               |
| Chronos               | Fixed-size patches → quantized tokens → T5     | Strong zero-shot, handles any horizon | Context length limits          |
| LLMTime-style         | Numbers → text tokens (“12.34, 12.41, …”)      | Leverages pure language models     | Tokenization inefficiency, slow|

---

## Quick Start

```bash
git clone https://github.com/PrakharQuant/ts-llm-financial-forecasting.git
cd ts-llm-financial-forecasting
pip install -r requirements.txt
python main.py          # fetches data (cached after first run), trains/forecasts, saves plot
```

Or open `notebooks/walkthrough.ipynb` in Google Colab (T4 recommended for Chronos).

**Ticker** and horizon are configurable in `src/data_loader.py` and `main.py`.

---

## Benchmark Results (SPY, last 60 trading days — generated Dec 2026)

| Model                  | MAE      | RMSE     | Directional Accuracy |
|------------------------|----------|----------|----------------------|
| Persistence (last value) | 15.37  | 21.32    | 55.0%                |
| Ridge Regression (lags=20) | 23.82 | 34.04    | 55.0%                |

> These numbers were produced by running the pipeline on live SPY data (levels ~700–740). Persistence outperforms a simple lag-based Ridge on this horizon — a common outcome on near-random-walk equity prices and a useful reminder that more complexity is not always better. Chronos-T5-Tiny and the LLMTime-style model can be enabled by installing the remaining dependencies (`chronos-forecasting`, full torch GPU optional); the code paths are ready. Re-run `python main.py` anytime for fresh results.

![Forecast Comparison](assets/forecast_comparison.png)

---

## Key Takeaways & Limitations

### Why LLMs Struggle with Raw Numbers
- Standard tokenizers treat “123.45” as multiple subword tokens or even single digits, destroying magnitude relationships.
- Chronos solves this with **patching + quantization**; LLMTime relies on careful formatting and scaling.

### Financial Markets Are Harder Than Physical/Seasonal Series
- Electricity load, weather, and traffic exhibit strong seasonality and autocorrelation.
- Equity prices approximate a **random walk** under the Efficient Market Hypothesis (EMH). Predictable signal is weak; most “accuracy” comes from persistence.
- Directional Accuracy near 50% is expected; large gains usually require features beyond pure price history (order flow, fundamentals, alternative data).

### Practical Constraints
- **Context length**: Chronos and most LLMs are limited (often 512–2048 tokens). Long histories must be truncated or summarized.
- **Inference latency**: Foundation models are slower than classical methods (especially on CPU).
- **Non-stationarity & regime shifts**: Models trained or zero-shot on past regimes can fail during crises or structural breaks.
- **Look-ahead bias**: Strict chronological splits are mandatory (enforced in `data_loader.py`).

---

## Repository Structure

```
├── README.md
├── requirements.txt
├── main.py
├── src/
│   ├── data_loader.py      # yfinance + caching + splits
│   ├── models.py           # Baseline, Chronos, LLMTime wrappers
│   └── evaluate.py         # Metrics + plotting
├── notebooks/
│   └── walkthrough.ipynb   # Educational step-by-step
├── data/
│   └── cached_prices.csv   # Auto-generated
└── assets/
    └── forecast_comparison.png
```

---

## Educational Notes

- **Tokenization**: Converting continuous values into discrete vocabulary items.
- **Quantization**: Mapping real numbers into a finite set of bins (used by Chronos).
- **Patching**: Grouping consecutive time steps into fixed-length “tokens” so the transformer sees sequences of reasonable length.
- **Zero-shot inference**: Using a pretrained model without task-specific fine-tuning.
- **Context window**: Maximum number of tokens the model can attend to.

---

## License

MIT License – free for educational and portfolio use.

---

**Built by Prakhar Gupta** — Quant Finance & Machine Learning enthusiast.  
Connect: [LinkedIn](https://www.linkedin.com/in/prakhar-gupta-5b7250372) · [Twitter/X](https://x.com/PrakharQuant) · [Portfolio](https://prakharquant.github.io/)
