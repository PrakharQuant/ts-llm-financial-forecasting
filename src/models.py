"""
Modular model wrappers for:
1. Classical baseline (Ridge Regression on lag features)
2. Pretrained Time Series Foundation Model (Amazon Chronos-T5-Tiny)
3. Zero-shot text-prompting approach inspired by LLMTime
"""

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from typing import Optional

# Chronos
try:
    from chronos import ChronosPipeline
    CHRONOS_AVAILABLE = True
except ImportError:
    CHRONOS_AVAILABLE = False
    print("[models] chronos-forecasting not installed. Chronos wrapper will be unavailable.")

# Transformers for LLMTime-style
from transformers import AutoTokenizer, AutoModelForCausalLM


class RidgeBaseline:
    """
    Simple Ridge Regression using lag features.
    Fast, interpretable classical baseline. Runs entirely on CPU.
    """

    def __init__(self, lags: int = 20, alpha: float = 1.0):
        self.lags = lags
        self.model = Ridge(alpha=alpha)
        self.scaler = StandardScaler()

    def _create_lag_features(self, series: pd.Series) -> tuple:
        values = series.values
        X, y = [], []
        for i in range(self.lags, len(values)):
            X.append(values[i - self.lags : i])
            y.append(values[i])
        return np.array(X), np.array(y)

    def fit(self, train_series: pd.Series):
        X, y = self._create_lag_features(train_series)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        return self

    def predict(self, train_series: pd.Series, horizon: int) -> np.ndarray:
        """Recursive multi-step forecast."""
        history = list(train_series.values[-self.lags :])
        forecasts = []
        for _ in range(horizon):
            X = np.array(history[-self.lags :]).reshape(1, -1)
            X_scaled = self.scaler.transform(X)
            pred = self.model.predict(X_scaled)[0]
            forecasts.append(pred)
            history.append(pred)
        return np.array(forecasts)


class ChronosForecaster:
    """
    Wrapper around Amazon Chronos-T5-Tiny (or Small).
    Uses patch-based tokenization + T5 encoder-decoder for zero-shot forecasting.
    Recommended to run on GPU (Colab T4) for speed.
    """

    def __init__(self, model_name: str = "amazon/chronos-t5-tiny", device: Optional[str] = None):
        if not CHRONOS_AVAILABLE:
            raise ImportError("Install chronos-forecasting: pip install chronos-forecasting")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        print(f"[Chronos] Loading {model_name} on {device}...")
        self.pipeline = ChronosPipeline.from_pretrained(
            model_name,
            device_map=device,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        )

    def predict(self, train_series: pd.Series, horizon: int, num_samples: int = 20) -> np.ndarray:
        """
        Zero-shot forecast. Returns median of probabilistic samples.
        """
        context = torch.tensor(train_series.values, dtype=torch.float32)
        forecast = self.pipeline.predict(
            context,
            prediction_length=horizon,
            num_samples=num_samples,
        )
        # forecast shape: (num_samples, horizon)
        median_forecast = np.median(forecast.numpy(), axis=0)
        return median_forecast


class LLMTimeForecaster:
    """
    Lightweight implementation of the LLMTime idea:
    Format the numerical series as a comma-separated text string and
    let a causal language model continue the sequence.

    Uses a small open-weights model (default: gpt2) so it can run on CPU/Colab.
    Note: Full LLMTime papers used larger models (GPT-3/4, Llama). Results here
    are illustrative of the prompting technique rather than SOTA performance.
    """

    def __init__(self, model_name: str = "gpt2", max_context_tokens: int = 512):
        print(f"[LLMTime] Loading {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.eval()
        if torch.cuda.is_available():
            self.model = self.model.cuda()
        self.max_context_tokens = max_context_tokens

    def _series_to_text(self, series: pd.Series, precision: int = 2) -> str:
        """Serialize numbers as '12.34, 12.41, 12.55, ...' """
        formatted = [f"{v:.{precision}f}" for v in series.values]
        return ", ".join(formatted)

    def predict(self, train_series: pd.Series, horizon: int, temperature: float = 0.7) -> np.ndarray:
        """
        Generate continuation and parse numbers back.
        Truncates context to fit within token budget.
        """
        # Use recent history to stay within context
        recent = train_series.iloc[-200:]  # roughly safe for small models
        prompt = self._series_to_text(recent) + ", "

        inputs = self.tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        # Generate enough tokens for horizon numbers
        max_new = horizon * 12  # rough upper bound
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract the newly generated part
        continuation = generated[len(prompt):]

        # Parse numbers from continuation
        import re
        numbers = re.findall(r"-?\d+\.?\d*", continuation)
        forecasts = []
        for num_str in numbers[:horizon]:
            try:
                forecasts.append(float(num_str))
            except ValueError:
                continue

        # Pad if we didn't get enough numbers
        while len(forecasts) < horizon:
            forecasts.append(forecasts[-1] if forecasts else train_series.iloc[-1])

        return np.array(forecasts[:horizon])


# Convenience factory
def get_model(name: str, **kwargs):
    name = name.lower()
    if name == "ridge":
        return RidgeBaseline(**kwargs)
    elif name == "chronos":
        return ChronosForecaster(**kwargs)
    elif name in ("llmtime", "llm"):
        return LLMTimeForecaster(**kwargs)
    else:
        raise ValueError(f"Unknown model: {name}")
