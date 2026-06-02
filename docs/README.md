# DeepStock v7

AI-Powered Stock Analysis — a 411K parameter neural network that predicts stock direction, return magnitude, and confidence across 6 time horizons (1d to 365d).

**Try it live:** [tycooncoder.github.io/deepstock](https://tycooncoder.github.io/deepstock/)

## Features

- **6 Horizon Predictions**: 1-day, 5-day, 30-day, 90-day, 180-day, 365-day
- **Multi-signal Output**: Direction (BUY/HOLD/SELL), return magnitude, and confidence per horizon
- **148-Dimensional Features**: Momentum, volatility, volume, fundamentals, and macro indicators
- **Novel Architecture**: FiLM conditioning + Group Attention + Gated Residual Blocks
- **Runs in Browser**: Full inference in vanilla JavaScript — no server needed

## Model Architecture

```
Input (148) → LayerNorm → FiLM(horizon+sector) → GroupAttention(4×37) → FiLM²
  → InputProj(148→128) → 4× GatedResidualBlock → 6× HorizonHead
```

Each HorizonHead outputs:
- **Direction** (3-class: SELL/HOLD/BUY)
- **Return Magnitude** (predicted % return)
- **Confidence** (0–1 sigmoid)

## Training

- **Dataset**: 500K samples, 690 tickers, 10 years of data
- **Loss**: Focal loss (γ=2.0) for direction + MSE for return + BCE for confidence
- **Best Epoch**: 38 (composite score: 0.574)

| Horizon | Direction Accuracy | Return MAE |
|---------|-------------------|------------|
| 1d      | 55.8%             | 2.1%       |
| 5d      | 49.5%             | 3.9%       |
| 30d     | 49.2%             | 9.0%       |
| 90d     | 54.6%             | 15.3%      |
| 180d    | 58.1%             | 22.0%      |
| 365d    | 62.2%             | 35.6%      |

## Disclaimer

This is a research project and educational tool. It is **not** financial advice. The model's predictions should not be used to make actual investment decisions.
