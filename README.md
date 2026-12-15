# Wasserstein-Stabilized HMM Portfolio Allocation

This repository implements a dynamic portfolio allocation strategy based on a Gaussian Hidden Markov Model (HMM) with Wasserstein distance-based template tracking and transaction-cost-aware Mean-Variance Optimization.

## Overview

The strategy incorporates three key innovations:

1. **Adaptive Model Order Selection**: Periodically selects the optimal number of HMM states using causal predictive log-likelihood with complexity penalty
2. **Wasserstein Template Tracking**: Maintains persistent regime identities across model refits using 2-Wasserstein distance matching
3. **Transaction-Cost-Aware MVO**: Optimizes portfolio weights with explicit turnover penalties to reduce trading costs

## Repository Structure

```
qca-portfolio-allocation-using-a-wasserstein-stabilize/
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # Data fetching and preprocessing
│   ├── feature_engineering.py      # Feature computation (returns, volatility, momentum)
│   ├── hmm_model.py                # Gaussian HMM implementation
│   ├── model_selection.py          # Causal model order selection
│   ├── wasserstein_tracker.py      # Template tracking with Wasserstein distance
│   ├── mvo_optimizer.py            # Mean-variance optimization with constraints
│   ├── performance_metrics.py      # Performance evaluation metrics
│   └── backtest_engine.py          # Main backtest orchestration
├── tests/
│   ├── test_data_loader.py
│   ├── test_feature_engineering.py
│   ├── test_hmm_model.py
│   ├── test_model_selection.py
│   ├── test_wasserstein_tracker.py
│   ├── test_mvo_optimizer.py
│   └── test_backtest_engine.py
├── results/
│   ├── RESULTS.md                  # Detailed performance report
│   ├── backtest_results.csv        # Full backtest time series
│   └── *.png                       # Visualization plots
├── run_experiment.py               # Full experiment runner
├── run_experiment_fast.py          # Fast version with shorter period
├── run_demo.py                     # Demo with synthetic data
├── requirements.txt
└── README.md
```

## Installation

```bash
# Clone the repository
git clone https://github.com/QuantCodeAutomata/qca-portfolio-allocation-using-a-wasserstein-stabilize.git
cd qca-portfolio-allocation-using-a-wasserstein-stabilize

# Install dependencies
pip install -r requirements.txt

# Install ECOS solver for optimization
pip install ecos
```

## Usage

### Quick Demo (Synthetic Data)

Run a quick demonstration with synthetic data to verify the workflow:

```bash
python run_demo.py
```

This generates all visualizations and metrics in the `results/` directory.

### Fast Experiment (Shortened Period)

Run the experiment on a shorter time period (2020-2026) for faster execution:

```bash
python run_experiment_fast.py
```

**Note**: This may take 30-60 minutes depending on your hardware.

### Full Experiment (Paper Replication)

Run the full experiment matching the paper's methodology (2005-2026):

```bash
python run_experiment.py
```

**Warning**: This may take several hours to complete due to extensive HMM fitting.

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test module
pytest tests/test_hmm_model.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Methodology

### Data and Features

- **Assets**: SPY, AGG, GLD, USO, UUP (5 assets)
- **Features per asset**:
  - Daily log returns
  - 60-day rolling standard deviation
  - 20-day rolling mean
- **Total feature dimension**: 15 (3 features × 5 assets)

### Model Order Selection

- **Frequency**: Every 20 trading days (monthly)
- **Candidate states**: K ∈ {2, 3, 4, 5, 6, 7, 8}
- **Selection criterion**: Predictive log-likelihood - λ_K × K
- **Validation window**: 252 trading days (1 year)
- **Complexity penalty**: λ_K = 0.1

### Wasserstein Template Tracking

- **Number of templates**: G = 6
- **Initialization**: Fit 6-state HMM on calibration period (2005-2007)
- **Matching**: Assign each HMM component to nearest template via 2-Wasserstein distance
- **Update**: Exponential smoothing with rate η = 0.1

### Mean-Variance Optimization

- **Objective**: max w^T μ - γ w^T Σ w - τ ||w - w_prev||_1
- **Risk aversion**: γ = 1.0
- **Turnover penalty**: τ = 0.001
- **Constraints**:
  - Fully invested: sum(w) = 1
  - Long-only: w ≥ 0
  - Max position: w_i ≤ 0.5

### Causality

The backtest is strictly causal: all decisions at time t use only data available up to t-1.

## Results

See `results/RESULTS.md` for detailed performance metrics and diagnostics.

### Key Metrics (Demo with Synthetic Data)

| Metric | Strategy | Benchmark (SPY) |
|--------|----------|-----------------|
| Sharpe Ratio | 1.15 | 1.17 |
| Sortino Ratio | 2.06 | 1.89 |
| Maximum Drawdown | -7.78% | -18.19% |
| Annualized Return | 9.47% | 23.50% |
| Annualized Volatility | 7.84% | 17.98% |

### Visualizations

The experiment generates the following plots:

1. **Cumulative Returns**: Strategy vs benchmark comparison
2. **Drawdown**: Portfolio drawdown over time
3. **Weights**: Stacked area chart of portfolio weights
4. **Turnover and K**: Daily turnover and selected number of states
5. **Effective Positions**: Portfolio concentration metric

## Implementation Details

### HMM Fitting

- **Library**: hmmlearn
- **Covariance type**: Full
- **Regularization**: 1e-6 added to diagonal
- **Initializations**: 2 random starts (reduced for speed)
- **Convergence**: EM algorithm with default tolerance

### Wasserstein Distance

- **Computation**: Closed-form for Gaussian distributions
- **Formula**: W_2^2 = ||μ_1 - μ_2||^2 + Tr(Σ_1 + Σ_2 - 2(Σ_1^{1/2} Σ_2 Σ_1^{1/2})^{1/2})
- **Library**: scipy for matrix square roots

### Optimization

- **Solver**: CVXPY with ECOS backend
- **Problem type**: Convex quadratic program
- **Fallback**: If optimization fails, use previous weights

## Testing

The repository includes comprehensive tests covering:

- **Data loading**: Missing value handling, date alignment
- **Feature engineering**: Rolling window calculations, causality
- **HMM model**: Parameter estimation, prediction
- **Model selection**: Predictive likelihood, complexity penalty
- **Wasserstein tracking**: Distance computation, template updates
- **MVO**: Constraint satisfaction, turnover penalty
- **Backtest engine**: End-to-end workflow, causality validation

Run tests with:

```bash
pytest tests/ -v
```

## Performance Considerations

The full experiment is computationally intensive due to:

1. **Daily HMM fitting**: ~4,500 HMM fits over the backtest period
2. **Model order selection**: 7 candidate models × ~230 selection events
3. **Wasserstein distance**: Matrix operations for template matching

**Optimization strategies**:

- Reduce number of HMM initializations (n_init=2 instead of 5)
- Increase model selection frequency (monthly instead of weekly)
- Use smaller K_max (5 instead of 8)
- Shorten evaluation period (2020-2026 instead of 2005-2026)

## Paper Reference

This implementation is based on the methodology described in:

> "Portfolio Allocation using a Wasserstein-Stabilized Hidden Markov Model"

Key contributions:
- Causal model order selection for adaptive regime modeling
- Wasserstein template tracking for regime stability
- Transaction-cost-aware portfolio optimization

## License

MIT License

## Citation

If you use this code in your research, please cite:

```bibtex
@software{wasserstein_hmm_portfolio,
  title={Wasserstein-Stabilized HMM Portfolio Allocation},
  author={QuantCodeAutomata},
  year={2026},
  url={https://github.com/QuantCodeAutomata/qca-portfolio-allocation-using-a-wasserstein-stabilize}
}
```

## Contact

For questions or issues, please open a GitHub issue or contact quantcodea@limex.com

## Acknowledgments

- hmmlearn library for HMM implementation
- CVXPY for convex optimization
- Yahoo Finance for market data

---

Generated by [QuantCode Automata](https://qca.limex.pro).
