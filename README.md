# Computational Finance Portfolio Optimization

Python-based computational finance project comparing portfolio allocations built from a standard sample covariance matrix and a CAPM-implied covariance matrix.

The project covers data cleaning, return construction, CAPM estimation, constrained portfolio optimization, out-of-sample evaluation and a shrinkage extension.

![Portfolio weights](outputs/portfolio_weights.png)

## Project Overview

The goal was to evaluate whether CAPM-implied covariance estimates improve portfolio allocation compared with a standard sample covariance approach.

The analysis uses a synthetic dataset with five stocks, one market index and annual risk-free rates. Portfolio weights are estimated in-sample and then evaluated out-of-sample with fixed weights.

## Business / Analytical Questions

- How do sample covariance and CAPM-implied covariance matrices affect portfolio allocation?
- Which portfolio construction method performs better in-sample and out-of-sample?
- How do binding constraints change optimal portfolio weights?
- Does shrinkage improve realized performance in this setting?

## Methodology

- Loaded and cleaned a 523-row dataset containing five stocks, one market index and annual risk-free rates.
- Removed one duplicated date and interpolated two isolated missing prices.
- Computed daily simple returns and daily excess returns.
- Split the data into an in-sample estimation window and an out-of-sample evaluation window.
- Estimated CAPM regressions for each stock to obtain alphas, betas and residual variances.
- Built both sample covariance and CAPM-implied covariance matrices.
- Optimized constrained portfolios under no-short-selling, full-investment and 50% maximum-weight constraints.
- Compared Equal-Weight, Minimum-Variance and Maximum-Sharpe portfolios.
- Tested out-of-sample robustness using fixed in-sample weights.
- Added a shrinkage extension between sample and CAPM covariance estimates.

## Key Results

- Maximum-Sharpe portfolios achieved the strongest in-sample efficiency, with an annual Sharpe ratio around 1.17.
- Out-of-sample, the Minimum-Variance portfolio based on the sample covariance matrix achieved the highest realized Sharpe ratio.
- CAPM-implied and sample covariance results were very similar, suggesting the dataset behaves close to a single-factor structure.
- Binding constraints materially affected portfolio behavior, especially the 50% upper cap on SafeUtilities and the 0% floor on DeltaEnergy.
- Shrinkage added limited value in this specific dataset, while remaining useful in larger real-world portfolios.

![Out-of-sample Sharpe](outputs/out_of_sample_sharpe.png)

## Final Recommendation

The recommended portfolio is the Minimum-Variance portfolio based on the sample covariance matrix, because it offered the best balance between simplicity, robustness and out-of-sample risk-adjusted performance.

## Tools & Technologies

- Python
- pandas
- NumPy
- SciPy
- Matplotlib
- Jupyter Notebook
- CAPM
- Portfolio Optimization
- Risk / Return Analysis

## Repository Structure

```text
notebooks/       Reproducible Jupyter notebook
src/             Standalone Python script to regenerate outputs
data/            Input dataset
outputs/         Generated tables and figures
presentation/    Final presentation deck
docs/            Contribution statement and project context
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the full analysis from the repository root:

```bash
python src/analysis.py
```

Or open the notebook:

```bash
jupyter notebook notebooks/computational-finance-analysis.ipynb
```

## Project Context

Academic group project developed for Computational Finance.

My contribution focused on programming tasks 7-9 and the final presentation, covering portfolio optimization, binding-constraint analysis, out-of-sample evaluation and interpretation of results.

See `docs/CONTRIBUTION_STATEMENT.md` for the original contribution split.

## Notes

This project uses a synthetic academic dataset. Results should be interpreted as a methodological portfolio optimization exercise rather than investment advice.
