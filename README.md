# US Sector Equal-Weight Portfolio – Streamlit app

2270 Financial Modeling, Nova SBE 

**Group AY:** Eline Høgh, Jakob Kalvatn, Mathias Riborg Lona, Siri Louise Lien, Andreas Møbius, Peter Rundtom Brudeli

An interactive version of our group assignment: an equal-weight (1/n) portfolio of the 11 US Select Sector SPDR ETFs for a young pension saver, compared with the S&P 500 Total Return index.

**Live app:** https://fmsector.streamlit.app/

## What the user can change
- Rebalancing frequency (monthly, quarterly, annual)
- Transaction cost (% of traded value)
- Sample period
- Pension projection: yearly saving, years until retirement, glide path length and equity share at retirement

The app shows cumulative performance and drawdowns against the benchmark, the performance measures (return, volatility, Sharpe ratio, beta, alpha, information ratio, maximum drawdown), the portfolio weights over time and a Monte Carlo projection with and without a glide path.

## Consistency with the notebook
The backtest, performance measures and Monte Carlo use the same functions and assumptions as our Colab notebook (`backtest_equal_weight`, `perf_stats`, glide-path simulation with seed 2270). With the default settings (quarterly rebalancing, 0.10% cost, 1999–2025, USD 6,000 a year for 40 years, 5-year glide path to 50% equity) the app reproduces the numbers in the prospectus.

## Data
Monthly adjusted prices from Yahoo Finance via `yfinance`: the sector ETFs, `^SP500TR` (benchmark), `^IRX` (3-month T-bill, risk-free rate) and `AGG` (bonds, for the glide path). All figures in USD, before taxes.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py` – the app
- `requirements.txt` – Python packages
- `README.md` – this file
