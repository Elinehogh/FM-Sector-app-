"""
2270 Financial Modeling - Group AY
Equal-weight US sector ETF portfolio for a young pension saver.

The calculations below are the same functions as in the group's notebook
(backtest_equal_weight, perf_stats and the glide-path Monte Carlo), so the
default settings reproduce the numbers in the prospectus.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import streamlit as st
import yfinance as yf

# ---------------------------------------------------------------------------
# Fixed assumptions (identical to Section 1 of the notebook)
# ---------------------------------------------------------------------------
START, END = '1999-01-01', '2026-01-01'   # yfinance 'end' is exclusive -> last month Dec 2025
SECTORS = ['XLB', 'XLE', 'XLF', 'XLI', 'XLK', 'XLP', 'XLU', 'XLV', 'XLY', 'XLRE', 'XLC']
SECTOR_NAMES = {'XLB': 'Materials', 'XLE': 'Energy', 'XLF': 'Financials', 'XLI': 'Industrials',
                'XLK': 'Technology', 'XLP': 'Consumer Staples', 'XLU': 'Utilities',
                'XLV': 'Health Care', 'XLY': 'Consumer Discretionary',
                'XLRE': 'Real Estate', 'XLC': 'Communication Services'}
BENCHMARK, RF_TICKER, BOND = '^SP500TR', '^IRX', 'AGG'
PERIODS = 12
N_SIM = 10_000

st.set_page_config(page_title='US Sector Equal-Weight Portfolio', layout='wide')


# ---------------------------------------------------------------------------
# Data (downloaded once and cached for a day)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=24 * 3600, show_spinner='Downloading data from Yahoo Finance...')
def download_close(tickers):
    data = yf.download(list(tickers), start=START, end=END, interval='1mo',
                       auto_adjust=True, progress=False)
    close = data['Close']
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    if close.index.tz is not None:
        close.index = close.index.tz_localize(None)
    return close


# ---------------------------------------------------------------------------
# Strategy and performance functions (copied from the notebook)
# ---------------------------------------------------------------------------
def rebalance_flags(index, freq):
    if freq == 'M':
        flags = np.ones(len(index), dtype=bool)
    elif freq == 'Q':
        flags = np.isin(index.month, [1, 4, 7, 10])
    elif freq == 'A':
        flags = index.month == 1
    else:
        raise ValueError("freq must be 'M', 'Q' or 'A'")
    return pd.Series(flags, index=index)


def backtest_equal_weight(simple_rets, available, freq='Q', cost=0.0):
    flags = rebalance_flags(simple_rets.index, freq)
    w = pd.Series(0.0, index=simple_rets.columns)          # start in cash
    results, weights = [], []
    for i, t in enumerate(simple_rets.index):
        if i == 0 or flags.loc[t]:
            avail_t = available.loc[t]
            target = avail_t.astype(float) / avail_t.sum()
            turnover = (target - w).abs().sum()
            w = target
        else:
            turnover = 0.0
        weights.append(w.rename(t))
        r_t = simple_rets.loc[t].fillna(0.0)
        gross = float((w * r_t).sum())
        net = (1 - cost * turnover) * (1 + gross) - 1
        results.append({'date': t, 'gross': gross, 'net': net, 'turnover': turnover,
                        'n_funds': int((w > 0).sum())})
        w = w * (1 + r_t) / (1 + gross)                      # weights drift until next rebalancing
    return pd.DataFrame(results).set_index('date'), pd.DataFrame(weights)


def perf_stats(p, b, rf, periods=PERIODS):
    ex_p, ex_b = p - rf, b - rf
    reg = sm.OLS(ex_p.values, sm.add_constant(ex_b.values)).fit()
    alpha_m, beta = reg.params
    active = p - b
    te = active.std()
    growth = np.exp(p.cumsum())
    drawdown = growth / np.maximum(growth.cummax(), 1.0) - 1
    return pd.Series({
        'Annualised average return': periods * p.mean(),
        'CAGR': np.exp(periods * p.mean()) - 1,
        'Annualised volatility': np.sqrt(periods) * p.std(),
        'Sharpe ratio': np.sqrt(periods) * ex_p.mean() / ex_p.std(),
        'Beta': beta,
        'Alpha (annualised)': periods * alpha_m,
        'Alpha t-stat': reg.tvalues[0] if te > 1e-12 else np.nan,
        'Tracking error (annualised)': np.sqrt(periods) * te,
        'Information ratio': np.sqrt(periods) * active.mean() / te if te > 1e-12 else np.nan,
        'Max drawdown': drawdown.min(),
        'Growth of 1': growth.iloc[-1],
    })


PCT_ROWS = ['Annualised average return', 'CAGR', 'Annualised volatility', 'Alpha (annualised)',
            'Tracking error (annualised)', 'Max drawdown']


def format_stats(df):
    out = df.copy().astype(object)
    for r in df.index:
        out.loc[r] = [('–' if pd.isna(v) else (f'{v:.2%}' if r in PCT_ROWS else f'{v:.2f}'))
                      for v in df.loc[r]]
    return out


def simulate_wealth(returns, contribution):
    wealth = np.zeros_like(returns)
    w = np.zeros(returns.shape[0])
    for t in range(returns.shape[1]):
        w = (w + contribution) * (1 + returns[:, t])
        wealth[:, t] = w
    return wealth


# ---------------------------------------------------------------------------
# Sidebar: the assumptions the user can change
# ---------------------------------------------------------------------------
st.sidebar.header('Backtest settings')
freq_label = st.sidebar.radio('Rebalancing frequency', ['Monthly', 'Quarterly', 'Annual'], index=1)
freq = {'Monthly': 'M', 'Quarterly': 'Q', 'Annual': 'A'}[freq_label]
cost_pct = st.sidebar.slider('Transaction cost (% of traded value)', 0.0, 1.0, 0.10, 0.05)
start_year, end_year = st.sidebar.slider('Sample period (calendar years)', 1999, 2025, (1999, 2025))

st.sidebar.header('Pension projection')
contribution = st.sidebar.number_input('Yearly saving (USD)', 1_000, 50_000, 6_000, 500)
horizon = st.sidebar.slider('Years until retirement', 10, 50, 40)
glide_years = st.sidebar.slider('Glide path length (years before retirement)', 0, 15, 5)
final_equity = st.sidebar.slider('Equity share at retirement (%)', 0, 100, 50, 5) / 100

st.sidebar.caption('Default settings reproduce the numbers in the prospectus.')

# ---------------------------------------------------------------------------
# Data preparation (same steps as Section 2 of the notebook)
# ---------------------------------------------------------------------------
try:
    prices = download_close(tuple(SECTORS))[SECTORS]
    bench_px = download_close((BENCHMARK,))[BENCHMARK]
    irx = download_close((RF_TICKER,))[RF_TICKER]
    agg = download_close((BOND,))[BOND]
except Exception as e:
    st.error(f'Could not download data from Yahoo Finance ({e}). Please try again in a minute.')
    st.stop()

log_rets = np.log(prices).diff()
simple_rets = np.exp(log_rets) - 1
bench_log = np.log(bench_px).diff()
rf_log = np.log(1 + irx.ffill() / 100).shift(1) / PERIODS
available = prices.notna().shift(1, fill_value=False)

idx = (bench_log.dropna().index
       .intersection(rf_log.dropna().index)
       .intersection(available.index[available.any(axis=1)]))
idx = idx[(idx.year >= start_year) & (idx.year <= end_year)]
if len(idx) < 24:
    st.warning('Please choose a sample period of at least two years.')
    st.stop()

R, AV = simple_rets.loc[idx], available.loc[idx]
bench, rf = bench_log.loc[idx].rename('Benchmark'), rf_log.loc[idx].rename('rf')

res, W = backtest_equal_weight(R, AV, freq=freq, cost=cost_pct / 100)
ptf_net = np.log1p(res['net']).rename('Strategy (net)')
ptf_gross = np.log1p(res['gross']).rename('Strategy (gross)')

stats = pd.concat({'Strategy (net)': perf_stats(ptf_net, bench, rf),
                   'Strategy (gross)': perf_stats(ptf_gross, bench, rf),
                   'Benchmark': perf_stats(bench, bench, rf)}, axis=1)
turnover = res['turnover'].iloc[1:].sum() / (len(res) / PERIODS)

# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title('US Sector Equal-Weight Portfolio')
st.markdown(
    'An equal-weight (1/n) portfolio of the 11 US Select Sector SPDR ETFs for a young pension saver, '
    'compared with the S&P 500 Total Return index. All figures in USD, before taxes. '
    '*Past performance is not a reliable indicator of future results.*')
st.caption(f'Sample: {idx.min():%b %Y} – {idx.max():%b %Y} · rebalancing: {freq_label.lower()} · '
           f'transaction cost: {cost_pct:.2f}% · average annual turnover: {turnover:.1%}')

s, b = stats['Strategy (net)'], stats['Benchmark']
c1, c2, c3, c4 = st.columns(4)
c1.metric('CAGR (strategy, net)', f"{s['CAGR']:.2%}", f"{s['CAGR'] - b['CAGR']:+.2%} vs S&P 500")
c2.metric('Volatility', f"{s['Annualised volatility']:.2%}",
          f"{s['Annualised volatility'] - b['Annualised volatility']:+.2%} vs S&P 500", delta_color='inverse')
c3.metric('Sharpe ratio', f"{s['Sharpe ratio']:.2f}", f"{s['Sharpe ratio'] - b['Sharpe ratio']:+.2f} vs S&P 500")
c4.metric('Max drawdown', f"{s['Max drawdown']:.1%}", f"{s['Max drawdown'] - b['Max drawdown']:+.1%} vs S&P 500")

tab1, tab2, tab3 = st.tabs(['Performance', 'Portfolio weights', 'Pension projection'])

with tab1:
    growth = np.exp(pd.concat([ptf_net, bench], axis=1).cumsum())
    start = pd.DataFrame(1.0, index=[growth.index[0] - pd.DateOffset(months=1)], columns=growth.columns)
    growth = pd.concat([start, growth])
    dd = growth / growth.cummax() - 1

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    ax1.plot(growth['Strategy (net)'], lw=2, label='Equal-weight sectors (net of costs)')
    ax1.plot(growth['Benchmark'], lw=2, label='S&P 500 total return')
    ax1.axhline(1, color='grey', lw=0.8); ax1.set_title('Growth of 1 invested'); ax1.legend()
    ax2.plot(100 * dd['Strategy (net)'], label='Equal-weight sectors (net)')
    ax2.plot(100 * dd['Benchmark'], label='S&P 500 total return')
    ax2.set_title('Drawdown from previous peak (%)')
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader('Performance measures')
    st.dataframe(format_stats(stats), width='stretch')
    st.caption('Monthly log returns. Means × 12, volatilities × √12. Sharpe ratio and alpha use the 3-month '
               'T-bill (^IRX). Alpha and beta from an OLS regression of excess returns on the benchmark\'s '
               'excess returns; beta is not annualised. Information ratio = mean active return / tracking error.')

with tab2:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    W.rename(columns=SECTOR_NAMES).plot.area(ax=ax, lw=0, alpha=0.9, colormap='tab20')
    ax.set_ylim(0, 1); ax.set_title('Start-of-month portfolio weights'); ax.set_xlabel('')
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    st.caption('Weights are reset to 1/n at each rebalancing date and drift in between. '
               'XLRE and XLC enter at the first rebalancing after their first month-end price.')

with tab3:
    # same method as the notebook's Monte Carlo and glide-path cells
    yearly = np.exp(pd.concat([ptf_net, bench], axis=1).groupby(lambda d: d.year).sum()) - 1
    agg_log = np.log(agg).diff().dropna()
    agg_year = agg_log.groupby(agg_log.index.year).agg(['sum', 'count'])
    agg_year = np.exp(agg_year.loc[agg_year['count'] == 12, 'sum']) - 1

    eq_year = yearly['Strategy (net)']
    common = eq_year.index.intersection(agg_year.index)
    if len(common) < 5:
        st.warning('The sample period needs at least five calendar years after 2004 (when bond data from AGG '
                   'starts) to estimate the bond assumptions.')
        st.stop()
    mu_eq, sd_eq = eq_year.mean(), eq_year.std()
    mu_bd, sd_bd = agg_year.mean(), agg_year.std()
    corr = np.corrcoef(eq_year.loc[common], agg_year.loc[common])[0, 1]

    T = horizon
    w_eq = np.ones(T)
    if glide_years > 0:
        w_eq[-glide_years:] = np.linspace(1 - (1 - final_equity) / glide_years, final_equity, glide_years)

    np.random.seed(2270)
    cov = [[sd_eq**2, corr * sd_eq * sd_bd], [corr * sd_eq * sd_bd, sd_bd**2]]
    draws = np.random.multivariate_normal([mu_eq, mu_bd], cov, size=(N_SIM, T))
    r_eq, r_bd = draws[:, :, 0], draws[:, :, 1]
    r_glide = w_eq * r_eq + (1 - w_eq) * r_bd
    paths_eq = simulate_wealth(r_eq, contribution)
    paths_gp = simulate_wealth(r_glide, contribution)

    window = max(glide_years, 1)

    def plan_stats(paths, r):
        final = paths[:, -1]
        big_fall = (r[:, -window:] < -0.20).any(axis=1)
        return {'Median': np.median(final), 'Mean': final.mean(),
                '5th percentile': np.percentile(final, 5), '95th percentile': np.percentile(final, 95),
                f'P(a >20% fall in the last {window} years)': big_fall.mean()}

    gp_label = f'Glide path (to {final_equity:.0%} equity)'
    gp_table = pd.DataFrame({'100% equity': plan_stats(paths_eq, r_eq), gp_label: plan_stats(paths_gp, r_glide)})
    gp_table['Difference'] = gp_table.iloc[:, 1] - gp_table.iloc[:, 0]

    st.markdown(
        f'Saving **USD {contribution:,} a year for {T} years** from 2026. Annual returns are drawn from a '
        f'normal distribution ({N_SIM:,} paths): equity mean {mu_eq:.1%} and volatility {sd_eq:.1%} from the '
        f'strategy\'s calendar-year returns in the chosen sample; bonds (AGG, {agg_year.index.min()}–'
        f'{agg_year.index.max()}) mean {mu_bd:.1%} and volatility {sd_bd:.1%}; correlation {corr:.2f}.')

    fmt = gp_table.copy().astype(object)
    for r in gp_table.index:
        fmt.loc[r] = [f'{v:.1%}' if r.startswith('P(') else f'USD {v:,.0f}' for v in gp_table.loc[r]]
    st.dataframe(fmt, width='stretch')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={'width_ratios': [2, 1]})
    bins = np.linspace(0, np.percentile(paths_eq[:, -1], 97), 60)
    ax1.hist(paths_eq[:, -1], bins=bins, alpha=0.5, label='100% equity')
    ax1.hist(paths_gp[:, -1], bins=bins, alpha=0.5, label=gp_label)
    for paths, c in [(paths_eq, 'C0'), (paths_gp, 'C1')]:
        ax1.axvline(np.percentile(paths[:, -1], 5), color=c, ls='--', lw=1)
        ax1.axvline(np.median(paths[:, -1]), color=c, lw=2)
    ax1.set_title(f'Wealth at retirement after {T} years (solid: median, dashed: 5th percentile)')
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v/1e6:.1f}M'))
    ax1.set_xlabel('USD'); ax1.legend()
    ax2.plot(np.arange(2026, 2026 + T), 100 * w_eq, lw=2)
    ax2.set_ylim(0, 105); ax2.set_title('Equity share (%)'); ax2.set_xlabel('Year')
    plt.tight_layout()
    st.pyplot(fig)
    st.caption('Illustrative, not a forecast: the normal distribution understates crash risk, and future '
               'returns may differ from the sample.')

st.divider()
st.caption('2270 Financial Modeling, Nova SBE · Group AY · Data: Yahoo Finance via yfinance. '
           'Calculations are identical to the group\'s Colab notebook.')
