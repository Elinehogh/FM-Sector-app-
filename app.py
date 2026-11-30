"""
2270 Financial Modeling - Group AY
Equal-weight US sector ETF portfolio for a young pension saver.

The calculations below are the same functions as in the group's notebook
(backtest_equal_weight, perf_stats and the glide-path Monte Carlo), so the
default settings reproduce the numbers in the prospectus.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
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
GITHUB_URL = 'https://github.com/Elinehogh/FM-Sector-app-'

# Colours (match the prospectus): navy for the strategy, gold for the benchmark
NAVY, GOLD, GREY = '#1F3864', '#B08D3C', '#8C8C8C'
SECTOR_COLOURS = ['#1F3864', '#3B5998', '#5B7DB1', '#8FA9D3', '#B08D3C', '#C9A961',
                  '#DCC48E', '#6B8E5A', '#9BB88A', '#8C6D9E', '#B9A3C6']

# Default settings = the prospectus
DEFAULTS = {'freq': 'Quarterly', 'cost': 0.10, 'years': (1999, 2025), 'saving': 6_000,
            'horizon': 40, 'glide': 5, 'final_eq': 50}

st.set_page_config(page_title='US Sector Equal-Weight Portfolio', page_icon='📊', layout='wide')

st.markdown("""
<style>
    .block-container {padding-top: 4rem; max-width: 1200px;}
      .eyebrow {font-variant: small-caps; letter-spacing: 0.08em; color: #B08D3C; font-size: 1.05rem;
              line-height: 1.6; padding-top: 0.3rem; margin-bottom: 0;}
    .subtitle {font-style: italic; color: #555; font-size: 1.1rem; border-bottom: 2px solid #B08D3C;
               padding-bottom: 0.6rem; margin-bottom: 1rem;}
    div[data-testid="stMetric"] {background: #F4F1EA; border-radius: 10px; padding: 0.8rem 1rem;
                                 border-left: 4px solid #1F3864;}
    .headline {font-size: 1.15rem; margin: 0.4rem 0 1rem 0;}
</style>
""", unsafe_allow_html=True)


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


def style_fig(fig, height=420, yaxis_title=None):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), hovermode='x unified',
                      plot_bgcolor='white', legend=dict(orientation='h', y=1.08, x=0),
                      font=dict(size=13), yaxis_title=yaxis_title)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor='#EEEEEE')
    return fig


# ---------------------------------------------------------------------------
# Sidebar: the assumptions the user can change
# ---------------------------------------------------------------------------
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def reset_defaults():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


with st.sidebar:
    st.header('Backtest settings')
    freq_label = st.radio('Rebalancing frequency', ['Monthly', 'Quarterly', 'Annual'], key='freq',
                          help='How often the portfolio is reset to equal weights. More frequent '
                               'rebalancing means more trading and higher costs.')
    cost_pct = st.slider('Transaction cost (% of traded value)', 0.0, 1.0, step=0.05, key='cost',
                         help='Cost per unit of turnover: spread and commission. About 0.1% is typical '
                              'for liquid ETFs; 0.5% is conservative.')
    start_year, end_year = st.slider('Sample period', 1999, 2025, key='years',
                                     help='Calendar years used in the backtest.')

    st.header('Pension projection')
    contribution = st.number_input('Yearly saving (USD)', 1_000, 50_000, step=500, key='saving')
    horizon = st.slider('Years until retirement', 10, 50, key='horizon')
    glide_years = st.slider('Glide path length (years)', 0, 15, key='glide',
                            help='Number of years before retirement over which the portfolio moves '
                                 'gradually from equities into bonds. 0 = no glide path.')
    final_equity = st.slider('Equity share at retirement (%)', 0, 100, step=5, key='final_eq') / 100

    st.button('Reset to prospectus settings', on_click=reset_defaults, width='stretch')
    st.caption('The default settings reproduce the numbers in the prospectus.')

freq = {'Monthly': 'M', 'Quarterly': 'Q', 'Annual': 'A'}[freq_label]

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
s, b = stats['Strategy (net)'], stats['Benchmark']

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<div class="eyebrow">Investor prospectus · interactive version</div>', unsafe_allow_html=True)
st.title('US Sector Equal-Weight Portfolio')
st.markdown('<div class="subtitle">An equal-weight portfolio of US sector ETFs for long-term pension savers'
            '</div>', unsafe_allow_html=True)

with st.expander('How to use this app', expanded=True):
    st.markdown(
        '1. **Change the settings in the left sidebar**: how often the portfolio is rebalanced, the '
        'trading cost, the period and the pension plan.\n'
        '2. **See the effect immediately**: every number, table and chart updates and is compared with '
        'the S&P 500 Total Return index.\n'
        '3. **Use the tabs below** for performance, portfolio weights, the pension projection and a '
        'plain-language guide to the measures.\n\n'
        'The button *Reset to prospectus settings* restores the assumptions used in our prospectus. '
        'All figures are in USD, before taxes. *Past performance is not a reliable indicator of future results.*')

final_strategy = 10_000 * s['Growth of 1']
final_bench = 10_000 * b['Growth of 1']
st.markdown(
    f'<div class="headline">USD 10,000 invested in <b>{idx.min():%B %Y}</b> grew to '
    f'<b style="color:{NAVY}">USD {final_strategy:,.0f}</b> with the strategy by {idx.max():%B %Y}, '
    f'compared with <b style="color:{GOLD}">USD {final_bench:,.0f}</b> in the S&amp;P 500.</div>',
    unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric('Annual growth (CAGR)', f"{s['CAGR']:.2%}", f"{s['CAGR'] - b['CAGR']:+.2%} vs S&P 500")
c2.metric('Volatility', f"{s['Annualised volatility']:.2%}",
          f"{s['Annualised volatility'] - b['Annualised volatility']:+.2%} vs S&P 500", delta_color='inverse')
c3.metric('Sharpe ratio', f"{s['Sharpe ratio']:.2f}", f"{s['Sharpe ratio'] - b['Sharpe ratio']:+.2f} vs S&P 500")
c4.metric('Largest fall', f"{s['Max drawdown']:.1%}", f"{s['Max drawdown'] - b['Max drawdown']:+.1%} vs S&P 500")
st.caption(f'{idx.min():%b %Y} – {idx.max():%b %Y} · rebalancing: {freq_label.lower()} · transaction cost: '
           f'{cost_pct:.2f}% · average annual turnover: {turnover:.1%} · strategy net of costs')

tab1, tab2, tab3, tab4, tab5 = st.tabs(['Performance', 'Portfolio', 'Pension projection',
                                        'Guide to the measures', 'Method and data'])

# ---------------------------------------------------------------------------
# Tab 1: performance
# ---------------------------------------------------------------------------
with tab1:
    growth = np.exp(pd.concat([ptf_net, bench], axis=1).cumsum())
    start = pd.DataFrame(1.0, index=[growth.index[0] - pd.DateOffset(months=1)], columns=growth.columns)
    growth = pd.concat([start, growth])
    dd = growth / growth.cummax() - 1

    log_scale = st.toggle('Logarithmic scale', value=False,
                          help='On a log scale, equal percentage changes look equally large.')
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=growth.index, y=growth['Strategy (net)'], name='Equal-weight sectors (net)',
                             line=dict(color=NAVY, width=2.5), hovertemplate='%{y:.2f}'))
    fig.add_trace(go.Scatter(x=growth.index, y=growth['Benchmark'], name='S&P 500 total return',
                             line=dict(color=GOLD, width=2.5), hovertemplate='%{y:.2f}'))
    fig.update_layout(title='Growth of 1 invested')
    if log_scale:
        fig.update_yaxes(type='log')
    st.plotly_chart(style_fig(fig, 430), width='stretch')

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dd.index, y=100 * dd['Strategy (net)'], name='Equal-weight sectors (net)',
                             fill='tozeroy', line=dict(color=NAVY, width=1.5), hovertemplate='%{y:.1f}%'))
    fig.add_trace(go.Scatter(x=dd.index, y=100 * dd['Benchmark'], name='S&P 500 total return',
                             line=dict(color=GOLD, width=1.5), hovertemplate='%{y:.1f}%'))
    fig.update_layout(title='Fall from previous peak (drawdown, %)')
    st.plotly_chart(style_fig(fig, 300, '%'), width='stretch')

    yearly = np.exp(pd.concat([ptf_net, bench], axis=1).groupby(lambda d: d.year).sum()) - 1
    fig = go.Figure()
    fig.add_trace(go.Bar(x=yearly.index, y=100 * yearly['Strategy (net)'], name='Equal-weight sectors (net)',
                         marker_color=NAVY, hovertemplate='%{y:.1f}%'))
    fig.add_trace(go.Bar(x=yearly.index, y=100 * yearly['Benchmark'], name='S&P 500 total return',
                         marker_color=GOLD, hovertemplate='%{y:.1f}%'))
    fig.update_layout(title='Calendar-year returns (%)', barmode='group')
    st.plotly_chart(style_fig(fig, 330, '%'), width='stretch')
    beat = (yearly['Strategy (net)'] > yearly['Benchmark']).sum()
    st.caption(f'The strategy beat the S&P 500 in {beat} of {len(yearly)} calendar years.')

    st.subheader('Performance measures')
    st.dataframe(format_stats(stats), width='stretch')
    st.caption('See the tab *Guide to the measures* for what each number means.')

# ---------------------------------------------------------------------------
# Tab 2: portfolio weights
# ---------------------------------------------------------------------------
with tab2:
    fig = go.Figure()
    for i, col in enumerate(W.columns):
        fig.add_trace(go.Scatter(x=W.index, y=100 * W[col], name=SECTOR_NAMES[col], stackgroup='one',
                                 line=dict(width=0), fillcolor=SECTOR_COLOURS[i % len(SECTOR_COLOURS)],
                                 hovertemplate='%{y:.1f}%'))
    fig.update_layout(title='Portfolio weights at the start of each month (%)', yaxis_range=[0, 100])
    fig = style_fig(fig, 480, '%')
    fig.update_layout(legend=dict(orientation='v', y=0.5, x=1.02))
    st.plotly_chart(fig, width='stretch')
    st.markdown(
        f'Each sector gets **1/n of the portfolio** at every rebalancing date ({freq_label.lower()} in the '
        'current settings) and the weights **drift** with prices in between. XLRE (real estate) and XLC '
        '(communication services) join at the first rebalancing after they started trading, so the '
        'number of holdings grows from 9 to 11. In the S&P 500, technology is a much larger share than '
        'the roughly 9–11% it gets here, which is the main reason for the difference in returns.')

# ---------------------------------------------------------------------------
# Tab 3: pension projection with glide path (same method as the notebook)
# ---------------------------------------------------------------------------
with tab3:
    agg_log = np.log(agg).diff().dropna()
    agg_year = agg_log.groupby(agg_log.index.year).agg(['sum', 'count'])
    agg_year = np.exp(agg_year.loc[agg_year['count'] == 12, 'sum']) - 1

    eq_year = yearly['Strategy (net)']
    common = eq_year.index.intersection(agg_year.index)
    if len(common) < 5:
        st.warning('The sample period needs at least five calendar years after 2004 (when bond data from AGG '
                   'starts) to estimate the bond assumptions.')
    else:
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
        gp_table = pd.DataFrame({'100% equity': plan_stats(paths_eq, r_eq),
                                 gp_label: plan_stats(paths_gp, r_glide)})
        gp_table['Difference'] = gp_table.iloc[:, 1] - gp_table.iloc[:, 0]
        fall_key = f'P(a >20% fall in the last {window} years)'

        k1, k2, k3 = st.columns(3)
        k1.metric('Median wealth at retirement', f"USD {gp_table.loc['Median', gp_label]:,.0f}",
                  f"{gp_table.loc['Median', 'Difference']:+,.0f} vs 100% equity")
        k2.metric('Bad case (5th percentile)', f"USD {gp_table.loc['5th percentile', gp_label]:,.0f}",
                  f"{gp_table.loc['5th percentile', 'Difference']:+,.0f} vs 100% equity")
        k3.metric(f'Risk of a >20% fall in the last {window} years', f"{gp_table.loc[fall_key, gp_label]:.1%}",
                  f"{gp_table.loc[fall_key, 'Difference']:+.1%} vs 100% equity", delta_color='inverse')

        fig = go.Figure()
        bins = dict(start=0, end=float(np.percentile(paths_eq[:, -1], 97)),
                    size=float(np.percentile(paths_eq[:, -1], 97)) / 60)
        fig.add_trace(go.Histogram(x=paths_eq[:, -1], name='100% equity', xbins=bins, marker_color=NAVY,
                                   opacity=0.55))
        fig.add_trace(go.Histogram(x=paths_gp[:, -1], name=gp_label, xbins=bins, marker_color=GOLD,
                                   opacity=0.55))
        for paths, c in [(paths_eq, NAVY), (paths_gp, GOLD)]:
            fig.add_vline(x=float(np.median(paths[:, -1])), line_color=c, line_width=2)
            fig.add_vline(x=float(np.percentile(paths[:, -1], 5)), line_color=c, line_dash='dash', line_width=1)
        fig.update_layout(barmode='overlay', title=f'Wealth at retirement after {T} years '
                                                   '(solid line: median, dashed: 5th percentile)')
        fig = style_fig(fig, 420)
        fig.update_layout(hovermode='closest')
        fig.update_xaxes(title='USD', tickformat='$.2s')
        fig.update_yaxes(title='Number of simulations')

        col_a, col_b = st.columns([2, 1])
        col_a.plotly_chart(fig, width='stretch')
        fig2 = go.Figure(go.Scatter(x=np.arange(2026, 2026 + T), y=100 * w_eq, line=dict(color=NAVY, width=3),
                                    hovertemplate='%{x}: %{y:.0f}% equity'))
        fig2.update_layout(title='Equity share over time (%)', yaxis_range=[0, 105])
        col_b.plotly_chart(style_fig(fig2, 420), width='stretch')

        fmt = gp_table.copy().astype(object)
        for r in gp_table.index:
            fmt.loc[r] = [f'{v:.1%}' if r.startswith('P(') else f'USD {v:,.0f}' for v in gp_table.loc[r]]
        st.dataframe(fmt, width='stretch')
        st.markdown(
            f'Saving **USD {contribution:,} a year for {T} years** from 2026, simulated {N_SIM:,} times. '
            f'Equity returns: mean {mu_eq:.1%}, volatility {sd_eq:.1%} (the strategy\'s calendar-year returns '
            f'in the chosen period). Bonds (AGG, {agg_year.index.min()}–{agg_year.index.max()}): mean '
            f'{mu_bd:.1%}, volatility {sd_bd:.1%}. Correlation {corr:.2f}. Returns are drawn from a normal '
            'distribution, which understates crash risk, so the results are illustrative, not a forecast.')

# ---------------------------------------------------------------------------
# Tab 4: guide to the measures (plain language, with the current numbers)
# ---------------------------------------------------------------------------
with tab4:
    st.markdown('What each number means for you as a long-term saver, using the current settings.')
    guide = [
        ('Annual growth (CAGR)', f"{s['CAGR']:.2%} vs {b['CAGR']:.2%}",
         'The average yearly growth rate of your money, with returns reinvested. Over decades, even small '
         'differences compound into large amounts.'),
        ('Volatility', f"{s['Annualised volatility']:.2%} vs {b['Annualised volatility']:.2%}",
         'How much returns swing from year to year. In roughly two years out of three, the return lies within '
         'the average plus or minus one volatility. Lower means a calmer ride.'),
        ('Sharpe ratio', f"{s['Sharpe ratio']:.2f} vs {b['Sharpe ratio']:.2f}",
         'Return above a risk-free T-bill per unit of volatility: how well you are paid for the risk you take. '
         'Higher is better; broad stock markets typically score around 0.3–0.6.'),
        ('Beta', f"{s['Beta']:.2f}",
         f'How strongly the portfolio follows the S&P 500. A beta of {s["Beta"]:.2f} means that if the market '
         f'moves 10%, the portfolio tends to move about {10 * s["Beta"]:.1f}%. Below 1 is more defensive than '
         'the market, above 1 more aggressive.'),
        ('Alpha', f"{s['Alpha (annualised)']:.2%} a year (t = {s['Alpha t-stat']:.2f})",
         'Return beyond what the market exposure (beta) explains. A t-statistic below about 2 means the alpha '
         'is not statistically significant: it could be luck, so we do not claim the strategy beats the market.'),
        ('Tracking error', f"{s['Tracking error (annualised)']:.2%}",
         'How much the portfolio\'s return differs from the S&P 500 from year to year. It measures how '
         'different the strategy is from simply buying the index.'),
        ('Information ratio', f"{s['Information ratio']:.2f}",
         'Extra return over the S&P 500 per unit of tracking error. Around 0.5 is considered good; close to 0 '
         'means the strategy performs about like the index.'),
        ('Largest fall (max drawdown)', f"{s['Max drawdown']:.1%} vs {b['Max drawdown']:.1%}",
         'The biggest loss from a peak to the following low. This is the loss you must be able to sit through '
         'without selling: selling in a crash locks in the loss.'),
    ]
    for name, value, text in guide:
        with st.container(border=True):
            c_a, c_b = st.columns([1, 3])
            c_a.markdown(f'**{name}**  \n<span style="color:{NAVY}; font-size:1.2rem">{value}</span>',
                         unsafe_allow_html=True)
            c_b.markdown(text)
    st.caption('Values: strategy (net of costs) vs S&P 500 where both are shown.')

# ---------------------------------------------------------------------------
# Tab 5: method and data
# ---------------------------------------------------------------------------
with tab5:
    st.markdown(f"""
| | |
|---|---|
| **Universe** | The 11 Select Sector SPDR ETFs; XLRE and XLC join at the first rebalancing after they start trading |
| **Rule** | Equal weight (1/n) across available sectors; weights drift between rebalancing dates |
| **Timing** | Weights use only information available at the end of the previous month (no look-ahead) |
| **Transaction costs** | Cost × turnover, where turnover = sum of absolute weight changes, including the initial purchase |
| **Benchmark** | S&P 500 Total Return (`^SP500TR`) |
| **Risk-free rate** | 3-month US T-bill (`^IRX`) |
| **Data** | Monthly adjusted prices from Yahoo Finance via `yfinance`, 1999–2025, in USD |
| **Returns** | Monthly log returns; means × 12, volatilities × √12; beta not annualised |
| **Alpha and beta** | OLS regression of excess returns on the benchmark's excess returns |
| **Pension projection** | Monte Carlo, 10,000 paths, normal distribution, correlated equity and bond returns (AGG) |

The calculations are identical to our Colab notebook, so the default settings reproduce the numbers in the
prospectus. Source code: [{GITHUB_URL}]({GITHUB_URL})
""")

st.divider()
st.caption(f'2270 Financial Modeling, Nova SBE · Group AY · Data: Yahoo Finance · [Source code on GitHub]({GITHUB_URL})')
