import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="2x S&P 500 Leverage Rotation Portfolio", layout="wide")

# Headings in the portfolio's green; the body text stays black (set in .streamlit/config.toml)
st.markdown("<style>h1, h2, h3 {color: #1F5F5B;}</style>", unsafe_allow_html=True)

# One colour set for every chart: dark green for the portfolio, grey for SPY, light green for SSO
navy, grey, light_blue = '#1F5F5B', '#9AA5A3', '#7FA8A3'
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.edgecolor'] = grey
plt.rcParams['axes.titlecolor'] = navy
plt.rcParams['axes.labelcolor'] = '#1E1E1E'
plt.rcParams['font.size'] = 11

# Fixed settings from the strategy specification
start_download = '2006-01-01'    # earlier than the backtest so the moving average is filled
end_download = '2026-10-31'      # yf.download excludes its end date, so one day after end_date
start_date = '2007-06-01'        # first backtest day
end_date = '2026-10-30'          # last backtest day
tickers = ['SPY', 'SSO', 'BIL']
periods_per_year = 252

# Sidebar: the page and the three inputs the user can change
st.sidebar.title("2x S&P 500 Leverage Rotation Portfolio")
st.sidebar.caption("Student project, 2270 Financial Modeling, Nova SBE")
page = st.sidebar.radio("Page", ["Overview", "Today's signal", "Performance", "How it works", "Risk and suitability"])
st.sidebar.divider()
st.sidebar.subheader("Assumptions")
sma_window = st.sidebar.slider("Moving average window (trading days)", 50, 250, 200, step=10)
transaction_cost = st.sidebar.slider("Cost per switch (%)", 0.0, 0.5, 0.10, step=0.05) / 100
lag = st.sidebar.radio("Trading lag (days)", [1, 2], horizontal=True)
st.sidebar.caption("1: trade at the close that gives the signal (our rule). 2: trade one day later.")
st.sidebar.caption("Defaults as in the prospectus: 200 days, 0.10% per switch, lag 1.")


# st.cache_data keeps the download in memory, so moving a slider does not download the prices again
@st.cache_data
def load_prices():
    data = yf.download(tickers, start=start_download, end=end_download,
                       interval='1d', auto_adjust=True, progress=False)
    return data['Close']


df = load_prices().copy()


# Separate, recent download for today's signal; it is not used by the backtest.
# ttl=900: the latest price is fetched again at most every 15 minutes
@st.cache_data(ttl=900)
def load_latest_spy():
    data = yf.download('SPY', period='2y', interval='1d', auto_adjust=True, progress=False)
    return data['Close']['SPY']


# Same lines as notebook sections 3 and 4
df.loc[:, 'SPY_log_rtn'] = np.log(df['SPY']).diff(1)
df.loc[:, 'SSO_log_rtn'] = np.log(df['SSO']).diff(1)
df.loc[:, 'BIL_log_rtn'] = np.log(df['BIL']).diff(1)

df.loc[:, 'sma'] = df['SPY'].rolling(window=sma_window).mean()
df.loc[:, 'position'] = 0
df.loc[df['SPY'] > df['sma'], 'position'] = 1

held = df['position'].shift(lag)   # lag 1: decided at yesterday's close; lag 2: one day later
df.loc[:, 'strategy_rtn'] = held * df['SSO_log_rtn'] + (1 - held) * df['BIL_log_rtn']
df.loc[:, 'tc'] = df['position'].shift(lag - 1).diff(1).abs() * transaction_cost   # cost on the day the trade is made
df.loc[:, 'strategy_rtn_net'] = df['strategy_rtn'] + np.log1p(-df['tc'])   # the simple cost as a log return, as in section 4

backtest = df.loc[start_date:end_date].copy()

# Growth of 1, as in notebook section 5
backtest.loc[:, 'strategy_rtn_cum_net'] = backtest['strategy_rtn_net'].cumsum().apply(np.exp)
backtest.loc[:, 'bh_rtn_cum'] = backtest['SPY_log_rtn'].cumsum().apply(np.exp)
backtest.loc[:, 'sso_rtn_cum'] = backtest['SSO_log_rtn'].cumsum().apply(np.exp)
cum_cols = ['strategy_rtn_cum_net', 'bh_rtn_cum', 'sso_rtn_cum']
backtest.loc[:, cum_cols] = backtest[cum_cols] / backtest[cum_cols].iloc[0]

# Performance measures as in notebook section 6: from the second backtest day on,
# BIL as the risk-free rate, SPY as the benchmark
performance = backtest.iloc[1:].copy()
rf = performance['BIL_log_rtn']
spy_ex = performance['SPY_log_rtn'] - rf

table = pd.DataFrame(index=['Portfolio, after costs', 'SPY, held throughout', 'SSO, held throughout'],
                     columns=['Annualised return (%)', 'Volatility (%)', 'Sharpe ratio',
                              'Beta', 'Alpha (%)', 'Information ratio'])

for name, rtn in [('Portfolio, after costs', performance['strategy_rtn_net']),
                  ('SPY, held throughout', performance['SPY_log_rtn']),
                  ('SSO, held throughout', performance['SSO_log_rtn'])]:
    ex = rtn - rf
    beta = ex.cov(spy_ex) / spy_ex.var()
    alpha = ex.mean() - beta * spy_ex.mean()
    active = rtn - performance['SPY_log_rtn']
    table.loc[name, 'Annualised return (%)'] = 100 * (np.exp(rtn.mean() * periods_per_year) - 1)
    table.loc[name, 'Volatility (%)'] = 100 * rtn.std() * np.sqrt(periods_per_year)
    table.loc[name, 'Sharpe ratio'] = ex.mean() / ex.std() * np.sqrt(periods_per_year)
    table.loc[name, 'Beta'] = beta
    table.loc[name, 'Alpha (%)'] = 100 * alpha * periods_per_year
    table.loc[name, 'Information ratio'] = active.mean() / active.std() * np.sqrt(periods_per_year)

table = table.astype(float)
table.loc['SPY, held throughout', 'Information ratio'] = np.nan   # SPY has no information ratio against itself

# Maximum drawdown from the three value series; cum_cols has the same order as the rows of table
drawdown = (backtest[cum_cols] / backtest[cum_cols].cummax() - 1).min()
table.loc[:, 'Maximum drawdown (%)'] = 100 * drawdown.values

# Rolling one-year beta, as in notebook section 7
strategy_ex = performance['strategy_rtn_net'] - rf
rolling_beta = (strategy_ex.rolling(periods_per_year).cov(spy_ex)
                / spy_ex.rolling(periods_per_year).var())

# Other numbers used on the pages
n_switches = backtest['position'].diff(1).abs().sum()
switches_per_year = n_switches / (len(backtest) / periods_per_year)
share_invested = backtest['position'].mean()
first_day = backtest.index[0]
last_day = backtest.index[-1]

# Today's signal, computed once for the Overview and the page "Today's signal"
spy_live = load_latest_spy()
sma_live = spy_live.rolling(window=sma_window).mean()
price_now = spy_live.iloc[-1]
average_now = sma_live.iloc[-1]
gap = price_now / average_now - 1
day_change = price_now / spy_live.iloc[-2] - 1
band = 0.0025   # as in the prospectus and notebook section 8: no trade while SPY is within 0.25% of its average

# Same loop as notebook section 8: keep yesterday's position whenever SPY is within the band
signal = (spy_live > sma_live).astype(int)
near = (spy_live / sma_live - 1).abs() < band
position_band = np.zeros(len(spy_live))
for i in range(1, len(spy_live)):
    if near.iloc[i]:
        position_band[i] = position_band[i - 1]
    else:
        position_band[i] = signal.iloc[i]
in_sso_yesterday = position_band[-2] == 1   # position held now, decided at the previous close
in_sso_today = position_band[-1] == 1       # position at today's close if the latest price were the close
live_switch = signal.index[signal.diff(1).abs() == 1][-1]   # last time SPY crossed its average

if abs(gap) < band:
    action = "Hold " + ("SSO" if in_sso_yesterday else "BIL")
    reason = "SPY is within 0.25% of its average, so the rule keeps the current fund and checks again at the next close."
elif in_sso_today == in_sso_yesterday:
    action = "Hold " + ("SSO" if in_sso_today else "BIL")
    reason = "No trade: SPY is on the same side of its average as at the previous close."
else:
    action = "Switch to " + ("SSO" if in_sso_today else "BIL")
    reason = ("SPY has crossed its average since the previous close: sell "
              + ("BIL and buy SSO" if in_sso_today else "SSO and buy BIL") + " at the close.")


# Two small functions, because the growth chart and the table appear on more than one page
def growth_chart():
    fig, ax = plt.subplots(figsize=(10, 5))
    backtest[cum_cols].plot(ax=ax, color=[navy, grey, light_blue], linewidth=1.3)
    ax.set_yscale('log')                                  # as Figure 1: equal distances = equal percentage changes
    ax.set_yticks([0.2, 0.5, 1, 2, 5, 10], ['0.2', '0.5', '1', '2', '5', '10'])
    ax.set_ylabel('Value of 1 USD (log scale)')
    ax.set_xlabel('')
    ax.legend(['Portfolio, after costs', 'SPY, held throughout', 'SSO, held throughout'])
    plt.tight_layout()
    return fig


def show_table(t):
    # One decimal for columns in %, two for the others, as in the prospectus;
    # '+ 0' turns -0.0 into 0.0; 'n/a' where there is no value
    shown = t.copy().astype(object)
    for col in t.columns:
        decimals = 1 if '%' in col else 2
        shown[col] = (t[col].round(decimals) + 0).map(lambda x: 'n/a' if pd.isna(x) else f'{x:.{decimals}f}')
    st.table(shown)


st.title("2x S&P 500 Leverage Rotation Portfolio")
st.header(page)   # the page you are on
st.markdown(f"<hr style='margin-top: 0; border: none; border-top: 2px solid {navy};'>", unsafe_allow_html=True)

if page == "Overview":
    st.subheader("The rule")
    st.write(f"Every trading day at the close: if SPY closes above its {sma_window}-day average, the portfolio "
             "holds 100% SSO, a fund that returns twice the daily move of the S&P 500. Otherwise it holds "
             "100% BIL, a fund of US Treasury bills with one to three months to maturity. "
             "Rule from Gayed and Bilello (2016).")

    st.subheader(f"Today's signal ({spy_live.index[-1].day} {spy_live.index[-1]:%B %Y})")
    a, b, c, d = st.columns(4)
    a.metric("SPY, latest price", f"${price_now:,.2f}", f"{day_change:+.2%} on the day")
    b.metric(f"{sma_window}-day average", f"${average_now:,.2f}")
    c.metric("Distance to the average", f"{gap:+.2%}")
    d.metric("At today's close", action)
    st.write(reason)
    st.caption("Price from Yahoo Finance, delayed by up to 15 minutes. "
               "The signal is final only at the close (4 pm New York, 9 pm Lisbon).")

    st.subheader(f"Backtest, {first_day.day} {first_day:%B %Y} to {last_day.day} {last_day:%B %Y}")
    st.pyplot(growth_chart())
    show_table(table.loc[['Portfolio, after costs', 'SPY, held throughout'],
                         ['Annualised return (%)', 'Volatility (%)', 'Sharpe ratio', 'Maximum drawdown (%)']])
    st.caption("After costs, with the inputs in the sidebar.")

if page == "Today's signal":
    st.caption(f"Latest SPY price: {spy_live.index[-1].day} {spy_live.index[-1]:%B %Y}")
    a, b, c = st.columns(3)
    a.metric("SPY, latest price", f"${price_now:,.2f}", f"{day_change:+.2%} on the day")
    b.metric(f"{sma_window}-day average", f"${average_now:,.2f}")
    c.metric("Distance to the average", f"{gap:+.2%}")

    with st.container(border=True):
        st.metric("At today's close", action)
        st.write(reason)
        st.caption(f"Last crossing of the average: {live_switch.day} {live_switch:%B %Y}.")
        if abs(gap) < 0.01:
            st.caption("SPY is within 1% of its average, so check again in the last minutes of trading.")

    st.subheader("SPY and its average over the last year")
    last_year = spy_live.index[-periods_per_year:]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(last_year, spy_live.loc[last_year].min() * 0.97, spy_live.loc[last_year].max() * 1.03,
                    where=signal.loc[last_year] == 1, color=light_blue, alpha=0.12, linewidth=0)
    ax.plot(last_year, spy_live.loc[last_year], color=navy, linewidth=1.3)
    ax.plot(last_year, sma_live.loc[last_year], color=grey, linewidth=1.3)
    ax.plot([last_year[-1]], [price_now], 'o', color=navy)              # the latest price
    ax.legend(['Days on which the rule holds SSO', 'SPY', f'{sma_window}-day average'], loc='upper left')
    ax.set_xlabel('')
    ax.set_ylabel('USD')
    plt.tight_layout()
    st.pyplot(fig)

    st.caption("Prices from Yahoo Finance, delayed by up to about 15 minutes. During trading hours the latest price "
               "is not yet the close, so the signal is final only at the close (4 pm New York, 9 pm Lisbon). "
               "The rule uses the moving-average window chosen in the sidebar.")

if page == "Performance":
    st.subheader(f"Value of 1 USD invested at the close of {first_day.day} {first_day:%B %Y}")
    st.pyplot(growth_chart())

    st.subheader(f"Performance measures, {first_day.day} {first_day:%B %Y} to {last_day.day} {last_day:%B %Y}, after costs")
    show_table(table)
    a, b = st.columns(2)
    a.metric("Switches per year", f"{switches_per_year:.1f}")
    b.metric("Days in SSO", f"{share_invested:.0%}")

    st.subheader("Market exposure")
    fig, ax = plt.subplots(figsize=(10, 4))
    rolling_beta.plot(ax=ax, color=navy, linewidth=1.2)
    ax.axhline(1, color=grey, linestyle='--', linewidth=1)
    ax.axhline(0, color=grey, linestyle=':', linewidth=0.8)
    ax.set_ylabel('Rolling one-year beta against SPY')
    ax.set_xlabel('')
    plt.tight_layout()
    st.pyplot(fig)
    st.caption("Rolling one-year beta against SPY: close to 2 after a year in SSO, close to 0 after long periods in "
               f"BIL. Over the full sample the beta is {table.loc['Portfolio, after costs', 'Beta']:.2f}, because "
               "the portfolio held BIL on the days on which the index moved most.")

    st.caption("Daily log returns. Annualised return = exp(252 × mean daily return) − 1; volatility = standard "
               "deviation × √252. Sharpe ratio, beta and alpha use daily returns in excess of BIL; beta is not "
               "annualised. Information ratio = mean return above SPY ÷ its standard deviation × √252. "
               "Maximum drawdown = largest fall from a previous high.")

if page == "How it works":
    st.subheader("The rule")
    if lag == 1:
        timing = "The trade is made at the close that gives the signal, so the new position earns the next day's return."
    else:
        timing = "The trade is made one day after the signal."
    st.markdown(f"""
1. Every trading day at the close, compare SPY's adjusted close with its {sma_window}-day simple moving average.
2. SPY above its average: hold 100% SSO. At or below: hold 100% BIL. There are no partial weights.
3. {timing}
4. Each switch costs {transaction_cost:.2%} of the portfolio, for selling one fund and buying the other.
""")
    st.subheader("What the rule did in one year")
    year = st.selectbox("Year", [str(y) for y in range(2007, 2027)], index=1)   # 2008 first: the crisis year
    fig, ax = plt.subplots(2, sharex=True, figsize=(10, 6), height_ratios=[3, 1])
    backtest.loc[year, ['SPY', 'sma']].plot(ax=ax[0], color=[navy, grey])
    backtest.loc[year, 'position'].plot(ax=ax[1], drawstyle='steps-post', color=navy)   # steps: the position jumps, it does not slide
    ax[0].set_title(f'SPY, its {sma_window}-day average and the position in {year}')
    ax[0].legend(['SPY adjusted close', f'{sma_window}-day moving average'])
    ax[1].set_yticks([0, 1])
    ax[1].set_yticklabels(['BIL', 'SSO'])
    ax[1].set_xlabel('')
    plt.tight_layout()
    st.pyplot(fig)
    st.subheader("Data and assumptions")
    st.markdown("""
- Backtest from 1 June 2007 to 30 October 2026.
- Daily closing prices of SPY, SSO and BIL from Yahoo Finance, adjusted for splits and dividends.
- The funds' fees and the cost of SSO's leverage are already in their prices.
- BIL is the risk-free rate. SPY is the benchmark and the market for alpha and beta.
- Taxes and currency effects are left out.
""")

if page == "Risk and suitability":
    st.subheader("Main risks")
    st.markdown("""
- **Leverage:** SSO doubles daily moves in both directions. A fall of 10% in one day costs the portfolio about 20%.
- **Volatile markets:** a 2x fund loses ground when the index swings up and down, even if the index ends where it started. Holding BIL below the average reduces this loss but does not remove it.
- **Fast falls:** the rule acts only at the close and only once SPY is below its average. In March 2020 the portfolio lost 32.5%, about as much as SPY (33.7%). A crash within a single day is not avoided at all.
- **False signals:** in sideways markets SPY crosses its average often, and each switch costs money. In 2011 the portfolio lost 20.4% while SPY gained 1.9%.
- **Interest rates:** SSO pays the short-term rate on its borrowed half, so high rates lower its return.
- **One market, one issuer:** the portfolio holds either the US stock market with leverage or T-bills. SSO comes from one issuer and partly uses swaps.
- **Past results:** the backtest contains one long bear market, and most of the risk advantage comes from it. Since Gayed and Bilello published the rule in 2016, the portfolio earned more than SPY but not more per unit of risk.
""")
    st.subheader("Suitability")
    st.write("For investors who want more return than an index fund and can carry more risk for it, such as a saver "
             "early in working life. They must be able to watch the holding lose a third within a month, as in "
             "March 2020, or trail the index for years, and still follow the rule. In a retirement account (IRA) "
             "the switches are not taxed. With a quarter or a half in the portfolio and the rest in an S&P 500 "
             "index fund, the mix earned more than SPY at SPY's volatility.")

st.divider()
st.caption("Rule: Gayed, M. A., & Bilello, C. (2016). Leverage for the long run: A systematic approach to managing "
           "risk and magnifying returns in stocks. SSRN. https://doi.org/10.2139/ssrn.2741701")
st.caption("Not an offer and not investment advice. Past performance does not predict future returns.")
