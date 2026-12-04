import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="2x S&P 500 Leverage Rotation Portfolio", layout="wide")

# One colour set for every chart: navy for the strategy, grey for SPY, light blue for SSO
navy, grey, light_blue = '#0B2545', '#8D99AE', '#5B8DB8'
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.edgecolor'] = grey
plt.rcParams['axes.titlecolor'] = navy
plt.rcParams['axes.labelcolor'] = navy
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
lag = st.sidebar.radio("Lag: days between the signal and the return it earns", [1, 2], horizontal=True)
st.sidebar.caption("The default values (200 days, 0.10%, lag 1) are the ones in our prospectus.")


# st.cache_data keeps the download in memory, so moving a slider does not download the prices again
@st.cache_data
def load_prices():
    data = yf.download(tickers, start=start_download, end=end_download,
                       interval='1d', auto_adjust=True, progress=False)
    return data['Close']


df = load_prices().copy()


# Separate, recent download for the page "Today's signal"; it is not used by the backtest.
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

table = pd.DataFrame(index=['Strategy, after costs', 'SPY, held throughout', 'SSO, held throughout'],
                     columns=['Annualised return (%)', 'Volatility (%)', 'Sharpe ratio',
                              'Beta', 'Alpha (%)', 'Information ratio'])

for name, rtn in [('Strategy, after costs', performance['strategy_rtn_net']),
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

# Rolling one-year beta, as in notebook section 7
strategy_ex = performance['strategy_rtn_net'] - rf
rolling_beta = (strategy_ex.rolling(periods_per_year).cov(spy_ex)
                / spy_ex.rolling(periods_per_year).var())

# Other numbers used on the pages
n_switches = backtest['position'].diff(1).abs().sum()
switches_per_year = n_switches / (len(backtest) / periods_per_year)
share_invested = backtest['position'].mean()
max_drawdown = (backtest['strategy_rtn_cum_net'] / backtest['strategy_rtn_cum_net'].cummax() - 1).min()
spy_max_drawdown = (backtest['bh_rtn_cum'] / backtest['bh_rtn_cum'].cummax() - 1).min()

last_day = backtest.index[-1]
last_position = backtest['position'].iloc[-1]
spy_close = backtest['SPY'].iloc[-1]
sma_now = backtest['sma'].iloc[-1]
distance = spy_close / sma_now - 1
last_switch = backtest.index[backtest['position'].diff(1).abs() == 1][-1]   # last day the position changed
days_held = len(backtest.loc[last_switch:]) - 1


# Two small functions, because the growth chart and the table appear on more than one page
def growth_chart():
    fig, ax = plt.subplots(figsize=(10, 5))
    backtest[cum_cols].plot(ax=ax, color=[navy, grey, light_blue], linewidth=1.3)
    ax.set_yscale('log')                                  # as Figure 1: equal distances = equal percentage changes
    ax.set_yticks([0.2, 0.5, 1, 2, 5, 10], ['0.2', '0.5', '1', '2', '5', '10'])
    ax.set_ylabel('Value of 1 (log scale)')
    ax.set_xlabel('')
    ax.legend(['Strategy, after costs', 'SPY, held throughout', 'SSO, held throughout'])
    plt.tight_layout()
    return fig


def show_table(t):
    # Two decimals everywhere; '+ 0' turns -0.00 into 0.00; 'n/a' where there is no value
    st.table((t.round(2) + 0).map(lambda x: 'n/a' if pd.isna(x) else f'{x:.2f}'))


st.title("2x S&P 500 Leverage Rotation Portfolio")
st.caption("Based on the Leverage Rotation Strategy of Gayed and Bilello (2016); full reference at the bottom of the page.")
st.caption(f"Backtest from {backtest.index[0]:%d %b %Y} to {last_day:%d %b %Y}. "
           f"Inputs: {sma_window}-day average, {transaction_cost:.2%} per switch, lag of {lag} day(s).")

if page == "Overview":
    box_top = 280   # fixed height in pixels, so the three boxes in the top row line up
    col1, col2, col3 = st.columns(3)
    with col1:
        with st.container(border=True, height=box_top):
            st.caption(f"POSITION AT THE CLOSE OF {last_day:%d %b %Y}")
            if last_position == 1:
                st.metric("Growth mode", "100% SSO")
                st.write("ProShares Ultra S&P500: twice the daily return of the S&P 500")
            else:
                st.metric("Defensive mode", "100% BIL")
                st.write("SPDR Bloomberg 1-3 Month T-Bill ETF")
            st.caption(f"Held since the switch on {last_switch:%d %b %Y}, {days_held} trading days ago.")
    with col2:
        with st.container(border=True, height=box_top):
            st.caption("WHY")
            a, b = st.columns(2)
            a.metric("SPY close", f"${spy_close:,.2f}")
            b.metric(f"{sma_window}-day average", f"${sma_now:,.2f}")
            if distance > 0:
                st.write(f"SPY is {distance:.1%} above its {sma_window}-day average, so the rule holds SSO.")
            else:
                st.write(f"SPY is {-distance:.1%} below its {sma_window}-day average, so the rule holds BIL.")
    with col3:
        with st.container(border=True, height=box_top):
            st.caption("NEXT STEP")
            if last_position == 1:
                st.write(f"The rule switches to BIL when SPY closes at or below its {sma_window}-day average "
                         f"(now ${sma_now:,.2f}).")
            else:
                st.write(f"The rule switches back to SSO when SPY closes above its {sma_window}-day average "
                         f"(now ${sma_now:,.2f}).")
            st.write(f"In the backtest the rule switched {switches_per_year:.1f} times a year "
                     f"and held SSO on {share_invested:.0%} of the days.")
            st.caption("SSO aims for twice the daily return of the S&P 500, so losses are doubled too.")

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.subheader("Performance")
            st.pyplot(growth_chart())
            a, b, c = st.columns(3)
            a.metric("Annualised return", f"{table.loc['Strategy, after costs', 'Annualised return (%)']:.2f}%")
            b.metric("Volatility", f"{table.loc['Strategy, after costs', 'Volatility (%)']:.2f}%")
            c.metric("Sharpe ratio", f"{table.loc['Strategy, after costs', 'Sharpe ratio']:.2f}")
            st.caption("Strategy after costs. SPY over the same period: "
                       f"{table.loc['SPY, held throughout', 'Annualised return (%)']:.2f}% a year, "
                       f"Sharpe ratio {table.loc['SPY, held throughout', 'Sharpe ratio']:.2f}.")
    with col2:
        with st.container(border=True):
            st.subheader("Market exposure")
            fig, ax = plt.subplots(figsize=(10, 5))
            rolling_beta.plot(ax=ax, color=navy, linewidth=1.2)
            ax.axhline(1, color=grey, linestyle='--', linewidth=1)
            ax.axhline(0, color=grey, linestyle=':', linewidth=0.8)
            ax.set_ylabel('Rolling one-year beta against SPY')
            ax.set_xlabel('')
            plt.tight_layout()
            st.pyplot(fig)
            a, b, c = st.columns(3)
            a.metric("Beta, last year", f"{rolling_beta.iloc[-1]:.2f}")
            b.metric("Beta, full sample", f"{table.loc['Strategy, after costs', 'Beta']:.2f}")
            c.metric("Days in SSO", f"{share_invested:.0%}")
            st.caption("Beta is about 2 while the rule holds SSO and about 0 while it holds BIL.")

if page == "Today's signal":
    spy_live = load_latest_spy()
    sma_live = spy_live.rolling(window=sma_window).mean()
    price_now = spy_live.iloc[-1]
    average_now = sma_live.iloc[-1]
    gap = price_now / average_now - 1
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
    day_change = price_now / spy_live.iloc[-2] - 1
    live_position = (spy_live > sma_live).astype(int)
    live_switch = live_position.index[live_position.diff(1).abs() == 1][-1]   # last time SPY crossed its average

    st.subheader(f"Signal with the latest SPY price ({spy_live.index[-1]:%d %b %Y})")
    a, b, c = st.columns(3)
    a.metric("SPY, latest price", f"${price_now:,.2f}", f"{day_change:+.2%} on the day")
    b.metric(f"{sma_window}-day average", f"${average_now:,.2f}")
    c.metric("Distance to the average", f"{gap:+.2%}")

    with st.container(border=True):
        if abs(gap) < band:
            st.metric("At today's close", "Hold " + ("SSO" if in_sso_yesterday else "BIL"))
            st.write("SPY is within 0.25% of its average: too close to call, so no trade today. "
                     "Check again at tomorrow's close.")
        elif in_sso_today == in_sso_yesterday:
            st.metric("At today's close", "Hold " + ("SSO" if in_sso_today else "BIL"))
            st.write("No trade: SPY is on the same side of its average as at the previous close.")
        else:
            st.metric("At today's close", "Switch to " + ("SSO" if in_sso_today else "BIL"))
            st.write("SPY has crossed its average since the previous close: sell "
                     + ("BIL and buy SSO" if in_sso_today else "SSO and buy BIL") + " at the close.")
        st.caption(f"Last crossing of the average: {live_switch:%d %b %Y}.")
        if abs(gap) < 0.01:
            st.caption("SPY is within 1% of its average, so check again in the last minutes of trading.")

    st.subheader("SPY and its average over the last year")
    last_year = spy_live.index[-periods_per_year:]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(last_year, spy_live.loc[last_year].min() * 0.97, spy_live.loc[last_year].max() * 1.03,
                    where=live_position.loc[last_year] == 1, color=light_blue, alpha=0.12, linewidth=0)
    ax.plot(last_year, spy_live.loc[last_year], color=navy, linewidth=1.3)
    ax.plot(last_year, sma_live.loc[last_year], color=grey, linewidth=1.3)
    ax.plot([last_year[-1]], [price_now], 'o', color=navy)              # the latest price
    ax.legend(['Days on which the rule holds SSO', 'SPY', f'{sma_window}-day average'], loc='upper left')
    ax.set_xlabel('')
    ax.set_ylabel('USD')
    plt.tight_layout()
    st.pyplot(fig)

    st.caption("The latest price comes from Yahoo Finance and can be delayed by about 15 minutes. While the "
               "market is open it is not yet the close, so the signal is only final at the close (4 pm New York, "
               "9 pm Lisbon). This page is separate from the backtest, which ends on 30 October 2026. The rule "
               "uses the moving-average window chosen in the sidebar. For illustration only, not investment advice.")

if page == "Performance":
    st.subheader(f"Value of 1 invested at the close of {backtest.index[0]:%d %B %Y}")
    st.pyplot(growth_chart())
    st.subheader("Performance measures")
    show_table(table)
    a, b, c, d = st.columns(4)
    a.metric("Switches per year", f"{switches_per_year:.1f}")
    b.metric("Days invested in SSO", f"{share_invested:.0%}")
    c.metric("Maximum drawdown, strategy", f"{max_drawdown:.1%}")
    d.metric("Maximum drawdown, SPY", f"{spy_max_drawdown:.1%}")
    st.caption("Daily log returns; annualised return = exp(252 x mean) - 1, volatility x square root of 252; "
               "beta not annualised; alpha and beta against SPY on daily excess returns over BIL. "
               "Information ratio: average return above SPY divided by its standard deviation. "
               "Maximum drawdown: the largest fall from a previous high.")

if page == "How it works":
    st.subheader("The rule")
    st.markdown(f"""
1. Every day at the close, compare the SPY adjusted close with its {sma_window}-day simple moving average.
2. SPY above its average: hold 100% SSO. At or below: hold 100% BIL. There are no partial weights.
3. The position decided at a close earns the returns from {lag} trading day(s) later on.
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
- Daily closing prices of SPY, SSO and BIL from Yahoo Finance, adjusted for splits and dividends.
- The funds' fees and the cost of SSO's leverage are already in their prices.
- BIL is the risk-free rate. SPY is the benchmark and the market for alpha and beta.
- Taxes and currency effects are left out.
""")

if page == "Risk and suitability":
    st.subheader("Main risks")
    st.markdown(f"""
- **Leverage:** SSO doubles daily moves in both directions. A fall of 10% in one day costs the portfolio about 20%.
- **Fast crashes:** the rule only reacts at the close, after SPY has fallen below its average. It does not protect against a sharp fall within a single day.
- **False signals:** in sideways markets SPY crosses its average often, and each switch costs money. In the backtest the rule switched {switches_per_year:.1f} times a year.
- **One market:** the portfolio holds either the US stock market with leverage or T-bills, nothing else.
- **Past results:** the backtest covers one sample, and the 200-day rule was well known before it.
""")
    st.subheader("Suitability")
    st.write("For US retail investors who want more than the index over ten years or more, fear a long bear "
             "market more than a sudden crash, and can stick to the rule through years in which it trails the "
             "index. Best held as one part of an equity portfolio next to an index fund, in a retirement account "
             "(IRA), where the switches are not taxed.")

st.divider()
st.caption("Source of the rule: Gayed, M. A., & Bilello, C. (2016). Leverage for the long run: A systematic approach "
           "to managing risk and magnifying returns in stocks. SSRN. https://ssrn.com/abstract=2741701")
st.caption("Student project for 2270 Financial Modeling at Nova SBE. Not an offer and not investment advice. "
           "Past performance does not predict future returns.")
