import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.title("2x S&P 500 Trend Portfolio")
st.write("The portfolio holds SSO (twice the daily return of the S&P 500) while SPY closes above its moving average, "
         "and BIL (US T-bills) otherwise. Change the inputs to see how the result moves. "
         "The default values are the ones in our prospectus.")

# Fixed settings from the strategy specification
start_download = '2006-01-01'    # earlier than the backtest so the moving average is filled
end_download = '2026-10-31'      # yf.download excludes its end date, so one day after end_date
start_date = '2007-06-01'        # first backtest day
end_date = '2026-10-30'          # last backtest day
tickers = ['SPY', 'SSO', 'BIL']
periods_per_year = 252

# The three inputs the user can change
sma_window = st.slider("Moving average window (trading days)", 50, 250, 200, step=10)
transaction_cost = st.slider("Cost per switch (%)", 0.0, 0.5, 0.10, step=0.05) / 100
lag = st.radio("Lag: days between the signal and the return it earns", [1, 2], horizontal=True)


# st.cache_data keeps the download in memory, so moving a slider does not download the prices again
@st.cache_data
def load_prices():
    data = yf.download(tickers, start=start_download, end=end_download,
                       interval='1d', auto_adjust=True, progress=False)
    return data['Close']


df = load_prices().copy()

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
cum_cols = ['strategy_rtn_cum_net', 'bh_rtn_cum']
backtest.loc[:, cum_cols] = backtest[cum_cols] / backtest[cum_cols].iloc[0]

st.subheader(f"Value of 1 invested at the close of {backtest.index[0]:%d %B %Y}")
fig, ax = plt.subplots(figsize=(10, 5))
backtest[cum_cols].plot(ax=ax)
ax.set_ylabel('Value')
ax.set_xlabel('')
ax.legend(['2x S&P 500 Trend Portfolio, after costs', 'SPY, held throughout'])
plt.tight_layout()
st.pyplot(fig)

# Performance measures as in notebook section 6: from the second backtest day on,
# BIL as the risk-free rate, SPY as the benchmark
performance = backtest.iloc[1:].copy()
rf = performance['BIL_log_rtn']
spy_ex = performance['SPY_log_rtn'] - rf

table = pd.DataFrame(index=['Strategy, after costs', 'SPY'],
                     columns=['Annualised return (%)', 'Volatility (%)', 'Sharpe ratio',
                              'Beta', 'Alpha (%)', 'Information ratio'])

for name, rtn in [('Strategy, after costs', performance['strategy_rtn_net']), ('SPY', performance['SPY_log_rtn'])]:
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

st.subheader("Performance measures")
# Two decimals everywhere; '+ 0' turns -0.00 into 0.00; '-' where there is no value
table_display = (table.astype(float).round(2) + 0).map(lambda x: 'n/a' if pd.isna(x) else f'{x:.2f}')
st.table(table_display)

n_switches = backtest['position'].diff(1).abs().sum()
st.write(f"Switches per year: {n_switches / (len(backtest) / periods_per_year):.1f}. "
         f"Share of days invested in SSO: {backtest['position'].mean():.0%}.")
st.caption(f"Sample {backtest.index[0]:%d %b %Y} to {backtest.index[-1]:%d %b %Y}, daily data from Yahoo Finance "
           "(prices adjusted for splits and dividends). Daily log returns; annualised return = exp(252 x mean) - 1, "
           "volatility x square root of 252; beta not annualised. Information ratio: average return "
           "above SPY divided by its standard deviation. SPY has no information ratio against itself.")
