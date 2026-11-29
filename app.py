import streamlit as st

st.title("2x S&P 500 Trend Portfolio")
st.write("Group project for 2270 Financial Modeling at Nova SBE. The full app follows after the numbers freeze.")

sma_window = st.slider("SMA window (trading days)", 50, 250, 200, step=50)
st.write("Selected window:", sma_window)
