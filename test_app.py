
import streamlit as st

st.set_page_config(page_title="Test", layout="wide")

st.title("UPI Sentinel - Dashboard Test")

st.success("Streamlit is working!")

st.metric("Test transactions", 100000)

st.write("If you can see this page, Streamlit is rendering correctly.")
