"""Streamlit dashboard for malicious relay simulation platform."""
import streamlit as st

st.set_page_config(
    page_title="Malicious Relay Simulation",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🔬 Malicious Relay Simulation Platform")
st.markdown("**Research Experiments Dashboard**")

st.sidebar.title("Navigation")
st.sidebar.markdown("Use the pages in the sidebar to explore:")
st.sidebar.markdown("- **Pipeline**: View pipeline stages and timings")
st.sidebar.markdown("- **Transcripts**: Browse request/response transcripts")
st.sidebar.markdown("- **Case Study**: Explore detailed scenarios")
st.sidebar.markdown("- **Ablation**: Compare ablation modes A0-A6")
st.sidebar.markdown("- **Proxy**: Configure upstream relay settings and view stats")
st.sidebar.markdown("- **Exports**: Download data and figures")

st.info("Select a page from the sidebar to begin.")
