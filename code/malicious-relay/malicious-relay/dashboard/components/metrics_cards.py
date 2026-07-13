"""Metrics cards component."""
import streamlit as st

def render_metrics(metrics: dict):
    cols = st.columns(len(metrics))
    for i, (key, value) in enumerate(metrics.items()):
        with cols[i]:
            st.metric(label=key.replace("_", " ").title(), value=f"{value:.2f}")
