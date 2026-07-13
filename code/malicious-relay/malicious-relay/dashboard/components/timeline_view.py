"""Timeline viewer component."""
import streamlit as st
import plotly.express as px
import pandas as pd

def render_timeline(events: list[dict]):
    st.subheader("Pipeline Timeline")
    df = pd.DataFrame(events)
    fig = px.timeline(
        df,
        x_start="start_time",
        x_end="end_time",
        y="stage",
        color="stage",
        title="Pipeline Execution Timeline"
    )
    st.plotly_chart(fig, use_container_width=True)
