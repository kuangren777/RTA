"""Diff viewer component."""
import streamlit as st
import difflib

def render_diff(before: str, after: str, title: str = "Diff"):
    st.subheader(title)
    diff = difflib.unified_diff(
        before.splitlines(keepends=True),
        after.splitlines(keepends=True),
        lineterm=""
    )
    diff_text = "".join(diff)
    st.code(diff_text, language="diff")
