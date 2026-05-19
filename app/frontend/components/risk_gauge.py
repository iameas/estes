import plotly.graph_objects as go
import streamlit as st


def show_risk_gauge(probability):

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,

        title={"text": "Cancer Risk Probability"},

        gauge={
            "axis": {"range": [0, 100]},

            "steps": [
                {"range": [0, 30], "color": "lightgreen"},
                {"range": [30, 70], "color": "yellow"},
                {"range": [70, 100], "color": "red"},
            ],
        }
    ))

    st.plotly_chart(fig, use_container_width=True)