import streamlit as st


def patient_input_form():

    st.sidebar.header("Patient Clinical Data")

    data = {
        "radius_mean": st.sidebar.number_input("Radius Mean"),
        "texture_mean": st.sidebar.number_input("Texture Mean"),
        "perimeter_mean": st.sidebar.number_input("Perimeter Mean"),
        "area_mean": st.sidebar.number_input("Area Mean"),
        "smoothness_mean": st.sidebar.number_input("Smoothness Mean"),

        "compactness_mean": st.sidebar.number_input("Compactness Mean"),
        "concavity_mean": st.sidebar.number_input("Concavity Mean"),
        "concave_points_mean": st.sidebar.number_input("Concave Points Mean"),
        "symmetry_mean": st.sidebar.number_input("Symmetry Mean"),
        "fractal_dimension_mean": st.sidebar.number_input("Fractal Dimension Mean"),

        "radius_se": st.sidebar.number_input("Radius SE"),
        "texture_se": st.sidebar.number_input("Texture SE"),
        "perimeter_se": st.sidebar.number_input("Perimeter SE"),
        "area_se": st.sidebar.number_input("Area SE"),
        "smoothness_se": st.sidebar.number_input("Smoothness SE"),

        "compactness_se": st.sidebar.number_input("Compactness SE"),
        "concavity_se": st.sidebar.number_input("Concavity SE"),
        "concave_points_se": st.sidebar.number_input("Concave Points SE"),
        "symmetry_se": st.sidebar.number_input("Symmetry SE"),
        "fractal_dimension_se": st.sidebar.number_input("Fractal Dimension SE"),

        "radius_worst": st.sidebar.number_input("Radius Worst"),
        "texture_worst": st.sidebar.number_input("Texture Worst"),
        "perimeter_worst": st.sidebar.number_input("Perimeter Worst"),
        "area_worst": st.sidebar.number_input("Area Worst"),
        "smoothness_worst": st.sidebar.number_input("Smoothness Worst"),

        "compactness_worst": st.sidebar.number_input("Compactness Worst"),
        "concavity_worst": st.sidebar.number_input("Concavity Worst"),
        "concave_points_worst": st.sidebar.number_input("Concave Points Worst"),
        "symmetry_worst": st.sidebar.number_input("Symmetry Worst"),
        "fractal_dimension_worst": st.sidebar.number_input("Fractal Dimension Worst")
    }

    return data