
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Page configuration
st.set_page_config(
    page_title="AutoValue | Car Price Predictor",
    page_icon="🚗",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #17263b);
    color: white;
}
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
}
.subtitle {
    color: #aab8cc;
    font-size: 17px;
}
.section-title {
    color: #ff914d;
    font-size: 23px;
    font-weight: bold;
}
.info-card {
    background-color: #22344b;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #344b66;
    margin-bottom: 15px;
}
.result-card {
    background: linear-gradient(120deg, #ff914d, #ff623d);
    padding: 25px;
    border-radius: 15px;
    color: white;
    text-align: center;
}
.result-card h2 {
    color: white;
    font-size: 18px;
}
.result-card h1 {
    color: white;
    font-size: 36px;
}
div.stButton > button {
    background-color: #ff914d;
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: bold;
    width: 100%;
}
div.stButton > button:hover {
    background-color: #ff623d;
    color: white;
}
label {
    color: white !important;
}
</style>
""", unsafe_allow_html=True)

# Train model
@st.cache_resource
def train_model():
    df = pd.read_csv("CAR DETAILS FROM CAR DEKHO.csv")
    df = df.drop_duplicates()
    df = df.dropna(
        subset=["year", "km_driven", "selling_price"]
    )

    X = df[["year", "km_driven"]]
    y = df["selling_price"]

    model = LinearRegression()
    model.fit(X, y)

    return model

model = train_model()

# Header
st.markdown(
    '<div class="main-title">🚗 AutoValue</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart Used Car Price Prediction</div>',
    unsafe_allow_html=True
)

st.write("")
st.markdown("---")

# Introduction
st.markdown(
    '<div class="section-title">Find Your Car\'s Estimated Value</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter your car details below to estimate its selling price "
    "using Multiple Linear Regression."
)

st.write("")

# Input section
left, right = st.columns([1, 1])

with left:
    st.markdown(
        '<div class="info-card"><h3>🚘 Car Details</h3>'
        '<p>Enter the following information</p></div>',
        unsafe_allow_html=True
    )

    year = st.number_input(
        "Manufacturing Year",
        min_value=1990,
        max_value=2026,
        value=2014,
        step=1
    )

    km_driven = st.number_input(
        "Kilometres Driven",
        min_value=0,
        value=61585,
        step=1000
    )

    predict = st.button("✨ Predict Car Price")

with right:
    st.markdown(
        '<div class="info-card"><h3>📊 Prediction Details</h3>'
        '<p>Our model estimates the selling price based on:</p>'
        '<ul><li>Manufacturing Year</li>'
        '<li>Kilometres Driven</li>'
        '<li>Multiple Linear Regression</li></ul></div>',
        unsafe_allow_html=True
    )

    st.info(
        "The result is an estimated price, not a guaranteed "
        "market selling price."
    )

# Prediction
if predict:
    input_data = pd.DataFrame({
        "year": [year],
        "km_driven": [km_driven]
    })

    prediction = model.predict(input_data)[0]

    st.write("")
    st.markdown(
        f"""
        <div class="result-card">
            <h2>💰 Estimated Selling Price</h2>
            <h1>₹ {prediction:,.2f}</h1>
            <p>Your car's predicted value</p>
        </div>
        """,
        unsafe_allow_html=True
    )

# Footer
st.write("")
st.markdown("---")
st.caption(
    "AutoValue | Machine Learning Project | "
    "Algorithm: Multiple Linear Regression"
)
