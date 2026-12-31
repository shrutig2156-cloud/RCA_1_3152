
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.set_page_config(
    page_title="Used Car Price Prediction",
    page_icon="🚗"
)

st.title("🚗 Used Car Price Prediction")

st.write(
    "Predict the selling price of a used car "
    "using Multiple Linear Regression."
)

@st.cache_resource
def train_model():

    df = pd.read_csv("CAR DETAILS FROM CAR DEKHO.csv")

    df = df.drop_duplicates()
    df = df.dropna(subset=["year", "km_driven", "selling_price"])

    X = df[["year", "km_driven"]]
    y = df["selling_price"]

    model = LinearRegression()
    model.fit(X, y)

    return model, df

model, df = train_model()

st.subheader("Enter Car Details")

year = st.number_input(
    "Manufacturing Year",
    min_value=1990,
    max_value=2026,
    value=2014
)

km_driven = st.number_input(
    "Kilometres Driven",
    min_value=0,
    value=61585
)

if st.button("Predict Selling Price"):

    input_data = pd.DataFrame({
        "year": [year],
        "km_driven": [km_driven]
    })

    prediction = model.predict(input_data)[0]

    st.success(
        f"Estimated Selling Price: ₹{prediction:,.2f}"
    )

st.caption(
    "Model: Multiple Linear Regression | "
    "Features: Year and Kilometres Driven"
)
