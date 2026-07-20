import streamlit as st
import joblib
import numpy as np

# -----------------------------------
# Load Model
# -----------------------------------
model = joblib.load("model.pkl")

MODEL_R2 = 0.8051
MODEL_MAE = 32754

# -----------------------------------
# Page Configuration
# -----------------------------------
st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# -----------------------------------
# Display Banner Image
# -----------------------------------
st.image("house.jpg", use_container_width=True)

# -----------------------------------
# Custom CSS
# -----------------------------------
st.markdown("""
<style>

.main{
    background-color:#f4f7fc;
}

h1{
    color:#1565C0;
}

.stButton>button{
    background-color:#1565C0;
    color:white;
    border-radius:10px;
    height:55px;
    width:100%;
    font-size:18px;
    font-weight:bold;
}

.stButton>button:hover{
    background-color:#0D47A1;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# Sidebar
# -----------------------------------
st.sidebar.title("📘 About")

st.sidebar.info("""
### California House Price Prediction

This Machine Learning application predicts house prices using a trained **Random Forest Regression** model.

### Technologies Used

- Python
- Streamlit
- Scikit-Learn
- NumPy
- Joblib

Developed by **Masmo**
""")

# -----------------------------------
# Main Title
# -----------------------------------
st.title("🏠 California House Price Prediction")

st.markdown("""
### Predict California House Prices Using Machine Learning

This application uses a **Random Forest Regression** model trained on the California Housing Dataset.

Enter the property details below and click **Predict House Price**.
""")

st.info("""
🤖 **Model:** Random Forest Regressor

📊 **Dataset:** California Housing Dataset

🎯 **Machine Learning Task:** Regression
""")

# -----------------------------------
# Input Section
# -----------------------------------

col1, col2 = st.columns(2)

with col1:

    MedInc = st.slider(
        "Median Income",
        0.0,
        15.0,
        5.0,
        0.1
    )

    HouseAge = st.slider(
        "House Age",
        1,
        60,
        20
    )

    AveRooms = st.slider(
        "Average Rooms",
        1.0,
        15.0,
        5.0,
        0.1
    )

    AveBedrms = st.slider(
        "Average Bedrooms",
        1.0,
        10.0,
        1.0,
        0.1
    )

with col2:

    Population = st.number_input(
        "Population",
        min_value=1,
        value=1000
    )

    AveOccup = st.slider(
        "Average Occupancy",
        1.0,
        10.0,
        3.0,
        0.1
    )

    Latitude = st.number_input(
        "Latitude",
        value=37.0
    )

    Longitude = st.number_input(
        "Longitude",
        value=-122.0
    )

# -----------------------------------
# Prediction
# -----------------------------------

if st.button("🔮 Predict House Price"):

    features = np.array([[
        MedInc,
        HouseAge,
        AveRooms,
        AveBedrms,
        Population,
        AveOccup,
        Latitude,
        Longitude
    ]])

    prediction = model.predict(features)[0]

    predicted_price = prediction * 100000

    st.balloons()

    st.success("Prediction Completed Successfully!")

    st.metric(
        label="💰 Estimated House Price",
        value=f"${predicted_price:,.2f}"
    )

    st.markdown("---")

    st.subheader("📊 Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "R² Score",
            f"{MODEL_R2:.2%}"
        )

    with col2:
        st.metric(
            "Mean Absolute Error",
            f"${MODEL_MAE:,.0f}"
        )

    with st.expander("📖 How does this model work?"):

        st.write("""
This application predicts California house prices using a **Random Forest Regression** model.

### Features Used

- Median Income
- House Age
- Average Rooms
- Average Bedrooms
- Population
- Average Occupancy
- Latitude
- Longitude

The model was trained on the **California Housing Dataset** from Scikit-Learn.
""")

# -----------------------------------
# Footer
# -----------------------------------

st.markdown("---")

st.caption("© 2026 | California House Price Prediction | Developed by Masmo")