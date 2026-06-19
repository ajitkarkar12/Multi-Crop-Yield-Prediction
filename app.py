# ============================================================
# 🌾 Crop Yield Forecast Dashboard (Multi-Crop, State-Level)
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

# ============================================================
# 1️⃣ Streamlit Page Setup
# ============================================================
st.set_page_config(page_title="Crop Yield Forecast", layout="wide")
st.title("🌾 Crop Yield Forecast Dashboard")
st.markdown("""
This dashboard predicts future **crop yields (2025–2050)** for multiple Indian states using **XGBoost regression**.
""")

# ============================================================
# 2️⃣ Upload Dataset
# ============================================================
uploaded_file = st.file_uploader("📂 Upload your dataset (CSV with columns like Year, State, Crop, Area_ha, Production_tonnes, Yield_t_ha, Rainfall_mm):", type="csv")
if uploaded_file is None:
    st.warning("Please upload the dataset to continue.")
    st.stop()

df = pd.read_csv(uploaded_file)
st.success(f"✅ Dataset loaded successfully with {df.shape[0]} records and {df.shape[1]} columns.")

# ============================================================
# 3️⃣ Data Overview
# ============================================================
st.subheader("🔍 Data Preview")
st.dataframe(df.head())

# Rename for consistency
df.rename(columns={
    'Yield_t_ha': 'Yield (tons/ha)',
    'Area_ha': 'Area (ha)',
    'Production_tonnes': 'Production (tons)',
    'Rainfall_mm': 'Rainfall (mm)'
}, inplace=True)

# ============================================================
# 4️⃣ Sidebar Filters
# ============================================================
st.sidebar.header("🎚️ Filters")
selected_states = st.sidebar.multiselect("Select State(s)", df["State"].unique())
selected_crops = st.sidebar.multiselect("Select Crop(s)", df["Crop"].unique())

filtered_df = df.copy()
if selected_states:
    filtered_df = filtered_df[filtered_df["State"].isin(selected_states)]
if selected_crops:
    filtered_df = filtered_df[filtered_df["Crop"].isin(selected_crops)]

st.write(f"Showing **{filtered_df.shape[0]} rows** after filtering.")

# ============================================================
# 5️⃣ Historical Yield Trend
# ============================================================
st.subheader("📈 Historical Crop Yield (2000–2023)")
if not filtered_df.empty:
    avg_yield = filtered_df.groupby(["Year", "Crop"])["Yield (tons/ha)"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(10, 5))
    for crop in avg_yield["Crop"].unique():
        sub = avg_yield[avg_yield["Crop"] == crop]
        ax.plot(sub["Year"], sub["Yield (tons/ha)"], marker='o', label=crop)

    ax.set_xlabel("Year")
    ax.set_ylabel("Yield (tons/ha)")
    ax.set_title("Historical Crop Yield Trend (2000–2023)")
    ax.legend(title="Crop", loc="best")
    ax.grid(True)
    st.pyplot(fig)
else:
    st.info("Please select filters to view yield trends.")

# ============================================================
# 6️⃣ Model Training (XGBoost)
# ============================================================
st.subheader("🧠 Model Training and Forecast")

target = "Yield (tons/ha)"
X = df.drop(columns=[target])
y = df[target]

# One-hot encode categorical variables
X = pd.get_dummies(X, drop_first=True)
feature_names = X.columns  # Save for future alignment

# Normalize numeric data
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Train model
model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_scaled, y)
st.success("✅ Model trained successfully!")

# ============================================================
# 7️⃣ Forecast (2024–2050)
# ============================================================
future_years = list(range(2024, 2051))
future_data = []

crops_unique = df["Crop"].unique()
states_unique = df["State"].unique()

for crop in crops_unique:
    for state in states_unique:
        for year in future_years:
            future_data.append({
                "Year": year,
                "State": state,
                "Crop": crop,
                "Area (ha)": np.random.randint(50000, 400000),
                "Production (tons)": 0,
                "Rainfall (mm)": 800 + np.random.randint(-100, 200)
            })

future_df = pd.DataFrame(future_data)

# Encode & align columns
future_encoded = pd.get_dummies(future_df, drop_first=True)
for col in feature_names:
    if col not in future_encoded.columns:
        future_encoded[col] = 0
future_encoded = future_encoded[feature_names]

# Apply scaler
future_scaled = scaler.transform(future_encoded)

# Predict
future_df["Predicted_Yield (tons/ha)"] = model.predict(future_scaled)

st.success("✅ Forecast for 2024–2050 generated successfully!")

# ============================================================
# 8️⃣ Forecast Visualization
# ============================================================
st.subheader("📊 Forecast Yield by Year (2024–2050)")

fig2, ax2 = plt.subplots(figsize=(10, 5))
for crop in future_df["Crop"].unique():
    crop_data = future_df.groupby("Year")["Predicted_Yield (tons/ha)"].mean().reset_index()
    ax2.plot(crop_data["Year"], crop_data["Predicted_Yield (tons/ha)"], marker="o", linestyle="--", label=crop)

ax2.set_xlabel("Year")
ax2.set_ylabel("Predicted Yield (tons/ha)")
ax2.set_title("Crop Yield Forecast (2024–2050)")
ax2.legend(title="Crop")
ax2.grid(True)
st.pyplot(fig2)

# ============================================================
# 9️⃣ Historical + Forecast Comparison (Optional)
# ============================================================
st.subheader("🔄 Historical vs Forecast Comparison")

combined_fig, ax3 = plt.subplots(figsize=(10, 5))
if not filtered_df.empty:
    historical_avg = filtered_df.groupby("Year")["Yield (tons/ha)"].mean().reset_index()
    ax3.plot(historical_avg["Year"], historical_avg["Yield (tons/ha)"],
             marker="o", color="green", label="Historical (2000–2023)")

forecast_avg = future_df.groupby("Year")["Predicted_Yield (tons/ha)"].mean().reset_index()
ax3.plot(forecast_avg["Year"], forecast_avg["Predicted_Yield (tons/ha)"],
         marker="o", linestyle="--", color="red", label="Forecast (2024–2050)")

ax3.set_xlabel("Year")
ax3.set_ylabel("Yield (tons/ha)")
ax3.set_title("Historical vs Forecast Crop Yield (2000–2050)")
ax3.legend()
ax3.grid(True)
st.pyplot(combined_fig)

# ============================================================
# 🔟 Download Forecast
# ============================================================
csv = future_df.to_csv(index=False).encode('utf-8')
st.download_button(
    "📥 Download Forecast CSV",
    data=csv,
    file_name="forecast_yield_2024_2050.csv",
    mime="text/csv"
)
