
import streamlit as st
import pandas as pd
from pathlib import Path

from prediction import predict_blood_demand


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Blood Bank Demand Prediction",
    page_icon="🩸",
    layout="wide"
)

# Get the project folder location
BASE_DIR = Path(__file__).resolve().parent

# Dataset and report paths
DATA_PATH = BASE_DIR / "Data" / "feature_engineered_blood_demand.csv"
REPORT_PATH = BASE_DIR / "reports" / "model_evaluation_results.csv"


# ==========================================
# APPLICATION TITLE
# ==========================================

st.title("🩸 Blood Bank Demand Prediction System")

st.write(
    "A Machine Learning application that predicts "
    "blood demand using historical and hospital-related data."
)

st.divider()


# ==========================================
# PROJECT OVERVIEW
# ==========================================

st.header("Project Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Dataset Records", "1,827")
col2.metric("ML Models Trained", "4")
col3.metric("Best Model", "Linear Regression")

st.divider()


# ==========================================
# INTERACTIVE EDA DASHBOARD
# ==========================================

st.header("📊 Blood Demand Analytics Dashboard")

st.write(
    "Explore historical blood demand patterns "
    "and understand the factors associated with demand."
)

# Check whether the dataset exists
if DATA_PATH.exists():

    try:

        # Load feature-engineered dataset
        eda_df = pd.read_csv(DATA_PATH)

        # Convert Date column into datetime format
        eda_df["Date"] = pd.to_datetime(eda_df["Date"])

        # Check required columns
        required_columns = [
            "Year",
            "Month",
            "PredictedBloodDemand",
            "HistoricalBloodUsage",
            "BloodDonorsAvailable"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in eda_df.columns
        ]

        if missing_columns:
            st.error(
                f"Missing columns in dataset: {missing_columns}"
            )

        else:

            # ======================================
            # YEAR FILTER
            # ======================================

            st.subheader("Filter Data")

            available_years = sorted(
                eda_df["Year"].dropna().unique().tolist()
            )

            selected_year = st.selectbox(
                "Select Year for Analysis",
                options=["All Years"] + available_years
            )

            # Filter dataset
            if selected_year == "All Years":

                filtered_df = eda_df.copy()

            else:

                filtered_df = eda_df[
                    eda_df["Year"] == selected_year
                ].copy()

            # ======================================
            # KPI CARDS
            # ======================================

            st.subheader("Key Performance Indicators")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Records",
                f"{len(filtered_df):,}"
            )

            col2.metric(
                "Average Blood Demand",
                f"{filtered_df['PredictedBloodDemand'].mean():.2f}"
            )

            col3.metric(
                "Maximum Blood Demand",
                f"{filtered_df['PredictedBloodDemand'].max():.0f}"
            )

            # ======================================
            # MONTHLY BLOOD DEMAND TREND
            # ======================================

            st.subheader("Monthly Blood Demand Trend")

            monthly_demand = (
                filtered_df.groupby("Month")[
                    "PredictedBloodDemand"
                ]
                .mean()
                .reindex(range(1, 13))
            )

            month_names = [
                "Jan", "Feb", "Mar", "Apr",
                "May", "Jun", "Jul", "Aug",
                "Sep", "Oct", "Nov", "Dec"
            ]

            monthly_demand_df = pd.DataFrame({
                "Month": month_names,
                "Average Blood Demand": monthly_demand.values
            })

            st.line_chart(
                monthly_demand_df,
                x="Month",
                y="Average Blood Demand"
            )

            # ======================================
            # YEAR-WISE BLOOD DEMAND
            # ======================================

            st.subheader("Year-wise Blood Demand")

            yearly_demand = (
                eda_df.groupby("Year")[
                    "PredictedBloodDemand"
                ]
                .mean()
                .reset_index()
            )

            yearly_demand.columns = [
                "Year",
                "Average Blood Demand"
            ]

            st.bar_chart(
                yearly_demand,
                x="Year",
                y="Average Blood Demand"
            )

            # ======================================
            # HISTORICAL USAGE VS DEMAND
            # ======================================

            st.subheader(
                "Historical Blood Usage vs Blood Demand"
            )

            st.scatter_chart(
                filtered_df,
                x="HistoricalBloodUsage",
                y="PredictedBloodDemand",
                x_label="Historical Blood Usage",
                y_label="Predicted Blood Demand"
            )

            # ======================================
            # DONOR AVAILABILITY VS DEMAND
            # ======================================

            st.subheader(
                "Blood Donor Availability vs Blood Demand"
            )

            st.scatter_chart(
                filtered_df,
                x="BloodDonorsAvailable",
                y="PredictedBloodDemand",
                x_label="Blood Donors Available",
                y_label="Predicted Blood Demand"
            )

            # ======================================
            # DATASET PREVIEW
            # ======================================

            st.subheader("Dataset Preview")

            st.dataframe(
                filtered_df.head(10),
                use_container_width=True,
                hide_index=True
            )

    except Exception as e:

        st.error(
            f"Error loading EDA dashboard: {e}"
        )

else:

    st.error(
        "Feature-engineered dataset not found. "
        "Expected file: Data/feature_engineered_blood_demand.csv"
    )


# ==========================================
# BLOOD DEMAND PREDICTION SECTION
# ==========================================

st.divider()

st.header("🔮 Predict Blood Demand")

st.write(
    "Enter the details below to estimate blood demand."
)


# ==========================================
# USER INPUT FORM
# ==========================================

with st.form("prediction_form"):

    st.subheader("Calendar Information")

    selected_date = st.date_input(
        "Select Prediction Date",
        value=pd.to_datetime("2024-01-15").date(),
        min_value=pd.to_datetime("2020-01-01").date(),
        max_value=pd.to_datetime("2024-12-31").date()
    )

    # Automatically extract date features
    day_of_week = selected_date.weekday()
    month = selected_date.month
    year = selected_date.year
    day = selected_date.day
    day_of_year = selected_date.timetuple().tm_yday
    quarter = (month - 1) // 3 + 1
    is_weekend = 1 if day_of_week >= 5 else 0

    st.caption(
        f"Selected: {selected_date.strftime('%A, %d %B %Y')} "
        f"| Quarter: {quarter}"
    )

    st.divider()

    # ======================================
    # BLOOD BANK AND HOSPITAL INFORMATION
    # ======================================

    st.subheader(
        "Blood Bank and Hospital Information"
    )

    col1, col2 = st.columns(2)

    with col1:

        population = st.number_input(
            "Population",
            min_value=0,
            value=170000
        )

        events = st.selectbox(
            "Special Event",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        historical_usage = st.number_input(
            "Historical Blood Usage",
            min_value=0,
            value=200
        )

    with col2:

        hospital_admissions = st.number_input(
            "Hospital Admissions",
            min_value=0,
            value=150
        )

        donors_available = st.number_input(
            "Blood Donors Available",
            min_value=0,
            value=100
        )

        temperature = st.number_input(
            "Temperature",
            min_value=0.0,
            max_value=50.0,
            value=28.5
        )

    submit = st.form_submit_button(
        "Predict Blood Demand",
        use_container_width=True
    )


# ==========================================
# GENERATE BLOOD DEMAND PREDICTION
# ==========================================

if submit:

    input_data = {

        "DayOfWeek": day_of_week,
        "Month": month,
        "Population": population,
        "Events": events,
        "HistoricalBloodUsage": historical_usage,
        "HospitalAdmissions": hospital_admissions,
        "BloodDonorsAvailable": donors_available,
        "Temperature": temperature,
        "Year": year,
        "Day": day,
        "DayOfYear": day_of_year,
        "Quarter": quarter,
        "IsWeekend": is_weekend

    }

    try:

        prediction = predict_blood_demand(input_data)

        st.success(
            "Prediction generated successfully!"
        )

        st.subheader("Predicted Blood Demand")

        st.metric(
            label="Estimated Demand",
            value=f"{prediction:.2f} units"
        )

    except Exception as e:

        st.error(
            f"Prediction error: {e}"
        )


# ==========================================
# MODEL PERFORMANCE COMPARISON
# ==========================================

st.divider()

st.header("📈 Model Performance Comparison")

if REPORT_PATH.exists():

    try:

        results = pd.read_csv(REPORT_PATH)

        # Display comparison table
        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        # Display best model
        best_model = results.sort_values(
            by="MAE"
        ).iloc[0]

        st.success(
            f"Best Performing Model: {best_model['Model']}"
        )

        # Display model metrics
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Best Model MAE",
            f"{best_model['MAE']:.2f}"
        )

        col2.metric(
            "Best Model RMSE",
            f"{best_model['RMSE']:.2f}"
        )

        col3.metric(
            "Best Model R²",
            f"{best_model['R2 Score']:.4f}"
        )

    except Exception as e:

        st.error(
            f"Error displaying model performance: {e}"
        )

else:

    st.warning(
        "Model evaluation results are not available. "
        "Please check the reports folder."
    )


# ==========================================
# PROJECT FOOTER
# ==========================================

st.divider()

st.caption(
    "Blood Bank Demand Prediction System | "
    "Machine Learning Academic Project"
)
