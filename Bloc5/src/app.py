"""Streamlit application consuming the FastAPI service."""

from __future__ import annotations

import pandas as pd
import requests
import streamlit as st

from config import API_URL

st.set_page_config(
    page_title="Diabetes Screening & Drug Review",
    page_icon="📊",
    layout="wide",
)
st.title("Diabetes Data Science Platform")
st.caption(
    "Diabetes screening/orientation and drug-review sentiment analysis."
)

screening_tab, review_tab, reviews_drugs_tab = st.tabs(
    ["Diabetes Screening", "Drug Review Sentiment", "reviews_drugs"]
)

GENERAL_HEALTH_LABELS = {
    -1: "Unknown / not reported",
    1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor",
}
AGE_GROUP_LABELS = {
    -1: "Unknown / not reported",
    1: "18–24 years", 2: "25–29 years", 3: "30–34 years", 4: "35–39 years",
    5: "40–44 years", 6: "45–49 years", 7: "50–54 years", 8: "55–59 years",
    9: "60–64 years", 10: "65–69 years", 11: "70–74 years", 12: "75–79 years",
    13: "80 years or older",
}
EDUCATION_LABELS = {
    -1: "Unknown / refused",
    1: "Never attended school or only kindergarten",
    2: "Grades 1 through 8 (Elementary)",
    3: "Grades 9 through 11 (Some high school)",
    4: "Grade 12 or GED (High school graduate)",
    5: "College 1 to 3 years (Some college or technical school)",
    6: "College 4 years or more (College graduate)",
}
INCOME_LABELS = {
    -1: "Unknown / not sure / refused",
    1: "Less than $10,000", 2: "$10,000 to less than $15,000",
    3: "$15,000 to less than $20,000", 4: "$20,000 to less than $25,000",
    5: "$25,000 to less than $35,000", 6: "$35,000 to less than $50,000",
    7: "$50,000 to less than $75,000", 8: "$75,000 to less than $100,000",
    9: "$100,000 to less than $150,000", 10: "$150,000 to less than $200,000",
    11: "$200,000 or more",
}
SEX_LABELS = {0: "Male", 1: "Female"}
YES_NO_LABELS = {-1: "Unknown / not sure", 0: "No", 1: "Yes"}
RISK_LEVEL_LABELS = {"low": "Low", "intermediate": "Intermediate", "high": "High"}


def select_labeled(label: str, labels: dict, default_value):
    options = list(labels.keys())
    return st.selectbox(
        label,
        options,
        index=options.index(default_value),
        format_func=lambda value: labels[value],
    )


def day_label(value: int) -> str:
    if value == -1:
        return "Unknown / not reported"
    if value == 0:
        return "No days"
    if value == 1:
        return "1 day"
    return f"{value} days"


def select_days(label: str, default_value: int = 0) -> int:
    options = [-1, *range(0, 31)]
    return st.selectbox(
        label,
        options,
        index=options.index(default_value),
        format_func=day_label,
    )


def get_json(path: str) -> dict:
    response = requests.get(f"{API_URL}{path}", timeout=60)
    response.raise_for_status()
    return response.json()


def post_json(path: str, payload: dict) -> dict:
    response = requests.post(f"{API_URL}{path}", json=payload, timeout=60)
    response.raise_for_status()
    return response.json()


with screening_tab:
    st.header("Diabetes Screening and Orientation")
    st.info(
        "The categories follow the U.S. BRFSS 2023 reference system. "
        "The result is an orientation score, not a diagnosis."
    )

    col1, col2 = st.columns(2)
    with col1:
        bmi = st.number_input("Body Mass Index (BMI)", 10.0, 80.0, 27.0, 0.1)
        mental_health_days = select_days("Days of poor mental health during the past 30 days")
        physical_health_days = select_days("Days of poor physical health during the past 30 days")
        general_health = select_labeled("General health", GENERAL_HEALTH_LABELS, 3)
        age_group = select_labeled("Age group", AGE_GROUP_LABELS, 8)
        education = select_labeled("Education level — U.S. system", EDUCATION_LABELS, 5)
        income = select_labeled("Annual household income — U.S. dollars", INCOME_LABELS, 7)

    with col2:
        sex = select_labeled("Sex — BRFSS reference", SEX_LABELS, 0)
        medical_cost_barrier = select_labeled(
            "Could not see a doctor because of cost during the past 12 months",
            YES_NO_LABELS, 0,
        )
        current_smoker = select_labeled("Current smoker", YES_NO_LABELS, 0)
        physical_inactivity = select_labeled(
            "No physical activity or exercise during the past 30 days, other than work",
            YES_NO_LABELS, 0,
        )
        high_blood_pressure = select_labeled(
            "High blood pressure reported by a healthcare professional", YES_NO_LABELS, 0
        )
        high_cholesterol = select_labeled(
            "High cholesterol reported by a healthcare professional", YES_NO_LABELS, 0
        )
        heavy_drinking = select_labeled(
            "Heavy alcohol consumption according to the BRFSS definition", YES_NO_LABELS, 0
        )

    if st.button("Calculate screening score", type="primary"):
        payload = {
            "bmi": bmi,
            "mental_health_days": mental_health_days,
            "physical_health_days": physical_health_days,
            "general_health": general_health,
            "age_group": age_group,
            "education": education,
            "income": income,
            "sex": sex,
            "medical_cost_barrier": medical_cost_barrier,
            "current_smoker": current_smoker,
            "physical_inactivity": physical_inactivity,
            "high_blood_pressure": high_blood_pressure,
            "high_cholesterol": high_cholesterol,
            "heavy_drinking": heavy_drinking,
        }
        try:
            result = post_json("/screening/predict", payload)
            st.metric("Estimated probability", f"{result['risk_score']:.1%}")
            st.write("Orientation level:", RISK_LEVEL_LABELS[result["risk_level"]])
            st.write("Clinical screening orientation:", "Yes" if result["screening_orientation"] else "No")
            st.info(result["recommendation"])
            st.caption(result["disclaimer"])
        except Exception as exc:
            st.error(f"API error: {exc}")


with review_tab:
    st.header("Drug Review Sentiment")
    st.write(
        "Choose a drug from the dataset, write an English-language review, then add it. "
        "The TF-IDF + Dense model classifies the sentiment before the review is stored."
    )

    try:
        drugs_result = get_json("/drugs")
        drugs = drugs_result["drugs"]
    except Exception as exc:
        drugs = []
        st.error(f"Unable to load the drug list: {exc}")

    selected_drug = st.selectbox(
        "Drug",
        drugs if drugs else ["No drug available"],
        disabled=not drugs,
    )
    st.caption(f"{len(drugs)} drugs available in the diabetes-review dataset.")

    review = st.text_area(
        "Your review",
        value="This medication helped me a lot and the side effects were manageable.",
        height=160,
    )

    if st.button("Analyze and add review", type="primary", disabled=not drugs):
        if len(review.strip()) < 10:
            st.warning("Please write a more complete review (at least 10 characters).")
        else:
            try:
                result = post_json(
                    "/reviews",
                    {"drug_name": selected_drug, "review": review},
                )
                st.success(f"Review added for {result['drug_name']}.")
                st.metric("Detected sentiment", result["sentiment"].capitalize())
                st.write("Positive probability:", f"{result['positive_probability']:.1%}")
                st.write("Model: TF-IDF + Dense")
                st.caption(result["disclaimer"])
            except Exception as exc:
                st.error(f"API error: {exc}")


with reviews_drugs_tab:
    st.header("reviews_drugs")
    st.write(
        "Positive and negative review counts by drug. Counts combine the prepared Bloc 4 dataset "
        "with reviews added through this application."
    )

    try:
        summary_result = get_json("/reviews/drugs")
        summary = pd.DataFrame(summary_result["reviews_drugs"])
        if not summary.empty:
            summary = summary.sort_values(
                "drug_name",
                key=lambda series: series.astype(str).str.casefold(),
            ).reset_index(drop=True)
    except Exception as exc:
        summary = pd.DataFrame()
        st.error(f"Unable to load reviews_drugs: {exc}")

    if not summary.empty:
        drug_options = summary["drug_name"].tolist()
        selected_summary_drug = st.selectbox(
            "Drug to inspect",
            drug_options,
            key="reviews_drugs_selected_drug",
        )
        selected_row = summary[summary["drug_name"] == selected_summary_drug].iloc[0]

        col_positive, col_negative, col_total = st.columns(3)
        col_positive.metric("Positive reviews", int(selected_row["positive_reviews"]))
        col_negative.metric("Negative reviews", int(selected_row["negative_reviews"]))
        col_total.metric("Total reviews", int(selected_row["total_reviews"]))

        st.dataframe(
            summary.rename(
                columns={
                    "drug_name": "Drug",
                    "positive_reviews": "Positive reviews",
                    "negative_reviews": "Negative reviews",
                    "total_reviews": "Total reviews",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No review summary is available.")
