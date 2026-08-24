---
title: Diabetes Screening & Drug Review Sentiment
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Diabetes Data Science Platform

Public preview of two models:

- diabetes screening/orientation using the optimized Random Forest pipeline;
- drug-review sentiment analysis using the TF-IDF + Dense model.

The Space runs a single Docker container. Streamlit is exposed on port `7860`; FastAPI runs internally on port `8000`.

## Data handling

Screening inputs are used only for inference. Reviews added through **Analyze and add review** are classified and appended to `data/reviews_drugs.csv`.

The CSV is local container storage and may be reset during a rebuild or restart. It must not be treated as durable persistence.

## Limitations

The screening output is an orientation score, not a medical diagnosis. The sentiment output reflects language expressed in a review and does not measure clinical effectiveness or provide therapeutic advice.

Users should not enter identifiable or sensitive personal information in free-text reviews.

## Runtime

`PYTHONPATH=/app` allows both Uvicorn (`src.api`) and Streamlit (`src/app.py`) to import the shared root `config.py` consistently.
