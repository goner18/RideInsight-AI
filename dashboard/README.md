# RideInsight AI Dashboard

A Streamlit dashboard based on the uploaded RideInsight Jupyter notebook.

## Run locally

1. Install Python 3.10+.
2. Open a terminal in this folder.
3. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the dashboard:

   ```bash
   streamlit run app.py
   ```

5. Open the local URL shown in the terminal (usually http://localhost:8501).
6. Upload your `Bookings.csv` using the sidebar.

## Dashboard tabs

- **Overview:** booking KPIs, booking status mix, daily volume, data quality.
- **Cancellation patterns:** vehicle type, booking hour, pickup area, recorded reasons.
- **ML model:** Logistic Regression, Decision Tree, Random Forest and Gradient Boosting; model selection prioritizes cancellation F1 then ROC-AUC.
- **Booking segments:** K-Means clustering and cancellation rates by cluster.
- **Action simulator:** hypothetical cancellation-rate reduction and operational checks.

## Data expectations

The CSV must contain `Booking_Status`. `Success` is treated as a completed ride; all other non-empty statuses are treated as cancelled/unsuccessful, matching the notebook. Optional columns are used when available.

The app intentionally excludes post-outcome fields such as cancellation reasons, turnaround times and ratings from ML predictors to reduce target leakage. The simulator is a scenario estimate, not a causal forecast.
