import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="Machine Failure Risk", page_icon="⚙️", layout="centered")

TEAL, RED, GREEN, GRAY = "#2F6F73", "#B5483D", "#3F7D58", "#8A8F94"

st.markdown(
    """
    <style>
    .box {border-radius: 10px; padding: 14px 16px; font-size: 16px; margin: 8px 0 14px 0;}
    .bad  {background: #F1DEDA; color: #7A2E25;}
    .good {background: #DCEADF; color: #2B5A3E;}
    .note {color: #6B7075; font-size: 13px;}
    </style>
    """,
    unsafe_allow_html=True,
)


def box(text, kind):
    st.markdown(f'<div class="box {kind}">{text}</div>', unsafe_allow_html=True)


@st.cache_resource
def load():
    model = joblib.load(BASE / "model.joblib")
    meta = json.load(open(BASE / "meta.json"))
    try:
        import shap
        explainer = shap.TreeExplainer(model)
    except Exception:
        explainer = None
    return model, meta, explainer


model, meta, explainer = load()

NAMES = {
    "Air_temperature_K": "Air temperature",
    "Process_temperature_K": "Process temperature",
    "Rotational_speed_rpm": "Rotational speed",
    "Torque_Nm": "Torque",
    "Tool_wear_min": "Tool wear",
    "temp_diff": "Temperature difference",
    "power": "Power",
    "Type_L": "Type L",
    "Type_M": "Type M",
}

st.title("Machine Failure Risk")
st.caption("Predicts failure probability and recommends a maintenance decision. "
           "Trained on the synthetic AI4I 2020 dataset.")

tab1, tab2, tab3 = st.tabs(["Predict", "Model performance", "About"])

with tab1:
    st.subheader("Machine readings")
    c1, c2 = st.columns(2)
    with c1:
        type_ = st.selectbox("Product type", ["L", "M", "H"])
        air = st.number_input("Air temperature [K]", 290.0, 310.0, 300.0, 0.1)
        proc = st.number_input("Process temperature [K]", 300.0, 320.0, 310.0, 0.1)
    with c2:
        rpm = st.number_input("Rotational speed [rpm]", 1000.0, 3000.0, 1500.0, 10.0)
        torque = st.number_input("Torque [Nm]", 0.0, 100.0, 40.0, 0.5)
        wear = st.number_input("Tool wear [min]", 0.0, 300.0, 100.0, 5.0)

    row = {
        "Air_temperature_K": air,
        "Process_temperature_K": proc,
        "Rotational_speed_rpm": rpm,
        "Torque_Nm": torque,
        "Tool_wear_min": wear,
        "temp_diff": proc - air,
        "power": torque * rpm * 2 * np.pi / 60,
        "Type_L": int(type_ == "L"),
        "Type_M": int(type_ == "M"),
    }
    X = pd.DataFrame([row])[meta["columns"]]
    p = float(model.predict_proba(X)[0, 1])

    st.subheader("Cost analysis")
    k1, k2 = st.columns(2)
    c_m = k1.number_input("Maintenance cost", 0, 1_000_000, 1000, 100)
    c_f = k2.number_input("Failure cost", 0, 10_000_000, 20000, 1000)

    expected_loss = p * c_f
    break_even = (c_m / c_f) if c_f > 0 else 1.0
    maintain = expected_loss > c_m

    st.subheader("Result")
    m1, m2, m3 = st.columns(3)
    m1.metric("Failure probability", f"{p:.1%}")
    m2.metric("Expected loss if you wait", f"{expected_loss:,.0f}")
    m3.metric("Maintenance cost", f"{c_m:,.0f}")

    if maintain:
        box("Recommend maintenance. The expected loss from a failure is higher "
            "than the cost of maintaining now.", "bad")
    else:
        box("Machine OK. Maintaining now costs more than the expected loss.", "good")
    st.markdown(
        f'<p class="note">Decision rule: maintain when failure probability is above '
        f'maintenance cost / failure cost = {break_even:.1%}.</p>',
        unsafe_allow_html=True,
    )

    st.subheader("Why this prediction?")
    if explainer is None:
        st.info("SHAP is not available in this environment.")
    else:
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)[0]
        order = np.argsort(np.abs(sv))
        labels = [NAMES.get(meta["columns"][i], meta["columns"][i]) for i in order]
        vals = sv[order]

        fig, ax = plt.subplots(figsize=(6, 3.6))
        fig.patch.set_facecolor("#F6F4EE")
        ax.set_facecolor("#F6F4EE")
        ax.barh(labels, vals, color=[RED if v > 0 else TEAL for v in vals])
        ax.axvline(0, color=GRAY, lw=0.8)
        ax.set_xlabel("Effect on failure risk (SHAP, log-odds)")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown('<p class="note">Red bars push the risk up, teal bars push it down.</p>',
                    unsafe_allow_html=True)

with tab2:
    st.subheader("Model comparison")
    st.caption("5-fold stratified cross-validation on the training set (8,000 rows). "
               "Random guessing scores about 0.034 PR-AUC.")
    cv = pd.DataFrame(
        {
            "Model": ["GradBoost", "RandomForest", "LightGBM", "XGBoost",
                      "DecisionTree", "SVM", "KNN", "LogReg"],
            "Train PR-AUC": [0.963, 0.998, 1.000, 0.994, 0.859, 0.769, 0.737, 0.483],
            "CV PR-AUC": [0.885, 0.870, 0.861, 0.822, 0.755, 0.694, 0.517, 0.484],
        }
    )
    cv["Gap"] = (cv["Train PR-AUC"] - cv["CV PR-AUC"]).round(3)
    st.dataframe(cv.set_index("Model"), use_container_width=True)
    st.bar_chart(cv.set_index("Model")["CV PR-AUC"], color=TEAL)

    st.subheader("Top 3 on the test set")
    st.caption("Threshold chosen by cross-validation on the training set, "
               "then applied once to the test set (2,000 rows, 68 failures). "
               "Cost = (alarms x 1,000) + (missed failures x 20,000).")
    top = pd.DataFrame(
        {
            "Model": ["LightGBM", "GradBoost", "RandomForest"],
            "Threshold": [0.01, 0.03, 0.13],
            "Recall": [0.93, 0.94, 0.93],
            "Precision": [0.43, 0.37, 0.40],
            "Accuracy": [0.96, 0.94, 0.95],
            "Missed failures": [5, 4, 5],
            "False alarms": [83, 111, 96],
            "Total cost": [246000, 255000, 259000],
        }
    )
    st.dataframe(top.set_index("Model"), use_container_width=True)
    st.markdown(
        '<p class="note">Accuracy is lower than a default-threshold model (about 0.99) '
        'on purpose: a missed failure costs 20x a maintenance visit, so the threshold is '
        'set low and the system accepts extra alarms. The three models are within one '
        'failure of each other in cost, so the ranking is not statistically meaningful. '
        'No maintenance at all would cost 1,360,000 on the same test set.</p>',
        unsafe_allow_html=True,
    )

    st.subheader("Sensitivity to the cost ratio (GradBoost)")
    sens = pd.DataFrame(
        {
            "Failure / maintenance cost": ["5x", "10x", "20x", "50x"],
            "Best threshold": [0.20, 0.15, 0.03, 0.01],
            "Test cost": [126000, 180000, 255000, 384000],
            "No maintenance": [340000, 680000, 1360000, 3400000],
            "Saving %": [62.9, 73.5, 81.2, 88.7],
        }
    )
    st.dataframe(sens.set_index("Failure / maintenance cost"), use_container_width=True)

with tab3:
    st.subheader("About")
    st.markdown(
        """
        **Data.** AI4I 2020 Predictive Maintenance dataset: 10,000 rows, about 3.4% failures.
        It is synthetic, so real plants will behave differently.

        **Pipeline.** The failure-cause columns (TWF, HDF, PWF, OSF, RNF) are excluded
        from training because they leak the target. Two engineered features are added:
        temperature difference (heat dissipation) and power (torque x angular speed).

        **Model.** Gradient Boosting, chosen on cross-validated PR-AUC and stability.

        **Limitations.** Synthetic data, one train/test split, and cost values that are
        assumptions. Replace them with your own figures in the Predict tab.
        """
    )
    st.markdown(f'<p class="note">Cross-validated decision threshold from the notebook: '
                f'{meta.get("threshold", 0.03)}</p>', unsafe_allow_html=True)
