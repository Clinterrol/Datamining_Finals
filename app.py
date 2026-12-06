"""E-Commerce Customer Satisfaction Classification - Streamlit app.

Run with:  python -m streamlit run app.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import predictor as P

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "data" / "final_cleaned_dataset.csv"
OUT = BASE / "outputs"

GREEN, RED, BLUE, GRAY = "#2F9E5B", "#D64545", "#3B5BDB", "#5A6272"

st.set_page_config(page_title="Customer Satisfaction Classifier", page_icon="🛍️", layout="wide")

st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .block-container {padding-top: 2rem; max-width: 1100px;}
    h1 {font-size: 2rem !important; line-height: 1.2 !important;}
    .sub {color: #5A6272; font-size: 1.05rem; margin: -0.4rem 0 1.4rem 0;}
    .card {border: 1px solid #E2E5EC; border-radius: 12px; padding: 16px 18px; background: #fff;}
    .card .lbl {color: #5A6272; font-size: 0.85rem;}
    .card .val {font-size: 1.6rem; font-weight: 700; margin-top: 4px; color: #1F2430;}
    .badge {display: inline-block; padding: 8px 20px; border-radius: 999px;
            font-weight: 700; font-size: 1.3rem;}
    .step {border: 1px solid #E2E5EC; border-radius: 12px; padding: 14px 16px; background: #fff;}
    .step b {color: #3B5BDB;}
    section[data-testid="stSidebar"] {background: #F0F2F6;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- cached loaders ----------
@st.cache_resource
def get_bundle():
    return P.load_bundle()


@st.cache_data
def get_data():
    return pd.read_csv(DATA_FILE)


@st.cache_data
def get_comparison():
    f = OUT / "model_comparison.csv"
    return pd.read_csv(f) if f.exists() else None


def card(label, value):
    st.markdown(
        f"<div class='card'><div class='lbl'>{label}</div><div class='val'>{value}</div></div>",
        unsafe_allow_html=True,
    )


def clean_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=GRAY)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#C9CEDA")


# ---------- sidebar ----------
st.sidebar.markdown("### 🛍️ Customer Satisfaction Classifier")
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Predict", "Data Insights", "Model Performance"],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.caption("Data Mining Finals · National Teachers College")


# ======================= HOME =======================
if page == "Home":
    st.title("E-Commerce Customer Satisfaction Classification")
    st.markdown(
        "<div class='sub'>Using review sentiment, product ratings, and service experience</div>",
        unsafe_allow_html=True,
    )

    data = get_data()
    comp = get_comparison()
    best_name, best_acc = "Logistic Regression", "78.1%"
    if comp is not None and len(comp):
        best = comp.sort_values("F1(macro)", ascending=False).iloc[0]
        best_name, best_acc = best["Model"], f"{best['Accuracy']:.1%}"

    c1, c2, c3 = st.columns(3)
    with c1:
        card("Dataset", f"{len(data):,} reviews")
    with c2:
        card("Best model", best_name)
    with c3:
        card("Accuracy", best_acc)

    st.markdown("")
    st.subheader("How it works")
    s1, s2, s3 = st.columns(3)
    s1.markdown("<div class='step'><b>1. Enter</b><br>Type a customer review, the delivery time, price, and payment type.</div>", unsafe_allow_html=True)
    s2.markdown("<div class='step'><b>2. Analyze</b><br>The app scores the review sentiment and prepares the inputs the same way the training data was prepared.</div>", unsafe_allow_html=True)
    s3.markdown("<div class='step'><b>3. Predict</b><br>The trained model predicts whether the customer is Satisfied or Not Satisfied.</div>", unsafe_allow_html=True)

    st.markdown("")
    with st.expander("About this project and its limitations"):
        st.markdown(
            """
            - **Goal:** classify a customer as *Satisfied* or *Not Satisfied* (Neutral and Dissatisfied are grouped).
            - **Data:** Olist Brazilian E-Commerce reviews, translated from Portuguese to English and scored with VADER sentiment.
            - **Features:** review sentiment, delivery days, price, and payment type.
            - **Limits:** only four features are used, sentiment comes from machine-translated text, and prices are in Brazilian reais (R$).
            - Write reviews in **English** for the best results.
            """
        )

# ======================= PREDICT =======================
elif page == "Predict":
    st.title("Predict Satisfaction")
    st.markdown("<div class='sub'>Enter the order details to predict how the customer feels.</div>", unsafe_allow_html=True)

    bundle = get_bundle()
    pay_options = list(P.PAYMENT_MAP.keys())

    # default widget values
    st.session_state.setdefault("review", "")
    st.session_state.setdefault("delivery", 7.0)
    st.session_state.setdefault("price", 120.0)
    st.session_state.setdefault("payment", pay_options[0])

    def use_sample(kind):
        if kind == "happy":
            st.session_state.review = "Fast delivery and the product is excellent. Very happy with my purchase!"
            st.session_state.delivery, st.session_state.price = 4.0, 120.0
            st.session_state.payment = "Credit card"
        else:
            st.session_state.review = "The product arrived very late and was damaged. I want a refund."
            st.session_state.delivery, st.session_state.price = 28.0, 250.0
            st.session_state.payment = "Boleto (bank slip)"

    tab_one, tab_batch = st.tabs(["Single prediction", "Batch (CSV)"])

    with tab_one:
        left, right = st.columns([1.2, 1])

        with left:
            with st.container(border=True):
                st.text_area("Customer review (English)", key="review", height=120,
                             placeholder="Example: The delivery was fast and the product works great.")
                a, b = st.columns(2)
                with a:
                    st.number_input("Delivery time (days)", min_value=0.0, max_value=120.0, step=1.0, key="delivery")
                with b:
                    st.number_input("Order price (R$)", min_value=1.0, max_value=20000.0, step=10.0, key="price")
                st.selectbox("Payment type", pay_options, key="payment")

                b1, b2, b3 = st.columns([1, 1, 1])
                b1.button("Use happy sample", on_click=use_sample, args=("happy",))
                b2.button("Use complaint sample", on_click=use_sample, args=("bad",))
                go = b3.button("Predict", type="primary")

            if st.session_state.delivery > P.DELIVERY_MAX or st.session_state.price > P.PRICE_MAX:
                st.warning(
                    f"Delivery above {P.DELIVERY_MAX:.0f} days or price above R${P.PRICE_MAX:.0f} is outside "
                    "the range the model was trained on, so the prediction may be less reliable."
                )

        if go:
            if not st.session_state.review.strip():
                st.session_state.result = None
                st.warning("Please type a review first.")
            else:
                try:
                    st.session_state.result = P.predict_one(
                        bundle,
                        st.session_state.review,
                        st.session_state.delivery,
                        st.session_state.price,
                        st.session_state.payment,
                    )
                except ImportError:
                    st.session_state.result = None
                    st.error("The sentiment library is missing. Run:  pip install vaderSentiment")

        with right:
            res = st.session_state.get("result")
            with st.container(border=True):
                if not res:
                    st.markdown("#### Result")
                    st.caption("Fill in the form and press **Predict**.")
                else:
                    ok = res["label"] == "Satisfied"
                    color, bg = ("#176B3A", "#E6F6EC") if ok else ("#B42318", "#FDECEA")
                    st.caption("Prediction")
                    st.markdown(
                        f"<div class='badge' style='background:{bg};color:{color}'>{res['label']}</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown("")
                    st.caption(f"Probability Satisfied: {res['p_satisfied']:.0%}")
                    st.progress(float(res["p_satisfied"]))
                    st.caption(f"Probability Not Satisfied: {res['p_not_satisfied']:.0%}")
                    st.progress(float(res["p_not_satisfied"]))
                    m1, m2 = st.columns(2)
                    m1.metric("Confidence", f"{max(res['p_satisfied'], res['p_not_satisfied']):.0%}")
                    m2.metric("Sentiment score", f"{res['sentiment']:+.2f}")
                    st.caption(f"The review reads as **{P.sentiment_label(res['sentiment']).lower()}**.")

        res = st.session_state.get("result")
        if res and res["contributions"]:
            st.markdown("##### What influenced this prediction")
            st.bar_chart(pd.Series(res["contributions"], name="Effect"))
            st.caption("Bars above zero push the prediction toward Satisfied; bars below zero push it toward Not Satisfied.")

    with tab_batch:
        st.write("Upload a CSV to predict many reviews at once. Required columns: "
                 "`review`, `delivery_days`, `price`, `payment_type` "
                 "(credit_card, boleto, voucher, or debit_card).")
        template = pd.DataFrame({
            "review": ["Great product, arrived fast!", "Late delivery and the box was damaged."],
            "delivery_days": [5, 25],
            "price": [99.9, 180.0],
            "payment_type": ["credit_card", "boleto"],
        })
        st.download_button("Download CSV template", template.to_csv(index=False).encode("utf-8"),
                           file_name="batch_template.csv", mime="text/csv")
        up = st.file_uploader("Upload CSV", type="csv")
        if up is not None:
            try:
                out = P.predict_batch(bundle, pd.read_csv(up))
                n_sat = int((out["prediction"] == "Satisfied").sum())
                c1, c2, c3 = st.columns(3)
                c1.metric("Rows", len(out))
                c2.metric("Satisfied", n_sat)
                c3.metric("Not Satisfied", len(out) - n_sat)
                st.dataframe(out)
                st.download_button("Download results", out.to_csv(index=False).encode("utf-8"),
                                   file_name="predictions.csv", mime="text/csv")
            except ImportError:
                st.error("The sentiment library is missing. Run:  pip install vaderSentiment")
            except Exception as e:
                st.error(f"Could not process the file: {e}")

# ======================= DATA INSIGHTS =======================
elif page == "Data Insights":
    st.title("Data Insights")
    st.markdown("<div class='sub'>Graphs from the cleaned dataset used to train the model.</div>", unsafe_allow_html=True)

    d = get_data().copy()
    d["group"] = np.where(d["satisfaction"] == "Satisfied", "Satisfied", "Not Satisfied")

    c1, c2, c3 = st.columns(3)
    with c1:
        card("Records", f"{len(d):,}")
    with c2:
        card("Attributes", f"{d.shape[1]}")
    with c3:
        card("Satisfied", f"{(d['group'] == 'Satisfied').mean():.1%}")

    st.markdown("")
    g1, g2 = st.columns(2)

    with g1:
        st.markdown("##### Class distribution")
        counts = d["group"].value_counts().reindex(["Satisfied", "Not Satisfied"])
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        bars = ax.bar(counts.index, counts.values, color=[GREEN, RED], width=0.55)
        for bar, v in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 20, f"{v:,}", ha="center", color=GRAY, fontsize=9)
        ax.set_ylabel("Records", color=GRAY)
        clean_axes(ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Satisfied is the majority class, so accuracy alone can be misleading.")

    with g2:
        st.markdown("##### Review sentiment by class")
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        bins = np.linspace(-1, 1, 21)
        ax.hist(d.loc[d["group"] == "Satisfied", "sentiment_score"], bins=bins, alpha=0.7, color=GREEN, label="Satisfied")
        ax.hist(d.loc[d["group"] == "Not Satisfied", "sentiment_score"], bins=bins, alpha=0.7, color=RED, label="Not Satisfied")
        ax.set_xlabel("Sentiment score", color=GRAY)
        ax.set_ylabel("Records", color=GRAY)
        ax.legend(frameon=False)
        clean_axes(ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Satisfied customers tend to write more positive reviews.")

    g3, g4 = st.columns(2)
    with g3:
        st.markdown("##### Correlation heatmap")
        cols = ["delivery_days", "price", "payment_type", "sentiment_score"]
        corr = d.assign(satisfied=(d["group"] == "Satisfied").astype(int))[cols + ["satisfied"]].corr()
        names = ["delivery", "price", "payment", "sentiment", "satisfied"]
        fig, ax = plt.subplots(figsize=(4.6, 3.8))
        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(5))
        ax.set_xticklabels(names, rotation=40, ha="right", color=GRAY)
        ax.set_yticks(range(5))
        ax.set_yticklabels(names, color=GRAY)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Sentiment has the strongest relationship with satisfaction.")

    with g4:
        st.markdown("##### Data dictionary")
        st.dataframe(pd.DataFrame({
            "Attribute": ["delivery_days", "price", "payment_type", "sentiment_score", "satisfaction"],
            "Type": ["Numerical (scaled)", "Numerical (scaled)", "Categorical (0-3)", "Numerical (-1 to 1)", "Categorical (target)"],
            "Description": ["Days from purchase to delivery", "Total price of the order items",
                            "Payment method code", "VADER score of the English review",
                            "Satisfied, Neutral, or Dissatisfied"],
        }))

    with st.expander("Preview the dataset"):
        st.dataframe(d.drop(columns="group").head(20))

# ======================= MODEL PERFORMANCE =======================
else:
    st.title("Model Performance")
    st.markdown("<div class='sub'>Comparison of the trained models on the test set.</div>", unsafe_allow_html=True)

    comp = get_comparison()
    if comp is None:
        st.warning("outputs/model_comparison.csv was not found. Run train_models.py first.")
    else:
        best = comp.sort_values("F1(macro)", ascending=False).iloc[0]
        c1, c2, c3 = st.columns(3)
        with c1:
            card("Best model", best["Model"])
        with c2:
            card("Accuracy", f"{best['Accuracy']:.1%}")
        with c3:
            card("F1-score (macro)", f"{best['F1(macro)']:.3f}")

        st.markdown("")
        st.markdown("##### Model comparison")
        st.dataframe(comp)
        st.caption("The best model is chosen by macro F1-score because the classes are imbalanced.")

        t1, t2, t3, t4 = st.tabs(["Logistic Regression", "Random Forest", "Decision Tree", "Feature importance"])
        for tab, name in ((t1, "Logistic_Regression"), (t2, "Random_Forest"), (t3, "Decision_Tree")):
            with tab:
                img = OUT / f"cm_{name}.png"
                if img.exists():
                    st.image(str(img), caption=f"Confusion matrix: {name.replace('_', ' ')}")
                else:
                    st.info("Confusion matrix image not found in outputs/.")
        with t4:
            img = OUT / "feature_importance.png"
            if img.exists():
                st.image(str(img), caption="Random Forest feature importance")
            else:
                st.info("feature_importance.png not found in outputs/.")

        with st.expander("What do these metrics mean?"):
            st.markdown(
                """
                - **Accuracy:** share of all predictions that were correct.
                - **Precision:** of the customers predicted Not Satisfied, how many truly were.
                - **Recall:** of the customers who were truly Not Satisfied, how many were found.
                - **F1-score:** balance of precision and recall. The macro average treats both classes equally.
                - **Confusion matrix:** shows exactly which mistakes the model makes.
                """
            )
