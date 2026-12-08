import base64
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import analytics as A
import predictor as P

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "data" / "final_cleaned_dataset.csv"
OUT = BASE / "outputs"
LOGO = BASE / "assets" / "logo.png"

NAVY, INDIGO, GREEN, RED, AMBER, INK, MUTED, LINE = (
    "#0B1F3A", "#3B5BDB", "#2F9E5B", "#D64545", "#E0A100", "#1F2430", "#5A6272", "#E2E5EC")

def _logo_icon():
    try:
        from PIL import Image
        return Image.open(LOGO)
    except Exception:
        return "📊"


def _logo_b64():
    try:
        return base64.b64encode(LOGO.read_bytes()).decode()
    except Exception:
        return ""


st.set_page_config(page_title="Customer Satisfaction Intelligence", page_icon=_logo_icon(), layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea {font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;}
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 1.4rem; max-width: 1180px;}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #0B1F3A 0%, #12305A 100%);}
[data-testid="stSidebar"] * {color: #DCE3F2 !important;}
[data-testid="stSidebar"] hr {border-color: rgba(255,255,255,0.15);}
[data-testid="stSidebarHeader"] {height:auto !important; min-height:0 !important; padding:0.6rem 1rem 0 1rem !important;}
[data-testid="stSidebarUserContent"] {padding-top:0.2rem !important;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {min-height: calc(100vh - 2.5rem); gap: 0.5rem;}
.element-container:has(.side-foot), [data-testid="stElementContainer"]:has(.side-foot) {margin-top:auto;}
.brand {display:flex; align-items:center; gap:12px; padding: 0 2px 16px 2px; margin-bottom:10px;
  border-bottom:1px solid rgba(255,255,255,0.15);}
.brand .logo {width:50px; height:50px; flex:0 0 50px; border-radius:14px; background:#fff; padding:4px;
  box-shadow: 0 2px 8px rgba(0,0,0,0.25);}
.brand .logo img {width:100%; height:100%; object-fit:contain; display:block; border-radius:10px;}
.brand .name {font-weight:800; font-size:1.05rem; line-height:1.15; color:#fff !important;}
.brand .tag {font-size:0.72rem; opacity:0.75; margin-top:2px;}
.side-foot {border-top:1px solid rgba(255,255,255,0.15); padding-top:12px; margin-top:8px;}
.pill-side {display:inline-block; font-size:0.72rem; padding:3px 10px; border-radius:999px;
  background: rgba(255,255,255,0.10); margin: 0 4px 6px 0;}
.side-foot .org {font-size:0.75rem; opacity:0.7; margin-top:4px;}
.hero {background: linear-gradient(120deg, #0B1F3A 0%, #1B3F8F 55%, #3B5BDB 100%); color:#fff; border-radius:18px;
  padding: 28px 32px; margin-bottom: 22px; position:relative; overflow:hidden;}
.hero:after {content:""; position:absolute; right:-60px; top:-60px; width:240px; height:240px; border-radius:50%;
  background: radial-gradient(circle, rgba(18,181,166,0.55), rgba(18,181,166,0) 70%);}
.hero h1 {color:#fff !important; font-size:1.9rem !important; font-weight:800 !important; margin:0 0 6px 0; line-height:1.2;}
.hero p {color:#CFD8F2; margin:0 0 14px 0; font-size:1rem; max-width: 760px;}
.chip {display:inline-block; font-size:0.78rem; font-weight:600; padding:4px 12px; border-radius:999px;
  background: rgba(255,255,255,0.14); color:#fff; margin-right:8px; border:1px solid rgba(255,255,255,0.18);}
.kpi {background:#fff; border:1px solid #E2E5EC; border-radius:14px; padding:16px 18px; border-left:5px solid #3B5BDB;
  box-shadow: 0 1px 2px rgba(16,24,40,0.04); height:100%;}
.kpi .lbl {font-size:0.76rem; font-weight:600; letter-spacing:0.04em; text-transform:uppercase; color:#5A6272;}
.kpi .val {font-size:1.7rem; font-weight:800; color:#1F2430; margin-top:4px; line-height:1.15;}
.kpi .sub {font-size:0.8rem; color:#5A6272; margin-top:4px;}
.kpi.green {border-left-color:#2F9E5B;} .kpi.red {border-left-color:#D64545;} .kpi.amber {border-left-color:#E0A100;} .kpi.teal {border-left-color:#12B5A6;}
.sec {font-size:1.05rem; font-weight:700; color:#1F2430; margin: 22px 0 10px 0; display:flex; align-items:center; gap:8px;}
.sec:before {content:""; width:6px; height:18px; border-radius:3px; background:#3B5BDB; display:inline-block;}
.flow {display:grid; grid-template-columns: repeat(5, 1fr); gap:10px;}
.fstep {background:#fff; border:1px solid #E2E5EC; border-radius:14px; padding:14px; position:relative;}
.fstep .n {width:26px; height:26px; border-radius:50%; background:#3B5BDB; color:#fff; font-weight:700; font-size:0.8rem;
  display:flex; align-items:center; justify-content:center; margin-bottom:8px;}
.fstep b {display:block; font-size:0.95rem; margin-bottom:4px;}
.fstep span {font-size:0.8rem; color:#5A6272; line-height:1.35; display:block;}
.find {background:#F6F8FF; border:1px solid #DCE3FB; border-radius:14px; padding:16px 18px; height:100%;}
.find .big {font-size:1.5rem; font-weight:800; color:#3B5BDB;}
.find b {display:block; margin: 2px 0 4px 0;}
.find span {font-size:0.85rem; color:#5A6272;}
.panel {background:#fff; border:1px solid #E2E5EC; border-radius:16px; padding:20px 22px; box-shadow: 0 1px 3px rgba(16,24,40,0.05);}
.verdict {display:inline-block; padding:8px 22px; border-radius:999px; font-weight:800; font-size:1.25rem;}
.rlabel {font-size:0.74rem; font-weight:600; letter-spacing:0.04em; text-transform:uppercase; color:#5A6272; margin:14px 0 6px 0;}
.meter {position:relative; height:10px; border-radius:6px; background: linear-gradient(90deg,#D64545 0%,#C9CEDA 50%,#2F9E5B 100%);}
.meter .mk {position:absolute; top:-5px; width:6px; height:20px; border-radius:3px; background:#0B1F3A; border:2px solid #fff;
  box-shadow:0 0 0 1px #0B1F3A;}
.mscale {display:flex; justify-content:space-between; font-size:0.72rem; color:#5A6272; margin-top:4px;}
.fr {display:grid; grid-template-columns: 112px 1fr 48px; align-items:center; gap:10px; margin:7px 0; font-size:0.84rem;}
.ft {position:relative; height:12px; background:#F0F2F6; border-radius:6px;}
.ft:before {content:""; position:absolute; left:50%; top:-2px; bottom:-2px; width:1px; background:#9AA3B5;}
.fb {position:absolute; top:0; height:12px; border-radius:6px;}
.fv {text-align:right; font-variant-numeric: tabular-nums; color:#5A6272;}
.mini {display:grid; grid-template-columns: 1fr 1fr; gap:10px; margin-top:6px;}
.mini div {background:#F6F8FF; border-radius:12px; padding:10px 12px;}
.mini .l {font-size:0.72rem; color:#5A6272; text-transform:uppercase; letter-spacing:0.04em; font-weight:600;}
.mini .v {font-size:1.3rem; font-weight:800; color:#1F2430;}
.empty {text-align:center; padding:46px 10px; color:#5A6272;}
.empty .ic {font-size:2.4rem; margin-bottom:8px;}
div.stButton > button {border-radius:10px; font-weight:600; border:1px solid #C9CEDA;}
div.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg,#3B5BDB,#2B47B8); border:0; color:#fff;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------- small helpers ----------
def html(s):
    """Render HTML safely (blank lines would end an HTML block in Markdown)."""
    st.markdown("\n".join(l.strip() for l in s.strip().splitlines() if l.strip()), unsafe_allow_html=True)


def hero(title, subtitle, chips=()):
    chip_html = "".join(f"<span class='chip'>{c}</span>" for c in chips)
    html(f"<div class='hero'><h1>{title}</h1><p>{subtitle}</p>{chip_html}</div>")


def kpi(label, value, sub="", tone=""):
    return (f"<div class='kpi {tone}'><div class='lbl'>{label}</div><div class='val'>{value}</div>"
            f"<div class='sub'>{sub}</div></div>")


def kpi_row(items):
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        with col:
            html(kpi(*it))


def section(text):
    html(f"<div class='sec'>{text}</div>")


def style_ax(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#C9CEDA")
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#EDF0F5", linewidth=0.8)
        ax.set_axisbelow(True)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def gauge_svg(p, color):
    arc = 251.3  # length of a half circle with radius 80
    return (
        "<svg viewBox='0 0 200 118' width='100%' style='max-width:300px;display:block;margin:6px auto 0 auto'>"
        "<path d='M20 100 A80 80 0 0 1 180 100' fill='none' stroke='#EDF0F5' stroke-width='16' stroke-linecap='round'/>"
        f"<path d='M20 100 A80 80 0 0 1 180 100' fill='none' stroke='{color}' stroke-width='16' stroke-linecap='round' "
        f"stroke-dasharray='{p * arc:.1f} {arc}'/>"
        f"<text x='100' y='88' text-anchor='middle' font-size='30' font-weight='800' fill='{INK}'>{p:.0%}</text>"
        f"<text x='100' y='108' text-anchor='middle' font-size='9.5' fill='{MUTED}'>probability Satisfied</text>"
        "</svg>"
    )


def result_card(res):
    ok = res["label"] == "Satisfied"
    color, bg = (GREEN, "#E6F6EC") if ok else (RED, "#FDECEA")
    text = "#176B3A" if ok else "#B42318"
    conf = max(res["p_satisfied"], res["p_not_satisfied"])
    pos = (res["sentiment"] + 1) / 2 * 100

    contrib = res["contributions"]
    rows = ""
    if contrib:
        mx = max(abs(v) for v in contrib.values()) or 1.0
        for name, v in sorted(contrib.items(), key=lambda kv: -abs(kv[1])):
            w = abs(v) / mx * 50
            left = 50 if v >= 0 else 50 - w
            c = GREEN if v >= 0 else RED
            rows += (f"<div class='fr'><span>{name}</span><div class='ft'><div class='fb' "
                     f"style='left:{left:.1f}%;width:{w:.1f}%;background:{c}'></div></div><span class='fv'>{v:+.2f}</span></div>")

    return (
        "<div class='panel'>"
        "<div class='rlabel' style='margin-top:0'>Prediction</div>"
        f"<span class='verdict' style='background:{bg};color:{text}'>{res['label']}</span>"
        f"{gauge_svg(res['p_satisfied'], color)}"
        "<div class='mini'>"
        f"<div><div class='l'>Confidence</div><div class='v'>{conf:.0%}</div></div>"
        f"<div><div class='l'>Sentiment</div><div class='v'>{res['sentiment']:+.2f}</div></div>"
        "</div>"
        "<div class='rlabel'>Review tone</div>"
        f"<div class='meter'><div class='mk' style='left:calc({pos:.1f}% - 3px)'></div></div>"
        f"<div class='mscale'><span>Negative</span><span>Neutral</span><span>Positive</span></div>"
        "<div class='rlabel'>What drove this prediction</div>"
        f"{rows}"
        f"<div class='mscale'><span>&larr; toward Not Satisfied</span><span>toward Satisfied &rarr;</span></div>"
        "</div>"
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


@st.cache_data
def get_test_scores():
    return A.test_scores(get_bundle(), get_data())


# ---------- sidebar ----------
_b64 = _logo_b64()
_img = f"<img src='data:image/png;base64,{_b64}' alt='logo'>" if _b64 else "📊"
st.sidebar.markdown(
    f"<div class='brand'><div class='logo'>{_img}</div><div><div class='name'>Satisfaction<br>Intelligence</div>"
    "<div class='tag'>Data Mining Finals</div></div></div>",
    unsafe_allow_html=True,
)
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Predict", "Data Insights", "Model Performance"],
    label_visibility="collapsed",
)
st.sidebar.markdown(
    "<div class='side-foot'><span class='pill-side'>Logistic Regression</span><span class='pill-side'>VADER</span>"
    "<span class='pill-side'>2 classes</span><div class='org'>National Teachers College</div></div>",
    unsafe_allow_html=True,
)


# ======================= HOME =======================
if page == "Home":
    data = get_data()
    comp = get_comparison()
    baseline = float((data["satisfaction"] == "Satisfied").mean())
    best_name, best_acc, best_f1 = "Logistic Regression", 0.781, 0.762
    if comp is not None and len(comp):
        best = comp.sort_values("F1(macro)", ascending=False).iloc[0]
        best_name, best_acc, best_f1 = best["Model"], float(best["Accuracy"]), float(best["F1(macro)"])

    hero("Customer Satisfaction Intelligence",
         "E-commerce customer satisfaction classification using review sentiment, product ratings, and service experience.",
         ["Classification", best_name, "VADER sentiment", f"{len(data):,} reviews"])

    kpi_row([
        ("Dataset", f"{len(data):,}", "reviews after cleaning", ""),
        ("Best model", best_name, "selected by macro F1", "teal"),
        ("Accuracy", f"{best_acc:.1%}", f"{(best_acc - baseline) * 100:+.1f} pts vs always-Satisfied ({baseline:.1%})", "green"),
        ("Macro F1", f"{best_f1:.3f}", "balanced across both classes", "amber"),
    ])

    section("Project pipeline")
    html("""
    <div class='flow'>
    <div class='fstep'><div class='n'>1</div><b>Data</b><span>Olist reviews, 4 tables merged, 3,000 sampled</span></div>
    <div class='fstep'><div class='n'>2</div><b>Prepare</b><span>Translate, VADER sentiment, IQR outliers, encode, scale</span></div>
    <div class='fstep'><div class='n'>3</div><b>Model</b><span>Decision Tree, Random Forest, Logistic Regression</span></div>
    <div class='fstep'><div class='n'>4</div><b>Evaluate</b><span>F1, confusion matrix, ROC, 5-fold CV</span></div>
    <div class='fstep'><div class='n'>5</div><b>Predict</b><span>Satisfied or Not Satisfied with a probability</span></div>
    </div>
    """)

    section("Key findings")
    f1, f2, f3 = st.columns(3)
    with f1:
        html("<div class='find'><div class='big'>71%</div><b>Sentiment leads</b>"
             "<span>The review sentiment score carries the most weight in the Random Forest, far above delivery time, price, and payment type.</span></div>")
    with f2:
        html(f"<div class='find'><div class='big'>{best_acc:.1%}</div><b>Beats the baseline</b>"
             f"<span>Always predicting Satisfied would be right {baseline:.1%} of the time, so the model adds real signal.</span></div>")
    with f3:
        html("<div class='find'><div class='big'>9.5%</div><b>Neutral is rare</b>"
             "<span>Neutral reviews were too few to learn well, so they are grouped with Dissatisfied as Not Satisfied.</span></div>")

    st.markdown("")
    with st.expander("About this project and its limitations"):
        st.markdown(
            """
            - **Data:** Olist Brazilian E-Commerce reviews, translated from Portuguese to English and scored with VADER.
            - **Features:** review sentiment, delivery days, price, and payment type.
            - **Limits:** only four features are used, sentiment comes from machine-translated text, and prices are in Brazilian reais (R$).
            - Write reviews in **English** for the best results.
            """
        )

# ======================= PREDICT =======================
elif page == "Predict":
    hero("Predict Satisfaction",
         "Enter an order and a review. The model estimates the probability that the customer is satisfied.",
         ["Single prediction", "Batch CSV"])

    bundle = get_bundle()
    pay_options = list(P.PAYMENT_MAP.keys())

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
        left, right = st.columns([1.1, 1])

        with left:
            section("Order details")
            with st.container(border=True):
                st.text_area("Customer review (English)", key="review", height=130,
                             placeholder="Example: The delivery was fast and the product works great.")
                a, b = st.columns(2)
                with a:
                    st.number_input("Delivery time (days)", min_value=0.0, max_value=120.0, step=1.0, key="delivery")
                with b:
                    st.number_input("Order price (R$)", min_value=1.0, max_value=20000.0, step=10.0, key="price")
                st.selectbox("Payment type", pay_options, key="payment")

                b1, b2, b3 = st.columns(3)
                b1.button("Happy sample", on_click=use_sample, args=("happy",))
                b2.button("Complaint sample", on_click=use_sample, args=("bad",))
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
                        bundle, st.session_state.review, st.session_state.delivery,
                        st.session_state.price, st.session_state.payment)
                except ImportError:
                    st.session_state.result = None
                    st.error("The sentiment library is missing. Run:  pip install vaderSentiment")

        with right:
            section("Result")
            res = st.session_state.get("result")
            if not res:
                html("<div class='panel'><div class='empty'><div class='ic'>🔍</div>"
                     "<b>No prediction yet</b><br>Fill in the order details and press <b>Predict</b>.</div></div>")
            else:
                html(result_card(res))

    with tab_batch:
        section("Batch prediction")
        st.write("Upload a CSV with the columns `review`, `delivery_days`, `price`, and `payment_type` "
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
                kpi_row([
                    ("Rows", f"{len(out):,}", "", ""),
                    ("Satisfied", f"{n_sat:,}", f"{n_sat / len(out):.0%} of rows", "green"),
                    ("Not Satisfied", f"{len(out) - n_sat:,}", f"{(len(out) - n_sat) / len(out):.0%} of rows", "red"),
                ])
                st.markdown("")
                st.dataframe(out)
                st.download_button("Download results", out.to_csv(index=False).encode("utf-8"),
                                   file_name="predictions.csv", mime="text/csv")
            except ImportError:
                st.error("The sentiment library is missing. Run:  pip install vaderSentiment")
            except Exception as e:
                st.error(f"Could not process the file: {e}")

# ======================= DATA INSIGHTS =======================
elif page == "Data Insights":
    d = get_data().copy()
    d["group"] = np.where(d["satisfaction"] == "Satisfied", "Satisfied", "Not Satisfied")
    d["delivery_raw"] = d["delivery_days"] * P.DELIVERY_STD + P.DELIVERY_MEAN
    d["price_raw"] = d["price"] * P.PRICE_STD + P.PRICE_MEAN
    groups = ["Satisfied", "Not Satisfied"]
    gcol = {"Satisfied": GREEN, "Not Satisfied": RED}

    hero("Data Insights", "How the cleaned dataset looks, and how satisfied and unsatisfied customers differ.",
         [f"{len(d):,} records", "5 attributes", "Outliers removed (IQR)"])

    kpi_row([
        ("Records", f"{len(d):,}", "after cleaning", ""),
        ("Satisfied", f"{(d['group'] == 'Satisfied').mean():.1%}", "majority class", "green"),
        ("Median delivery", f"{d['delivery_raw'].median():.1f} days", "typical order", "teal"),
        ("Median price", f"R$ {d['price_raw'].median():.0f}", "typical order value", "amber"),
    ])

    section("Distribution of satisfaction")
    c1, c2 = st.columns(2)
    with c1:
        counts = d["satisfaction"].value_counts().reindex(["Satisfied", "Neutral", "Dissatisfied"])
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        ax.pie(counts.values, colors=[GREEN, AMBER, RED], startangle=90, counterclock=False,
               wedgeprops=dict(width=0.38, edgecolor="white", linewidth=2))
        ax.text(0, 0.08, f"{len(d):,}", ha="center", va="center", fontsize=20, fontweight="bold", color=INK)
        ax.text(0, -0.2, "reviews", ha="center", va="center", fontsize=9, color=MUTED)
        labels = [f"{n}  {v:,} ({v / len(d):.1%})" for n, v in zip(counts.index, counts.values)]
        ax.legend(labels, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9)
        ax.set_title("Original three classes", fontsize=10, color=MUTED, loc="left")
        fig.tight_layout()
        show(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        bins = np.linspace(-1, 1, 21)
        for g in groups:
            vals = d.loc[d["group"] == g, "sentiment_score"]
            ax.hist(vals, bins=bins, density=True, alpha=0.6, color=gcol[g], label=g)
            ax.axvline(vals.median(), color=gcol[g], linestyle="--", linewidth=1.4)
        ax.set_xlabel("Sentiment score (dashed line = median)")
        ax.set_ylabel("Density")
        ax.legend(frameon=False, fontsize=9)
        ax.set_title("Review sentiment by group", fontsize=10, color=MUTED, loc="left")
        style_ax(ax)
        fig.tight_layout()
        show(fig)
    st.caption("Satisfied customers write noticeably more positive reviews; this is why sentiment is the strongest feature.")

    section("Service and order value")
    c3, c4, c5 = st.columns(3)

    def box(ax, col, ylabel, title):
        parts = ax.boxplot([d.loc[d["group"] == g, col] for g in groups], patch_artist=True, widths=0.55,
                           medianprops=dict(color=INK, linewidth=1.6), showfliers=False)
        for patch, g in zip(parts["boxes"], groups):
            patch.set_facecolor(gcol[g])
            patch.set_alpha(0.55)
            patch.set_edgecolor(gcol[g])
        ax.set_xticks([1, 2])
        ax.set_xticklabels(groups)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10, color=MUTED, loc="left")
        style_ax(ax)

    with c3:
        fig, ax = plt.subplots(figsize=(3.7, 3.3))
        box(ax, "delivery_raw", "Days", "Delivery time")
        fig.tight_layout()
        show(fig)
    with c4:
        fig, ax = plt.subplots(figsize=(3.7, 3.3))
        box(ax, "price_raw", "R$", "Order price")
        fig.tight_layout()
        show(fig)
    with c5:
        pay = d["payment_type"].map({v: k for k, v in P.PAYMENT_MAP.items()}).value_counts(normalize=True)
        fig, ax = plt.subplots(figsize=(3.7, 3.3))
        ax.barh(pay.index[::-1], pay.values[::-1] * 100, color=INDIGO, height=0.55)
        for i, v in enumerate(pay.values[::-1] * 100):
            ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=8.5, color=MUTED)
        ax.set_xlim(0, max(pay.values) * 100 * 1.2)
        ax.set_xlabel("Share of orders (%)")
        ax.set_title("Payment type", fontsize=10, color=MUTED, loc="left")
        style_ax(ax, "x")
        fig.tight_layout()
        show(fig)
    st.caption("Boxes show the middle 50% of orders and the line is the median; extreme outliers were removed during preprocessing.")

    section("Relationships and summary statistics")
    c6, c7 = st.columns([1, 1.15])
    with c6:
        cols = ["delivery_raw", "price_raw", "payment_type", "sentiment_score"]
        names = ["delivery", "price", "payment", "sentiment", "satisfied"]
        corr = d.assign(satisfied=(d["group"] == "Satisfied").astype(int))[cols + ["satisfied"]].corr()
        fig, ax = plt.subplots(figsize=(4.8, 4.0))
        im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(5))
        ax.set_xticklabels(names, rotation=40, ha="right", color=MUTED, fontsize=8.5)
        ax.set_yticks(range(5))
        ax.set_yticklabels(names, color=MUTED, fontsize=8.5)
        for i in range(5):
            for j in range(5):
                v = corr.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > 0.55 else INK)
        for s in ax.spines.values():
            s.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        ax.set_title("Correlation matrix", fontsize=10, color=MUTED, loc="left")
        fig.tight_layout()
        show(fig)
    with c7:
        summary = d.groupby("satisfaction").agg(
            Records=("satisfaction", "size"),
            Sentiment_mean=("sentiment_score", "mean"),
            Delivery_days_median=("delivery_raw", "median"),
            Price_median=("price_raw", "median"),
        ).reindex(["Satisfied", "Neutral", "Dissatisfied"]).round(2)
        st.markdown("**Summary by original class**")
        st.dataframe(summary)
        st.markdown("**Data dictionary**")
        st.dataframe(pd.DataFrame({
            "Attribute": ["delivery_days", "price", "payment_type", "sentiment_score", "satisfaction"],
            "Type": ["Numerical (scaled)", "Numerical (scaled)", "Categorical (0-3)", "Numerical (-1 to 1)", "Categorical (target)"],
            "Description": ["Days from purchase to delivery", "Total price of the order items", "Payment method code",
                            "VADER score of the English review", "Satisfied, Neutral, or Dissatisfied"],
        }))

    with st.expander("Preview the dataset"):
        st.dataframe(d[["delivery_days", "price", "payment_type", "sentiment_score", "satisfaction"]].head(20))

# ======================= MODEL PERFORMANCE =======================
else:
    comp = get_comparison()
    y_sat, p_sat = get_test_scores()
    fpr, tpr, auc = A.roc(y_sat, p_sat)
    base = A.metrics_at(y_sat, p_sat, 0.5)

    hero("Model Performance", "How the models compare, and how the final Logistic Regression behaves on unseen test data.",
         ["Test set: 517 reviews", "5-fold cross-validation", f"ROC AUC {auc:.2f}"])

    if comp is None:
        st.warning("outputs/model_comparison.csv was not found. Run train_models.py first.")
    else:
        best = comp.sort_values("F1(macro)", ascending=False).iloc[0]
        kpi_row([
            ("Best model", best["Model"], "highest macro F1", "teal"),
            ("Accuracy", f"{best['Accuracy']:.1%}", "on the test set", "green"),
            ("Macro F1", f"{best['F1(macro)']:.3f}", f"CV F1 {best['CV F1(5-fold)']:.3f}", "amber"),
            ("ROC AUC", f"{auc:.2f}", "ranking quality (1.0 is perfect)", ""),
        ])

        section("Model comparison")
        c1, c2 = st.columns([1.35, 1])
        with c1:
            metrics = ["Accuracy", "F1(macro)", "CV F1(5-fold)"]
            colors = [INDIGO, "#12B5A6", AMBER]
            fig, ax = plt.subplots(figsize=(6.2, 3.5))
            x = np.arange(len(comp))
            w = 0.26
            for i, (m, c) in enumerate(zip(metrics, colors)):
                bars = ax.bar(x + (i - 1) * w, comp[m], w, color=c, label=m.replace("(macro)", " (macro)").replace("(5-fold)", ""))
                for bar, v in zip(bars, comp[m]):
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8, color=MUTED)
            baseline = float((get_data()["satisfaction"] == "Satisfied").mean())
            ax.axhline(baseline, color=RED, linestyle="--", linewidth=1.2, label=f"Always-Satisfied baseline ({baseline:.2f})")
            ax.set_xticks(x)
            ax.set_xticklabels(comp["Model"], fontsize=9)
            ax.set_ylim(0, 1.0)
            ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
            style_ax(ax)
            fig.tight_layout()
            show(fig)
        with c2:
            st.dataframe(comp.set_index("Model"))
            st.caption("The final model is chosen by macro F1 because the classes are imbalanced.")

        section("Logistic Regression on the test set")
        thr = st.slider("Decision threshold: predict Satisfied when its probability is at least", 0.10, 0.90, 0.50, 0.05)
        m = A.metrics_at(y_sat, p_sat, thr)
        if abs(thr - 0.5) > 1e-9:
            st.caption("Moving the threshold trades precision for recall. The saved model and the app use 0.50.")

        kpi_row([
            ("Accuracy", f"{m['accuracy']:.1%}", "", ""),
            ("Not Satisfied recall", f"{m['recall_ns']:.1%}", "unhappy customers found", "red"),
            ("Not Satisfied precision", f"{m['precision_ns']:.1%}", "flags that were correct", "amber"),
            ("Macro F1", f"{m['macro_f1']:.3f}", "both classes equally", "teal"),
        ])
        st.markdown("")

        c3, c4 = st.columns(2)
        with c3:
            cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
            rowpct = cm / cm.sum(axis=1, keepdims=True)
            fig, ax = plt.subplots(figsize=(4.8, 3.9))
            ax.imshow(rowpct, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Not Satisfied", "Satisfied"])
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["Not Satisfied", "Satisfied"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]}\n{rowpct[i, j]:.0%}", ha="center", va="center", fontsize=13,
                            fontweight="bold", color="white" if rowpct[i, j] > 0.55 else INK)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=9)
            ax.xaxis.label.set_color(MUTED)
            ax.yaxis.label.set_color(MUTED)
            ax.set_title("Confusion matrix (counts and row %)", fontsize=10, color=MUTED, loc="left")
            fig.tight_layout()
            show(fig)
        with c4:
            fig, ax = plt.subplots(figsize=(4.8, 3.9))
            ax.plot(fpr, tpr, color=INDIGO, linewidth=2.2, label=f"Logistic Regression (AUC {auc:.2f})")
            ax.plot([0, 1], [0, 1], color="#9AA3B5", linestyle="--", linewidth=1, label="Random guess")
            ax.scatter([m["fpr"]], [m["tpr"]], color=RED, zorder=5, s=55, label=f"Threshold {thr:.2f}")
            ax.fill_between(fpr, tpr, alpha=0.08, color=INDIGO)
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
            ax.set_title("ROC curve", fontsize=10, color=MUTED, loc="left")
            ax.legend(frameon=False, fontsize=8.5, loc="lower right")
            style_ax(ax, "both")
            fig.tight_layout()
            show(fig)

        section("How well the probabilities separate the classes")
        fig, ax = plt.subplots(figsize=(9.6, 3.0))
        bins = np.linspace(0, 1, 26)
        ax.hist(p_sat[~y_sat], bins=bins, alpha=0.65, color=RED, label="Actually Not Satisfied")
        ax.hist(p_sat[y_sat], bins=bins, alpha=0.65, color=GREEN, label="Actually Satisfied")
        ax.axvline(thr, color=INK, linestyle="--", linewidth=1.3)
        ax.text(thr + 0.008, ax.get_ylim()[1] * 0.92, f"threshold {thr:.2f}", fontsize=8.5, color=INK)
        ax.set_xlabel("Predicted probability of Satisfied")
        ax.set_ylabel("Test reviews")
        ax.legend(frameon=False, fontsize=9)
        style_ax(ax)
        fig.tight_layout()
        show(fig)
        st.caption("The less the two colors overlap, the better the model separates satisfied from unsatisfied customers.")

        with st.expander("Charts saved by train_models.py"):
            t1, t2, t3, t4 = st.tabs(["Logistic Regression", "Random Forest", "Decision Tree", "Feature importance"])
            for tab, name in ((t1, "Logistic_Regression"), (t2, "Random_Forest"), (t3, "Decision_Tree")):
                with tab:
                    img = OUT / f"cm_{name}.png"
                    if img.exists():
                        st.image(str(img), caption=f"Confusion matrix: {name.replace('_', ' ')}")
                    else:
                        st.info("Image not found in outputs/.")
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
                - **Precision:** of the customers flagged Not Satisfied, how many truly were.
                - **Recall:** of the customers who were truly Not Satisfied, how many were found.
                - **F1-score:** balance of precision and recall; the macro average treats both classes equally.
                - **ROC AUC:** chance that a random satisfied customer gets a higher probability than a random unsatisfied one.
                - **Threshold:** the probability cut-off. Lower it to catch more unhappy customers, at the cost of more false alarms.
                """
            )