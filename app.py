
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config("Homicide Cold Files", "🩸", layout="wide")

st.markdown("""<style>
.stApp{background:radial-gradient(ellipse at top,#2b070b 0%,#0a0506 55%)}
.block-container{padding-top:3rem}
.tape{background:#e6b800;color:#111;font:700 13px monospace;letter-spacing:4px;white-space:nowrap;overflow:hidden;padding:4px 0;transform:rotate(-.6deg)}
.hero{padding:24px 28px;margin:14px 0 18px;border:1px solid #5c0a10;border-left:8px solid #c1121f;background:linear-gradient(100deg,#3d0208,#0a0506);box-shadow:0 0 35px #c1121f44}
.hero h1{margin:0;padding:0;color:#f1e6e1;letter-spacing:6px;text-shadow:0 0 14px #c1121f}
[data-testid="stMetric"]{background:#14080a;border:1px solid #3d0d11;border-bottom:4px solid #c1121f;padding:14px 18px;transition:.2s}
[data-testid="stMetric"]:hover{transform:translateY(-3px);box-shadow:0 0 22px #c1121f66}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#2b070b,#0a0506 60%);border-right:3px solid #c1121f}
[data-testid="stSidebar"] h2{color:#f1e6e1;letter-spacing:3px;text-transform:uppercase;border-bottom:2px dashed #e6b800}
[data-testid="stSidebar"] label p{color:#e0a8a8;text-transform:uppercase;letter-spacing:1px;font-size:.8rem}
[data-testid="stSidebar"] [data-baseweb="select"]>div{background:#14080a;border-color:#5c0a10}
[data-testid="stSidebar"] [data-baseweb="tag"]{background:#8d0a15}
.tape{max-width:100%}
.stApp{overflow-x:hidden}
@media (max-width:640px){
.block-container{padding:3.5rem .8rem 2rem}
.tape{font-size:10px;letter-spacing:2px;transform:none}
.hero{padding:16px 14px;margin:10px 0 14px;border-left-width:5px;font-size:.9rem}
.hero h1{font-size:1.6rem;letter-spacing:2px;line-height:1.2}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]){flex-direction:row;flex-wrap:wrap;gap:.6rem}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"])>[data-testid="stColumn"]{flex:1 1 calc(50% - .6rem);min-width:calc(50% - .6rem);width:calc(50% - .6rem)}
[data-testid="stMetric"]{padding:10px}
[data-testid="stMetricValue"]{font-size:1.4rem}
[data-baseweb="tab-list"]{overflow-x:auto;scrollbar-width:none}
[data-baseweb="tab"]{flex-shrink:0}
h2{font-size:1.4rem!important}h3{font-size:1.15rem!important}
.stDownloadButton button{width:100%}
}
</style>
<div class="tape">""" + "CRIME SCENE · DO NOT CROSS · " * 8 + """</div>
<div class="hero"><h1>HOMICIDE · COLD FILES</h1>Unclosed cases across US cities · Washington Post data</div>""",
            unsafe_allow_html=True)

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "cold_cases.csv"
MODEL = ROOT / "outputs" / "model.joblib"
OUT = ROOT / "outputs"

if not (DATA.exists() and MODEL.exists()):
    st.info("Run `python pipeline.py` first, then reload this page.")
    st.stop()


@st.cache_data
def load():
    return pd.read_csv(DATA)


df = load()
f = df

st.sidebar.header("Case filters")

years = st.sidebar.slider(
    "Year",
    int(df.Year.min()),
    int(df.Year.max()),
    (int(df.Year.min()), int(df.Year.max()))
)

f = f[f.Year.between(*years)]

for col, label in [
    ("City", "City"),
    ("VictimRace", "Victim race"),
    ("VictimSex", "Victim sex"),
    ("AgeGroup", "Age group")
]:
    pick = st.sidebar.multiselect(
        label,
        sorted(df[col].unique()),
        placeholder="All"
    )
    if pick:
        f = f[f[col].isin(pick)]

if f.empty:
    st.warning("No cases match these filters.")
    st.stop()

rate = f.Cold.mean() * 100

k = st.columns(4)
k[0].metric("Total cases", f"{len(f):,}")
k[1].metric("Solved by arrest", f"{len(f) - f.Cold.sum():,}")
k[2].metric("Cold cases", f"{f.Cold.sum():,}")
k[3].metric(
    "Cold rate",
    f"{rate:.1f}%",
    f"{rate - df.Cold.mean() * 100:+.1f} pts vs all data",
    delta_color="inverse"
)


def show(fig, h=380):
    fig.update_layout(
        height=h,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig, width="stretch")


def rates(col):
    g = f.groupby(col).Cold.agg(["mean", "size"]).reset_index()
    g["Cold rate %"] = (g["mean"] * 100).round(1)
    return g.rename(columns={"size": "Cases"})


def bar(col, title, **kw):
    show(px.bar(
        rates(col),
        x=col,
        y="Cold rate %",
        hover_data=["Cases"],
        title=title,
        color="Cold rate %",
        color_continuous_scale="Reds",
        **kw
    ))


COLS = ["City", "VictimRace", "VictimSex", "AgeGroup"]

t1, t2, t3, t4, t5 = st.tabs([
    "📈 Overview",
    "🗺️ Geography",
    "👥 Victim patterns",
    "🔎 Explainable AI",
    "🤖 Risk predictor"
])


# ==========================================================
# TAB 1: OVERVIEW
# ==========================================================

with t1:
    a, b = st.columns([2, 1])

    with a:
        show(px.area(
            rates("Year"),
            x="Year",
            y="Cold rate %",
            markers=True,
            title="Cold rate by year",
            color_discrete_sequence=["#c1121f"]
        ))

    with b:
        show(px.pie(
            f,
            names="Disposition",
            hole=.65,
            title="Case outcome",
            color_discrete_sequence=["#6b6262", "#c1121f", "#6a040f"]
        ))

    bar("MonthNo", "Cold rate by month")


# ==========================================================
# TAB 2: GEOGRAPHY
# ==========================================================

with t2:
    city = f.groupby(["City", "State"]).agg(
        Lat=("Latitude", "median"),
        Lon=("Longitude", "median"),
        Cases=("Cold", "size"),
        Rate=("Cold", "mean")
    ).reset_index()

    city["Cold rate %"] = (city.Rate * 100).round(1)

    fig = px.scatter_geo(
        city,
        lat="Lat",
        lon="Lon",
        size="Cases",
        color="Cold rate %",
        hover_name="City",
        scope="usa",
        color_continuous_scale="Reds",
        title="City hotspots (size = cases)"
    )

    fig.update_geos(
        bgcolor="rgba(0,0,0,0)",
        landcolor="#1a0b0d",
        subunitcolor="#7a2a30"
    )

    show(fig, 500)

    st.dataframe(
        city[["City", "State", "Cases", "Cold rate %"]]
        .sort_values("Cold rate %", ascending=False),
        hide_index=True,
        width="stretch"
    )


# ==========================================================
# TAB 3: VICTIM PATTERNS
# ==========================================================

with t3:
    a, b = st.columns(2)

    with a:
        bar("AgeGroup", "By age group")
        bar("VictimSex", "By sex")

    with b:
        bar("VictimRace", "By race")

        heat = f.pivot_table(
            index="AgeGroup",
            columns="VictimSex",
            values="Cold"
        ) * 100

        show(px.imshow(
            heat.round(1),
            text_auto=True,
            aspect="auto",
            title="Age × sex cold rate %",
            color_continuous_scale="Reds"
        ))

    st.caption(
        "Association is not cause. Small groups can give unstable rates."
    )


# ==========================================================
# TAB 4: EXPLAINABLE AI
# ==========================================================

with t4:

    st.markdown("## 🔎 Explainable AI Analysis")

    st.write(
        "This section explains how the machine-learning model makes "
        "predictions using LIME and SHAP explainability techniques."
    )

    st.divider()

    # ------------------------------------------------------
    # 1. LIME
    # ------------------------------------------------------

    st.markdown("### 1. LIME - Local Explanation")

    st.write(
        "**LIME (Local Interpretable Model-agnostic Explanations)** "
        "explains an individual prediction by approximating the model "
        "locally with an interpretable model."
    )

    lime_img = OUT / "lime.png"

    if lime_img.exists():
        st.image(
            str(lime_img),
            caption="LIME explanation for an individual case",
            width="stretch"
        )
    else:
        st.warning(
            "LIME output not found. Run python pipeline.py first."
        )

    st.info(
        "Interpretation: LIME identifies the features that influence "
        "the prediction of one particular case. Positive and negative "
        "weights indicate the direction of the local contribution."
    )

    st.divider()

    # ------------------------------------------------------
    # 2. SHAP
    # ------------------------------------------------------

    st.markdown("### 2. SHAP - Feature Importance")

    st.write(
        "**SHAP (SHapley Additive exPlanations)** assigns feature "
        "contributions to explain model predictions using Shapley values."
    )

    shap_img = OUT / "shap.png"

    if shap_img.exists():
        st.image(
            str(shap_img),
            caption="SHAP feature importance summary",
            width="stretch"
        )
    else:
        st.warning(
            "SHAP output not found. Run python pipeline.py first."
        )

    st.info(
        "Interpretation: Features with larger absolute SHAP values "
        "have greater influence on the model output across the "
        "analysed sample. The summary also displays the direction "
        "and distribution of feature contributions."
    )

    st.divider()

    # ------------------------------------------------------
    # 3. KERNEL SHAP VS TREE SHAP
    # ------------------------------------------------------

    st.markdown("### 3. Kernel SHAP vs Tree SHAP")

    st.write(
        "Kernel SHAP is a model-agnostic approach, while Tree SHAP "
        "is specifically designed for tree-based machine-learning models."
    )

    compare_img = OUT / "kernel_vs_tree.png"
    compare_csv = OUT / "kernel_vs_tree.csv"
    compare_txt = OUT / "kernel_vs_tree.txt"

    if compare_img.exists():
        st.image(
            str(compare_img),
            caption="Kernel SHAP vs Tree SHAP feature contribution comparison",
            width="stretch"
        )
    else:
        st.warning(
            "Comparison chart not found. Run python pipeline.py "
            "to generate it."
        )

    if compare_csv.exists():

        st.markdown("#### Numerical Comparison")

        comparison = pd.read_csv(compare_csv)

        st.dataframe(
            comparison.style.format({
                "Tree SHAP": "{:.4f}",
                "Kernel SHAP": "{:.4f}"
            }),
            hide_index=True,
            width="stretch"
        )

        # Interactive comparison chart

        fig = go.Figure()

        fig.add_trace(go.Bar(
            name="Tree SHAP",
            x=comparison["Feature"],
            y=comparison["Tree SHAP"],
            marker_color="#c1121f"
        ))

        fig.add_trace(go.Bar(
            name="Kernel SHAP",
            x=comparison["Feature"],
            y=comparison["Kernel SHAP"],
            marker_color="#777777"
        ))

        fig.update_layout(
            title="Interactive SHAP Comparison",
            barmode="group",
            xaxis_title="Features",
            yaxis_title="Mean Absolute SHAP Value",
            height=450,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#f1e6e1",
            legend_title="Method"
        )

        st.plotly_chart(fig, width="stretch")

    else:
        st.warning("Kernel SHAP comparison CSV not found.")

    # ------------------------------------------------------
    # 4. COMPUTATION METRICS
    # ------------------------------------------------------

    if compare_txt.exists():

        st.markdown("#### Computation Performance")

        details = compare_txt.read_text(
            encoding="utf-8"
        )

        parts = [
            item.strip()
            for item in details.replace("|", "\n").splitlines()
            if item.strip()
        ]

        metric_cols = st.columns(min(4, len(parts)))

        for i, item in enumerate(parts[:4]):

            if ":" in item:
                label, value = item.split(":", 1)

                metric_cols[i].metric(
                    label.strip(),
                    value.strip()
                )
            else:
                metric_cols[i].info(item)

    st.divider()

    # ------------------------------------------------------
    # 5. METHOD COMPARISON
    # ------------------------------------------------------

    st.markdown("### 4. Understanding the Methods")

    method_data = pd.DataFrame({
        "Technique": [
            "LIME",
            "SHAP",
            "Kernel SHAP",
            "Tree SHAP"
        ],
        "Explanation Type": [
            "Local",
            "Local and Global",
            "Local",
            "Local and Global"
        ],
        "Approach": [
            "Local surrogate model",
            "Shapley values",
            "Model-agnostic SHAP",
            "Tree-specific SHAP"
        ]
    })

    st.dataframe(
        method_data,
        hide_index=True,
        width="stretch"
    )

    st.markdown("### 5. Key Observations")

    st.write("""
    - **LIME:** Explains the factors influencing an individual prediction.
    - **SHAP:** Measures feature contributions using Shapley values.
    - **Kernel SHAP:** Can explain different model types but is computationally expensive.
    - **Tree SHAP:** Uses tree-specific calculations and is generally faster for tree models.
    """)

    st.warning(
        "These explanations describe associations learned by the model. "
        "They do not establish causation, prove guilt, or provide evidence "
        "for actual criminal investigations. This is an academic project "
        "and must not be used to prioritise real cases."
    )

# ==========================================================
# TAB 5: RISK PREDICTOR
# ==========================================================

with t5:
    saved = joblib.load(MODEL)

    a, b = st.columns(2)

    with a:
        row = {
            c: st.selectbox(
                c.replace("Victim", "Victim "),
                sorted(df[c].unique()),
                key="p" + c
            )
            for c in COLS
        }

        row["MonthNo"] = st.slider("Month", 1, 12, 6)

        row["Year"] = st.slider(
            "Case year",
            int(df.Year.min()),
            int(df.Year.max()),
            2015
        )

    score = saved["pipeline"].predict_proba(
        pd.DataFrame([row])
    )[0, 1] * 100

    with b:
        show(go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(score),
            title={"text": f"Cold-case risk ({saved['name']})"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#c1121f"}
            }
        )))

        st.info(
            "Model estimate. Sidebar filters do not change the model. "
            "Student practice only, not for real investigations."
        )

# ==========================================================
# DOWNLOAD DATA
# ==========================================================

st.download_button(
    "⬇️ Download filtered data",
    f.to_csv(index=False),
    "filtered_cases.csv"
)
