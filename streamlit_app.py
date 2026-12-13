import os
import numpy as np, pandas as pd, streamlit as st
import plotly.express as px, plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, roc_auc_score, classification_report

st.set_page_config(page_title="Population Analytics", page_icon="👥", layout="wide")
px.defaults.color_discrete_sequence = ["#1f3a7d", "#17aecb", "#8aa9d6", "#94cfe0", "#5b84b8", "#0f1f45"]
px.defaults.template = "plotly_white"
SCALE = ["#eef6fa", "#94cfe0", "#17aecb", "#1f3a7d"]
YOUNG = ("Below 5", "5-9", "10-14", "15-19")

@st.cache_data
def load():
    df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "population.csv"), skiprows=1)
    geo = df["Geolocation"]
    male = [c for c in df if "Male" in c]; female = [c for c in df if "Female" in c]
    feats = male + female
    young = [c for c in feats if c.endswith(YOUNG)]
    df["Name"] = geo.str.lstrip(".").str.strip()
    df["Level"] = np.where(geo.str.startswith("...."), "City/Province", np.where(geo.str.startswith(".."), "Region", "National"))
    df["Male"], df["Female"] = df[male].sum(axis=1), df[female].sum(axis=1)
    df["Total"] = df["Male"] + df["Female"]
    df["Youth_Ratio"] = df[young].sum(axis=1) / df["Total"]
    df["High"] = (df["Youth_Ratio"] > df["Youth_Ratio"].median()).astype(int)
    return df, feats, young

@st.cache_resource
def train(cols):
    df = load()[0]
    X = df[list(cols)].div(df[list(cols)].sum(axis=1), axis=0)
    Xa, Xb, ya, yb = train_test_split(X, df["High"], test_size=0.25, random_state=42, stratify=df["High"])
    sc = StandardScaler().fit(Xa)
    models = {"Logistic Regression": LogisticRegression(random_state=42),
              "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
              "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
              "Gradient Boosting": GradientBoostingClassifier(random_state=42)}
    rows, out = [], {}
    for n, m in models.items():
        m.fit(sc.transform(Xa), ya)
        p = m.predict(sc.transform(Xb)); pr = m.predict_proba(sc.transform(Xb))[:, 1]
        rows.append({"Model": n, "Accuracy": accuracy_score(yb, p), "Precision": precision_score(yb, p, zero_division=0),
                     "Recall": recall_score(yb, p, zero_division=0), "F1-Score": f1_score(yb, p, zero_division=0), "AUC": roc_auc_score(yb, pr)})
        out[n] = dict(cm=confusion_matrix(yb, p, labels=[0, 1]), roc=roc_curve(yb, pr)[:2],
                      report=pd.DataFrame(classification_report(yb, p, output_dict=True, zero_division=0)).T)
    return sc, models, pd.DataFrame(rows), out

df, feats, young = load()
scaler, models, table, out = train(tuple(feats))
regions = df[df["Level"] == "Region"].sort_values("Total", ascending=False)
local = df[df["Level"] == "City/Province"]
nation = df[df["Level"] == "National"].iloc[0]

st.markdown("""<style>
.stApp{background:#f5f7fa}
[data-testid="stHeader"]{background:#f5f7fa}
[data-testid="stSidebar"]{background:#0f1b33}
[data-testid="stSidebar"] :is(h3,p,label,.brand){color:#e8edf7}
[data-testid="stSidebar"] hr{border-color:#ffffff26}
[data-testid="stSidebar"] button{background:transparent;border:1px solid #ffffff1f;border-radius:10px;padding:10px}
[data-testid="stSidebar"] button:hover{background:#ffffff14;border-color:#17aecb}
[data-testid="stSidebar"] button[kind="primary"]{background:#1f3a7d;border-color:#1f3a7d}
.card,.sec,.hero{background:#fff;border:1px solid #e3e8f0;border-radius:12px;box-shadow:0 2px 8px #0f1b330f;margin-bottom:14px;color:#14213d}
.card{padding:18px;min-height:150px}
.card small{color:#64748b;font-weight:600}.card b{display:block;font-size:1.8rem;margin:6px 0;color:#0f1b33}
.sec{padding:14px 22px;font-weight:700;font-size:1.15rem;border-bottom:3px solid #1f3a7d}
.hero{display:flex;gap:20px;align-items:center;padding:24px;font-size:1.45rem;font-weight:700}
.brand{display:flex;gap:12px;align-items:center;font-weight:700;font-size:1.15rem;margin-bottom:12px}
[data-testid="stPlotlyChart"]{background:#fff;border-radius:12px;padding:8px;border:1px solid #e3e8f0;box-shadow:0 2px 8px #0f1b330f}
</style>""", unsafe_allow_html=True)

LOGO = '<svg width="64" height="64" viewBox="0 0 54 54" style="flex:none"><rect x="1" y="1" width="52" height="52" rx="12" fill="#fff" stroke="#17aecb" stroke-width="2"/><g fill="#1f3a7d"><circle cx="27" cy="16" r="6"/><path d="M18 40v-8a9 9 0 0118 0v8z"/><circle cx="13" cy="23" r="4"/><path d="M7 40v-6a6 6 0 019-5v11z"/><circle cx="41" cy="23" r="4"/><path d="M47 40v-6a6 6 0 00-9-5v11z"/></g></svg>'
NAV = ["All Modules", "Descriptive Analytics", "Predictive Analytics", "Comparison Table", "Confusion Matrices", "ROC Curve", "Visualizations", "Future Predictions"]
page = st.session_state.get("page", NAV[0])

def open_page(name):
    st.session_state["page"] = name

with st.sidebar:
    st.markdown(f'<div class="brand">{LOGO}Population Analytics</div>', unsafe_allow_html=True)
    mobile = st.radio("Device Layout Preview", ["Web Desktop View", "Mobile Compact View"]).startswith("Mobile")
    st.divider(); st.subheader("Navigation")
    for name in NAV:
        st.button(name, on_click=open_page, args=(name,), width="stretch", type="primary" if name == page else "secondary")
if mobile:
    st.markdown("<style>.block-container{max-width:430px}.hero{flex-direction:column;font-size:1.1rem}</style>", unsafe_allow_html=True)

def grid(n):
    return [st.container() for _ in range(n)] if mobile else st.columns(n)

def sec(title):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)

def card(box, label, value, note):
    box.markdown(f'<div class="card"><small>{label}</small><b>{value}</b>{note}</div>', unsafe_allow_html=True)

def chart(box, fig, title):
    fig.update_layout(title=title, margin=dict(l=10, r=10, t=60, b=10), paper_bgcolor="white", font_color="#14213d", colorway=px.defaults.color_discrete_sequence)
    box.plotly_chart(fig, theme=None)

def descriptive():
    sec("1. Descriptive Analytics — Regional Population (2010)")
    chart(st, px.bar(regions, x="Name", y="Total"), "Population by Region")
    a, b = grid(2)
    chart(a, px.pie(regions, names="Name", values="Total", hole=.35).update_layout(showlegend=False).update_traces(textinfo="percent"), "Share by Region (hover for names)")
    chart(b, px.scatter(local, x="Total", y="Youth_Ratio", hover_name="Name", size="Total", log_x=True), "Population vs Youth Ratio")

def predictive():
    sec("2. Predictive Analytics — Classification Reports (test set)")
    boxes = grid(2)
    for k, (n, o) in enumerate(out.items()):
        boxes[k % 2].subheader(n); boxes[k % 2].dataframe(o["report"].round(2))
    st.subheader("Try a prediction")
    i = st.selectbox("Location", df.index, format_func=lambda k: df.at[k, "Name"])
    shift = st.slider("Change in youth share (points)", -20, 20, 0) / 100
    x = df.loc[i, feats].astype(float) / df.at[i, "Total"]
    old = [c for c in feats if c not in young]
    now = x[young].sum(); new = min(max(now + shift, .01), .99)
    x[young] *= new / now; x[old] *= (1 - new) / (1 - now)
    z = scaler.transform(pd.DataFrame([x]))
    for box, (n, m) in zip(grid(4), models.items()):
        p = m.predict_proba(z)[0, 1]
        card(box, n, "High youth" if p >= .5 else "Low youth", f"{p:.1%} probability of high")

def comparison():
    sec("Comparison Table — Model Performance")
    a, b = grid(2)
    a.dataframe(table.round(4), hide_index=True)
    chart(b, px.bar(table.melt("Model", var_name="Metric", value_name="Score"), x="Metric", y="Score", color="Model", barmode="group"), "Performance Comparison")
    st.write("**Leakage check: age mix among adults (20+) only**")
    st.dataframe(train(tuple(c for c in feats if c not in young))[2].round(4), hide_index=True)

def confusion():
    sec("3. Confusion Matrices")
    boxes = grid(2)
    for k, (n, o) in enumerate(out.items()):
        fig = px.imshow(o["cm"], x=["Low", "High"], y=["Low", "High"], text_auto=True, color_continuous_scale=SCALE, labels=dict(x="Predicted label", y="True label"))
        chart(boxes[k % 2], fig, n)

def roc():
    sec("4. ROC Curve & AUC Comparison")
    fig = go.Figure()
    for (n, o), auc, dash in zip(out.items(), table["AUC"], ["solid", "dot", "dash", "dashdot"]):
        fig.add_scatter(x=o["roc"][0], y=o["roc"][1], name=f"{n} ({auc:.4f})", line=dict(dash=dash, width=3))
    fig.add_scatter(x=[0, 1], y=[0, 1], name="Random baseline", line=dict(color="gray", dash="longdash"))
    fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate", legend=dict(orientation="h", y=-.2), height=520)
    chart(st, fig, "ROC Curve Comparison")

def visuals():
    sec("5. Visualizations — Line, Heatmap, Box and Cluster Plots")
    ages = [c.split("Male ", 1)[1] for c in feats if " Male " in c]
    profile = pd.DataFrame({"Age": ages, "Male": [nation[c] for c in feats if " Male " in c], "Female": [nation[c] for c in feats if " Female " in c]})
    a, b = grid(2)
    chart(a, px.line(profile, x="Age", y=["Male", "Female"], markers=True), "National Age Profile")
    broad = pd.DataFrame({"Youth (<20)": df["Youth_Ratio"],
        "Seniors (65+)": df[[c for c in feats if c.endswith(("65-69", "70-74", "75-79", "80 and over"))]].sum(axis=1) / df["Total"],
        "Male share": df["Male"] / df["Total"], "Population": df["Total"]})
    chart(b, px.imshow(broad.corr().round(2), text_auto=True, color_continuous_scale=SCALE), "Correlation Heatmap")
    a, b = grid(2)
    chart(a, px.box(df[df["Level"] != "National"], x="Level", y="Total", points="all", log_y=True), "Population by Geographic Level")
    Z = StandardScaler().fit_transform(np.column_stack([np.log(local["Total"]), local["Youth_Ratio"]]))
    group = KMeans(3, n_init=10, random_state=42).fit_predict(Z)
    chart(b, px.scatter(local, x="Total", y="Youth_Ratio", color=[f"Cluster {g + 1}" for g in group], hover_name="Name", log_x=True), "K-Means Clusters")

def future():
    sec("6. Future Predictions")
    st.info("The dataset has one year (2010), so this is a growth scenario you control, not a model forecast.")
    i = st.selectbox("Location", df.index, format_func=lambda k: df.at[k, "Name"], key="f")
    rate = st.number_input("Assumed yearly growth (%)", -10.0, 10.0, 1.5) / 100
    end = st.slider("Project up to year", 2011, 2060, 2030)
    years = np.arange(2010, end + 1)
    pop = df.at[i, "Total"] * (1 + rate) ** (years - 2010)
    card(st, f"Projected population in {end}", f"{pop[-1]:,.0f}", f"2010: {df.at[i, 'Total']:,.0f}")
    chart(st, px.line(x=years, y=pop, markers=True, labels=dict(x="Year", y="Population")), "Projection")

PAGES = dict(zip(NAV[1:], [descriptive, predictive, comparison, confusion, roc, visuals, future]))
if page == NAV[0]:
    st.markdown(f'<div class="hero">{LOGO}<div>Total Population by Age Group, Sex, Region, Province and Highly Urbanized City: 2010</div></div>', unsafe_allow_html=True)
    best = table["Accuracy"].max()
    a, b, c, d = grid(4)
    card(a, "National population (2010)", f"{nation['Total'] / 1e6:.2f}M", f"{nation['Male'] / nation['Total']:.1%} male")
    card(b, "Youth median threshold", f"{df['Youth_Ratio'].median():.2%}", "Share under 20")
    card(c, "Largest region", regions.iloc[0]["Name"], f"{regions.iloc[0]['Total'] / 1e6:.2f}M people")
    card(d, "Best classifier", f"{best:.2%}", " & ".join(table[table["Accuracy"] == best]["Model"]))
    for show in PAGES.values():
        show()
else:
    PAGES[page]()
