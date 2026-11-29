"""AURAHEALTH INTELLIGENCE — hackathon MVP dashboard."""
import requests
import streamlit as st
import plotly.express as px

from src.data import load_all, get_fact
from src.analytics import with_workforce, train_predict, pressure_table, TARGETS

st.set_page_config(page_title="AuraHealth Intelligence", layout="wide",
                   page_icon=":material/monitor_heart:")

st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 12px 16px;
    }
    [data-testid="stMetricLabel"] { font-size: 0.8rem; opacity: 0.85; }
    [data-testid="stMetricValue"] { font-size: 1.5rem; font-weight: 600; }
    .stTabs [data-baseweb="tab"] { font-size: 0.95rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title(":material/monitor_heart: AuraHealth Intelligence")
st.caption("Global healthcare analytics · forecasting · resource planning")

try:
    tables = load_all()
    fact = get_fact()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

countries = st.sidebar.multiselect(":material/public: Countries",
                                    sorted(fact.country_name.unique()),
                                    default=sorted(fact.country_name.unique()))
f = fact[fact.country_name.isin(countries)] if countries else fact

tab1, tab2, tab3, tab4 = st.tabs(
    [":material/dashboard: Dashboard", ":material/model_training: Predictive",
     ":material/local_hospital: Resources", ":material/smart_toy: AI Assistant"])

# ---------- 1. DASHBOARD ----------
with tab1:
    st.subheader(":material/query_stats: Healthcare performance overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(":material/heart_check: Avg ICU occupancy", f"{f.icu_occupancy_pct.mean():.1f}%")
    c2.metric(":material/bed: Beds / 1,000", f"{f.beds_per_1000.mean():.2f}")
    c3.metric(":material/ambulance: ED 4-hr performance", f"{f.ed_4hr_pct.mean():.1f}%")
    c4.metric(":material/schedule: Elective wait", f"{f.elective_wait_weeks.mean():.1f} wks")

    by_cty = f.groupby("country_name").agg(
        icu=("icu_occupancy_pct", "mean"), beds=("beds_per_1000", "mean"),
        ed=("ed_4hr_pct", "mean"), wait=("elective_wait_weeks", "mean")).reset_index()
    st.plotly_chart(px.bar(by_cty.sort_values("icu"), x="icu", y="country_name",
                           orientation="h", title="ICU occupancy % by country (mean)"), use_container_width=True)
    st.plotly_chart(px.bar(by_cty.sort_values("beds"), x="beds", y="country_name",
                           orientation="h", title="Hospital beds per 1,000 by country (mean)"), use_container_width=True)

    metric = st.selectbox(":material/chart_line: Trend metric", ["icu_occupancy_pct", "ed_4hr_pct",
                                           "elective_wait_weeks", "beds_per_1000"])
    trend = (f.groupby(["date_id", "year_quarter"])[metric].mean()
               .reset_index().sort_values("date_id"))
    st.plotly_chart(px.line(trend, x="year_quarter", y=metric,
                            title=f"Quarterly trend — {metric}"), use_container_width=True)

    pan = f.groupby("pandemic_phase")[["icu_occupancy_pct", "ed_4hr_pct",
                                        "elective_wait_weeks"]].mean().reset_index()
    st.plotly_chart(px.bar(pan.melt(id_vars="pandemic_phase"),
                           x="pandemic_phase", y="value", color="variable",
                           barmode="group", title="Pandemic-period comparison (means)"),
                    use_container_width=True)

# ---------- 2. PREDICTIVE ----------
with tab2:
    st.subheader(":material/model_training: Capacity forecasting")
    st.caption("Genuine Ridge regression · chronological split")
    label = st.selectbox(":material/target: Target indicator", list(TARGETS))
    target = TARGETS[label]
    df = with_workforce(f, tables["workforce"])
    m, out = train_predict(df, target)
    st.caption(f"Train quarters ≤ date_id {m['cut_date_id']:.0f} (n={m['n_train']:,}) → "
               f"test quarters after (n={m['n_test']:,}). Features: {', '.join(m['features'])}. "
               "No target-derived features (no leakage).")
    k1, k2, k3 = st.columns(3)
    k1.metric("MAE", f"{m['MAE']:.2f}")
    k2.metric("RMSE", f"{m['RMSE']:.2f}")
    k3.metric("R²", f"{m['R²']:.3f}")
    st.plotly_chart(px.scatter(out, x=target, y="predicted", color="country_name",
                               title="Actual vs predicted (test set)"), use_container_width=True)
    agg = (out.groupby(["date_id", "year_quarter"])[[target, "predicted"]]
              .mean().reset_index().sort_values("date_id"))
    st.plotly_chart(px.line(agg, x="year_quarter", y=[target, "predicted"],
                            title="Actual vs predicted over test quarters"),
                    use_container_width=True)

# ---------- 3. RESOURCES ----------
with tab3:
    st.subheader(":material/medical_services: Resource pressure")
    st.caption("Transparent scoring · evidence-based recommendations")
    with st.expander(":material/function: Scoring formula (0–100, min-max normalised)"):
        st.code("score = 100 × (0.30·vacancy + 0.30·burnout + 0.15·(1−doctors)\n"
                "              + 0.15·(1−nurses) + 0.10·icu_occupancy)")
    pt, latest = pressure_table(f, tables["workforce"])
    st.caption(f"Latest quarter in selection: date_id {latest}. "
               f"{len(pt)} regions scored; top 15 shown.")
    top = pt.head(15)
    st.plotly_chart(px.bar(top.sort_values("pressure_score"), x="pressure_score",
                           y="system_name", color="country_name", orientation="h",
                           title="Top 15 regions by pressure score"), use_container_width=True)
    st.dataframe(top[["system_name", "country_name", "pressure_score", "vacancy_rate_pct",
                      "burnout_index", "doctors_per_1000", "nurses_per_1000",
                      "icu_occupancy_pct", "recommendation"]], use_container_width=True)

# ---------- 4. AI ASSISTANT ----------
with tab4:
    st.subheader(":material/chat: Ask about the dashboard")
    st.caption("Ollama Gemma 3 4B — optional")
    try:
        tags = requests.get("http://localhost:11434/api/tags", timeout=3).json()
        models = [m["name"] for m in tags.get("models", [])]
        st.success(f":material/check_circle: Ollama connected. Models: {', '.join(models) or 'none'}")
        ollama_ok = True
    except Exception:
        st.info(":material/info: Ollama not reachable at localhost:11434 — dashboard still works; "
                "start Ollama (`ollama serve`) with Gemma 3 4B to enable this tab.")
        ollama_ok, models = False, []
    q = st.text_area(":material/edit: Your question", "Which regions are under most pressure and why?")
    if st.button("Ask", icon=":material/send:", disabled=not ollama_ok) and ollama_ok:
        pt2, _ = pressure_table(f, tables["workforce"])
        top3 = pt2.head(3)[["system_name", "country_name",
                            "pressure_score"]].to_string(index=False)
        ctx = (f"Synthetic demo data. {f.system_id.nunique()} regions, "
               f"{f.country_name.nunique()} countries. Avg ICU {f.icu_occupancy_pct.mean():.1f}%, "
               f"avg elective wait {f.elective_wait_weeks.mean():.1f} wks. "
               f"Top-pressure regions:\n{top3}")
        model = next((m for m in models if "gemma" in m.lower()), "gemma3:4b")
        try:
            with st.spinner("Thinking…"):
                r = requests.post("http://localhost:11434/api/generate", timeout=180,
                                  json={"model": model, "stream": False,
                                        "prompt": f"You are a healthcare analytics assistant. "
                                                  f"All data is synthetic/simulated — say so. Context: {ctx}\n"
                                                  f"Question: {q}"})
                r.raise_for_status()
                st.write(r.json().get("response", "(empty response)"))
        except Exception as e:
            st.error(f"Ollama request failed: {e}")
