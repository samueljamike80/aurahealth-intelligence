"""AURAHEALTH INTELLIGENCE — hackathon MVP dashboard."""
import os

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
    st.caption("Powered by Gemini 3.5 Flash-Lite")

    def get_api_key() -> str | None:
        try:
            key = st.secrets.get("GEMINI_API_KEY")
            if key:
                return key
        except Exception:
            pass
        return os.environ.get("GEMINI_API_KEY") or None

    api_key = get_api_key()
    if not api_key:
        st.error(":material/key_off: Gemini API key not configured. Add `GEMINI_API_KEY` "
                 "to Streamlit secrets (Cloud: App settings → Secrets) or set the "
                 "`GEMINI_API_KEY` environment variable locally. All other tabs work normally.")
    else:
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            gemini_ok, gemini_err = True, ""
        except Exception as e:
            client, gemini_ok, gemini_err = None, False, str(e)
            st.error(f":material/cloud_off: Could not initialise Gemini client: {e}")

    if api_key and gemini_ok:
        pt2, latest2 = pressure_table(f, tables["workforce"])
        top5 = pt2.head(5)[["system_name", "country_name", "pressure_score",
                            "vacancy_rate_pct", "burnout_index",
                            "icu_occupancy_pct"]].to_string(index=False)
        ctx = (
            "You are a healthcare analytics assistant for the AuraHealth Intelligence "
            "dashboard. All performance & workforce measurements are SYNTHETIC/SIMULATED "
            "demonstration data — always say so, never present them as real national statistics. "
            "Answer ONLY from the context below; do not invent statistics.\n\n"
            f"Scope: {f.system_id.nunique()} regions, {f.country_name.nunique()} countries "
            f"({', '.join(sorted(f.country_name.unique()))}). Latest quarter: date_id {latest2}.\n"
            f"Averages — ICU occupancy {f.icu_occupancy_pct.mean():.1f}%, "
            f"beds/1,000 {f.beds_per_1000.mean():.2f}, "
            f"ED 4-hr {f.ed_4hr_pct.mean():.1f}%, "
            f"elective wait {f.elective_wait_weeks.mean():.1f} wks, "
            f"vacancy {f.vacancy_rate_pct.mean() if 'vacancy_rate_pct' in f else float('nan'):.1f}%, "
            f"burnout {f.burnout_index.mean() if 'burnout_index' in f else float('nan'):.1f}.\n"
            f"Top-5 pressure regions (score 0–100):\n{top5}"
        )

        if "gemini_history" not in st.session_state:
            st.session_state.gemini_history = []  # [{role, text}]
        for msg in st.session_state.gemini_history:
            with st.chat_message(msg["role"]):
                st.write(msg["text"])

        q = st.chat_input("Ask about the dashboard findings…")
        if q:
            st.session_state.gemini_history.append({"role": "user", "text": q})
            with st.chat_message("user"):
                st.write(q)
            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    try:
                        convo = "\n".join(
                            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['text']}"
                            for m in st.session_state.gemini_history[-8:])
                        resp = client.models.generate_content(
                            model="gemini-3.5-flash-lite",
                            contents=f"{ctx}\n\nConversation so far:\n{convo}\n\n"
                                     f"Answer the last user question from the context above.")
                        answer = (resp.text or "").strip() or "(empty response)"
                        st.write(answer)
                        st.session_state.gemini_history.append(
                            {"role": "assistant", "text": answer})
                    except Exception as e:
                        msg = str(e)
                        if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower():
                            st.error(":material/timer: Gemini quota / rate limit reached. "
                                     "Please wait a minute and try again.")
                        elif "API_KEY_INVALID" in msg or "API key" in msg or "401" in msg or "403" in msg:
                            st.error(":material/key_off: Gemini API key rejected. "
                                     "Check the key in Streamlit secrets.")
                        elif "not found" in msg.lower() or "404" in msg:
                            st.error(":material/search_off: Model `gemini-3.5-flash-lite` not available "
                                     "for this key — enable it in Google AI Studio.")
                        else:
                            st.error(f":material/cloud_off: Gemini request failed ({type(e).__name__}). "
                                     "Check your connection and try again.")
