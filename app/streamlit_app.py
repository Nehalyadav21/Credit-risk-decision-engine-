"""Credit Risk Decision Engine - Streamlit front end.

Run:  streamlit run app/streamlit_app.py
"""
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant.assistant import GeminiAssistant, OfflineAssistant  # noqa: E402
from engine.config import ARTIFACTS, PSI_ALERT, PSI_WARN, SCENARIOS  # noqa: E402
from engine.features import LABELS  # noqa: E402
from engine.service import APPLICANT_DEFAULTS, CreditEngine  # noqa: E402

st.set_page_config(page_title="Credit Risk Decision Engine", layout="wide")

BLUE, ORANGE, RED, GREY = "#257de0", "#f47230", "#ec4647", "#8a8a8a"


@st.cache_resource(show_spinner="Loading model…")
def get_engine() -> CreditEngine:
    if not (ARTIFACTS / "metrics.json").exists():
        from engine.build import run
        run(verbose=False)
    return CreditEngine()


def pct(v, d=1):
    return f"{v * 100:.{d}f}%"


def money(v):
    a = abs(v)
    s = "-" if v < 0 else ""
    return f"{s}${a / 1e6:.1f}M" if a >= 1e6 else f"{s}${a / 1e3:.0f}K"


def style(fig, h=320):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=1.12, x=0),
                      hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)")
    return fig


engine = get_engine()
m = engine.metrics

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Decision settings")
    cutoff = st.slider("PD cutoff (approve below)", 0.05, 0.60, float(engine.cutoff), 0.005, format="%.3f",
                       help=f"Profit-maximising cutoff chosen on validation: {engine.cutoff:.3f}")
    scenario = st.selectbox("Scenario", list(SCENARIOS), format_func=lambda s: SCENARIOS[s]["label"])
    st.caption(SCENARIOS[scenario]["description"])
    st.divider()
    st.subheader("Gemini assistant")
    api_key = st.text_input("GEMINI_API_KEY", value=os.environ.get("GEMINI_API_KEY", ""), type="password",
                            help="Leave empty to use the offline rule-based assistant.")

st.title("Credit Risk Decision Engine")
st.caption(f"Lending Club · {m['data']['model_loans']:,} loans after SQL quality rules · "
           f"{m['model_selected'].replace('_', ' ')} PD model · results on {m['data']['holdout']:,} holdout loans")

res = engine.run_scenario(scenario, cutoff)
k = st.columns(5)
k[0].metric("Holdout AUC", f"{m['holdout']['auc']:.3f}", help=f"Gini {m['holdout']['gini']:.3f}, KS {m['holdout']['ks']:.3f}")
k[1].metric("Approval rate", pct(res["approval_rate"]))
k[2].metric("Expected loss cut", pct(res["expected_loss_reduction"]), help="vs. approving every applicant")
k[3].metric("Expected loss (approved)", money(res["expected_loss_approved"]))
k[4].metric("Expected profit (approved)", money(res["expected_profit_approved"]))

tabs = st.tabs(["Model & cutoff", "Scenarios", "Decisions & reasons", "Assistant", "Drift (PSI)", "Data quality"])

# ---------------------------------------------------------------- model & cutoff
with tabs[0]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Profit by cutoff")
        curve = pd.DataFrame(m["cutoff_curve_validation"])
        fig = go.Figure()
        fig.add_scatter(x=curve.cutoff, y=curve.realised_profit / 1e6, name="Realised profit ($M, validation)",
                        line=dict(color=BLUE, width=2))
        fig.add_vline(x=engine.cutoff, line_dash="dash", line_color=GREY,
                      annotation_text=f"Profit-max {engine.cutoff:.3f}")
        if abs(cutoff - engine.cutoff) > 1e-9:
            fig.add_vline(x=cutoff, line_dash="dot", line_color=ORANGE, annotation_text=f"Selected {cutoff:.3f}",
                          annotation_position="bottom right")
        fig.update_xaxes(title="PD cutoff")
        fig.update_yaxes(title="$M")
        st.plotly_chart(style(fig), use_container_width=True)
    with c2:
        st.subheader("Calibration (holdout)")
        cal = pd.DataFrame(m["calibration_holdout"])
        fig = go.Figure()
        fig.add_bar(x=cal.band, y=cal.mean_pd, name="Predicted PD", marker_color=BLUE)
        fig.add_bar(x=cal.band, y=cal.default_rate, name="Actual default rate", marker_color=ORANGE)
        fig.update_xaxes(title="Risk decile")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(style(fig), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Model comparison")
        rows = [{"model": n.replace("_", " "), "split": s, **v[s]} for n, v in m["model_comparison"].items()
                for s in ("train", "validation")]
        rows.append({"model": m["model_selected"].replace("_", " ") + " (selected)", "split": "holdout", **m["holdout"]})
        st.dataframe(pd.DataFrame(rows)[["model", "split", "auc", "gini", "ks", "brier"]], hide_index=True,
                     use_container_width=True)
    with c4:
        st.subheader("Top risk drivers (mean |SHAP|)")
        imp = pd.DataFrame(m["global_importance"]).head(10).iloc[::-1]
        fig = go.Figure(go.Bar(x=imp.mean_abs_shap, y=[LABELS.get(f, f) for f in imp.field], orientation="h",
                               marker_color=BLUE))
        st.plotly_chart(style(fig, 340), use_container_width=True)

# ---------------------------------------------------------------- scenarios
with tabs[1]:
    comp = pd.DataFrame(engine.compare_scenarios(cutoff)["scenarios"])
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_bar(x=comp.label, y=comp.approval_rate, name="Approval rate", marker_color=BLUE,
                    text=[pct(v) for v in comp.approval_rate], textposition="outside")
        fig.add_bar(x=comp.label, y=comp.expected_loss_reduction, name="Expected loss cut", marker_color=ORANGE,
                    text=[pct(v) for v in comp.expected_loss_reduction], textposition="outside")
        fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
        st.plotly_chart(style(fig, 360), use_container_width=True)
    with c2:
        fig = go.Figure(go.Bar(x=comp.label, y=comp.expected_profit_approved / 1e6,
                               marker_color=[RED if v < 0 else BLUE for v in comp.expected_profit_approved],
                               text=[money(v) for v in comp.expected_profit_approved], textposition="outside"))
        fig.update_layout(title="Expected profit on approved loans ($M)")
        st.plotly_chart(style(fig, 360), use_container_width=True)
    show = comp.copy()
    for c in ("approval_rate", "mean_pd_approved", "expected_loss_reduction", "expected_loss_rate_approved"):
        show[c] = show[c].map(pct)
    for c in ("expected_loss_approved", "expected_profit_approved", "approved_volume"):
        show[c] = show[c].map(money)
    st.dataframe(show.drop(columns="scenario"), hide_index=True, use_container_width=True)
    for s, spec in SCENARIOS.items():
        st.markdown(f"**{spec['label']}** — {spec['description']}")

# ---------------------------------------------------------------- decisions
with tabs[2]:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Look up a holdout loan")
        sample = engine.holdout[["loan_id", "loan_amnt", "int_rate", "term_months", "purpose", "bad_loan"]].head(200)
        loan_id = st.selectbox("Loan ID", sample.loan_id.tolist())
        r = engine.explain_loan(int(loan_id), scenario, cutoff)
    with right:
        st.subheader("Score a new applicant")
        with st.form("applicant"):
            a1, a2 = st.columns(2)
            inp = {
                "loan_amnt": a1.number_input("Loan amount ($)", 500, 40000, APPLICANT_DEFAULTS["loan_amnt"], 500),
                "term_months": a2.selectbox("Term (months)", [36, 60]),
                "int_rate": a1.number_input("Interest rate (%)", 5.0, 30.0, APPLICANT_DEFAULTS["int_rate"], 0.25),
                "annual_inc": a2.number_input("Annual income ($)", 5000, 1000000, APPLICANT_DEFAULTS["annual_inc"], 1000),
                "dti": a1.number_input("Debt-to-income (%)", 0.0, 60.0, APPLICANT_DEFAULTS["dti"], 0.5),
                "revol_util": a2.number_input("Revolving utilisation (%)", 0.0, 120.0, APPLICANT_DEFAULTS["revol_util"], 1.0),
                "emp_length": a1.number_input("Employment (years, 10 = 10+)", 0, 10, APPLICANT_DEFAULTS["emp_length"]),
                "delinq_2yrs": a2.number_input("Delinquencies (2 yrs)", 0, 30, 0),
                "home_ownership": a1.selectbox("Home ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"]),
                "purpose": a2.selectbox("Purpose", ["debt_consolidation", "credit_card", "home_improvement",
                                                    "small_business", "major_purchase", "car", "medical", "other"]),
            }
            submitted = st.form_submit_button("Score applicant")
        if submitted:
            r = engine.score_applicant(cutoff=cutoff, **inp)

    tone = st.success if r["decision"] == "approve" else st.error
    tone(f"**{r['decision'].upper()}** · PD {pct(r['pd'])} vs cutoff {pct(r['cutoff'])}"
         + (f" · loan {r['loan_id']} actually {r['actual_outcome']}" if "loan_id" in r else " · new applicant"))
    st.markdown("**Reasons for this decision** (SHAP):")
    for x in r["reasons"]:
        st.markdown(f"- {x['label'].capitalize()} — {x['value']} — {x['direction']}")
    both = r["risk_raising_factors"] + r["risk_lowering_factors"]
    df = pd.DataFrame(both).sort_values("impact")
    fig = go.Figure(go.Bar(x=df.impact, y=[f"{a} ({b})" for a, b in zip(df.label, df.value)], orientation="h",
                           marker_color=[RED if v > 0 else BLUE for v in df.impact]))
    fig.update_xaxes(title="Contribution to log-odds of default")
    st.plotly_chart(style(fig, 280), use_container_width=True)

# ---------------------------------------------------------------- assistant
with tabs[3]:
    st.subheader("Ask the engine in plain English")
    mode = "Gemini (answers checked against model outputs)" if api_key else "Offline rule-based mode (add a Gemini key for free-form questions)"
    st.caption(mode)
    examples = ["What happens to approvals and expected loss in a recession?",
                "Compare all scenarios", "What cutoff gives an approval rate of 75%?",
                f"Why was loan {int(engine.holdout.loan_id.iloc[1])} rejected?", "Any drift in the PSI report?"]
    st.write(" · ".join(f"`{e}`" for e in examples))
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for role, text, meta in st.session_state.chat:
        with st.chat_message(role):
            st.markdown(text)
            if meta:
                with st.expander("Tool calls behind this answer"):
                    st.json(meta)
    q = st.chat_input("e.g. What if rates rise 2% and we keep the cutoff?")
    if q:
        st.session_state.chat.append(("user", q, None))
        try:
            bot = GeminiAssistant(engine, api_key=api_key) if api_key else OfflineAssistant(engine)
            ans = bot.ask(q)
        except Exception as e:  # network / quota errors -> offline answer
            ans = OfflineAssistant(engine).ask(q)
            ans.text = f"_Gemini unavailable ({type(e).__name__}); offline answer:_\n\n" + ans.text
        meta = [{"tool": n, "args": a} for n, a, _ in ans.tool_calls]
        st.session_state.chat.append(("assistant", ans.text, meta))
        st.rerun()

# ---------------------------------------------------------------- drift
with tabs[4]:
    psi = pd.DataFrame(m["psi"])
    st.caption(f"PSI of each batch vs. the training sample. Stable < {PSI_WARN}, monitor {PSI_WARN}–{PSI_ALERT}, "
               f"alert > {PSI_ALERT}. The two stressed batches are simulated from the scenarios to test the monitor.")
    pivot = psi.pivot(index="variable", columns="batch", values="psi")
    pivot.index = [LABELS.get(i, "PD score" if i == "pd_score" else i) for i in pivot.index]
    st.dataframe(pivot.style.format("{:.3f}").background_gradient(cmap="Reds", vmin=0, vmax=0.4),
                 use_container_width=True)
    st.caption("Same data is exported to tableau/psi_summary.csv and tableau/psi_bins.csv for the Tableau drift dashboard.")

# ---------------------------------------------------------------- data quality
with tabs[5]:
    d = m["data"]
    st.markdown(f"**{d['raw_loans']:,}** raw loans → **{d['model_loans']:,}** after quality rules "
                f"({d['excluded_by_quality_rules']} excluded). Split: {d['train']:,} train / {d['validation']:,} "
                f"validation / {d['holdout']:,} holdout. Default rate {pct(d['default_rate'])}.")
    st.dataframe(pd.DataFrame(m["quality_checks"]), hide_index=True, use_container_width=True)
    st.caption("Checks run from sql/02_quality_checks.sql; the modelling extract is sql/03_model_extract.sql.")
