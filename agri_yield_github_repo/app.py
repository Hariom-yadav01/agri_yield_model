"""Streamlit demo: early crop-yield forecasting for procurement (Vidarbha, synthetic data)."""
import json
import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

REPO_URL = "https://github.com/Hariom-yadav01/agri_yield_model"

st.set_page_config(
    page_title="Crop-Yield Forecasting for Procurement",
    page_icon="🌾",
    layout="wide",
)

# ---------------------------------------------------------------- paths
HERE = Path(__file__).resolve().parent


def find_dir(name: str) -> Path | None:
    for base in (HERE, HERE / "agri_yield_github_repo", HERE.parent):
        if (base / name).is_dir():
            return base / name
    return None


OUT = find_dir("outputs")
FIG = find_dir("figures")

if OUT is None:
    st.error("Could not find the `outputs/` folder next to app.py.")
    st.stop()


# ---------------------------------------------------------------- data
@st.cache_data
def load_all():
    proc = pd.read_csv(OUT / "procurement_priority_2024.csv")
    proc["tier"] = proc["tier"].map(lambda s: re.sub(r"\s+", " ", s).strip())
    preds = pd.read_csv(OUT / "test_predictions.csv")
    shap = pd.read_csv(OUT / "shap_top_features.csv")
    with open(OUT / "metrics.json") as f:
        metrics = json.load(f)
    # main metric unit: block-crop-year (average the plots inside each block first)
    bcy = preds.groupby(["district", "block", "crop", "year"], as_index=False)[
        ["y", "pred", "baseline"]
    ].mean()
    return proc, preds, bcy, shap, metrics


proc, preds, bcy, shap, M = load_all()

TIER_COLOR = {
    "A Lock in early": "#2e7d32",
    "B Contract + backup supply": "#f9a825",
    "C Opportunistic buying": "#1976d2",
    "D Monitor / deprioritise": "#757575",
}
VERDICT_LABEL = {
    "flag correct": "✅ Call was right",
    "false alarm": "⚠️ False alarm",
    "missed shortfall": "❌ Missed shortfall",
}


def pretty(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=lambda c: c.replace("_", " ").title())


# ---------------------------------------------------------------- header
st.title("🌾 Early Crop-Yield Forecasting for Procurement")
st.caption("Six Vidarbha districts · six crops · forecasts made before harvest")

st.warning(
    "**All data in this demo is synthetic.** The project brief supplied no dataset, so "
    "the records were simulated. Results show that the method works. They say nothing "
    "about real farms, and the model must be re-trained on real records before any "
    "operational use."
)

tab_proc, tab_fc, tab_exp, tab_models, tab_about = st.tabs(
    [
        "📦 2024 Procurement plan",
        "📈 Forecast vs actual",
        "🔍 What drives the forecast",
        "🏁 Model comparison",
        "ℹ️ About",
    ]
)

# ---------------------------------------------------------------- tab 1
with tab_proc:
    st.subheader("Procurement priorities for 2024")
    st.write(
        "Each district-crop pair gets an action tier from the forecast made before the "
        "season. 'Hindsight' compares that call with what actually happened."
    )

    hs = M.get("tier_hindsight", {})
    total = sum(hs.values()) or 1
    c = st.columns(5)
    tiers = M.get("tiers", {})
    for col, (name, n) in zip(c[:4], sorted(tiers.items())):
        col.metric(re.sub(r"\s+", " ", name), f"{n} pairs")
    c[4].metric("Right in hindsight", f"{hs.get('flag correct', 0)} of {total}")

    st.divider()
    left, right = st.columns([1, 2])
    with left:
        district = st.selectbox("District", sorted(proc["district"].unique()), key="p_d")
        crop = st.selectbox(
            "Crop", sorted(proc.loc[proc["district"] == district, "crop"].unique()), key="p_c"
        )
        row = proc[(proc["district"] == district) & (proc["crop"] == crop)].iloc[0]
        st.markdown(
            f"<div style='padding:12px;border-radius:8px;background:"
            f"{TIER_COLOR.get(row['tier'], '#555')};color:white;font-size:1.1rem'>"
            f"<b>{row['tier']}</b></div>",
            unsafe_allow_html=True,
        )
        st.write("")
        st.write(row["action"])
        st.write(f"**In hindsight:** {VERDICT_LABEL.get(row['verdict_in_hindsight'], row['verdict_in_hindsight'])}")

    with right:
        m1, m2, m3 = st.columns(3)
        m1.metric("Forecast yield", f"{row['p']:.1f} q/ha", f"{row['chg_pred']:+.1f}% vs 3-yr mean")
        m2.metric("Actual yield", f"{row['y']:.1f} q/ha", f"{row['chg_act']:+.1f}% vs 3-yr mean")
        m3.metric("Sown area", f"{row['area']:,.0f} ha")

        bars = pd.DataFrame(
            {
                "Series": ["Model forecast", "Actual", "Last year's yield (baseline)", "3-year mean"],
                "Yield (q/ha)": [row["p"], row["y"], row["base"], row["trail"]],
            }
        )
        st.altair_chart(
            alt.Chart(bars)
            .mark_bar()
            .encode(
                x=alt.X("Series:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Yield (q/ha):Q"),
                color=alt.Color(
                    "Series:N",
                    legend=None,
                    scale=alt.Scale(
                        domain=bars["Series"].tolist(),
                        range=["#2e7d32", "#212121", "#bdbdbd", "#90a4ae"],
                    ),
                ),
                tooltip=["Series", alt.Tooltip("Yield (q/ha):Q", format=".2f")],
            )
            .properties(height=260),
            width="stretch",
        )
        st.caption(
            f"Expected production {row['exp_kt']:.1f} kt · actual {row['act_kt']:.1f} kt · "
            f"baseline would have said {row['base_kt']:.1f} kt (kt = thousand tonnes). "
            f"Shortfall flag: model **{'yes' if row['risk_pred'] else 'no'}**, "
            f"actual **{'yes' if row['risk_act'] else 'no'}**."
        )

    st.divider()
    st.markdown("**All 36 district-crop pairs**")
    tier_pick = st.multiselect("Filter by tier", sorted(proc["tier"].unique()), default=[])
    view = proc if not tier_pick else proc[proc["tier"].isin(tier_pick)]
    cols = ["district", "crop", "tier", "p", "y", "chg_pred", "chg_act", "exp_kt", "act_kt", "verdict_in_hindsight"]
    table = view[cols].rename(
        columns={
            "p": "forecast_q_ha",
            "y": "actual_q_ha",
            "chg_pred": "forecast_change_%",
            "chg_act": "actual_change_%",
            "exp_kt": "expected_kt",
            "act_kt": "actual_kt",
            "verdict_in_hindsight": "hindsight",
        }
    )
    st.dataframe(pretty(table), width="stretch", hide_index=True)
    st.download_button(
        "Download table (CSV)", table.to_csv(index=False), "procurement_priority_2024.csv", "text/csv"
    )

# ---------------------------------------------------------------- tab 2
with tab_fc:
    st.subheader("Forecast vs actual on the held-out test years (2022-2024)")
    st.write(
        "Values are averaged to block-crop-year, the unit a procurement plan works in. "
        "The model never saw these years during training."
    )
    a, b = st.columns(2)
    d2 = a.selectbox("District", sorted(bcy["district"].unique()), key="f_d")
    c2 = b.selectbox("Crop", sorted(bcy.loc[bcy["district"] == d2, "crop"].unique()), key="f_c")
    sel = bcy[(bcy["district"] == d2) & (bcy["crop"] == c2)]

    if sel.empty:
        st.info("No test records for this combination.")
    else:
        by_year = sel.groupby("year")[["y", "pred", "baseline"]].mean().reset_index()
        long = by_year.melt("year", var_name="Series", value_name="Yield (q/ha)").replace(
            {"y": "Actual", "pred": "Model forecast", "baseline": "Baseline (last year)"}
        )
        st.altair_chart(
            alt.Chart(long)
            .mark_line(point=True)
            .encode(
                x=alt.X("year:O", title="Year"),
                y=alt.Y("Yield (q/ha):Q", scale=alt.Scale(zero=False)),
                color=alt.Color(
                    "Series:N",
                    scale=alt.Scale(
                        domain=["Actual", "Model forecast", "Baseline (last year)"],
                        range=["#212121", "#2e7d32", "#bdbdbd"],
                    ),
                ),
                tooltip=["Series", "year", alt.Tooltip("Yield (q/ha):Q", format=".2f")],
            )
            .properties(height=300),
            width="stretch",
        )

        mae_model = (sel["pred"] - sel["y"]).abs().mean()
        mae_base = (sel["baseline"] - sel["y"]).abs().mean()
        k1, k2, k3 = st.columns(3)
        k1.metric("Model MAE", f"{mae_model:.2f} q/ha")
        k2.metric("Baseline MAE", f"{mae_base:.2f} q/ha")
        k3.metric("Blocks × years", f"{len(sel)}")

        year_pick = st.radio("Block-level scatter for year", sorted(sel["year"].unique()), horizontal=True)
        sc = sel[sel["year"] == year_pick]
        lo, hi = float(min(sc["y"].min(), sc["pred"].min())), float(max(sc["y"].max(), sc["pred"].max()))
        diag = pd.DataFrame({"x": [lo, hi], "y": [lo, hi]})
        pts = (
            alt.Chart(sc)
            .mark_circle(size=90, color="#2e7d32", opacity=0.8)
            .encode(
                x=alt.X("y:Q", title="Actual (q/ha)", scale=alt.Scale(domain=[lo, hi])),
                y=alt.Y("pred:Q", title="Forecast (q/ha)", scale=alt.Scale(domain=[lo, hi])),
                tooltip=["block", alt.Tooltip("y:Q", format=".2f"), alt.Tooltip("pred:Q", format=".2f")],
            )
        )
        line = alt.Chart(diag).mark_line(color="#9e9e9e", strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
        st.altair_chart((line + pts).properties(height=320), width="stretch")
        st.caption("Points on the dashed line are perfect forecasts.")

    overall = (bcy["pred"] - bcy["y"]).abs().mean()
    st.caption(
        f"Across all districts and crops: {len(bcy):,} block-crop-years, "
        f"model MAE {overall:.3f} q/ha. This matches the recalibrated test MAE in the metrics file "
        f"({M['recal']['test'][1]['MAE_bcy']:.3f}); the uncalibrated headline figure is "
        f"{M['criteria']['test_mae']:.3f}."
    )

# ---------------------------------------------------------------- tab 3
with tab_exp:
    st.subheader("What drives the forecast")
    st.write(
        "SHAP values show how much each input moves the forecast on average. "
        "The top drivers are things an agronomist would expect: irrigation, rainfall, "
        "rain against the crop's water need, and recent yield history."
    )
    l, r = st.columns(2)
    with l:
        st.markdown("**Top features (mean |SHAP| %)**")
        sh = shap.rename(columns={"mean_|SHAP|_%": "share"})
        st.altair_chart(
            alt.Chart(sh)
            .mark_bar(color="#2e7d32")
            .encode(
                y=alt.Y("feature:N", sort="-x", title=None),
                x=alt.X("share:Q", title="Share of total importance (%)"),
                tooltip=["feature", "group", "share"],
            )
            .properties(height=380),
            width="stretch",
        )
    with r:
        st.markdown("**By feature group**")
        grp = pd.DataFrame(
            {"group": list(M["shap_groups"].keys()), "share": list(M["shap_groups"].values())}
        )
        st.altair_chart(
            alt.Chart(grp)
            .mark_bar(color="#1976d2")
            .encode(
                y=alt.Y("group:N", sort="-x", title=None),
                x=alt.X("share:Q", title="Share of total importance (%)"),
            )
            .properties(height=380),
            width="stretch",
        )

    if FIG and (FIG / "shap_bar.png").exists():
        with st.expander("Original SHAP figure from the notebook"):
            st.image(str(FIG / "shap_bar.png"))

    w = M.get("wrong")
    if w:
        st.divider()
        st.markdown("**A forecast that went wrong: Yavatmal wheat, 2024**")
        st.write(
            f"Village `{w['village']}` was forecast at **{w['pred']:.1f} q/ha** but came in at "
            f"**{w['actual']:.1f} q/ha**. Pest outbreaks and local shocks cannot be predicted "
            "from these features, and they cause the largest misses. Monsoon rainfall was also "
            "missing for this village, so the model had less to go on."
        )
        contrib = pd.DataFrame(
            {"feature": list(w["shap_top"].keys()), "contribution": list(w["shap_top"].values())}
        )
        st.altair_chart(
            alt.Chart(contrib)
            .mark_bar()
            .encode(
                y=alt.Y("feature:N", sort="-x", title=None),
                x=alt.X("contribution:Q", title="SHAP contribution to this forecast"),
                color=alt.condition(alt.datum.contribution > 0, alt.value("#2e7d32"), alt.value("#c62828")),
            )
            .properties(height=220),
            width="stretch",
        )

# ---------------------------------------------------------------- tab 4
with tab_models:
    st.subheader("Model comparison")
    rows = []
    for name in M["test"]:
        v, t = M["val"].get(name, {}), M["test"][name]
        rows.append({"Model": name, "Validation MAE": v.get("MAE_bcy"), "Test MAE": t.get("MAE_bcy")})
    comp = pd.DataFrame(rows)
    p_val = comp.loc[comp["Model"].str.startswith("Persistence"), "Validation MAE"].iloc[0]
    p_test = comp.loc[comp["Model"].str.startswith("Persistence"), "Test MAE"].iloc[0]
    m_test = comp.loc[comp["Model"] == "3-yr mean", "Test MAE"].iloc[0]
    comp["Test: better than persistence"] = (1 - comp["Test MAE"] / p_test) * 100
    comp["Test: better than 3-yr mean"] = (1 - comp["Test MAE"] / m_test) * 100
    st.dataframe(
        comp.style.format(
            {
                "Validation MAE": "{:.3f}",
                "Test MAE": "{:.3f}",
                "Test: better than persistence": "{:+.1f}%",
                "Test: better than 3-yr mean": "{:+.1f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "MAE in quintal/ha per block-crop-year (lower is better). Persistence is a weak baseline "
        "when the data drifts, so the 3-year-mean column is the fairer comparison."
    )

    st.markdown("**Success criteria**")
    cr = M["criteria"]
    crit = pd.DataFrame(
        [
            {
                "Criterion": "Beat the baseline by at least 15%",
                "Result": f"{cr['improv_val']:.1f}% (validation), {cr['improv_test']:.1f}% (test)",
                "Verdict": "✅ Met",
            },
            {
                "Criterion": "Test within 5% of validation",
                "Result": f"+{cr['val_test_gap_pct']:.1f}% (block-crop-year), +{cr['gap_row_pct']:.1f}% (plot level)",
                "Verdict": "❌ Not met on the main metric",
            },
            {
                "Criterion": "Top five drivers make business sense",
                "Result": ", ".join(shap["feature"].head(5)),
                "Verdict": "✅ Met",
            },
        ]
    )
    st.dataframe(crit, width="stretch", hide_index=True)
    st.info(
        "The gap criterion was missed and not tuned away. Validation covers two years, test three, "
        f"and the data drifts between periods (adversarial validation AUC {M['adv_auc']:.1f}). "
        f"Tuning moved cross-validated MAE only from {M['tuning']['default_cv']:.3f} to "
        f"{M['tuning']['tuned_cv']:.3f}, so the tuned model's better test score is probably noise."
    )

    by_year = pd.DataFrame(M["by_year"]).melt(
        "year", value_vars=["MAE_bcy_model", "MAE_bcy_baseline"], var_name="Series", value_name="MAE"
    ).replace({"MAE_bcy_model": "LightGBM (tuned)", "MAE_bcy_baseline": "Persistence baseline"})
    st.markdown("**Error by year**")
    st.altair_chart(
        alt.Chart(by_year)
        .mark_bar()
        .encode(
            x=alt.X("year:O", title=None),
            y=alt.Y("MAE:Q", title="MAE (q/ha)"),
            xOffset="Series:N",
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=["LightGBM (tuned)", "Persistence baseline"], range=["#2e7d32", "#bdbdbd"]),
            ),
        )
        .properties(height=280),
        width="stretch",
    )

# ---------------------------------------------------------------- tab 5
with tab_about:
    st.subheader("About this project")
    st.markdown(
        f"""
Forecast crop yield (quintal/ha) across six Vidarbha districts (Nagpur, Wardha, Amravati,
Yavatmal, Chandrapur, Bhandara) early enough to plan procurement, and explain the drivers
to business users.

**What it covers:** data cleaning (mixed price and yield units, missing rainfall), a leakage
audit, a time-aware split (train 2007-2019, validation 2020-2021, test 2022-2024), 53 features,
ridge / random forest / LightGBM, SHAP explainability, fairness and stability checks, and a
procurement plan.

**Data quality handled:** {M['unit_wrong_before_pct']:.1f}% of yields in the wrong unit,
{M['price_kg_share_pct']:.0f}% of prices quoted per kg instead of per quintal,
{M['rain_miss_monsoon_pct']:.1f}% of monsoon rainfall readings missing.

**Leakage audit:** post-harvest columns cut error from {M['leak_mae_clean']:.2f} to
{M['leak_mae_leaky']:.2f} q/ha, so they were removed. A causality test passed
{M['causality_test']} rows.

**Limitations**
- The data is simulated, so no claim about real yields, prices or farm behaviour follows.
- The test-gap criterion was missed on the main metric, and the test period is only three years.
- Pest outbreaks and local shocks cannot be predicted from these features.
- Rainfall imputation error is large (about {M['rain_impute_rmse_mm']:.0f} mm), so forecasts
  are less reliable where gauges fail.
- Small district-crop cells (for example cotton in Bhandara, 14-15 rows) are unreliable.

**Code, notebook, model card and report:** [{REPO_URL}]({REPO_URL})
"""
    )

st.divider()
st.caption("Synthetic data · demo reads saved results only · MIT licensed")
