"""Streamlit dashboard for the fictional Credit Risk Scoring Engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from data.generate_data import FEATURE_COLUMNS, generate_applications
from src.evaluation import (
    calibration_stress_check,
    calibration_table,
    cutoff_curve,
    decision_metrics,
    model_comparison,
    probability_metrics,
)
from src.model import combine_predictions, score_contributions, train_models
from src.visualization import (
    applicant_explorer_figure,
    calibration_figure,
    contribution_figure,
    cutoff_figure,
    utilization_distribution_figure,
)
from src.workflow import (
    DEFAULT_SETTINGS,
    MODEL_COLUMNS,
    filter_results,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)

WORKFLOW_STEPS = [
    "1 · Inputs",
    "2 · Preparation",
    "3 · Analysis",
    "4 · Evaluation",
    "5 · Compare",
]

st.set_page_config(
    page_title="Credit Risk Scoring Engine",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
:root {
    --navy: #080C16;
    --panel: rgba(16, 24, 39, 0.84);
    --cyan: #42DCE8;
    --orange: #FFAD66;
    --heading: #F4F8FB;
    --muted: #A9BACA;
    --border: rgba(66, 220, 232, 0.22);
}
.stApp { background: var(--navy); color: var(--heading); }
[data-testid="stMainBlockContainer"] {
    max-width: 1500px; padding-top: 3.75rem; padding-bottom: 4rem;
}
[data-testid="stSidebar"] { background: #0C1320; border-right: 1px solid var(--border); }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 1rem; }
html, body, [class*="css"] {
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 16px; line-height: 1.6;
}
h1, h2, h3 { color: var(--heading); letter-spacing: -0.025em; line-height: 1.15; }
h1 { font-size: clamp(2.25rem, 4vw, 4.4rem); max-width: 980px; margin-bottom: 0.7rem; }
h2 { font-size: clamp(1.55rem, 2.3vw, 2.15rem); margin-top: 1.4rem; }
h3 { font-size: 1.15rem; }
p, li { color: #C5D1DD; }
.simulation-label {
    display: inline-flex; align-items: center; width: fit-content; max-width: 100%;
    color: #42DCE8; background: rgba(66, 220, 232, 0.08);
    border: 1px solid rgba(66, 220, 232, 0.35); border-radius: 999px;
    padding: 7px 16px; font-size: 11px; line-height: 1.4;
    font-weight: 700; letter-spacing: 1.25px; text-transform: uppercase;
    white-space: normal; overflow-wrap: anywhere;
    margin: 0 0 20px 0;
}
.lede { font-size: 1.16rem; max-width: 760px; color: #C5D1DD; margin-top: 8px; }
.action-note { color: var(--cyan); font-weight: 650; margin: 0.5rem 0 1.4rem; }
.run-stamp {
    color: var(--muted); font-size: 0.84rem; font-variant-numeric: tabular-nums;
    border-top: 1px solid var(--border); padding-top: 0.9rem; margin-top: 1.5rem;
}
[data-testid="stMetric"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.1rem; min-height: 142px;
}
[data-testid="stMetricLabel"] { color: #B7C6D4; font-size: 0.88rem; }
[data-testid="stMetricValue"] {
    color: var(--heading); font-size: 2rem; font-variant-numeric: tabular-nums;
}
[data-testid="stMetricDelta"] { font-size: 0.78rem; }
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"], [data-testid="stExpander"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
}
[data-testid="stPlotlyChart"] { padding: 0.3rem; overflow: hidden; }
[data-testid="stExpander"] { padding: 0 0.7rem; }
[data-testid="stRadio"] > div { gap: 0.45rem; }
[data-testid="stRadio"] label {
    background: rgba(16, 24, 39, 0.72); border: 1px solid transparent;
    padding: 0.55rem 0.8rem; border-radius: 8px;
}
[data-testid="stRadio"] label:has(input:checked) {
    border-color: var(--cyan); background: rgba(66, 220, 232, 0.09);
}
.stButton button, .stDownloadButton button {
    min-height: 44px; border-radius: 8px; border: 1px solid var(--border);
    background: #132333; color: var(--heading); font-weight: 650;
    transition: background-color 160ms ease-out, border-color 160ms ease-out;
}
.stButton button:hover, .stDownloadButton button:hover {
    background: #193142; border-color: var(--cyan); color: var(--heading);
}
.stButton button[kind="primary"] { background: var(--cyan); color: #071217; }
.stButton button[kind="primary"] p,
.stButton button[kind="primary"] span { color: #071217; }
.stButton button[kind="primary"]:hover,
.stButton button[kind="primary"]:hover p,
.stButton button[kind="primary"]:hover span { background: #7BE8F0; color: #071217; }
button:focus-visible, a:focus-visible, input:focus-visible, [tabindex]:focus-visible {
    outline: 3px solid var(--cyan) !important; outline-offset: 3px !important;
}
[role="dialog"] { max-height: 86vh; overflow-y: auto; }
.small-muted { color: var(--muted); font-size: 0.87rem; }
.decision-callout {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.2rem; margin: 0.5rem 0 1rem;
}
.decision-callout strong { color: var(--heading); }
hr { border-color: var(--border) !important; }
@media (max-width: 700px) {
    [data-testid="stMainBlockContainer"] { padding: 4.5rem 0.85rem 3rem; }
    [data-testid="stHorizontalBlock"] { flex-direction: column; }
    [data-testid="stColumn"] {
        width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important;
    }
    [data-testid="stRadio"] > div { flex-direction: column; }
    h1 { font-size: 2.35rem; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important; transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Generating the fixed sample and fitting models…")
def load_run(seed: int, n_rows: int):
    """Cache all costly work by data inputs, never by cutoff or filter."""
    applications = generate_applications(seed=seed, n_rows=n_rows)
    artifacts = train_models(applications, seed=seed)
    scored = combine_predictions(applications, artifacts)
    return applications, artifacts, scored


def percentage(value: float) -> str:
    return "N/A" if not np.isfinite(value) else f"{value:.2%}"


def open_compare() -> None:
    st.session_state.workflow = "5 · Compare"


def open_analysis() -> None:
    st.session_state.workflow = "3 · Analysis"


def open_case() -> None:
    st.session_state.show_case = True


def close_case() -> None:
    st.session_state.show_case = False


def generate_sample() -> None:
    st.session_state.active_seed = int(st.session_state.seed_input)
    st.session_state.active_rows = int(st.session_state.rows_input)
    st.session_state.selected_id = None


def restore_default_scenario() -> None:
    defaults = reset_settings()
    st.session_state.active_seed = defaults["seed"]
    st.session_state.active_rows = defaults["n_rows"]
    st.session_state.seed_input = defaults["seed"]
    st.session_state.rows_input = defaults["n_rows"]
    st.session_state.model_choice = defaults["model"]
    st.session_state.cutoff_pct = int(defaults["cutoff"] * 100)
    st.session_state.workflow = "5 · Compare"
    st.session_state.result_filter = defaults["result_filter"]
    st.session_state.selected_id = None


def reset_all() -> None:
    restore_default_scenario()
    st.session_state.workflow = DEFAULT_SETTINGS["workflow"]
    st.session_state.show_case = False
    st.session_state.pop("applicant_map", None)


def select_applicant() -> None:
    st.session_state.selected_id = st.session_state.applicant_select


def capture_map_selection() -> None:
    event = st.session_state.get("applicant_map", {})
    points = event.get("selection", {}).get("points", []) if event else []
    if points:
        customdata = points[0].get("customdata")
        if customdata:
            st.session_state.selected_id = customdata[0]
            st.session_state.applicant_select = customdata[0]


for key, value in (
    ("active_seed", DEFAULT_SETTINGS["seed"]),
    ("active_rows", DEFAULT_SETTINGS["n_rows"]),
    ("workflow", DEFAULT_SETTINGS["workflow"]),
    ("show_case", False),
    ("selected_id", None),
):
    st.session_state.setdefault(key, value)

with st.sidebar:
    st.markdown("### Experiment controls")
    st.caption("Data changes apply only when you explicitly generate a sample.")
    st.number_input("Random seed", min_value=1, max_value=999_999, value=42, key="seed_input")
    st.selectbox(
        "Dataset scale",
        options=[6_000, 12_000, 18_000, 24_000],
        index=1,
        format_func=lambda value: f"{value:,} applications",
        key="rows_input",
    )
    st.button("Generate fixed sample", on_click=generate_sample, width="stretch")
    st.divider()
    st.selectbox("Decision model", options=list(MODEL_COLUMNS)[:2], key="model_choice")
    st.slider(
        "Maximum predicted risk",
        min_value=1,
        max_value=50,
        value=10,
        step=1,
        format="%d%%",
        key="cutoff_pct",
        help="Approve applications with predicted 12-month default risk at or below this value.",
    )
    st.button(
        "One-click default scenario",
        on_click=restore_default_scenario,
        width="stretch",
        help="Restore seed 42, 12,000 rows, the logistic scorecard, and a 10% cutoff.",
    )
    st.button("Reset everything", on_click=reset_all, width="stretch")
    st.divider()
    st.caption(
        "Fictional households only. No real customers, lending decisions, deployment, "
        "or business impact are represented."
    )

applications, artifacts, scored = load_run(
    int(st.session_state.active_seed), int(st.session_state.active_rows)
)
model_name = st.session_state.model_choice
probability_column = MODEL_COLUMNS[model_name]
cutoff = st.session_state.cutoff_pct / 100
train = applications.loc[applications["split"] == "train"]
test = scored.loc[scored["split"] == "test"].copy()
test["predicted_risk"] = test[probability_column]
test["approved"] = test["predicted_risk"] <= cutoff
truth = test["outcome_12m"]
current_decision = decision_metrics(truth, test["predicted_risk"], cutoff)
decision_at_20 = decision_metrics(truth, test["predicted_risk"], 0.20)
current_probability = probability_metrics(truth, test["predicted_risk"])
baseline_probability = probability_metrics(truth, test["baseline_probability"])

if st.session_state.selected_id not in set(test["application_id"]):
    st.session_state.selected_id = str(test["application_id"].iloc[0])
selected = test.loc[test["application_id"] == st.session_state.selected_id].iloc[0]


@st.dialog("Credit Risk Scoring Engine · Case study", width="large")
def show_case_study() -> None:
    """A native keyboard-accessible dialog with dynamic, current-run findings."""
    comparison = pd.DataFrame(
        [
            {"cutoff": "10%", **decision_metrics(truth, test["predicted_risk"], 0.10)},
            {"cutoff": "20%", **decision_at_20},
        ]
    )
    st.markdown("## Executive summary")
    st.write(
        f"This educational simulation asks how much predicted 12-month default risk a "
        f"fictional lender should accept. In the current {len(test):,}-application test "
        f"partition, the {model_name.lower()} approves {current_decision['accepted_count']:,} "
        f"applications at a {cutoff:.0%} cutoff, with an observed accepted bad rate of "
        f"{percentage(current_decision['accepted_bad_rate'])}."
    )
    st.markdown("## Problem")
    st.write(
        "A lower cutoff usually protects the accepted pool by rejecting more risky loans, "
        "but it also reduces approval volume and can reject applicants who would not default. "
        "The experiment makes that trade-off visible rather than declaring one cutoff optimal."
    )
    st.markdown("## Data")
    st.write(
        f"The fixed sample contains {len(applications):,} fictional applications, one per "
        f"household, generated with seed {st.session_state.active_seed}. It is split 60% for "
        f"training, 20% for validation, and 20% for final reporting. Predictors include annual "
        f"income, credit utilization, arrears, on-time payment rate, history length, and "
        f"debt-to-income ratio. The target is a simulated 12-month default outcome."
    )
    st.markdown("## Method")
    st.write(
        "The interpretable baseline model is a logistic regression over train-only quantile "
        "bins transformed to smoothed weight of evidence. Smoothing keeps zero-event bins "
        "finite. Validation and test records use frozen training edges. A histogram gradient "
        "boosting model uses the same raw predictors and partitions as a flexible comparison. "
        "A constant training-event-rate prediction provides the naive reference."
    )
    st.markdown("## Measured results")
    st.write(
        f"On the reserved test partition, the selected model has ROC AUC "
        f"{current_probability['roc_auc']:.3f} and Brier score {current_probability['brier']:.3f}. "
        f"The naive baseline Brier score is {baseline_probability['brier']:.3f}. These are "
        f"simulation results, not evidence of production performance."
    )
    display = comparison[["cutoff", "accepted_count", "accepted_bad_rate"]].copy()
    display["accepted_bad_rate"] = display["accepted_bad_rate"].map(percentage)
    display.columns = ["Maximum predicted risk", "Accepted applications", "Observed accepted bad rate"]
    st.dataframe(display, hide_index=True, width="stretch")
    st.markdown("## Limitations")
    st.write(
        "The generator defines relationships that real credit data may not follow. There are "
        "no macroeconomic time periods, protected-class fairness analyses, reject inference, "
        "fraud signals, or concept drift. The unobserved household shock guarantees imperfect "
        "prediction. Stress outcomes in Evaluation are a separate what-if scenario, not facts."
    )
    st.markdown("## Guided experiment")
    st.write(
        f"At 10%, {int(comparison.iloc[0]['accepted_count']):,} applications are accepted; "
        f"at 20%, {int(comparison.iloc[1]['accepted_count']):,} are accepted. Move the risk "
        f"cutoff and observe the fixed-score trade-off. Brier score and ROC AUC do not change "
        f"with the cutoff because they evaluate probabilities or rankings, not approvals."
    )
    st.button("Close case study", on_click=close_case, type="primary")
    components.html(
        """
<script>
(() => {
    const doc = window.parent.document;
    if (window.parent.__creditRiskDialogKeyboard) return;
    window.parent.__creditRiskDialogKeyboard = true;
    const explicitClose = () => {
        const dialog = doc.querySelector('[role="dialog"]');
        return Array.from(dialog?.querySelectorAll('button') || []).find(
            button => button.innerText.trim() === 'Close case study'
        );
    };
    const returnFocus = () => {
        setTimeout(() => {
            const trigger = Array.from(doc.querySelectorAll('button')).find(
                button => button.innerText.trim() === 'View Case Study'
            );
            if (trigger) trigger.focus();
        }, 150);
    };
    doc.addEventListener('keydown', event => {
        if (event.key !== 'Escape') return;
        const close = explicitClose();
        if (close) {
            event.preventDefault();
            event.stopPropagation();
            close.click();
            returnFocus();
        }
    }, true);
    doc.addEventListener('click', event => {
        const button = event.target.closest('button');
        if (!button || !button.closest('[role="dialog"]')) return;
        if (button.getAttribute('aria-label') === 'Close') {
            event.preventDefault();
            event.stopPropagation();
            const close = explicitClose();
            if (close) close.click();
            returnFocus();
        } else if (button.innerText.trim() === 'Close case study') {
            returnFocus();
        }
    }, true);
})();
</script>
""",
        height=0,
        width=0,
    )


if st.session_state.show_case:
    show_case_study()

st.markdown(
    '<div class="simulation-label">SYNTHETIC DEMONSTRATION · EDUCATIONAL SIMULATION</div>',
    unsafe_allow_html=True,
)
st.title("Credit Risk Scoring Engine")
header_left, header_right = st.columns([3.2, 1.1], vertical_alignment="center")
with header_left:
    st.markdown(
        '<p class="lede">Explore a lending decision: how much predicted default risk '
        "should a fictional lender accept, and what changes when that line moves?</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="action-note">First action → compare the 10% and 20% risk cutoffs.</p>',
        unsafe_allow_html=True,
    )
with header_right:
    st.button("View Case Study", on_click=open_case, width="stretch")
    st.button("Open guided experiment", on_click=open_compare, type="primary", width="stretch")

st.radio("Workflow", WORKFLOW_STEPS, horizontal=True, key="workflow", label_visibility="collapsed")
st.markdown(
    f'<div class="run-stamp">Fixed run · seed {st.session_state.active_seed} · '
    f"{len(applications):,} households · {model_name} · cutoff {cutoff:.0%}</div>",
    unsafe_allow_html=True,
)
workflow = st.session_state.workflow

if workflow == "1 · Inputs":
    st.subheader("Decision at a glance")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Approved applications · count",
        f"{current_decision['accepted_count']:,}",
        delta=f"{current_decision['accepted_count'] - decision_at_20['accepted_count']:+,} vs 20% cutoff",
        delta_color="off",
    )
    bad_delta = current_decision["accepted_bad_rate"] - decision_at_20["accepted_bad_rate"]
    kpi2.metric(
        "Accepted observed defaults · rate",
        percentage(current_decision["accepted_bad_rate"]),
        delta="N/A" if not np.isfinite(bad_delta) else f"{bad_delta * 100:+.2f} pp vs 20% cutoff",
        delta_color="inverse",
    )
    kpi3.metric(
        "Brier score · probability error",
        f"{current_probability['brier']:.3f}",
        delta=f"{current_probability['brier'] - baseline_probability['brier']:+.3f} vs naive baseline",
        delta_color="inverse",
        help="Mean squared probability error; lower is better. A perfect score is 0.",
    )
    kpi4.metric(
        "ROC AUC · ranking quality",
        f"{current_probability['roc_auc']:.3f}",
        delta=f"{current_probability['roc_auc'] - 0.5:+.3f} vs random ranking",
        delta_color="off",
    )

    st.subheader("Approval volume versus missed defaults")
    curve = cutoff_curve(truth, test["predicted_risk"], extra_cutoffs=[cutoff, 0.10, 0.20])
    st.plotly_chart(cutoff_figure(curve, cutoff))
    st.markdown(
        f"**What this means:** at {cutoff:.0%}, {current_decision['approval_rate']:.1%} of test "
        f"applications are approved and {current_decision['missed_default_rate']:.1%} of all "
        f"observed defaults fall in the rejected group. Those rejected defaults are 'missed' "
        f"opportunities to prevent a loss, but rejecting more applications also turns away "
        f"applicants who would repay. This simulation does not assign revenue or loss amounts."
    )
    with st.expander("Table alternative · cutoff curve"):
        table = curve[
            ["cutoff", "accepted_count", "approval_rate", "accepted_bad_rate", "missed_default_rate"]
        ].copy()
        for column in ("cutoff", "approval_rate", "accepted_bad_rate", "missed_default_rate"):
            table[column] = table[column].map(percentage)
        table.columns = [
            "Cutoff",
            "Accepted count",
            "Approval rate",
            "Accepted bad rate",
            "Missed-default share",
        ]
        st.dataframe(table, hide_index=True, width="stretch")

    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("The fixed experiment")
        st.write(
            "Only **Generate fixed sample** regenerates households. Moving the cutoff, changing "
            "the model view, filtering records, or selecting an applicant reuses the same fitted "
            "models and fixed predictions. Raising the cutoff can add approvals but never removes "
            "an approval on those fixed scores."
        )
    with right:
        st.subheader("Selected household")
        st.write(
            f"**{selected['application_id']}** · predicted risk {selected['predicted_risk']:.2%} · "
            f"{'accepted' if selected['approved'] else 'rejected'} at {cutoff:.0%}."
        )
        st.button("Inspect score contributions", on_click=open_analysis)

elif workflow == "2 · Preparation":
    st.subheader("Inputs → preparation")
    st.write(
        "Every row below is fictional and represents one household. Splits are stratified by "
        "the simulated outcome and disjoint by application and household. No temporal split is "
        "claimed because the generator contains no dates."
    )
    preview_columns = [
        "application_id",
        "income_band",
        "annual_income",
        "credit_utilization",
        "arrears_24m",
        "on_time_payment_rate",
        "history_length_months",
        "debt_to_income",
        "outcome_12m",
        "split",
    ]
    st.dataframe(
        applications[preview_columns].head(15),
        hide_index=True,
        width="stretch",
        column_config={
            "annual_income": st.column_config.NumberColumn("Annual income (USD)", format="$%d"),
            "credit_utilization": st.column_config.NumberColumn("Utilization", format="%.1f%%"),
            "on_time_payment_rate": st.column_config.NumberColumn("On-time rate", format="%.1f%%"),
            "outcome_12m": st.column_config.NumberColumn("12-month default (0/1)"),
        },
    )
    quality_left, quality_right = st.columns([1, 1.5])
    with quality_left:
        st.markdown("### Distribution and quality checks")
        split_quality = (
            applications.groupby("split", observed=True)
            .agg(
                applications=("application_id", "size"),
                households=("household_id", "nunique"),
                observed_default_rate=("outcome_12m", "mean"),
            )
            .reset_index()
        )
        split_quality["observed_default_rate"] = split_quality["observed_default_rate"].map(percentage)
        split_quality.columns = ["Partition", "Applications", "Unique households", "Observed default rate"]
        st.dataframe(split_quality, hide_index=True, width="stretch")
        st.write(
            f"Missing predictor values: **{int(applications[FEATURE_COLUMNS].isna().sum().sum())}** · "
            f"duplicate households: **{int(applications['household_id'].duplicated().sum())}** · "
            f"overall simulated default rate: **{applications['outcome_12m'].mean():.2%}**."
        )
        st.caption(
            "Generation includes nonlinear latent risk, random noise, clipping at documented "
            "bounds, and no missingness. Zero rows or one-class targets are rejected by validation."
        )
    with quality_right:
        st.plotly_chart(utilization_distribution_figure(applications))

    st.subheader("Train-only WOE transformation")
    st.write(
        "Quantile edges and event/non-event WOE estimates are learned from the training rows "
        "only. Validation and test values can fall below the first edge or above the last edge; "
        "they use the frozen outer bins rather than refitting."
    )
    selected_feature = st.selectbox("Inspect a transformed predictor", FEATURE_COLUMNS)
    bin_table = artifacts.binner.bin_table(selected_feature).copy()
    def edge_label(value: float) -> str:
        if np.isneginf(value):
            return "−∞"
        if np.isposinf(value):
            return "+∞"
        return f"{value:.6g}"

    bin_table["lower"] = bin_table["lower"].map(edge_label)
    bin_table["upper"] = bin_table["upper"].map(edge_label)
    bin_table["woe"] = bin_table["woe"].map(lambda value: f"{value:+.4f}")
    bin_table.columns = [
        "Feature",
        "Bin",
        "Lower edge",
        "Upper edge",
        "Train count",
        "Events",
        "Non-events",
        "Smoothed WOE",
    ]
    st.dataframe(bin_table, hide_index=True, width="stretch")
    st.info(
        "Modeling assumption: after WOE transformation, each predictor contributes additively "
        "to default log-odds. This is transparent and useful for explanations, but it can miss "
        "interactions that gradient boosting may capture."
    )

elif workflow == "3 · Analysis":
    st.subheader("Analysis → one household, several coordinated views")
    st.write(
        "Select a household from the list or click a point on the map. The detail panel, "
        "decision, and scorecard contribution chart update together. Circles and crosses "
        "distinguish accepted from rejected points without relying on color."
    )
    options = test["application_id"].tolist()
    selected_index = options.index(st.session_state.selected_id)
    st.selectbox(
        "Selected test applicant",
        options=options,
        index=selected_index,
        key="applicant_select",
        on_change=select_applicant,
    )
    # Re-read after a widget update so every dependent view shares the selection.
    selected = test.loc[test["application_id"] == st.session_state.selected_id].iloc[0]
    sample = test.sample(n=min(900, len(test)), random_state=7)
    if selected["application_id"] not in set(sample["application_id"]):
        sample = pd.concat([sample, selected.to_frame().T], ignore_index=True)
    st.plotly_chart(
        applicant_explorer_figure(sample, selected, probability_column, cutoff),
        on_select=capture_map_selection,
        key="applicant_map",
    )

    detail, explanation = st.columns([0.85, 1.35])
    with detail:
        st.markdown("### Applicant detail")
        decision_label = "ACCEPT" if selected["approved"] else "REJECT"
        outcome_label = "Default" if selected["outcome_12m"] else "No default"
        st.markdown(
            f"<div class='decision-callout'><strong>{selected['application_id']}</strong><br>"
            f"Predicted risk · <strong>{selected['predicted_risk']:.2%}</strong><br>"
            f"Decision at {cutoff:.0%} · <strong>{decision_label}</strong><br>"
            f"Observed 12-month outcome · <strong>{outcome_label}</strong></div>",
            unsafe_allow_html=True,
        )
        details = pd.DataFrame(
            {
                "Predictor": [
                    "Annual income",
                    "Credit utilization",
                    "Arrears in 24 months",
                    "On-time payment rate",
                    "History length",
                    "Debt-to-income",
                ],
                "Value": [
                    f"${selected['annual_income']:,.0f}",
                    f"{selected['credit_utilization']:.1%}",
                    f"{int(selected['arrears_24m'])}",
                    f"{selected['on_time_payment_rate']:.1%}",
                    f"{int(selected['history_length_months'])} months",
                    f"{selected['debt_to_income']:.1%}",
                ],
            }
        )
        st.dataframe(details, hide_index=True, width="stretch")
    with explanation:
        st.markdown("### Logistic scorecard explanation")
        contributions, intercept, reconstructed = score_contributions(selected, artifacts)
        st.plotly_chart(contribution_figure(contributions))
        st.write(
            f"The scorecard starts at intercept **{intercept:+.4f}**. Feature contributions sum "
            f"to **{contributions['contribution'].sum():+.4f}**, giving log-odds "
            f"**{intercept + contributions['contribution'].sum():+.4f}** and probability "
            f"**{reconstructed:.2%}**. Positive contributions raise default log-odds; negative "
            f"contributions lower them. This decomposition is for the logistic scorecard even "
            f"when the map is colored by gradient boosting."
        )
        with st.expander("Table alternative · exact WOE contributions"):
            display = contributions.copy()
            for column in ("woe", "coefficient", "contribution"):
                display[column] = display[column].map(lambda value: f"{value:+.5f}")
            display.columns = ["Feature", "Applicant value", "WOE", "Coefficient", "Log-odds contribution"]
            st.dataframe(display, hide_index=True, width="stretch")

elif workflow == "4 · Evaluation":
    st.subheader("Evaluation → discrimination and calibration")
    st.write(
        "Validation supports model comparison during development; the reserved test partition "
        "provides the reported simulation results. All models use identical records and the "
        "same 12-month outcome. The naive baseline always predicts the training default rate."
    )
    comparison = pd.concat(
        [
            model_comparison(artifacts.predictions, "validation"),
            model_comparison(artifacts.predictions, "test"),
        ],
        ignore_index=True,
    )
    display = comparison.copy()
    for column in ("observed_default_rate", "mean_predicted_risk"):
        display[column] = display[column].map(percentage)
    for column in ("brier", "roc_auc"):
        display[column] = display[column].map(lambda value: f"{value:.4f}")
    display.columns = [
        "Model",
        "Partition",
        "Count",
        "Observed default rate",
        "Mean predicted risk",
        "Brier score",
        "ROC AUC",
    ]
    st.dataframe(display, hide_index=True, width="stretch")
    st.caption("Brier score: lower is better. ROC AUC: 0.5 is random ranking and 1.0 is perfect ranking.")

    calibration = calibration_table(
        truth,
        {
            "Logistic scorecard": test["logistic_probability"],
            "Gradient boosting": test["boosting_probability"],
        },
    )
    st.plotly_chart(calibration_figure(calibration))
    with st.expander("Table alternative · calibration bins"):
        table = calibration.copy()
        table["mean_predicted"] = table["mean_predicted"].map(percentage)
        table["observed_rate"] = table["observed_rate"].map(percentage)
        table.columns = [
            "Model",
            "Bin (low to high risk)",
            "Count",
            "Mean predicted risk",
            "Observed default rate",
        ]
        st.dataframe(table, hide_index=True, width="stretch")

    st.subheader("A case where the method performs poorly")
    stress, stressed_outcomes = calibration_stress_check(
        truth, test["predicted_risk"], seed=st.session_state.active_seed
    )
    observed_row = stress.iloc[0]
    stressed_row = stress.iloc[1]
    stress_left, stress_right = st.columns([1.2, 1])
    with stress_left:
        st.write(
            "A scorecard can fail when the environment changes after training. In this separate "
            "fictional stress shift, scores stay frozen but additional defaults are simulated, "
            "with more added risk where the model expected safety. This represents a shift that "
            "the original predictors do not capture; it is not part of the reported test outcome."
        )
        st.write(
            f"The default rate rises from **{observed_row['observed_default_rate']:.2%}** to "
            f"**{stressed_row['observed_default_rate']:.2%}**, while Brier score worsens from "
            f"**{observed_row['brier']:.3f}** to **{stressed_row['brier']:.3f}**. ROC AUC changes "
            f"from **{observed_row['roc_auc']:.3f}** to **{stressed_row['roc_auc']:.3f}**. "
            "Approval rules based on the old probabilities would therefore be miscalibrated."
        )
    with stress_right:
        stress_display = stress[["scenario", "observed_default_rate", "brier", "roc_auc"]].copy()
        stress_display["observed_default_rate"] = stress_display["observed_default_rate"].map(percentage)
        stress_display["brier"] = stress_display["brier"].map(lambda value: f"{value:.4f}")
        stress_display["roc_auc"] = stress_display["roc_auc"].map(lambda value: f"{value:.4f}")
        stress_display.columns = ["Scenario", "Default rate", "Brier", "ROC AUC"]
        st.dataframe(stress_display, hide_index=True, width="stretch")
        st.caption(f"Stress scenario contains {int(stressed_outcomes.sum()):,} simulated defaults.")

elif workflow == "5 · Compare":
    st.subheader("Guided experiment → 10% versus 20%")
    st.write(
        "Both scenarios reuse the same households, fitted models, predictions, and reserved test "
        "partition. Only the maximum predicted risk changes. Brier score and ROC AUC remain "
        "constant because neither is an approval metric."
    )
    st.button(
        "Run the one-click default scenario",
        on_click=restore_default_scenario,
        type="primary",
        help="Seed 42 · 12,000 rows · logistic scorecard · 10% cutoff",
    )
    scenario_cutoffs = sorted({0.10, 0.20, cutoff})
    scenario_rows = []
    for scenario_cutoff in scenario_cutoffs:
        label = f"{scenario_cutoff:.0%}" + (" · current" if scenario_cutoff == cutoff else "")
        scenario_rows.append(
            {
                "scenario": label,
                **decision_metrics(truth, test["predicted_risk"], scenario_cutoff),
                "brier": current_probability["brier"],
                "roc_auc": current_probability["roc_auc"],
            }
        )
    scenarios = pd.DataFrame(scenario_rows)
    scenario_display = scenarios[
        [
            "scenario",
            "accepted_count",
            "approval_rate",
            "accepted_bad_rate",
            "missed_defaults",
            "brier",
            "roc_auc",
        ]
    ].copy()
    scenario_display["approval_rate"] = scenario_display["approval_rate"].map(percentage)
    scenario_display["accepted_bad_rate"] = scenario_display["accepted_bad_rate"].map(percentage)
    scenario_display["brier"] = scenario_display["brier"].map(lambda value: f"{value:.4f}")
    scenario_display["roc_auc"] = scenario_display["roc_auc"].map(lambda value: f"{value:.4f}")
    scenario_display.columns = [
        "Maximum predicted risk",
        "Accepted count",
        "Approval rate",
        "Observed accepted bad rate",
        "Defaults in rejected group",
        "Brier score",
        "ROC AUC",
    ]
    st.dataframe(scenario_display, hide_index=True, width="stretch")

    at_10 = decision_metrics(truth, test["predicted_risk"], 0.10)
    st.markdown(
        f"**Plain-language reading:** moving from 10% to 20% adds "
        f"**{decision_at_20['accepted_count'] - at_10['accepted_count']:,} accepted applications**. "
        f"The observed accepted bad rate changes from **{percentage(at_10['accepted_bad_rate'])}** "
        f"to **{percentage(decision_at_20['accepted_bad_rate'])}**. That is the approval/risk "
        f"trade-off in this synthetic run—not an estimate of profit or a recommendation."
    )
    current_settings = {
        "seed": int(st.session_state.active_seed),
        "n_rows": int(st.session_state.active_rows),
        "model": model_name,
        "cutoff": cutoff,
    }
    changes = settings_changes(current_settings)
    if changes:
        st.info(
            "Settings changed from the default scenario:\n" + "\n".join(f"- {change}" for change in changes)
        )
    else:
        st.success(
            "No settings changed: this is the default 10% scenario with seed 42 and 12,000 applications."
        )

    st.markdown("### Selected applicant across scenarios")
    applicant_scenarios = pd.DataFrame(
        [
            {
                "Maximum predicted risk": f"{scenario_cutoff:.0%}",
                "Decision": "Accept" if selected["predicted_risk"] <= scenario_cutoff else "Reject",
                "Predicted risk": f"{selected['predicted_risk']:.2%}",
            }
            for scenario_cutoff in scenario_cutoffs
        ]
    )
    st.write(f"**{selected['application_id']}** keeps the same score in every row.")
    st.dataframe(applicant_scenarios, hide_index=True, width="stretch")

    st.subheader("Export the current view")
    st.selectbox(
        "Filter test results",
        ["All test applications", "Accepted", "Rejected", "Observed defaults"],
        key="result_filter",
    )
    filtered = filter_results(test, st.session_state.result_filter)
    if filtered.empty:
        st.info("No records match this filter. Choose another filter to enable a populated CSV.")
    st.write(
        f"**{len(filtered):,} rows** ready to export. "
        "Scores and decisions reflect the current settings above."
    )
    export_settings = {
        **current_settings,
        "result_filter": st.session_state.result_filter,
        "selected_application_id": st.session_state.selected_id,
        "feature_columns": FEATURE_COLUMNS,
        "probability_column": probability_column,
    }
    csv_col, json_col = st.columns(2)
    csv_col.download_button(
        "Download filtered results · CSV",
        data=results_to_csv(filtered),
        file_name="credit_risk_filtered_results.csv",
        mime="text/csv",
        width="stretch",
    )
    json_col.download_button(
        "Download reproducible settings · JSON",
        data=settings_to_json(export_settings),
        file_name="credit_risk_reproducible_settings.json",
        mime="application/json",
        width="stretch",
    )
    with st.expander("Preview exported rows"):
        st.dataframe(filtered.head(25), hide_index=True, width="stretch")

st.markdown("---")
st.caption(
    "Sital Nayee · Constellations of Intelligence · Credit Risk Scoring Engine. "
    "Fictional data and educational simulation only; not financial advice or a deployed lending system."
)
