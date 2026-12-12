"""Minimal, professional Streamlit interface for TalentScout AI."""

from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd
import streamlit as st

from scout.reporting import render_brief_json, render_brief_markdown
from scout.schemas import MarketBrief, UserPreferences
from scout.service import RunStateView, ScoutService

API_BASE_URL = os.getenv("SCOUT_API_URL", "").strip().rstrip("/")

STAGE_LABELS = [
    ("understanding_request", "Understanding request"),
    ("awaiting_clarification", "Awaiting clarification"),
    ("planning_search", "Planning search"),
    ("awaiting_plan_approval", "Awaiting plan approval"),
    ("fetching_postings", "Fetching real postings"),
    ("assessing_posting_count", "Evaluating posting coverage"),
    ("analyzing_batches", "Analyzing batches"),
    ("generating_brief", "Generating brief"),
    ("completed", "Completed"),
]


@st.cache_resource
def get_local_service() -> ScoutService:
    """In-process ScoutService used when SCOUT_API_URL is not configured."""
    return ScoutService()


def _start_run(payload: dict[str, Any]) -> RunStateView:
    if API_BASE_URL:
        resp = httpx.post(f"{API_BASE_URL}/runs", json=payload, timeout=120.0)
        resp.raise_for_status()
        return RunStateView.model_validate(resp.json())
    svc = get_local_service()
    return svc.start_run(
        raw_request=payload["request"],
        user_id=payload.get("user_id", "default"),
        location_hint=payload.get("location"),
        seniority_hint=payload.get("seniority"),
        currency_hint=payload.get("currency"),
        enable_plan_approval=payload.get("enable_plan_approval"),
    )


def _resume_run(thread_id: str, resume_payload: Any) -> RunStateView:
    if API_BASE_URL:
        resp = httpx.post(
            f"{API_BASE_URL}/runs/{thread_id}/resume",
            json={"resume": resume_payload},
            timeout=120.0,
        )
        resp.raise_for_status()
        return RunStateView.model_validate(resp.json())
    return get_local_service().resume_run(thread_id, resume_payload)


def _get_preferences(user_id: str) -> UserPreferences:
    if API_BASE_URL:
        resp = httpx.get(f"{API_BASE_URL}/preferences/{user_id}", timeout=10.0)
        resp.raise_for_status()
        return UserPreferences.model_validate(resp.json())
    return get_local_service().get_preferences(user_id)


def _save_preferences(prefs: UserPreferences) -> UserPreferences:
    if API_BASE_URL:
        resp = httpx.put(
            f"{API_BASE_URL}/preferences/{prefs.user_id}",
            json=prefs.model_dump(exclude={"user_id"}),
            timeout=10.0,
        )
        resp.raise_for_status()
        return UserPreferences.model_validate(resp.json())
    return get_local_service().save_preferences(prefs)


def _reset_preferences(user_id: str) -> UserPreferences:
    if API_BASE_URL:
        resp = httpx.delete(f"{API_BASE_URL}/preferences/{user_id}", timeout=10.0)
        resp.raise_for_status()
        return UserPreferences.model_validate(resp.json())
    return get_local_service().reset_preferences(user_id)


def _render_stage_status(view: RunStateView) -> None:
    st.subheader("Agent Stage")
    cols = st.columns(2)
    cols[0].metric("Status", view.status.replace("_", " ").title())
    cols[1].metric("Current Stage", view.current_stage.replace("_", " ").title())

    stage_lines = []
    for key, label in STAGE_LABELS:
        marker = "->" if key == view.current_stage else "  "
        stage_lines.append(f"{marker} {label}")
    st.caption(
        " | ".join(s.strip() for s in stage_lines if s.startswith("->")) or view.current_stage
    )


def _render_brief(brief: MarketBrief) -> None:
    st.divider()
    st.header(f"Talent Market Brief: {brief.role} — {brief.location}")
    st.write(brief.executive_summary)

    outlook = brief.hiring_outlook
    st.info(
        f"**Hiring Outlook:** {outlook.label} (Confidence: {outlook.confidence}) — "
        f"{outlook.reason}\n\n*{outlook.uncertainty_disclosure}*"
    )

    d = brief.statistics.demand
    c = brief.statistics.compensation
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Unique Relevant Postings", d.unique_relevant_count)
    m2.metric("Unique Employers", d.unique_employers_count)
    if c.median is not None:
        m3.metric("Annual Salary Median", f"{c.target_currency} {c.median:,.0f}")
    else:
        m3.metric("Annual Salary Median", "Unavailable")
    m4.metric("Salary Disclosure Rate", f"{c.disclosure_rate_pct}%")

    if c.p25 is not None and c.p75 is not None:
        st.caption(
            f"Interquartile Range (P25–P75): {c.target_currency} {c.p25:,.0f} – "
            f"{c.target_currency} {c.p75:,.0f} across {c.usable_disclosed_count} usable records."
        )
    else:
        st.caption(
            f"Compensation IQR unavailable ({c.usable_disclosed_count} usable employer-disclosed records)."
        )

    if brief.statistics.top_skills:
        st.subheader("Top Requested Skills")
        skills_df = pd.DataFrame(
            [
                {
                    "Skill": s.skill,
                    "Postings": s.posting_count,
                    "% of Analyzed": s.percentage,
                    "Required": s.required_count,
                    "Preferred": s.preferred_count,
                }
                for s in brief.statistics.top_skills
            ]
        )
        st.dataframe(skills_df, use_container_width=True, hide_index=True)
        st.bar_chart(skills_df.set_index("Skill")["Postings"])

    st.subheader("Evidence-Backed Insights")
    for ins in brief.insights:
        with st.container(border=True):
            st.markdown(
                f"**{ins.dimension.title()}** | Confidence: **{ins.confidence}** | "
                f"Supporting: **{ins.supporting_postings}/{ins.denominator}** postings"
            )
            st.write(ins.finding)
            if ins.caveat:
                st.caption(f"Caveat: {ins.caveat}")
            if ins.evidence:
                with st.expander("Source Evidence"):
                    for ref in ins.evidence:
                        label = f"{ref.posting_id} — {ref.title or ''} ({ref.employer or ''})"
                        if ref.source_url:
                            st.markdown(f"- [{label}]({ref.source_url})")
                        else:
                            st.markdown(f"- {label}")

    rec = brief.recommendations
    st.subheader("Recruiting Recommendations")
    st.markdown(f"- **Suggested Job Title:** {rec.suggested_job_title}")
    if rec.suggested_salary_min is not None and rec.suggested_salary_max is not None:
        st.markdown(
            f"- **Suggested Salary Range:** {rec.salary_currency or c.target_currency} "
            f"{rec.suggested_salary_min:,.0f} – {rec.suggested_salary_max:,.0f} ({rec.salary_period or 'annual'})"
        )
    else:
        st.markdown("- **Suggested Salary Range:** Unavailable from current evidence")
    if rec.salary_rationale:
        st.markdown(f"- **Salary Rationale:** {rec.salary_rationale}")
    if rec.top_skills_to_lead:
        st.markdown(f"- **Skills to Lead With:** {', '.join(rec.top_skills_to_lead)}")
    for item in rec.recruiting_recommendations:
        st.markdown(f"- {item}")

    with st.expander("Run Notes & Methodology"):
        rn = brief.run_notes
        st.json(rn.model_dump(mode="json"))

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "Download Brief (JSON)",
        data=render_brief_json(brief),
        file_name="talentscout_brief.json",
        mime="application/json",
    )
    dl2.download_button(
        "Download Brief (Markdown)",
        data=render_brief_markdown(brief),
        file_name="talentscout_brief.md",
        mime="text/markdown",
    )


def main() -> None:
    st.set_page_config(page_title="TalentScout AI", layout="wide")
    st.title("TalentScout AI — Talent Market Scout")
    st.caption(
        "Evidence-backed recruiting intelligence from real job postings. "
        "In-memory checkpoints and preferences reset on process restart."
    )

    with st.sidebar:
        st.header("Preferences (In-Memory Store)")
        user_id = st.text_input("User Profile ID", value="default")
        prefs = _get_preferences(user_id)
        pref_loc = st.text_input("Preferred Location", value=prefs.preferred_location or "")
        pref_curr = st.text_input("Default Currency", value=prefs.default_currency or "")
        pref_approval = st.checkbox(
            "Enable Search Plan Approval",
            value=bool(prefs.enable_plan_approval)
            if prefs.enable_plan_approval is not None
            else False,
        )
        pcol1, pcol2 = st.columns(2)
        if pcol1.button("Save Preferences"):
            _save_preferences(
                UserPreferences(
                    user_id=user_id,
                    preferred_location=pref_loc.strip() or None,
                    default_currency=pref_curr.strip().upper() or None,
                    enable_plan_approval=pref_approval,
                )
            )
            st.success("Preferences saved for this session.")
        if pcol2.button("Reset Preferences"):
            _reset_preferences(user_id)
            st.info("Preferences cleared.")

    if "run_view" not in st.session_state:
        st.session_state.run_view = None
    if "request_text" not in st.session_state:
        st.session_state.request_text = "Data Analyst, Bangalore"

    st.subheader("Hiring Request")
    ex_cols = st.columns(4)
    examples = [
        "Data Analyst, Bangalore",
        "Senior Backend Engineer, London",
        "Engineer, Texas",
        "AI Engineer, remote, India",
    ]
    for col, example in zip(ex_cols, examples, strict=True):
        if col.button(example, use_container_width=True):
            st.session_state.request_text = example

    with st.form("request_form"):
        req_input = st.text_area(
            "Natural-language hiring request",
            value=st.session_state.request_text,
            height=80,
        )
        c1, c2, c3, c4 = st.columns(4)
        opt_loc = c1.text_input("Location override (optional)")
        opt_sen = c2.text_input("Seniority (optional)")
        opt_curr = c3.text_input("Currency (optional)")
        opt_approve = c4.checkbox("Require plan approval", value=pref_approval)
        submitted = st.form_submit_button("Analyze Market", type="primary")

    if submitted and req_input.strip():
        st.session_state.request_text = req_input.strip()
        with st.spinner("Running TalentScout workflow..."):
            st.session_state.run_view = _start_run(
                {
                    "request": req_input.strip(),
                    "user_id": user_id,
                    "location": opt_loc.strip() or None,
                    "seniority": opt_sen.strip() or None,
                    "currency": opt_curr.strip().upper() or None,
                    "enable_plan_approval": opt_approve,
                }
            )

    view: RunStateView | None = st.session_state.run_view
    if view is None:
        return

    _render_stage_status(view)

    if view.warnings:
        for w in view.warnings:
            st.warning(w)
    if view.errors:
        for err in view.errors:
            st.error(err)
    if view.needs_input_reason:
        st.error(view.needs_input_reason)

    if view.status == "awaiting_clarification" and view.pending_interrupt:
        st.subheader("Clarification Needed")
        reasons = view.pending_interrupt.get("reasons") or []
        if reasons:
            st.caption("Why clarification is requested: " + "; ".join(reasons))
        questions = view.pending_interrupt.get("questions") or []
        with st.form("clarification_form"):
            answers: list[str] = []
            for idx, q in enumerate(questions):
                answers.append(st.text_input(q, key=f"clarify_{view.thread_id}_{idx}"))
            if st.form_submit_button("Submit Clarifications", type="primary"):
                with st.spinner("Resuming workflow..."):
                    st.session_state.run_view = _resume_run(view.thread_id, {"answers": answers})
                st.rerun()

    if view.search_plan:
        with st.expander("Search Plan", expanded=(view.status == "awaiting_plan_approval")):
            st.json(view.search_plan.model_dump(mode="json"))

    if view.status == "awaiting_plan_approval" and view.pending_interrupt:
        st.subheader("Approve or Edit Search Plan")
        plan = view.search_plan
        with st.form("plan_approval_form"):
            edit_title = st.text_input("Primary Title", value=plan.primary_title if plan else "")
            edit_variants = st.text_input(
                "Title Variants (comma-separated)",
                value=", ".join(plan.title_variants) if plan else "",
            )
            edit_loc = st.text_input("Location", value=plan.location if plan else "")
            c_days, c_target = st.columns(2)
            edit_days = c_days.number_input(
                "Max Days Old", min_value=1, max_value=365, value=plan.max_days_old if plan else 30
            )
            edit_target = c_target.number_input(
                "Target Postings",
                min_value=1,
                max_value=500,
                value=plan.target_postings if plan else 100,
            )
            b1, b2, b3 = st.columns(3)
            approve_btn = b1.form_submit_button("Approve Plan", type="primary")
            edit_btn = b2.form_submit_button("Apply Edits & Run")
            cancel_btn = b3.form_submit_button("Cancel Run")

        if approve_btn:
            st.session_state.run_view = _resume_run(view.thread_id, {"action": "approve"})
            st.rerun()
        elif edit_btn:
            st.session_state.run_view = _resume_run(
                view.thread_id,
                {
                    "action": "edit",
                    "primary_title": edit_title.strip(),
                    "title_variants": [v.strip() for v in edit_variants.split(",") if v.strip()],
                    "location": edit_loc.strip(),
                    "max_days_old": int(edit_days),
                    "target_postings": int(edit_target),
                },
            )
            st.rerun()
        elif cancel_btn:
            st.session_state.run_view = _resume_run(view.thread_id, {"action": "cancel"})
            st.rerun()

    if view.final_brief is not None:
        _render_brief(view.final_brief)


if __name__ == "__main__":
    main()
