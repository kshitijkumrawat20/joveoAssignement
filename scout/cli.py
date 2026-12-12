"""Command-line interface for running TalentScout AI interactively."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scout.reporting import render_brief_json, render_brief_markdown
from scout.service import ScoutService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TalentScout AI — Talent Market Scout CLI")
    parser.add_argument("request", nargs="?", help="Natural-language hiring request")
    parser.add_argument("--location", help="Optional preferred location hint")
    parser.add_argument("--seniority", help="Optional seniority hint")
    parser.add_argument("--currency", help="Optional preferred currency (e.g., USD, INR, GBP)")
    parser.add_argument(
        "--plan-approval",
        action="store_true",
        help="Pause for search plan approval before fetching postings",
    )
    parser.add_argument("--json-out", type=Path, help="Optional path to write brief JSON")
    parser.add_argument("--md-out", type=Path, help="Optional path to write brief Markdown")
    parser.add_argument(
        "--mermaid", action="store_true", help="Print compiled Mermaid graph and exit"
    )
    args = parser.parse_args(argv)

    svc = ScoutService()
    if args.mermaid:
        print(svc.get_mermaid())
        return 0

    if not args.request:
        parser.error("A hiring request is required unless --mermaid is specified.")

    view = svc.start_run(
        raw_request=args.request,
        location_hint=args.location,
        seniority_hint=args.seniority,
        currency_hint=args.currency,
        enable_plan_approval=True if args.plan_approval else None,
    )

    while view.status in ("awaiting_clarification", "awaiting_plan_approval"):
        payload = view.pending_interrupt or {}
        if view.status == "awaiting_clarification":
            print("\nClarification needed:")
            questions = payload.get("questions") or []
            answers = []
            for idx, q in enumerate(questions, start=1):
                ans = input(f"  {idx}. {q}\n     > ").strip()
                answers.append(ans)
            view = svc.resume_run(view.thread_id, {"answers": answers})
        else:
            print("\nProposed Search Plan:")
            print(json.dumps(payload.get("search_plan"), indent=2))
            choice = input("Approve search plan? [approve/cancel]: ").strip().lower()
            action = "cancel" if choice.startswith("c") else "approve"
            view = svc.resume_run(view.thread_id, {"action": action})

    print(f"\nRun Status: {view.status} (thread_id={view.thread_id})")
    if view.needs_input_reason:
        print(f"Needs Input: {view.needs_input_reason}")
        return 1
    if view.errors:
        print("Errors:", "; ".join(view.errors))
    if view.final_brief is None:
        return 1

    md_text = render_brief_markdown(view.final_brief)
    json_text = render_brief_json(view.final_brief)

    if args.json_out:
        args.json_out.write_text(json_text, encoding="utf-8")
    if args.md_out:
        args.md_out.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
