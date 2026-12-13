"""Command-line runner for the Talent Market Scout agent.

Examples
  python run_cli.py "Data Analyst, Bangalore"                       # interactive pauses
  python run_cli.py "Engineer, Texas" --answers "Software engineer" "Austin" --approve --save samples/02
  python run_cli.py "Data Analyst, Bangalore" --simulated           # offline, simulated data
"""
import argparse
import json
import uuid
from pathlib import Path

from langgraph.types import Command

from scout.graph import build_graph, open_persistence
from scout.report import to_markdown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("request")
    ap.add_argument("--answers", nargs="*", help="answers to clarifying questions (non-interactive)")
    ap.add_argument("--approve", action="store_true", help="auto-approve the search plan")
    ap.add_argument("--simulated", action="store_true", help="use simulated data (offline)")
    ap.add_argument("--save", help="folder to write brief.json, brief.md and transcript.json")
    args = ap.parse_args()

    graph = build_graph(*open_persistence())
    thread = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": "cli"}}
    transcript = {"request": args.request, "thread_id": thread["configurable"]["thread_id"], "pauses": []}

    payload = {"request": args.request, "data_mode": "simulated" if args.simulated else "live"}
    answers = list(args.answers or [])
    while True:
        result = graph.invoke(payload, thread)
        if "__interrupt__" not in result:
            break
        pause = result["__interrupt__"][0].value
        if pause["type"] == "clarify":
            print("\nThe agent needs clarification:")
            reply = []
            for q in pause["questions"]:
                a = answers.pop(0) if answers else input(f"  {q}\n  > ")
                print(f"  Q: {q}\n  A: {a}")
                reply.append(a)
        else:
            print("\nProposed search plan:\n" + json.dumps(pause["plan"], indent=2))
            ok = args.approve or input("Approve plan? [Y/n] ").strip().lower() in ("", "y", "yes")
            reply = {"action": "approve"} if ok else {"action": "approve", "plan": {
                "titles": [t.strip() for t in input("Titles (comma separated): ").split(",") if t.strip()]}}
        transcript["pauses"].append({"pause": pause, "resume_value": reply})
        payload = Command(resume=reply)  # resume the SAME thread from the paused node

    brief = result["brief"]
    md = to_markdown(brief)
    print("\n" + md)
    if args.save:
        out = Path(args.save)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(json.dumps(brief, indent=2, ensure_ascii=False))
        (out / "brief.md").write_text(md)
        (out / "transcript.json").write_text(json.dumps(transcript, indent=2, ensure_ascii=False))
        print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
