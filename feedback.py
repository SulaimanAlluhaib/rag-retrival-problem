"""Feedback loop for the relevance threshold: "Is this related?" -> recalibration.

The UI shows the sources the assistant used, each with a small pop-up:
"Is this related to your question?  [Yes] [No]". Every answer becomes one
event (make_event + record_feedback). A scheduled job (recalibrate) folds the
events into the calibration data and moves the threshold, with guardrails.
See README.md for the integration contract.

    python feedback.py --demo     simulated users, in a temporary folder
    python feedback.py            recalibrate from feedback.jsonl (if enough events)
"""

import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone

import calibration
import starter
from data import DOCS_BY_ID, EVAL_QUERIES
from negative_eval import NO_ANSWER_QUERIES

HERE = os.path.dirname(os.path.abspath(__file__))
FEEDBACK_FILE = os.path.join(HERE, "feedback.jsonl")

MIN_EVENTS = 30          # fewer distinct (query, doc) votes than this: do not move the threshold
MAX_STEP = 0.05          # the threshold moves at most this much per recalibration
MAX_RECALL_DROP = 0.06   # reject a change that costs more than ~1 of the 18 gold queries
PROBE_RATE = 0.1         # suggested share of answers where the UI also asks about result["probe"]


# --------------------------------------------------------------------------
# Events (what the dev team sends)
# --------------------------------------------------------------------------

def make_event(query, retrieval, doc_id, related, shown_as="result"):
    """One "Is this related?" answer.

    query      the user's question, exactly as it was searched
    retrieval  the dict starter.retrieve() returned for that question
    doc_id     the document the pop-up asked about
    related    True ("Yes") or False ("No")
    shown_as   "result" (a doc that passed the gate) or "probe" (the best doc that
               did not pass, shown to learn whether the threshold is too high)
    """
    if doc_id not in DOCS_BY_ID:
        raise ValueError("unknown doc id %r" % doc_id)
    if not isinstance(related, bool):
        raise ValueError("related must be True or False")
    if shown_as not in ("result", "probe"):
        raise ValueError("shown_as must be 'result' or 'probe'")
    rank = retrieval["docs"].index(doc_id) + 1 if doc_id in retrieval["docs"] else None
    return {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "query": query,
            "doc_id": doc_id,
            "related": related,
            "shown_as": shown_as,
            "rank": rank,
            "score": round(retrieval["scores"].get(doc_id, 0.0), 4),
            "cutoff": round(retrieval["cutoff"], 4),
            "policy_version": retrieval["policy_version"]}


def record_feedback(event, path=FEEDBACK_FILE):
    """Append one event as a JSON line (append-only, so nothing is ever lost)."""
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")


def load_feedback(path=FEEDBACK_FILE):
    if not os.path.exists(path):
        return []
    events = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                events.append(json.loads(line))
    return events


def majority_votes(events):
    """One vote per (query, doc): the majority answer. Ties carry no signal and are dropped.
    This stops one user clicking "No" fifty times from moving the threshold alone."""
    counts = {}
    for event in events:
        key = (event["query"], event["doc_id"])
        yes, no = counts.get(key, (0, 0))
        counts[key] = (yes + 1, no) if event["related"] else (yes, no + 1)
    votes = []
    for (query, doc_id), (yes, no) in sorted(counts.items()):
        if yes != no:
            votes.append({"query": query, "doc_id": doc_id, "related": yes > no})
    return votes


# --------------------------------------------------------------------------
# Recalibration (what the scheduled job runs)
# --------------------------------------------------------------------------

def recalibrate(feedback_path=FEEDBACK_FILE, threshold_path=starter.THRESHOLD_FILE,
                min_events=MIN_EVENTS, max_step=MAX_STEP, max_recall_drop=MAX_RECALL_DROP,
                write=True):
    """Recompute the threshold from the labelled sets + feedback, with guardrails:

    1. at least `min_events` distinct votes, otherwise no change;
    2. the same rule as the first calibration (calibration.calibrate);
    3. move at most `max_step` from the current threshold per run;
    4. regression gate: strict recall@5 on the gold EVAL_QUERIES may not drop by
       more than `max_recall_drop`, otherwise the change is rejected;
    5. the old policy is kept in "history", so a rollback is a one-line edit.
    """
    current = starter.load_policy(threshold_path)
    votes = majority_votes(load_feedback(feedback_path))
    decision = {"current": current["threshold"], "votes": len(votes), "changed": False}
    if len(votes) < min_events:
        decision["reason"] = "only %d votes, need %d" % (len(votes), min_events)
        return decision

    points = calibration.base_points() + calibration.feedback_points(votes)
    proposed = calibration.calibrate(points)["threshold"]
    low, high = current["threshold"] - max_step, current["threshold"] + max_step
    new = round(min(max(proposed, low), high), 4)
    decision.update({"proposed": proposed, "new": new, "clamped": new != proposed})

    before = calibration.policy_report(current)
    candidate = {"version": "candidate", "threshold": new, "relative": current.get("relative")}
    after = calibration.policy_report(candidate)
    decision["recall_before"] = before["strict_recall@5"]
    decision["recall_after"] = after["strict_recall@5"]
    decision["abstain_before"] = before["no_answer_abstain_rate"]
    decision["abstain_after"] = after["no_answer_abstain_rate"]
    if after["strict_recall@5"] < before["strict_recall@5"] - max_recall_drop:
        decision["reason"] = "rejected: recall@5 on the gold set would drop %.3f -> %.3f" % (
            before["strict_recall@5"], after["strict_recall@5"])
        return decision
    if new == current["threshold"]:
        decision["reason"] = "no change needed"
        return decision

    stored = {}
    if os.path.exists(threshold_path):
        with open(threshold_path, encoding="utf-8") as handle:
            stored = json.load(handle)
    history = stored.pop("history", [])
    history.append({key: stored.get(key) for key in ("version", "threshold", "created")})
    number = len(history)
    stored.update({"version": "feedback-%d" % number,
                   "threshold": new,
                   "relative": current.get("relative"),
                   "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "source": "calibration.py rule on EVAL_QUERIES + NO_ANSWER_QUERIES + feedback",
                   "feedback_events": len(votes),
                   "metrics": {"strict_recall@5": round(after["strict_recall@5"], 4),
                               "no_answer_abstain_rate": round(after["no_answer_abstain_rate"], 4)},
                   "history": history})
    if write:
        with open(threshold_path, "w", encoding="utf-8") as handle:
            json.dump(stored, handle, indent=2)
            handle.write("\n")
    decision.update({"changed": True, "version": stored["version"],
                     "reason": "threshold %.4f -> %.4f" % (current["threshold"], new)})
    return decision


# --------------------------------------------------------------------------
# Demo: simulated users clicking the pop-up
# --------------------------------------------------------------------------

def _simulate(feedback_path, policy, user):
    """Simulated users answer the pop-up for every shown doc, and for the probe.

    user="honest": a doc is related if it is a gold doc of an answerable query;
                   everything shown for a lost-user query is not related.
    user="grumpy": says "No" to everything (a broken button, or a bad week).
    """
    count = 0
    asked = []
    for query in EVAL_QUERIES:
        asked.append((query["query"], query["gold"]))
    for queries in NO_ANSWER_QUERIES.values():
        for text in queries:
            asked.append((text, []))
    for text, gold in asked:
        retrieval = starter.retrieve(text, 5, policy)
        shown = [(doc_id, "result") for doc_id in retrieval["docs"]]
        if retrieval["probe"]:
            shown.append((retrieval["probe"], "probe"))
        for doc_id, shown_as in shown:
            related = (doc_id in gold) if user == "honest" else False
            record_feedback(make_event(text, retrieval, doc_id, related, shown_as), feedback_path)
            count += 1
    return count


def _run_rounds(title, start_threshold, user, rounds, workdir):
    feedback_path = os.path.join(workdir, "feedback-%s.jsonl" % user)
    threshold_path = os.path.join(workdir, "threshold-%s.json" % user)
    with open(starter.THRESHOLD_FILE, encoding="utf-8") as handle:
        stored = json.load(handle)
    stored["threshold"] = start_threshold
    with open(threshold_path, "w", encoding="utf-8") as handle:
        json.dump(stored, handle)
    print(title)
    for round_number in range(1, rounds + 1):
        policy = starter.load_policy(threshold_path)
        open(feedback_path, "w").close()  # each round: a fresh batch of feedback
        events = _simulate(feedback_path, policy, user)
        decision = recalibrate(feedback_path, threshold_path)
        print("  round %d: threshold %.4f, %d events -> proposed %.4f%s | recall@5 %.3f -> %.3f | "
              "abstain %.0f%% -> %.0f%% | %s" % (
                  round_number, policy["threshold"], events, decision["proposed"],
                  " (capped at %.4f)" % decision["new"] if decision["clamped"] else "",
                  decision["recall_before"], decision["recall_after"],
                  100 * decision["abstain_before"], 100 * decision["abstain_after"],
                  decision["reason"]))


def demo():
    workdir = tempfile.mkdtemp(prefix="rag-feedback-demo-")
    try:
        policy = starter.load_policy()
        print("calibrated threshold: %.4f (%s)" % (policy["threshold"], policy["version"]))
        print()
        one = os.path.join(workdir, "one.jsonl")
        record_feedback(make_event("is there a dress code", starter.retrieve("is there a dress code"),
                                   "it-mfa", False), one)
        print("A. a single vote: " + recalibrate(one, starter.THRESHOLD_FILE, write=False)["reason"])
        print()
        _run_rounds("B. threshold mis-set too high (0.40), honest users: pulled back, max %.2f per run"
                    % MAX_STEP, 0.40, "honest", 5, workdir)
        print()
        _run_rounds("C. users say No to everything: the gold labels keep the threshold in place "
                    "(MISS_WEIGHT=2 protects them); the regression gate is the second line, "
                    "see test_threshold.py", policy["threshold"], "grumpy", 2, workdir)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    if "--demo" in sys.argv:
        demo()
    else:
        print(recalibrate())
