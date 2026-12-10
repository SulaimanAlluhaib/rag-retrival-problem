"""Calibrate the relevance threshold of the hybrid search.

    python calibration.py            report only
    python calibration.py --write    report, then write threshold.json

Labelled data (all of it is "judgement" data, nothing is guessed):
  - EVAL_QUERIES (data.py): the HR/IT teams' gold labels. Every gold doc that
    the fusion finds is a POSITIVE point: we want it to pass the gate.
  - NO_ANSWER_QUERIES (negative_eval.py): our "lost user" set. Nothing in the
    knowledge base answers them, so every doc the fusion finds is a NEGATIVE.
  - feedback events (feedback.py): "is this related?" answers from users.
  Non-gold docs found for answerable queries are NOT used: "not gold" means
  "not needed for the answer", which is not the same as "unrelated".

Rule (the same for the first calibration and every recalibration):
  pick the threshold with the best weighted balanced accuracy,
      (MISS_WEIGHT x TPR + TNR) / (MISS_WEIGHT + 1),
  over the labelled points; on a tie, pick the LOWER threshold.
  - Balanced: each class counts the same whatever its size (19 vs 83 points).
  - MISS_WEIGHT = 2: dropping a relevant doc costs twice a kept irrelevant
    one, because complaint #1 is "it often says I don't know". Weights 1, 2
    and 3 give the same threshold today; 2 was the most stable in the
    leave-one-query-out check (fold thresholds 0.221-0.250 instead of 0.267).
  - Ties go to the lower threshold: again, lean towards answering.
  Candidate thresholds are the midpoints between neighbouring observed scores,
  so the chosen cut never sits exactly on a labelled example.
"""

import json
import sys
from datetime import datetime, timezone

import starter
from data import EVAL_QUERIES
from negative_eval import NO_ANSWER_QUERIES

TOP_K = 5
MISS_WEIGHT = 2


# --------------------------------------------------------------------------
# Labelled points
# --------------------------------------------------------------------------

def base_points(fetch_depth=starter.FETCH_DEPTH):
    """[(score, label, query_key)] from the two labelled query sets."""
    points = []
    for query in EVAL_QUERIES:
        for doc_id in starter.fused_candidates(query["query"], fetch_depth):
            if doc_id in query["gold"]:
                points.append((starter.relevance(query["query"], doc_id), True, query["id"]))
    for category, queries in NO_ANSWER_QUERIES.items():
        for index, text in enumerate(queries):
            key = "%s-%d" % (category, index)
            for doc_id in starter.fused_candidates(text, fetch_depth):
                points.append((starter.relevance(text, doc_id), False, key))
    return points


def feedback_points(events):
    """Feedback events -> points. The score is recomputed now, so old events stay
    comparable if the scoring code changes; the logged score is kept for audit."""
    points = []
    for event in events:
        points.append((starter.relevance(event["query"], event["doc_id"]),
                       bool(event["related"]), "feedback"))
    return points


# --------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------

def candidate_thresholds(points):
    scores = sorted(set(score for score, _label, _key in points))
    cuts = [0.0]
    for low, high in zip(scores, scores[1:]):
        cuts.append((low + high) / 2)
    cuts.append(scores[-1] + 1e-9 if scores else 1.0)
    return cuts


def rates(points, threshold):
    positives = [score for score, label, _key in points if label]
    negatives = [score for score, label, _key in points if not label]
    tpr = sum(1 for s in positives if s >= threshold) / len(positives) if positives else 1.0
    tnr = sum(1 for s in negatives if s < threshold) / len(negatives) if negatives else 1.0
    return tpr, tnr


def weighted_balanced_accuracy(tpr, tnr, miss_weight=MISS_WEIGHT):
    return (miss_weight * tpr + tnr) / (miss_weight + 1)


def calibrate(points, miss_weight=MISS_WEIGHT):
    """Threshold with the best weighted balanced accuracy; lowest threshold on ties."""
    best = None
    for threshold in candidate_thresholds(points):
        tpr, tnr = rates(points, threshold)
        balanced = weighted_balanced_accuracy(tpr, tnr, miss_weight)
        if best is None or balanced > best[0] + 1e-12:
            best = (balanced, threshold, tpr, tnr)
    balanced, threshold, tpr, tnr = best
    return {"threshold": round(threshold, 4), "balanced_accuracy": balanced, "tpr": tpr, "tnr": tnr}


# --------------------------------------------------------------------------
# What a policy does end to end (query level, not doc level)
# --------------------------------------------------------------------------

def policy_report(policy, fetch_depth=starter.FETCH_DEPTH):
    """Answerable queries: strict recall@5 / MRR@5 where abstaining counts as a
    miss; contract recall@5 of hybrid_search. No-answer queries: abstain rate.
    Plus the mean number of docs handed to the LLM."""
    strict_recall = strict_rr = contract_recall = 0.0
    docs_answerable = 0
    misses = []
    for query in EVAL_QUERIES:
        result = starter.retrieve(query["query"], TOP_K, policy, fetch_depth)
        docs = result["docs"]
        strict_recall += starter.recall_at_k(docs, query["gold"], TOP_K)
        strict_rr += starter.reciprocal_rank(docs, query["gold"])
        if not set(query["gold"]).intersection(docs):
            misses.append(query["id"])
        contract = docs if docs else result["candidates"][:1]
        contract_recall += starter.recall_at_k(contract, query["gold"], TOP_K)
        docs_answerable += len(docs)
    abstained = docs_no_answer = 0
    total_no_answer = 0
    by_category = {}
    for category, queries in NO_ANSWER_QUERIES.items():
        category_abstained = 0
        for text in queries:
            result = starter.retrieve(text, TOP_K, policy, fetch_depth)
            total_no_answer += 1
            docs_no_answer += len(result["docs"])
            if not result["confident"]:
                abstained += 1
                category_abstained += 1
        by_category[category] = (category_abstained, len(queries))
    count = len(EVAL_QUERIES)
    return {"strict_recall@5": strict_recall / count,
            "strict_mrr@5": strict_rr / count,
            "contract_recall@5": contract_recall / count,
            "answerable_misses": misses,
            "no_answer_abstain_rate": abstained / total_no_answer,
            "abstain_by_category": by_category,
            "docs_per_answerable_query": docs_answerable / count,
            "docs_per_no_answer_query": docs_no_answer / total_no_answer}


def leave_one_query_out(points):
    """Hold out one labelled query at a time, calibrate on the rest, and check
    the held-out query. Answerable: did all its gold docs pass? No-answer: did
    every one of its docs fail (so the assistant abstains)?"""
    keys = sorted(set(key for _s, _l, key in points if key != "feedback"))
    answerable_ok = answerable_total = no_answer_ok = no_answer_total = 0
    thresholds = []
    for key in keys:
        train = [p for p in points if p[2] != key]
        held = [p for p in points if p[2] == key]
        threshold = calibrate(train)["threshold"]
        thresholds.append(threshold)
        if held[0][1]:
            answerable_total += 1
            answerable_ok += all(score >= threshold for score, _l, _k in held)
        else:
            no_answer_total += 1
            no_answer_ok += all(score < threshold for score, _l, _k in held)
    # no-answer queries with no candidate at all are trivially abstained
    empty = sum(len(q) for q in NO_ANSWER_QUERIES.values()) - no_answer_total
    return {"answerable": (answerable_ok, answerable_total),
            "no_answer": (no_answer_ok + empty, no_answer_total + empty),
            "threshold_min": min(thresholds), "threshold_max": max(thresholds)}


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    points = base_points()
    positives = sorted(s for s, label, _k in points if label)
    negatives = sorted(s for s, label, _k in points if not label)
    print("Labelled points: %d positive (gold docs found), %d negative (docs found for no-answer queries)"
          % (len(positives), len(negatives)))
    print("positive scores: " + " ".join("%.2f" % s for s in positives))
    print()

    print("1. THRESHOLD SWEEP (doc level: TPR = gold docs kept, TNR = no-answer docs dropped)")
    print("   %-9s %6s %6s %9s   %-13s %-13s %-9s %s" % (
        "threshold", "TPR", "TNR", "w.bal.acc", "strict rec@5", "abstain(neg)", "docs/ans", "answerable misses"))
    for threshold in (0.0, 0.05, 0.09, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
        tpr, tnr = rates(points, threshold)
        report = policy_report({"version": "sweep", "threshold": threshold, "relative": None})
        print("   %-9.2f %6.3f %6.3f %9.3f   %-13.3f %-13s %-9.1f %s" % (
            threshold, tpr, tnr, weighted_balanced_accuracy(tpr, tnr), report["strict_recall@5"],
            "%.0f%%" % (100 * report["no_answer_abstain_rate"]),
            report["docs_per_answerable_query"], ", ".join(report["answerable_misses"]) or "-"))
    print()

    chosen = calibrate(points)
    print("2. CALIBRATED: threshold = %.4f  (weighted balanced accuracy %.3f, TPR %.3f, TNR %.3f)" % (
        chosen["threshold"], chosen["balanced_accuracy"], chosen["tpr"], chosen["tnr"]))
    print()

    print("3. STATIC vs DYNAMIC (relative cut to the best candidate), end to end")
    print("   %-26s %-13s %-12s %-13s %-9s %-9s %s" % (
        "policy", "strict rec@5", "strict MRR", "abstain(neg)", "docs/ans", "docs/neg", "answerable misses"))
    policies = [("no gate (fusion only)", {"version": "x", "threshold": 0.0, "relative": None}),
                ("static", {"version": "x", "threshold": chosen["threshold"], "relative": None})]
    for relative in (0.25, 0.4, 0.5):
        policies.append(("static + relative %.2f" % relative,
                         {"version": "x", "threshold": chosen["threshold"], "relative": relative}))
    reports = {}
    for name, policy in policies:
        report = policy_report(policy)
        reports[name] = report
        print("   %-26s %-13.3f %-12.3f %-13s %-9.1f %-9.1f %s" % (
            name, report["strict_recall@5"], report["strict_mrr@5"],
            "%.0f%%" % (100 * report["no_answer_abstain_rate"]),
            report["docs_per_answerable_query"], report["docs_per_no_answer_query"],
            ", ".join(report["answerable_misses"]) or "-"))
    static = reports["static"]
    print("   abstain by category (static): " + ", ".join(
        "%s %d/%d" % (c, a, n) for c, (a, n) in static["abstain_by_category"].items()))
    print()

    loo = leave_one_query_out(points)
    print("4. LEAVE-ONE-QUERY-OUT (is the threshold overfitted to 39 queries?)")
    print("   held-out answerable queries whose gold docs all pass: %d/%d" % loo["answerable"])
    print("   held-out no-answer queries correctly abstained:       %d/%d" % loo["no_answer"])
    print("   threshold across folds: %.4f .. %.4f" % (loo["threshold_min"], loo["threshold_max"]))

    if "--write" in sys.argv:
        stored = {"version": "base-1",
                  "threshold": chosen["threshold"],
                  "relative": None,
                  "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "source": "calibration.py on EVAL_QUERIES + NO_ANSWER_QUERIES",
                  "rule": "max weighted balanced accuracy (miss_weight=%d), lowest threshold on ties" % MISS_WEIGHT,
                  "feedback_events": 0,
                  "metrics": {"weighted_balanced_accuracy": round(chosen["balanced_accuracy"], 4),
                              "tpr": round(chosen["tpr"], 4), "tnr": round(chosen["tnr"], 4),
                              "strict_recall@5": round(static["strict_recall@5"], 4),
                              "no_answer_abstain_rate": round(static["no_answer_abstain_rate"], 4)}}
        with open(starter.THRESHOLD_FILE, "w", encoding="utf-8") as handle:
            json.dump(stored, handle, indent=2)
            handle.write("\n")
        print()
        print("wrote %s" % starter.THRESHOLD_FILE)


if __name__ == "__main__":
    main()
