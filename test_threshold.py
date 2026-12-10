"""Tests for the relevance gate, the calibration rule and the feedback loop.

    python test_threshold.py

Plain asserts, like tests.py. Every file the feedback tests write goes to a
temporary folder; threshold.json and feedback.jsonl are never touched.
"""

import json
import os
import shutil
import sys
import tempfile
import traceback

import calibration
import feedback
import starter
from data import DOCS_BY_ID, EVAL_QUERIES


def test_retrieve_gate_then_cut():
    for query in EVAL_QUERIES:
        result = starter.retrieve(query["query"], 5)
        assert len(result["docs"]) <= 5
        for doc_id in result["docs"]:
            assert result["scores"][doc_id] >= result["cutoff"], (query["id"], doc_id)
            assert DOCS_BY_ID[doc_id]["metadata"]["status"] == "current"
        # the gate only removes candidates, it never reorders them
        order = [doc_id for doc_id in result["candidates"] if doc_id in result["docs"]]
        assert order == result["docs"], query["id"]
        # every candidate that passed and is missing from docs was cut by top_k
        passed = [d for d in result["candidates"] if result["scores"][d] >= result["cutoff"]]
        assert passed[:5] == result["docs"], query["id"]


def test_abstains_but_keeps_the_contract():
    for text in ("is there a dress code", "who is the CEO", "asdf qwer"):
        result = starter.retrieve(text, 5)
        assert not result["confident"], text
        assert result["docs"] == [], text
        contract = starter.hybrid_search(text, 5)
        assert contract == result["candidates"][:1], "hybrid_search keeps 'at least one' (%r)" % text
    assert starter.retrieve("can I work from home on Fridays?")["confident"]


def test_relevance_is_bounded_and_uses_old_versions():
    for query in EVAL_QUERIES:
        for doc_id in starter.fused_candidates(query["query"]):
            score = starter.relevance(query["query"], doc_id)
            assert 0.0 <= score <= 1.0, (query["id"], doc_id, score)
    # v1 mentions Fridays, v2 does not: the current doc inherits v1's evidence
    text = "can I work from home on Fridays?"
    import retrievers
    v1_keyword = starter.keyword_evidence(retrievers.tokenize(text), "hr-remote-v1")
    assert starter.relevance(text, "hr-remote-v2") >= v1_keyword > 0


def test_dynamic_relative_cutoff():
    text = "I lost my laptop and my badge on the train"
    static = starter.retrieve(text, 5, {"version": "t", "threshold": 0.1, "relative": None})
    dynamic = starter.retrieve(text, 5, {"version": "t", "threshold": 0.1, "relative": 0.5})
    best = max(dynamic["scores"].values())
    assert abs(dynamic["cutoff"] - max(0.1, 0.5 * best)) < 1e-12
    assert set(dynamic["docs"]) <= set(static["docs"] + static["candidates"])
    assert len(dynamic["docs"]) <= len(static["docs"])


def test_calibrate_rule():
    points = [(0.9, True, "a"), (0.6, True, "b"), (0.4, False, "c"), (0.1, False, "d")]
    result = calibration.calibrate(points)
    assert result["threshold"] == 0.5, result          # midpoint of the gap 0.4 .. 0.6
    assert result["tpr"] == 1.0 and result["tnr"] == 1.0
    # a missed positive costs MISS_WEIGHT times a kept negative: keep the 0.3 positive
    points = [(0.9, True, "a"), (0.3, True, "b"), (0.5, False, "c"), (0.1, False, "d")]
    assert calibration.calibrate(points)["threshold"] == 0.2


def test_feedback_events():
    retrieval = starter.retrieve("can I work from home on Fridays?")
    event = feedback.make_event("can I work from home on Fridays?", retrieval, "hr-remote-v2", True)
    assert event["rank"] == 1 and event["related"] is True and event["policy_version"]
    for bad in (("nope", True, "result"), ("hr-remote-v2", "yes", "result"), ("hr-remote-v2", True, "x")):
        try:
            feedback.make_event("q", retrieval, *bad)
            raise AssertionError("expected ValueError for %r" % (bad,))
        except ValueError:
            pass
    votes = feedback.majority_votes([
        {"query": "q", "doc_id": "a", "related": False},
        {"query": "q", "doc_id": "a", "related": False},
        {"query": "q", "doc_id": "a", "related": True},
        {"query": "q", "doc_id": "b", "related": True},
        {"query": "q", "doc_id": "b", "related": False},
    ])
    assert votes == [{"query": "q", "doc_id": "a", "related": False}], votes


def _workspace(threshold):
    workdir = tempfile.mkdtemp(prefix="rag-threshold-test-")
    threshold_path = os.path.join(workdir, "threshold.json")
    with open(threshold_path, "w", encoding="utf-8") as handle:
        json.dump({"version": "base-1", "threshold": threshold, "relative": None}, handle)
    feedback_path = os.path.join(workdir, "feedback.jsonl")
    for index in range(40):  # 40 distinct (query, doc) votes
        feedback.record_feedback({"query": "lost user question %d" % index, "doc_id": "it-mfa",
                                  "related": False}, feedback_path)
    return workdir, threshold_path, feedback_path


def _with_proposal(value, function):
    original = calibration.calibrate
    calibration.calibrate = lambda points, **kwargs: {"threshold": value}
    try:
        return function()
    finally:
        calibration.calibrate = original


def test_recalibrate_guardrails():
    workdir, threshold_path, feedback_path = _workspace(0.2236)
    try:
        few = feedback.recalibrate(feedback_path, threshold_path, min_events=100)
        assert not few["changed"] and "need 100" in few["reason"]

        # a big proposed jump is capped at MAX_STEP per run
        capped = _with_proposal(0.10, lambda: feedback.recalibrate(feedback_path, threshold_path))
        assert capped["changed"] and capped["clamped"] and abs(capped["new"] - 0.1736) < 1e-9, capped
        with open(threshold_path, encoding="utf-8") as handle:
            stored = json.load(handle)
        assert stored["version"] == "feedback-1" and stored["history"][0]["threshold"] == 0.2236
        assert starter.load_policy(threshold_path)["threshold"] == 0.1736

        # the regression gate rejects a change that loses gold recall, even unclamped
        rejected = _with_proposal(0.60, lambda: feedback.recalibrate(
            feedback_path, threshold_path, max_step=1.0))
        assert not rejected["changed"] and rejected["reason"].startswith("rejected"), rejected
        assert starter.load_policy(threshold_path)["threshold"] == 0.1736, "rejected change was written"
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


TESTS = [
    test_retrieve_gate_then_cut,
    test_abstains_but_keeps_the_contract,
    test_relevance_is_bounded_and_uses_old_versions,
    test_dynamic_relative_cutoff,
    test_calibrate_rule,
    test_feedback_events,
    test_recalibrate_guardrails,
]


def main():
    failed = 0
    for test in TESTS:
        try:
            test()
            print("PASS  %s" % test.__name__)
        except Exception as error:
            failed += 1
            print("FAIL  %s  %s: %s" % (test.__name__, type(error).__name__, error))
            traceback.print_exc()
    if failed:
        print("%d of %d failed" % (failed, len(TESTS)))
        sys.exit(1)
    print("threshold tests: all passed")


if __name__ == "__main__":
    main()
