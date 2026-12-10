"""Q4 evaluation report: keyword vs semantic vs your hybrid_search on the eval set.

Run against your build (starter.py):   python3 evaluate.py

All metrics in this report are computed by this file's own code, not by your
recall_at_k / reciprocal_rank / evaluate_retriever, so a bug in your metrics
cannot flatter your pipeline. Section 3 cross-checks your evaluate_retriever
against these numbers. The report is deterministic.

Each section catches its own exceptions and prints "ERROR: ...", so a partial
build still gets a report.
"""

import importlib
import sys

from data import DOCS_BY_ID, DOCUMENTS, EVAL_QUERIES
from retrievers import keyword_search, semantic_search

_target = sys.argv[1].removesuffix(".py") if len(sys.argv) > 1 else "starter"
try:
    impl = importlib.import_module(_target)
    IMPORT_ERROR = None
except Exception as import_error:  # a syntax error must not kill the baseline report
    impl = None
    IMPORT_ERROR = import_error

K = 5            # recall@5 and MRR@5: what the LLM actually gets to read
DISPLAY_DEPTH = 10  # for the per-query table: show near misses at ranks 6-10


# --------------------------------------------------------------------------
# Reference metric code (independent of the candidate's)
# --------------------------------------------------------------------------

def _recall(results, gold):
    gold_set = set(gold)
    if not gold_set:
        return 0.0
    found = gold_set.intersection(results[:K])
    return len(found) / len(gold_set)


def _first_gold_rank(results, gold):
    """1-based position of the first gold doc in results, or None."""
    gold_set = set(gold)
    for position, doc_id in enumerate(results, start=1):
        if doc_id in gold_set:
            return position
    return None


def _is_superseded(doc_id):
    doc = DOCS_BY_ID.get(doc_id)
    return doc is not None and doc["metadata"]["status"] == "superseded"


def _error_text(error):
    text = str(error)
    if text:
        return "%s: %s" % (type(error).__name__, text)
    return type(error).__name__


def run_system(search_fn):
    """Run search_fn on every query. Returns a dict with per-query rows and totals.

    Exceptions are caught per query so that one bad query does not hide the rest.
    """
    rows = {}
    problems = []
    for query in EVAL_QUERIES:
        row = {"error": None, "top": [], "deep": [], "recall": 0.0, "rr": 0.0, "superseded": 0}
        try:
            top = list(search_fn(query["query"], K))
            if len(top) > K:
                problems.append("%s: returned %d ids for top_k=%d (only the first %d are scored)" % (
                    query["id"], len(top), K, K))
            top = top[:K]
            if len(set(top)) != len(top):
                problems.append("%s: duplicate ids %r" % (query["id"], top))
            unknown = [doc_id for doc_id in top if doc_id not in DOCS_BY_ID]
            if unknown:
                problems.append("%s: unknown doc ids %r" % (query["id"], unknown))
            row["top"] = top
            row["recall"] = _recall(top, query["gold"])
            rank = _first_gold_rank(top, query["gold"])
            row["rr"] = 1.0 / rank if rank else 0.0
            superseded = 0
            for doc_id in top:
                if _is_superseded(doc_id):
                    superseded += 1
            row["superseded"] = superseded
            row["deep"] = list(search_fn(query["query"], DISPLAY_DEPTH))
        except Exception as error:
            row["error"] = _error_text(error)
        rows[query["id"]] = row

    count = len(EVAL_QUERIES)
    errors = []
    for query in EVAL_QUERIES:
        if rows[query["id"]]["error"]:
            errors.append(query["id"])
    misses = []
    for query in EVAL_QUERIES:
        if rows[query["id"]]["recall"] == 0.0:
            misses.append(query["id"])
    return {
        "rows": rows,
        "recall": sum(row["recall"] for row in rows.values()) / count,
        "mrr": sum(row["rr"] for row in rows.values()) / count,
        "superseded": sum(row["superseded"] for row in rows.values()),
        "misses": misses,
        "errors": errors,
        "problems": problems,
    }


# --------------------------------------------------------------------------
# Report sections
# --------------------------------------------------------------------------

def section_header():
    superseded = 0
    for doc in DOCUMENTS:
        if doc["metadata"]["status"] == "superseded":
            superseded += 1
    print("=" * 96)
    print("Q4 evaluation report  |  implementation: %s.py" % _target)
    print("corpus: %d documents (%d superseded)  |  eval set: %d queries  |  k = %d" % (
        len(DOCUMENTS), superseded, len(EVAL_QUERIES), K))
    print("=" * 96)
    if IMPORT_ERROR is not None:
        print("ERROR: could not import %s.py: %s" % (_target, _error_text(IMPORT_ERROR)))
        print("       Only the baselines are reported.")


def section_summary(results):
    print()
    print("1. SUMMARY (metrics computed by evaluate.py)")
    print("-" * 96)
    print("%-22s %9s %8s %12s %8s   %s" % ("system", "recall@5", "MRR@5", "superseded", "misses", "missed queries"))
    for name in ("keyword", "semantic", "hybrid"):
        result = results.get(name)
        label = LABELS[name]
        if isinstance(result, str):
            print("%-22s ERROR: %s" % (label, result))
            continue
        if len(result["errors"]) == len(EVAL_QUERIES):
            first_error = result["rows"][EVAL_QUERIES[0]["id"]]["error"]
            print("%-22s ERROR: %s" % (label, first_error))
            continue
        print("%-22s %9.3f %8.3f %12d %5d/%-2d   %s" % (
            label, result["recall"], result["mrr"], result["superseded"],
            len(result["misses"]), len(EVAL_QUERIES), ", ".join(result["misses"]) or "-"))
        if result["errors"]:
            print("%-22s ERROR on %d of %d queries: %s" % (
                "", len(result["errors"]), len(EVAL_QUERIES), ", ".join(result["errors"])))
            first_bad = result["errors"][0]
            print("%-22s first error (%s): %s" % ("", first_bad, result["rows"][first_bad]["error"]))
        for problem in result["problems"][:3]:
            print("%-22s WARNING %s" % ("", problem))
        if len(result["problems"]) > 3:
            print("%-22s WARNING ... and %d more" % ("", len(result["problems"]) - 3))
    print("superseded = number of superseded (old-version) documents returned in the top 5, summed over all queries")


def _cell(result, query):
    """One table cell: hit mark, rank of the first gold doc, * if a superseded doc is in the top 5."""
    if isinstance(result, str):
        return "ERR"
    row = result["rows"][query["id"]]
    if row["error"]:
        return "ERR"
    hit = row["recall"] > 0
    rank = _first_gold_rank(row["deep"], query["gold"])
    if hit:
        rank = _first_gold_rank(row["top"], query["gold"])
    text = ("✓ " if hit else "✗ ") + (str(rank) if rank else "-")
    if len(query["gold"]) > 1 and hit and row["recall"] < 1.0:
        found = int(round(row["recall"] * len(query["gold"])))
        text += " (%d/%d)" % (found, len(query["gold"]))
    if row["superseded"]:
        text += " *"
    return text


def section_per_query(results):
    print()
    print("2. PER QUERY  (rank of the first gold doc; ✓ = a gold doc is in the top 5; "
          "ranks 6-10: top-10 call)")
    print("-" * 96)
    print("%-4s %-42s %-26s %-9s %-9s %-9s" % ("id", "query", "gold", "keyword", "semantic", "hybrid"))
    for query in EVAL_QUERIES:
        text = query["query"]
        if len(text) > 42:
            text = text[:39] + "..."
        gold = ",".join(query["gold"])
        if len(gold) > 26:
            gold = gold[:23] + "..."
        print("%-4s %-42s %-26s %-9s %-9s %-9s" % (
            query["id"], text, gold,
            _cell(results["keyword"], query),
            _cell(results["semantic"], query),
            _cell(results["hybrid"], query)))
    print("* = that system put at least one superseded document in its top 5 for this query")


def section_cross_check(results):
    print()
    print("3. CROSS-CHECK: your evaluate_retriever vs evaluate.py on the baselines")
    print("-" * 96)
    if impl is None:
        print("ERROR: implementation not imported")
        return
    for name, search_fn in (("keyword", keyword_search), ("semantic", semantic_search)):
        try:
            theirs = impl.evaluate_retriever(search_fn, EVAL_QUERIES, k=K)
            ours = results[name]
            same = (abs(theirs["recall@k"] - ours["recall"]) < 1e-9
                    and abs(theirs["mrr"] - ours["mrr"]) < 1e-9
                    and list(theirs["misses"]) == ours["misses"])
            verdict = "MATCH" if same else "MISMATCH (expected recall@k=%.3f mrr=%.3f misses=%s)" % (
                ours["recall"], ours["mrr"], ours["misses"])
            print("%-9s recall@k=%.3f  mrr=%.3f  misses=%d  ->  %s" % (
                name, theirs["recall@k"], theirs["mrr"], len(theirs["misses"]), verdict))
        except Exception as error:
            print("%-9s ERROR: %s" % (name, _error_text(error)))


def section_verdict(results):
    print()
    print("4. HYBRID vs BEST BASELINE")
    print("-" * 96)
    hybrid = results["hybrid"]
    if isinstance(hybrid, str) or len(hybrid["errors"]) == len(EVAL_QUERIES):
        print("ERROR: hybrid results unavailable, nothing to compare.")
        return
    keyword = results["keyword"]
    semantic = results["semantic"]
    # Best baseline: higher recall@5, then higher MRR.
    if (keyword["recall"], keyword["mrr"]) >= (semantic["recall"], semantic["mrr"]):
        best_name, best = "keyword", keyword
    else:
        best_name, best = "semantic", semantic
    print("best baseline: %s (recall@5 %.3f, MRR %.3f)" % (best_name, best["recall"], best["mrr"]))
    print("recall@5     hybrid %.3f vs %.3f   (%+.3f)" % (hybrid["recall"], best["recall"], hybrid["recall"] - best["recall"]))
    print("MRR@5        hybrid %.3f vs %.3f   (%+.3f)" % (hybrid["mrr"], best["mrr"], hybrid["mrr"] - best["mrr"]))
    print("superseded   hybrid %d vs keyword %d, semantic %d" % (
        hybrid["superseded"], keyword["superseded"], semantic["superseded"]))

    fixed_vs_best = []
    rescued_from_both = []
    regressions = []
    missed_by_all = []
    for query in EVAL_QUERIES:
        query_id = query["id"]
        hybrid_hit = query_id not in hybrid["misses"]
        keyword_hit = query_id not in keyword["misses"]
        semantic_hit = query_id not in semantic["misses"]
        if hybrid_hit and query_id in best["misses"]:
            fixed_vs_best.append(query_id)
        if hybrid_hit and not keyword_hit and not semantic_hit:
            rescued_from_both.append(query_id)
        if not hybrid_hit and (keyword_hit or semantic_hit):
            regressions.append(query_id)
        if not hybrid_hit and not keyword_hit and not semantic_hit:
            missed_by_all.append(query_id)
    lines = [
        ("found by hybrid, missed by %s:" % best_name, fixed_vs_best),
        ("found by hybrid, missed by both:", rescued_from_both),
        ("regressions (a baseline found it):", regressions),
        ("missed by every system:", missed_by_all),
    ]
    for label, query_ids in lines:
        print("%-38s %s" % (label, ", ".join(query_ids) or "-"))

    beats_recall = hybrid["recall"] > best["recall"]
    beats_mrr = hybrid["mrr"] > best["mrr"]
    print()
    if beats_recall and beats_mrr and hybrid["superseded"] == 0:
        print("VERDICT: hybrid beats the best baseline on recall@5 (%+.3f) and MRR (%+.3f) "
              "and returns no superseded documents." % (hybrid["recall"] - best["recall"], hybrid["mrr"] - best["mrr"]))
    else:
        notes = []
        if not beats_recall:
            notes.append("does NOT beat the best baseline on recall@5")
        if not beats_mrr:
            notes.append("does NOT beat the best baseline on MRR")
        if hybrid["superseded"]:
            notes.append("returns %d superseded documents" % hybrid["superseded"])
        print("VERDICT: hybrid " + "; ".join(notes) + ".")


LABELS = {
    "keyword": "keyword (BM25)",
    "semantic": "semantic (toy embed)",
    "hybrid": "hybrid (%s.py)" % _target,
}


def main():
    section_header()

    results = {}
    for name, search_fn in (("keyword", keyword_search), ("semantic", semantic_search)):
        try:
            results[name] = run_system(search_fn)
        except Exception as error:
            results[name] = _error_text(error)
    if impl is None:
        results["hybrid"] = "implementation not imported"
    else:
        try:
            results["hybrid"] = run_system(impl.hybrid_search)
        except Exception as error:
            results["hybrid"] = _error_text(error)

    for section in (section_summary, section_per_query, section_cross_check, section_verdict):
        try:
            section(results)
        except Exception as error:
            print("ERROR in %s: %s" % (section.__name__, _error_text(error)))
    print()


if __name__ == "__main__":
    main()
