"""Q4 hard requirements: pass/fail. Plain asserts, no pytest, runs in well under a second.

Run against your build (starter.py):   python3 tests.py

Every test group runs even if an earlier one fails, so a partial build shows
exactly which parts already meet the requirements.
"""

import importlib
import os
import sys
import traceback

_target = sys.argv[1].removesuffix(".py") if len(sys.argv) > 1 else "starter"
impl = importlib.import_module(_target)

import retrievers
from data import DOCS_BY_ID, EVAL_QUERIES


def close(a, b):
    return abs(a - b) < 1e-9


def is_superseded(doc_id):
    return DOCS_BY_ID[doc_id]["metadata"]["status"] == "superseded"


# --------------------------------------------------------------------------
# 1. Metrics
# --------------------------------------------------------------------------

def test_recall_at_k():
    recall = impl.recall_at_k
    assert close(recall(["a", "b", "c"], ["b", "z"], 2), 0.5), "one of two gold docs in the top 2"
    assert close(recall(["a", "b", "c"], ["c"], 2), 0.0), "gold doc at rank 3 must not count for k=2"
    assert close(recall(["a", "b", "c"], ["a", "b", "c"], 3), 1.0), "all gold docs found"
    assert close(recall(["a", "b"], ["a", "b"], 10), 1.0), "k larger than the result list"
    assert close(recall(["a", "a", "b"], ["a", "c"], 3), 0.5), "a duplicated result counts once"
    assert close(recall(["x", "y"], ["a"], 2), 0.0), "no hit"
    assert close(recall([], ["a"], 5), 0.0), "no results"
    assert close(recall(["a", "b"], [], 5), 0.0), "empty gold must return 0.0"
    assert isinstance(recall(["a"], ["a"], 1), float), "recall_at_k must return a float"


def test_reciprocal_rank():
    rr = impl.reciprocal_rank
    assert close(rr(["a", "b", "c"], ["b"]), 0.5), "first gold doc at rank 2"
    assert close(rr(["a", "b", "c"], ["c", "a"]), 1.0), "the FIRST gold doc in the ranking counts"
    assert close(rr(["a", "b", "c", "d"], ["d"]), 0.25), "first gold doc at rank 4"
    assert close(rr(["a", "b"], ["z"]), 0.0), "no hit"
    assert close(rr([], ["a"]), 0.0), "no results"
    assert close(rr(["a"], []), 0.0), "empty gold must return 0.0"


def test_evaluate_retriever_on_fake_search():
    # The fake ignores top_k and returns more results than asked for, on purpose:
    # evaluate_retriever must only count the first k.
    fake_results = {
        "qa": ["d1", "d2", "d3"],
        "qb": ["d4", "d5", "d6", "d7"],
        "qc": ["d9"],
        "qd": ["d5", "d6", "d8"],
        "qe": ["d2", "d1"],
    }

    def fake_search(query, top_k=5):
        return list(fake_results[query])

    queries = [
        {"id": "A", "query": "qa", "gold": ["d2"]},
        {"id": "B", "query": "qb", "gold": ["d4", "d7"]},
        {"id": "C", "query": "qc", "gold": ["d1"]},
        {"id": "D", "query": "qd", "gold": ["d8"]},
        {"id": "E", "query": "qe", "gold": ["d1"]},
    ]

    result = impl.evaluate_retriever(fake_search, queries, k=2)
    for key in ("recall@k", "mrr", "misses"):
        assert key in result, "missing key %r in %r" % (key, result)
    # k=2: recall A=1, B=0.5, C=0, D=0 (d8 is 3rd), E=1 -> 2.5/5
    assert close(result["recall@k"], 0.5), "recall@k for k=2: got %r, expected 0.5" % result["recall@k"]
    # k=2: RR A=1/2, B=1, C=0, D=0 (d8 is 3rd, outside k), E=1/2 -> 2.0/5
    assert close(result["mrr"], 0.4), "mrr for k=2: got %r, expected 0.4" % result["mrr"]
    assert result["misses"] == ["C", "D"], "misses for k=2: got %r, expected ['C', 'D']" % result["misses"]

    result = impl.evaluate_retriever(fake_search, queries, k=3)
    # k=3: recall A=1, B=0.5, C=0, D=1, E=1 -> 3.5/5 ; RR 1/2 + 1 + 0 + 1/3 + 1/2
    assert close(result["recall@k"], 0.7), "recall@k for k=3: got %r, expected 0.7" % result["recall@k"]
    assert close(result["mrr"], (0.5 + 1.0 + 0.0 + 1.0 / 3 + 0.5) / 5), "mrr for k=3: got %r" % result["mrr"]
    assert result["misses"] == ["C"], "misses for k=3: got %r, expected ['C']" % result["misses"]


def test_evaluate_retriever_on_real_data():
    # Independent computation on the real eval set, compared with yours.
    for search_fn in (retrievers.keyword_search, retrievers.semantic_search):
        total_recall = 0.0
        total_rr = 0.0
        expected_misses = []
        for query in EVAL_QUERIES:
            top = search_fn(query["query"], 5)[:5]
            gold = set(query["gold"])
            found = gold.intersection(top)
            total_recall += len(found) / len(gold)
            for position, doc_id in enumerate(top, start=1):
                if doc_id in gold:
                    total_rr += 1.0 / position
                    break
            if not found:
                expected_misses.append(query["id"])
        count = len(EVAL_QUERIES)
        result = impl.evaluate_retriever(search_fn, EVAL_QUERIES, k=5)
        name = search_fn.__name__
        assert close(result["recall@k"], total_recall / count), "%s recall@k: got %r, expected %r" % (
            name, result["recall@k"], total_recall / count)
        assert close(result["mrr"], total_rr / count), "%s mrr: got %r, expected %r" % (
            name, result["mrr"], total_rr / count)
        assert result["misses"] == expected_misses, "%s misses: got %r, expected %r" % (
            name, result["misses"], expected_misses)


# --------------------------------------------------------------------------
# 2. Reciprocal Rank Fusion
# --------------------------------------------------------------------------

def check_fuse(rankings, expected, **kwargs):
    got = impl.rrf_fuse(rankings, **kwargs)
    assert got == expected, "rrf_fuse(%r, %r) = %r, expected %r" % (rankings, kwargs, got, expected)


def test_rrf_formula_and_order():
    check_fuse([["a", "b", "c"]], ["a", "b", "c"])
    # a = 1/61, b = 1/62 + 1/61, c = 1/62
    check_fuse([["a", "b"], ["b", "c"]], ["b", "a", "c"])
    # consensus wins: d is only 4th in both lists, but 2/64 > 1/61
    got = impl.rrf_fuse([["x", "y", "z", "d"], ["p", "q", "r", "d"]])
    assert got[0] == "d", "a doc ranked 4th in both lists should beat a doc ranked 1st in one: got %r" % got
    # rank starts at 1 and k is used: with k=1, b = 1/3 + 1/4 beats a = 1/2
    check_fuse([["a", "b"], ["x", "y", "b"]], ["b", "a", "x", "y"], k=1)
    # k=0 only works if rank starts at 1: a = y = 1/1, b = 2/3, x = z = 1/2
    check_fuse([["a", "x", "b"], ["y", "z", "b"]], ["a", "y", "b", "x", "z"], k=0)
    # same lists with the default k=60: b = 2/63 is first
    check_fuse([["a", "x", "b"], ["y", "z", "b"]], ["b", "a", "y", "x", "z"])


def test_rrf_ties_and_edge_cases():
    check_fuse([["b", "a"], ["a", "b"]], ["a", "b"])   # equal scores -> by id
    check_fuse([["z"], ["y"]], ["y", "z"])
    check_fuse([], [])
    check_fuse([[], []], [])
    got = impl.rrf_fuse([["a", "b", "c"], ["c", "d"], ["e"]])
    assert sorted(got) == ["a", "b", "c", "d", "e"], "every doc must appear exactly once: got %r" % got
    rankings = [["a", "b"], ["b", "c"]]
    impl.rrf_fuse(rankings)
    assert rankings == [["a", "b"], ["b", "c"]], "rrf_fuse must not modify its input lists"


# --------------------------------------------------------------------------
# 3. hybrid_search
# --------------------------------------------------------------------------

def test_hybrid_search_contract():
    for query in EVAL_QUERIES:
        for top_k in (1, 3, 5, 10):
            results = impl.hybrid_search(query["query"], top_k=top_k)
            label = "hybrid_search(%r, top_k=%d) = %r" % (query["query"], top_k, results)
            assert isinstance(results, list), label + ": must return a list"
            assert 1 <= len(results) <= top_k, label + ": must return between 1 and top_k ids"
            assert len(set(results)) == len(results), label + ": ids must be unique"
            for doc_id in results:
                assert doc_id in DOCS_BY_ID, label + ": unknown doc id %r" % doc_id
                assert not is_superseded(doc_id), label + ": returned superseded doc %r" % doc_id
    first_query = EVAL_QUERIES[0]["query"]
    assert len(impl.hybrid_search(first_query)) <= 5, "default top_k must be 5"
    assert impl.hybrid_search(first_query, top_k=5) == impl.hybrid_search(first_query, top_k=5), \
        "hybrid_search must be deterministic"
    nothing = impl.hybrid_search("zzzz qqqq xyzzy", top_k=5)
    assert nothing == [], "a query that matches nothing must return [], got %r" % nothing


def test_hybrid_uses_both_retrievers_and_rrf():
    calls = []

    def spy(name, function):
        def wrapper(*args, **kwargs):
            calls.append(name)
            return function(*args, **kwargs)
        return wrapper

    # Spy on helpers that only keyword_search / semantic_search call, so any
    # call path is seen (direct, aliased, stored in a list, via the module).
    # rrf_fuse is spied on wherever the implementation module refers to it.
    originals = []
    targets = [
        (retrievers, "keyword_search", retrievers._bm25_score),
        (retrievers, "semantic_search", retrievers.cosine_similarity),
        (impl, "rrf_fuse", impl.rrf_fuse),
    ]
    for place, name, function in targets:
        for attribute in dir(place):
            if getattr(place, attribute) is function:
                originals.append((place, attribute, function))
                setattr(place, attribute, spy(name, function))
    try:
        # A query no other test uses, so a cache cannot hide the calls.
        impl.hybrid_search("do I need the VPN to open the HR portal from home?", top_k=5)
    finally:
        for place, attribute, function in originals:
            setattr(place, attribute, function)

    for name in ("keyword_search", "semantic_search", "rrf_fuse"):
        assert name in calls, "hybrid_search must use %s" % name


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------

TESTS = [
    test_recall_at_k,
    test_reciprocal_rank,
    test_evaluate_retriever_on_fake_search,
    test_evaluate_retriever_on_real_data,
    test_rrf_formula_and_order,
    test_rrf_ties_and_edge_cases,
    test_hybrid_search_contract,
    test_hybrid_uses_both_retrievers_and_rrf,
]


def _where(error):
    """File and line of the failing assert in this file (or of the raise in yours)."""
    frames = traceback.extract_tb(error.__traceback__)
    this_file = os.path.basename(__file__)
    for frame in reversed(frames):
        if isinstance(error, AssertionError) and os.path.basename(frame.filename) != this_file:
            continue
        return "%s:%d" % (os.path.basename(frame.filename), frame.lineno)
    return "?"


def main():
    print("Q4 tests against: %s.py" % _target)
    failed = 0
    for test in TESTS:
        try:
            test()
            print("PASS  %s" % test.__name__)
        except Exception as error:
            failed += 1
            message = type(error).__name__
            if str(error):
                message += ": " + str(error)
            print("FAIL  %s  [%s] %s" % (test.__name__, _where(error), message))
    if failed:
        print("Q4: %d of %d test groups failed" % (failed, len(TESTS)))
        sys.exit(1)
    print("Q4: all tests passed")


if __name__ == "__main__":
    main()
