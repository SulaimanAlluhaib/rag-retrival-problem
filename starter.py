"""Q4: Fixing retrieval in a RAG assistant

Time: about 75 min (55 to build, then we run it and review it together) · AI tools: allowed (any AI assistant). You must be able to explain every line you keep.

SCENARIO
    An internal HR/IT assistant answers employee questions from about 30
    company pages. Users complain about two things:
      1. it often says "I don't know", and
      2. sometimes it answers from an OLD version of a policy.
    Logs show that the right page is often not in the top 5 retrieved
    documents, so the LLM never sees it.

    You have:
      data.py        DOCUMENTS (pages with version metadata) and EVAL_QUERIES
                     (real questions with the gold document ids).
      retrievers.py  the two retrievers in use today:
                     keyword_search(query, top_k)   BM25
                     semantic_search(query, top_k)  a toy embedding model
    Read both files; do not edit them.

    Build a better retrieval pipeline and prove it is better with numbers.

WHAT YOU BUILD (in this file; keep the function signatures)
    1. recall_at_k, reciprocal_rank and evaluate_retriever: metrics to measure
       any retriever on the eval set.
    2. rrf_fuse: Reciprocal Rank Fusion of several ranked lists.
    3. hybrid_search: your retrieval pipeline. It uses both retrievers and
       rrf_fuse, and never returns a superseded document. Everything else is
       your decision.
    You may add helper functions and constants.

HOW WE TEST AND EVALUATE IT
    python3 tests.py      hard requirements (pass/fail)
    python3 evaluate.py   report on the eval set: keyword vs semantic vs your hybrid
    Then a design review of your choices.
"""

import json
import os
from fractions import Fraction

import retrievers
from data import DOCS_BY_ID, DOCUMENTS, EVAL_QUERIES
from retrievers import keyword_search, semantic_search

FETCH_DEPTH = 10  # candidates taken from EACH retriever before fusion
RRF_K = 60        # the standard RRF constant (Cormack et al.)


# --------------------------------------------------------------------------
# 1. Metrics
# --------------------------------------------------------------------------

def recall_at_k(ranked_ids, gold_ids, k):
    """Fraction of the gold documents that appear in the first k results.

    - Only the first k entries of ranked_ids count.
    - Each gold document counts once, even if it appears twice in the results.
    - If gold_ids is empty, return 0.0.
    - Return a float between 0.0 and 1.0.

    Examples:
        recall_at_k(["a", "b", "c"], ["b", "z"], k=2)  -> 0.5
        recall_at_k(["a", "b", "c"], ["c"], k=2)       -> 0.0
        recall_at_k([], ["a"], k=5)                    -> 0.0
    """
    gold = set(gold_ids)
    if not gold:
        return 0.0
    found = gold.intersection(ranked_ids[:k])  # a set, so a duplicated hit counts once
    return len(found) / len(gold)


def reciprocal_rank(ranked_ids, gold_ids):
    """1 / position of the first gold document in ranked_ids (positions start at 1).

    - Return 0.0 if no gold document is in ranked_ids, or if gold_ids is empty.

    Examples:
        reciprocal_rank(["a", "b", "c"], ["b"])       -> 0.5
        reciprocal_rank(["a", "b", "c"], ["c", "a"])  -> 1.0
        reciprocal_rank(["a", "b"], ["z"])            -> 0.0
    """
    gold = set(gold_ids)
    for position, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in gold:
            return 1.0 / position
    return 0.0


def evaluate_retriever(search_fn, queries, k=5):
    """Run search_fn on every query and average the metrics.

    - search_fn(query_text, k) returns a ranked list of doc ids.
    - queries: a list of {"id": ..., "query": ..., "gold": [...]}, like EVAL_QUERIES.
    - Only the first k results of each search count, even if search_fn returns more.
    - Return a dict:
        "recall@k": mean of recall_at_k over the queries
        "mrr":      mean of reciprocal_rank (on the first k results) over the queries
        "misses":   ids of the queries with no gold document in the first k
                    results, in the same order as `queries`

    Example:
        evaluate_retriever(my_search, queries, k=5)
        -> {"recall@k": 0.75, "mrr": 0.5, "misses": ["q3"]}
    """
    total_recall = 0.0
    total_rr = 0.0
    misses = []
    for query in queries:
        top = search_fn(query["query"], k)[:k]  # never trust search_fn to respect k
        total_recall += recall_at_k(top, query["gold"], k)
        total_rr += reciprocal_rank(top, query["gold"])
        if not set(query["gold"]).intersection(top):
            misses.append(query["id"])
    count = len(queries)
    if count == 0:
        return {"recall@k": 0.0, "mrr": 0.0, "misses": []}
    return {"recall@k": total_recall / count, "mrr": total_rr / count, "misses": misses}


# --------------------------------------------------------------------------
# 2. Reciprocal Rank Fusion
# --------------------------------------------------------------------------

def rrf_fuse(rankings, k=60):
    """Reciprocal Rank Fusion (Cormack, Clarke and Buettcher, 2009).

    - rankings: a list of ranked lists of doc ids (best first).
    - score(doc) = sum, over the lists that contain doc, of 1 / (k + rank),
      where rank is 1 for the first item of a list.
    - Return every doc id that appears in any list, once, sorted by score
      (highest first). Break ties by doc id (alphabetical order).

    Examples:
        rrf_fuse([["a", "b"], ["b", "c"]])  -> ["b", "a", "c"]
        rrf_fuse([["b", "a"], ["a", "b"]])  -> ["a", "b"]    (tie, broken by id)
        rrf_fuse([])                         -> []
    """
    # Fractions keep the sums exact, so two docs with the same ranks always tie
    # exactly and the tie is broken by id, whatever order the lists come in.
    scores = {}
    for ranking in rankings:
        seen = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:  # a doc counts once per list, at its best rank
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0) + Fraction(1, k + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


# --------------------------------------------------------------------------
# 3. Your retrieval pipeline
# --------------------------------------------------------------------------

def hybrid_search(query, top_k=5):
    """Your retrieval pipeline. Return up to top_k doc ids, best first.

    Must:
    - use both keyword_search and semantic_search, and fuse them with rrf_fuse;
    - never return a superseded document (metadata "status" == "superseded");
      whether you replace it with its current version or drop it is your call;
    - return unique ids from DOCUMENTS, at most top_k of them, and at least
      one whenever either retriever finds something;
    - return [] (not crash) for a query that matches nothing.

    Everything else is up to you. Be ready to explain each choice with numbers.

    Example:
        hybrid_search("can I work from home on Fridays?", top_k=3)
        -> a list of 3 current doc ids, best first

    Our pipeline: retrieve() below (fuse -> relevance gate -> top_k).
    The contract says "at least one whenever either retriever finds something",
    so when NO candidate passes the relevance threshold we still return the
    single best fused candidate. Callers that must be able to abstain ("I don't
    know") use retrieve() and its "confident" flag instead.
    """
    result = retrieve(query, top_k=top_k)
    if result["docs"]:
        return result["docs"]
    return result["candidates"][:1]


def current_version(doc_id):
    """Follow the superseded_by chain (v1 -> v2 -> v3) to the current document.

    Returns None if the chain ends in a superseded doc with no successor, or loops.
    """
    seen = set()
    while doc_id is not None and doc_id not in seen:
        seen.add(doc_id)
        metadata = DOCS_BY_ID[doc_id]["metadata"]
        if metadata["status"] != "superseded":
            return doc_id
        doc_id = metadata["superseded_by"]
    return None


def to_current_versions(ranking):
    """Replace every superseded doc by its current version, keeping its rank.

    If the current version is already higher in the list, the duplicate is
    dropped, so each doc keeps its BEST rank in this retriever's list.
    """
    result = []
    seen = set()
    for doc_id in ranking:
        current = current_version(doc_id)
        if current is not None and current not in seen:
            seen.add(current)
            result.append(current)
    return result


def fused_candidates(query, fetch_depth=FETCH_DEPTH):
    """Both retrievers -> current versions -> RRF. Every candidate, best first."""
    rankings = [
        to_current_versions(keyword_search(query, fetch_depth)),
        to_current_versions(semantic_search(query, fetch_depth)),
    ]
    return rrf_fuse(rankings, k=RRF_K)


def _hybrid(query, top_k, fetch_depth):
    """Fusion only, no relevance gate (used to measure the fetch depth)."""
    return fused_candidates(query, fetch_depth)[:top_k]


# --------------------------------------------------------------------------
# 4. Relevance score and threshold (see README.md)
# --------------------------------------------------------------------------
#
# RRF scores come from ranks only: the best match of a query that matches
# nothing well gets exactly the same RRF score as a perfect match. So the gate
# uses the retrievers' raw evidence, put on a 0..1 scale:
#
#   keyword evidence  = BM25 score / the highest BM25 score the query could
#                       reach (every query term at full saturation). Query
#                       words no document contains count in the maximum, so
#                       "dress code" only gets the share that "code" explains.
#   semantic evidence = cosine similarity of the concept vectors (already 0..1).
#   relevance         = max(keyword evidence, semantic evidence)
#
# max(): one retriever is enough evidence, because each one covers the other's
# blind spot (codes and names vs paraphrases). On our labelled data the sum and
# noisy-OR scored the same (AUC 0.83-0.86), so we kept the simplest one.
# A current document is scored with the best evidence of any of its versions:
# an old version matching the query proves the topic matches.

THRESHOLD_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "threshold.json")

# Used only if threshold.json is missing. calibration.py writes the real value.
DEFAULT_POLICY = {"version": "builtin-0", "threshold": 0.0, "relative": None}

_DOC_VECTORS = {}
for _doc in DOCUMENTS:
    _DOC_VECTORS[_doc["id"]] = retrievers.embed(_doc["title"] + " " + _doc["text"])

_VERSIONS = {}  # current doc id -> ids of every version of it (itself included)
for _doc in DOCUMENTS:
    _current = current_version(_doc["id"])
    if _current is not None:
        _VERSIONS.setdefault(_current, []).append(_doc["id"])


def load_policy(path=THRESHOLD_FILE):
    """The threshold policy in use: {"version", "threshold", "relative"}."""
    if not os.path.exists(path):
        return dict(DEFAULT_POLICY)
    with open(path, encoding="utf-8") as handle:
        stored = json.load(handle)
    return {"version": stored["version"],
            "threshold": float(stored["threshold"]),
            "relative": stored.get("relative")}


POLICY = load_policy()


def keyword_evidence(query_terms, doc_id):
    """BM25 score divided by the best score these query terms could ever reach."""
    best_possible = sum(retrievers._idf(term) for term in query_terms) * (retrievers.BM25_K1 + 1)
    if best_possible == 0:
        return 0.0
    return retrievers._bm25_score(query_terms, doc_id) / best_possible


def relevance(query, doc_id):
    """0..1 evidence that doc_id (a current doc) is about the query."""
    query_terms = retrievers.tokenize(query)
    query_vector = retrievers.embed(query)
    best = 0.0
    for version_id in _VERSIONS.get(doc_id, [doc_id]):
        best = max(best,
                   keyword_evidence(query_terms, version_id),
                   retrievers.cosine_similarity(query_vector, _DOC_VECTORS[version_id]))
    return best


def retrieve(query, top_k=5, policy=None, fetch_depth=FETCH_DEPTH):
    """Hybrid retrieval with the relevance gate. What the assistant should call.

    - candidates: every fused candidate, best first (RRF order).
    - Gate, THEN cut to top_k: a weak candidate dropped by the gate frees its
      slot for the next candidate that passes.
    - policy["threshold"]: absolute minimum relevance (calibrated).
    - policy["relative"] (optional, the dynamic mode): also drop docs scoring
      below relative x the best candidate's score, so the cut adapts per query.
    - confident: False when nothing passes; the assistant should then say it
      does not know instead of answering from weak context.
    - probe: the best candidate that did NOT pass. The feedback UI can sometimes
      ask about it, so feedback can also show when the threshold is too high.

    Returns {"docs", "confident", "scores", "cutoff", "candidates", "probe", "policy_version"}.
    """
    policy = POLICY if policy is None else policy
    candidates = fused_candidates(query, fetch_depth)
    scores = {}
    for doc_id in candidates:
        scores[doc_id] = relevance(query, doc_id)
    cutoff = policy["threshold"]
    if policy.get("relative") and scores:
        cutoff = max(cutoff, policy["relative"] * max(scores.values()))
    passed = [doc_id for doc_id in candidates if scores[doc_id] >= cutoff]
    rejected = [doc_id for doc_id in candidates if scores[doc_id] < cutoff]
    probe = None
    if rejected:
        probe = min(rejected, key=lambda doc_id: (-scores[doc_id], doc_id))
    return {"docs": passed[:top_k],
            "confident": bool(passed),
            "scores": scores,
            "cutoff": cutoff,
            "candidates": candidates,
            "probe": probe,
            "policy_version": policy["version"]}
