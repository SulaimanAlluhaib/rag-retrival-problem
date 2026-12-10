"""Our own eval set: a "lost user" asking things the knowledge base does NOT answer.

Every query here has no correct document, so ANY returned document is a false
positive: the LLM gets context that looks relevant and may answer from it
instead of saying "I don't know".

Question: does top_k (how many we return) and the fetch depth (how many we take
from each retriever before fusion) change how often that happens?

    python negative_eval.py
"""

import sys

from retrievers import keyword_search, semantic_search
from data import EVAL_QUERIES
import starter

# category -> queries. None of the 31 pages answers any of these.
NO_ANSWER_QUERIES = {
    # Nothing in the knowledge base is even close.
    "off_topic": [
        "what is on the canteen menu today",
        "how do I join the pension scheme",
        "is there a dress code",
        "when is the christmas party",
        "who is the CEO",
        "is there a shuttle bus from the station",
        "how do I apply for an internal job",
    ],
    # Shares words or concepts with a page, but that page does not answer it.
    "near_miss": [
        "what is the wifi password for guests",              # password -> IT-SEC-04
        "can I bring my dog to work on Fridays",             # work + Fridays -> remote policy
        "how do I book a meeting room for my team",          # book -> travel booking
        "can I expense a gym membership",                    # expense -> expense policy
        "who approves my promotion",                         # approves -> approval pages
        "how do I reset my voicemail on my desk phone",      # phone -> MFA / lost device
        "can my partner come to the office party",           # partner, office -> dependant leave
        "I lost my umbrella in the kitchen",                 # lost -> lost device / badge
    ],
    # The user does not know what to ask.
    "vague": [
        "help",
        "something is wrong",
        "I have a question about my work",
        "who should I ask",
    ],
    # Nothing the tokenizer or the concept dictionary knows.
    "gibberish": [
        "asdf qwer",
        "donde esta la cafeteria",
    ],
}

TOP_KS = (1, 3, 5, 10)
FETCH_DEPTHS = (5, 10, 15, 20)


def all_queries():
    rows = []
    for category, queries in NO_ANSWER_QUERIES.items():
        for query in queries:
            rows.append((category, query))
    return rows


def false_positive_stats(search_fn, top_k):
    """(share of no-answer queries with >= 1 result, mean results returned)."""
    rows = all_queries()
    with_results = 0
    total_returned = 0
    for _category, query in rows:
        returned = len(search_fn(query, top_k)[:top_k])
        total_returned += returned
        if returned:
            with_results += 1
    return with_results / len(rows), total_returned / len(rows)


def per_category(search_fn, top_k):
    """{category: (queries with >= 1 result, queries in category)}."""
    result = {}
    for category, queries in NO_ANSWER_QUERIES.items():
        hits = sum(1 for query in queries if search_fn(query, top_k)[:top_k])
        result[category] = (hits, len(queries))
    return result


def hybrid_at_depth(depth):
    def search(query, top_k):
        return starter._hybrid(query, top_k, fetch_depth=depth)
    search.__name__ = "hybrid(depth=%d)" % depth
    return search


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rows = all_queries()
    systems = [("keyword", keyword_search), ("semantic", semantic_search)]
    for depth in FETCH_DEPTHS:
        systems.append(("hybrid depth=%d" % depth, hybrid_at_depth(depth)))

    print("No-answer set: %d queries (%s)" % (len(rows), ", ".join(
        "%s %d" % (c, len(q)) for c, q in NO_ANSWER_QUERIES.items())))
    print()
    print("1. FALSE POSITIVES  (% of no-answer queries that get >= 1 doc  |  mean docs returned)")
    header = "%-20s" % "system" + "".join("   top_k=%-2d       " % k for k in TOP_KS)
    print(header)
    for name, fn in systems:
        cells = []
        for top_k in TOP_KS:
            share, mean = false_positive_stats(fn, top_k)
            cells.append("%5.0f%% | %4.1f docs" % (100 * share, mean))
        print("%-20s" % name + "   ".join(cells))

    print()
    print("2. PER CATEGORY at top_k=5  (queries that get >= 1 doc / queries)")
    print("%-20s" % "system" + "".join("%-12s" % c for c in NO_ANSWER_QUERIES))
    for name, fn in systems:
        stats = per_category(fn, 5)
        print("%-20s" % name + "".join("%-12s" % ("%d/%d" % stats[c]) for c in NO_ANSWER_QUERIES))

    print()
    print("3. THE OTHER SIDE: answerable queries (EVAL_QUERIES), hybrid only")
    print("%-20s %10s %8s   %s" % ("system", "recall@5", "MRR@5", "misses"))
    for name, fn in systems[2:]:
        result = starter.evaluate_retriever(fn, EVAL_QUERIES, k=5)
        print("%-20s %10.3f %8.3f   %s" % (name, result["recall@k"], result["mrr"],
                                           ", ".join(result["misses"]) or "-"))

    print()
    print("4. WHAT THE LOST USER GETS (hybrid, depth=%d, top_k=5)" % starter.FETCH_DEPTH)
    for category, query in rows:
        print("  %-10s %-46s -> %s" % (category, query, starter.hybrid_search(query, 5) or "[]"))


if __name__ == "__main__":
    main()
