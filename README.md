# Fixing retrieval in a RAG assistant

An internal HR/IT assistant answers employee questions from 31 company pages.
Users complain about two things:

1. it often says **"I don't know"**, and
2. it sometimes answers from an **old version** of a policy.

The logs show why: the right page is often missing from the top 5 retrieved
documents, so the LLM never sees it.

This repo contains a hybrid retrieval pipeline that fixes both problems. It also
adds a calibrated relevance threshold, so the assistant can abstain when nothing
relevant exists, and a feedback loop that keeps that threshold tuned in
production.

| | recall@5 | MRR@5 | superseded docs returned |
|---|---|---|---|
| keyword search (BM25) | 0.611 | 0.449 | 7 |
| semantic search | 0.611 | 0.491 | 9 |
| **hybrid pipeline (this repo)** | **0.944** | **0.664** | **0** |

---

## Quick start

Python 3.9+, standard library only.

```bash
python tests.py            # required contract: 8 test groups
python test_threshold.py   # threshold, calibration and feedback loop: 7 tests
python evaluate.py         # keyword vs semantic vs hybrid on the labelled eval set
python negative_eval.py    # false positives on questions the pages cannot answer
python calibration.py      # threshold sweep, chosen threshold, leave-one-out check
python calibration.py --write   # ... and write threshold.json
python feedback.py --demo  # feedback loop with simulated users (temporary files only)
```

On Windows, set `PYTHONIOENCODING=utf-8` before running `evaluate.py`, because
its report prints ✓/✗.

## Files

| file | what it is |
|---|---|
| `data.py` | the 31 pages (with version metadata) and 18 labelled eval queries. *Given, not edited.* |
| `retrievers.py` | the two existing retrievers: BM25 and a toy concept embedding. *Given, not edited.* |
| `tests.py`, `evaluate.py` | the required tests and the evaluation report. *Given, not edited.* |
| `starter.py` | **the solution**: metrics, RRF, `hybrid_search`, the relevance score and `retrieve()` |
| `negative_eval.py` | our "lost user" set: 21 questions no page answers |
| `calibration.py` | how the threshold is chosen and validated |
| `threshold.json` | the threshold in use, its version, the rule, metrics and history |
| `feedback.py` | the "Is this related?" feedback loop and the guarded recalibration |
| `test_threshold.py` | tests for the gate, the calibration rule and the feedback loop |

---

## 1. Analysis: what goes wrong today

**Chunking: none needed.** Pages average 30 tokens; the largest, `it-error-codes`,
has 82. Each page is already one topic. The two retrievers index whole pages
(`title + text`), and the index can't be changed. The only real chunking candidate
is `it-error-codes`, a list of 8 unrelated error codes, which BM25 penalises for
its length. In a real deployment it should be split into one chunk per code, with
the title repeated in each chunk.

**Titles get no special weight.** The title is simply glued in front of the text,
and titles make up about 12% of all tokens. They help with codes ("HR-12",
"IT-SEC-04"), but they also hurt. All three versions of `IT-SEC-04` share the same
title words, so BM25 picks the shortest page, which is the **2018 version**.

**Each retriever fails where the other succeeds:**

| failure | example queries | keyword rank / semantic rank of the gold doc |
|---|---|---|
| superseded version ranked #1 | q03, q04, q05, q07 | old version first in both |
| paraphrase ("salary" vs "Salaries", "install" vs "installed") | q04, q05, q09, q13, q14 | keyword misses, semantic ranks it 1–2 |
| codes and product names (TOIL, GlobalConnect, Egencia) | q11, q16, q17 | semantic returns nothing at all |
| both weak | q15, q18 | ranks 6–8 in both, outside the top 5 |

## 2. The pipeline

```
query (unchanged, no preprocessing)
  ├─ keyword_search(query, 10) ─┐
  └─ semantic_search(query, 10) ┤ each list: superseded doc → its current version
                                └─ rrf_fuse (k = 60) ─→ relevance gate ─→ top_k
```

1. **Take 10 from each retriever, not 5.** q15 and q18 only appear at ranks 6–8.
   Going to 15 or 20 changed nothing (see `negative_eval.py`).
2. **Replace superseded docs; don't drop them.** Follow `superseded_by` to the end
   of the chain (v1 → v2 → v3). The current version takes the best rank any of its
   versions had. Dropping old versions instead would lose the answer whenever only
   the old page matched the query's words (q04: "Fridays" appears only in v1).
3. **Reciprocal Rank Fusion** with exact fractions, so equal scores tie exactly and
   are broken by doc id.
4. **Relevance gate, then cut to top_k** (section 4). A weak candidate removed by
   the gate frees its slot for the next one. That is how q13 ("install Python")
   gets its page into the top 5.

## 3. Results

`evaluate.py` (its metrics are computed independently of ours, and our
`evaluate_retriever` matches them exactly):

| | recall@5 | MRR@5 | superseded | misses |
|---|---|---|---|---|
| keyword | 0.611 | 0.449 | 7 | q04 q05 q09 q13 q14 q15 q18 |
| semantic | 0.611 | 0.491 | 9 | q01 q02 q11 q15 q16 q17 q18 |
| hybrid, fusion only | 0.944 | 0.648 | 0 | q13 |
| **hybrid + threshold** | **0.944** | **0.664** | **0** | q16 |

- **Current policy at rank 1:** q03, q04, q05 and q07 now get the current policy
  first.
- **Found by neither baseline:** q15 and q18.
- **The remaining miss, q16** ("GlobalConnect won't start"): two of its three words
  appear in no page, and the semantic model knows none of them. Its gold page
  scores 0.095 on our relevance score, below the threshold, so it is gated out.

## 4. Relevance threshold

### Why RRF can't be the score

RRF scores only positions. The best match for "is there a dress code" gets exactly
the same RRF score as the best match for "VPN error 809". We measured this on 21
questions that no page answers (`negative_eval.py`):

| | top_k=1 | 3 | 5 | 10 |
|---|---|---|---|---|
| questions that get ≥1 doc | 62% | 62% | 62% | 62% |
| average docs returned | 0.6 | 1.7 | 2.6 | 3.9 |

**top_k decides how much junk comes back, not whether junk comes back.** Any word
shared with any page is enough to return something.

### The score

Both values below are on a 0–1 scale:

```
keyword evidence  = BM25(query, doc) / highest BM25 the query terms could reach
semantic evidence = cosine similarity of the concept vectors
relevance         = max(keyword evidence, semantic evidence), best over the doc's versions
```

- **Unknown query words count against the keyword evidence.** Words that appear
  in no page still count towards the maximum, so "dress code" only gets the share
  that "code" explains.
- **Why `max`:** one retriever is enough evidence, because each covers the other's
  blind spot. The sum and noisy-OR scored the same (AUC 0.83–0.86 on our labels),
  so we kept the simplest.

### Calibration (`calibration.py`)

**Labelled points:**
- **Positives:** the 19 gold docs found for the 18 answerable queries.
- **Negatives:** the 83 docs found for the 21 no-answer queries.
- **Left out:** non-gold docs for answerable queries. "Not gold" means "not needed
  for the answer", which is not the same as "unrelated".

**Rule:** take the threshold with the best **weighted balanced accuracy**,
`(2·TPR + TNR) / 3`, where TPR is the share of gold docs kept and TNR the share of
no-answer docs dropped. On ties, take the lower threshold. Candidate thresholds are
midpoints between neighbouring observed scores.

- **Balanced:** the 19 positives count as much as the 83 negatives.
- **Weight 2 on missed gold docs:** complaint #1 is "I don't know" too often, so
  dropping a relevant page is treated as twice as bad as keeping a weak one.
  Weights 1, 2 and 3 give the same threshold today; 2 was the most stable in
  leave-one-out.

**Result: threshold = 0.2236.** 94.7% of gold docs pass and 66.3% of no-answer
docs are dropped.

| policy | strict recall@5 | strict MRR@5 | no-answer queries abstained | docs per answerable query |
|---|---|---|---|---|
| no gate | 0.944 | 0.648 | 38% | 4.9 |
| **static threshold 0.2236** | **0.944** | **0.664** | **52%** | **3.7** |
| static + relative 0.40 | 0.889 | 0.645 | 52% | 3.1 |
| static + relative 0.50 | 0.778 | 0.644 | 52% | 2.4 |

*Strict* means an abstention counts as a miss.

**Abstentions by category:** off-topic 6/7, vague 3/4, gibberish 2/2,
near-miss **0/8**. Near-misses such as "what is the wifi password for guests" score
as high as real answers; section 7 covers what to do about them.

**Overfitting check (leave one query out).** Calibrate without one query, then
test on it:
- 16/18 held-out answerable queries keep their gold docs;
- 11/21 held-out no-answer queries are correctly abstained;
- the threshold ranged from 0.221 to 0.250 across folds.

With only 39 labelled queries, treat 0.2236 as a well-founded starting point, not
a final value. That is what the feedback loop is for.

### Static and dynamic modes

The policy lives in `threshold.json`. `starter.py` loads it at import time, and
falls back to no gate if the file is missing.

```json
{"version": "base-1", "threshold": 0.2236, "relative": null, ...}
```

- **static** (`relative: null`, the default): one calibrated cut for every query.
- **dynamic per query** (`relative: 0.4`, for example): also drop docs that score
  below `relative × the best candidate's score`, so the cut adapts to each query.
  It is available but **off by default**: on this data it only cost recall (table
  above).
- **dynamic over time**: the feedback loop (section 5) recalibrates the threshold
  from real users.

### API

```python
from starter import retrieve, hybrid_search

result = retrieve("can I work from home on Fridays?", top_k=5)
result["docs"]        # current doc ids that passed the gate, best first -> send to the LLM
result["confident"]   # False -> answer "I don't know" instead of using weak context
result["scores"]      # relevance of every candidate
result["probe"]       # best candidate that did NOT pass (for the feedback pop-up)
result["policy_version"]

hybrid_search(query, top_k)  # required contract: always ≥1 doc if anything matched
```

The assignment requires `hybrid_search` to return at least one doc whenever either
retriever finds something. When nothing passes the gate, it therefore returns the
single best candidate. **The assistant itself should call `retrieve()`** and use
`confident` to decide whether to answer.

---

## 5. Feedback loop: "Is this related?"

### What the user sees

Under each answer the assistant lists the pages it used. Each page has a small
pop-up:

```
Sources:  Hybrid Working Policy (2024)    Is this related to your question?  [Yes] [No]
```

Two kinds of page can be asked about:

- **result:** pages that passed the gate and were sent to the LLM.
- **probe:** in about 10% of answers (`PROBE_RATE`), the UI also asks about
  `result["probe"]`, the best page that was **not** used. Without probes, users
  only ever see pages above the threshold, so the data could never show that the
  threshold is too high.

### What the dev team sends

One event per click:

```python
from starter import retrieve
from feedback import make_event, record_feedback

result = retrieve(question)                      # the same call that produced the answer
event = make_event(question, result, doc_id, related=True, shown_as="result")  # or "probe"
record_feedback(event)                           # appends one JSON line to feedback.jsonl
```

Event schema (`make_event` validates the doc id, the `related` bool and
`shown_as`):

```json
{"ts": "2026-12-10T09:00:00+00:00", "query": "can I work from home on Fridays?",
 "doc_id": "hr-remote-v2", "related": true, "shown_as": "result", "rank": 1,
 "score": 0.77, "cutoff": 0.2236, "policy_version": "base-1"}
```

- **Don't log who clicked.** The event needs no user id.
- **The question text can contain personal data.** Apply the same retention rules
  as the chat logs. `feedback.jsonl` is in `.gitignore`.
- **A web service only needs one endpoint** that calls `make_event` and
  `record_feedback`. For multiple servers, replace the JSONL file with a table that
  has the same fields.

### Recalibration job

Run `python feedback.py` on a schedule (nightly, for example). `recalibrate()`:

1. **Counts votes, not clicks.** It keeps one majority vote per (question, page)
   and drops ties, so one user clicking "No" fifty times counts once.
2. **Waits for data.** It does nothing until there are at least **30** votes
   (`MIN_EVENTS`).
3. **Applies the same rule as the first calibration** to the labelled sets plus
   the feedback. Scores are recomputed, so old events still count if the scoring
   code changes.
4. **Moves slowly.** The threshold moves at most **0.05 per run** (`MAX_STEP`).
5. **Regression gate.** It rejects any change that would drop strict recall@5 on
   the gold eval set by more than 0.06 (about 1 of 18 queries).
6. **Keeps a history.** It writes `threshold.json` with a new version
   (`feedback-N`) and appends the old version to `history`, so a rollback is a
   one-line edit. Every logged event carries the `policy_version` it was shown
   under.

Demo (`python feedback.py --demo`, simulated users, temporary files):

```
A. a single vote: only 1 votes, need 30
B. threshold mis-set too high (0.40), honest users:
   0.40 -> 0.35 -> 0.30 -> 0.25 -> 0.2236 (capped steps), recall@5 0.611 -> 0.944
C. users say No to everything: threshold stays at 0.2236; the gold labels outweigh blanket No votes
```

`test_threshold.py` also tests the step cap and the regression gate directly.

---

## 6. Design decisions

| decision | why |
|---|---|
| no chunking | pages are already one topic each, and the index is fixed |
| no query preprocessing | kept out of scope on purpose, so every gain comes from fusion, version handling and the gate |
| top 10 per retriever | recovers q15 and q18; 15 or 20 add nothing |
| replace superseded docs instead of dropping them | keeps the evidence from old versions and returns the current policy |
| `max` of the two evidences | either retriever alone is enough evidence; alternatives were no better |
| weighted balanced accuracy, weight 2 | balances classes of different size; favours answering, as complaint #1 asks |
| gate before top_k | junk removed by the gate frees slots for real answers (fixed q13) |
| relative cut off by default | measured: it only cost recall here |
| guarded recalibration | needs enough votes, moves in small steps, never loses gold recall, can roll back |

## 7. Limitations and next steps

- **Near-misses can't be caught by retrieval scores.** "Wifi password for guests"
  matches the password policy as strongly as a real question would. The next step
  is a check at answer time (does the retrieved text actually answer the
  question?) or a cross-encoder reranker. Pop-up feedback on those pages is
  exactly the data either would need.
- **q16 is lost by the gate.** A question made mostly of words the pages don't
  contain gets a low keyword score even when its one known word is decisive.
  Weighting the keyword evidence by IDF coverage, or a better embedding model,
  would help.
- **39 labelled queries is a small set.** The threshold moved 0.221–0.250 across
  leave-one-out folds. Extend both eval sets with real logged questions as they
  come in.
- **The relevance score uses two private helpers in `retrievers.py`** (`_bm25_score`
  and `_idf`), because the retrievers return ids only. A production retriever
  should return its scores.
