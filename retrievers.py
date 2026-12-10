"""The two retrievers the assistant uses today. Read them; do not edit them.

Both take a query string and return a ranked list of document ids, best first,
at most `top_k` long. Documents that score 0 are not returned, so a list can be
shorter than top_k (or empty). Ties are broken by document id, so results are
deterministic.

Both retrievers ignore document metadata: they will happily return an old,
superseded version of a policy.

keyword_search(query, top_k)
    BM25 over title + text. Matches exact tokens (no stemming), so it is good
    at codes and identifiers ("HR-12", "809") and bad at paraphrases
    ("install" does not match "installed").

semantic_search(query, top_k)
    A toy, deterministic stand-in for an embedding model. Each word is mapped
    to a concept with a hand-made dictionary (CONCEPTS below); a text becomes a
    vector of concept counts; documents are ranked by cosine similarity to the
    query. Good at paraphrases ("work from home" ~ "remote"), but, like real
    embedding models, weak on codes, numbers, product names and internal
    acronyms: words that are not in the dictionary are simply ignored.
"""

import math
import re

from data import DOCUMENTS


# --------------------------------------------------------------------------
# Tokenisation (shared by both retrievers)
# --------------------------------------------------------------------------

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "get", "has", "have", "how", "i", "if", "in", "into", "is", "it",
    "its", "me", "my", "of", "on", "or", "our", "s", "so", "t", "the", "their",
    "them", "they", "this", "to", "up", "was", "we", "what", "when", "where",
    "which", "who", "will", "with", "you", "your",
}


def tokenize(text):
    """Lowercase word tokens without stopwords.

    Hyphenated codes stay one token: "Form HR-12" -> ["form", "hr-12"].
    """
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    kept = []
    for token in tokens:
        if token not in STOPWORDS:
            kept.append(token)
    return kept


def _document_text(doc):
    return doc["title"] + " " + doc["text"]


def _rank_by_score(scores, top_k):
    """scores: {doc_id: score}. Highest score first, ties by doc id, zeros dropped."""
    scored = []
    for doc_id, score in scores.items():
        if score > 0:
            scored.append((-score, doc_id))
    scored.sort()
    ranked_ids = []
    for _negative_score, doc_id in scored[:top_k]:
        ranked_ids.append(doc_id)
    return ranked_ids


# --------------------------------------------------------------------------
# Keyword retriever: BM25
# --------------------------------------------------------------------------

BM25_K1 = 1.5   # how quickly repeated terms stop adding score
BM25_B = 0.75   # how strongly long documents are penalised

_DOC_TOKENS = {}  # doc id -> list of tokens
for _doc in DOCUMENTS:
    _DOC_TOKENS[_doc["id"]] = tokenize(_document_text(_doc))

_AVERAGE_LENGTH = sum(len(tokens) for tokens in _DOC_TOKENS.values()) / len(_DOC_TOKENS)

_DOC_FREQUENCY = {}  # term -> number of documents that contain it
for _tokens in _DOC_TOKENS.values():
    for _term in set(_tokens):
        _DOC_FREQUENCY[_term] = _DOC_FREQUENCY.get(_term, 0) + 1


def _idf(term):
    """Rare terms are worth more than common ones."""
    number_of_docs = len(_DOC_TOKENS)
    docs_with_term = _DOC_FREQUENCY.get(term, 0)
    return math.log(1 + (number_of_docs - docs_with_term + 0.5) / (docs_with_term + 0.5))


def _bm25_score(query_terms, doc_id):
    doc_tokens = _DOC_TOKENS[doc_id]
    length_ratio = len(doc_tokens) / _AVERAGE_LENGTH
    score = 0.0
    for term in query_terms:
        term_count = doc_tokens.count(term)
        if term_count == 0:
            continue
        length_norm = 1 - BM25_B + BM25_B * length_ratio
        saturation = term_count * (BM25_K1 + 1) / (term_count + BM25_K1 * length_norm)
        score += _idf(term) * saturation
    return score


def keyword_search(query, top_k=5):
    """BM25 ranking of all documents for `query`. Returns up to top_k doc ids."""
    query_terms = tokenize(query)
    scores = {}
    for doc_id in _DOC_TOKENS:
        scores[doc_id] = _bm25_score(query_terms, doc_id)
    return _rank_by_score(scores, top_k)


# --------------------------------------------------------------------------
# "Semantic" retriever: concept vectors + cosine similarity
# --------------------------------------------------------------------------

# concept -> words that express it. Each word belongs to exactly one concept.
CONCEPTS = {
    "remote_work": ["remote", "remotely", "home", "telework", "hybrid", "wfh", "workstation"],
    "office": ["office", "onsite", "building", "floor", "reception", "premises"],
    "weekday": ["monday", "mondays", "tuesday", "tuesdays", "wednesday", "wednesdays",
                "thursday", "thursdays", "friday", "fridays", "saturday", "saturdays",
                "sunday", "sundays", "weekend", "weekends", "weekday", "weekdays"],
    "time_off": ["leave", "vacation", "holiday", "holidays", "absence", "off", "pto", "lieu"],
    "family": ["baby", "child", "children", "kid", "kids", "son", "daughter", "born", "birth",
               "adoption", "adopted", "parent", "parental", "paternity", "maternity",
               "caregiver", "father", "mother", "dad", "dads", "mum", "mom", "newborn",
               "dependant", "dependants", "partner"],
    "illness": ["ill", "sick", "sickness", "illness", "flu", "doctor", "medical"],
    "pay": ["pay", "payday", "paid", "salary", "salaries", "payroll", "payslip", "payslips",
            "payment", "wage", "wages", "bonus", "rate"],
    "expenses": ["expense", "expenses", "receipt", "receipts", "claim", "claims", "claimed",
                 "reimbursed", "reimbursement", "allowance", "spending"],
    "travel": ["travel", "trip", "trips", "hotel", "hotels", "flight", "flights", "airport",
               "night", "abroad", "business"],
    "password": ["password", "passwords", "passphrase", "credentials", "username", "login"],
    "security": ["security", "secure", "suspicious", "phish", "phishing", "scam", "exposed",
                 "compromised", "hacked", "police"],
    "mfa": ["mfa", "authenticator", "authentication", "multi-factor", "2fa"],
    "vpn": ["vpn", "tunnel", "tunnelling", "protocol"],
    "network": ["network", "networks", "wifi", "wi-fi", "internet", "connection", "connect",
                "connecting", "server"],
    "device": ["laptop", "laptops", "computer", "computers", "pc", "phone", "tablet", "device",
               "devices", "hardware", "monitor", "headset", "equipment", "accessories"],
    "loss": ["lost", "stolen", "theft", "thefts", "missing", "wiped", "wipe"],
    "software": ["software", "install", "installed", "installing", "application",
                 "applications", "app", "apps", "program", "programs", "tool", "tools"],
    "problem": ["error", "errors", "problem", "problems", "issue", "issues", "broken",
                "failed", "fails", "jams", "stopped", "stops"],
    "email": ["email", "emails", "outlook", "mail", "inbox", "attachments", "links", "link"],
    "printing": ["print", "printer", "printers", "printing", "scan", "scans", "scanning",
                 "toner"],
    "access_badge": ["badge", "badges", "door", "doors", "access", "visitors", "escorted"],
    "paperwork": ["form", "forms", "submit", "submitted", "request", "requests", "portal",
                  "ticket", "tickets"],
    "approval": ["approve", "approves", "approved", "approval", "agreed", "exception"],
    "new_hire": ["new", "starter", "starters", "joining", "joiner", "onboarding", "hire",
                 "hiring", "probation", "recruit"],
    "personal_data": ["address", "name", "details", "bank", "contact", "profile"],
    "complaint": ["bullying", "bullied", "harassment", "harassed", "discrimination",
                  "grievance", "complaint", "concern", "concerns", "retaliation", "speak"],
    "overtime": ["overtime", "hourly", "extra", "hours"],
    "duration": ["days", "weeks", "months", "year", "years", "within", "deadline", "late",
                 "often", "every", "daily"],
    "parking": ["parking", "park", "car", "bike", "bicycle"],
    "manager": ["manager", "managers", "boss", "supervisor", "team", "line"],
    "work": ["work", "works", "working", "worked", "job", "staff", "employee", "employees",
             "colleague", "colleagues", "company"],
}

WORD_TO_CONCEPT = {}
for _concept, _words in CONCEPTS.items():
    for _word in _words:
        WORD_TO_CONCEPT[_word] = _concept


def embed(text):
    """Toy embedding: {concept: count}. Words not in CONCEPTS are ignored."""
    vector = {}
    for token in tokenize(text):
        concept = WORD_TO_CONCEPT.get(token)
        if concept is not None:
            vector[concept] = vector.get(concept, 0) + 1
    return vector


def cosine_similarity(vector_a, vector_b):
    dot_product = 0.0
    for concept, count in vector_a.items():
        dot_product += count * vector_b.get(concept, 0)
    norm_a = math.sqrt(sum(count * count for count in vector_a.values()))
    norm_b = math.sqrt(sum(count * count for count in vector_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


_DOC_VECTORS = {}  # doc id -> concept vector
for _doc in DOCUMENTS:
    _DOC_VECTORS[_doc["id"]] = embed(_document_text(_doc))


def semantic_search(query, top_k=5):
    """Cosine-similarity ranking over concept vectors. Returns up to top_k doc ids."""
    query_vector = embed(query)
    scores = {}
    for doc_id, doc_vector in _DOC_VECTORS.items():
        scores[doc_id] = cosine_similarity(query_vector, doc_vector)
    return _rank_by_score(scores, top_k)
