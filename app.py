"""
IR Assignment 1 - End-to-End Information Retrieval System
Course: Information Retrieval (AIMLCZG537 / DSECLZG537)

This Streamlit application demonstrates:
1. Dataset upload and document preview
2. Text preprocessing with tokenization, lowercasing, stop-word removal, hyphen handling,
   stemming, lemmatization, and inverted index creation
3. Stemming vs lemmatization comparison using retrieval-quality proxy metrics
4. Phrase query processing using biword index and positional index
5. Dictionary search using Binary Search Tree and B-Tree
6. Tolerant retrieval using edit-distance spelling correction and wildcard matching
7. Final inference and discussion for the report

Run command:
    streamlit run app.py
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd
import streamlit as st

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.metrics.distance import edit_distance
    from nltk.stem import PorterStemmer, WordNetLemmatizer
    from nltk.tokenize import word_tokenize
except Exception:  # pragma: no cover - handled inside app
    nltk = None
    stopwords = None
    edit_distance = None
    PorterStemmer = None
    WordNetLemmatizer = None
    word_tokenize = None


# -----------------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------------
st.set_page_config(layout="wide", page_title="IR Assignment 1")
st.title("End-to-End Information Retrieval System")
st.markdown(
    "This application implements preprocessing, indexing, phrase querying, "
    "dictionary search, and tolerant retrieval through a Streamlit front end."
)


# -----------------------------------------------------------------------------
# NLTK setup and fallback tokenization
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def setup_nltk() -> Tuple[Set[str], object, object]:
    """Download/load NLTK resources and return stop words, stemmer, lemmatizer.

    The fallback keeps the app usable even if the environment has restricted internet.
    """
    fallback_stopwords = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
        "to", "was", "were", "will", "with", "this", "these", "those", "or",
        "but", "not", "have", "had", "they", "their", "you", "your", "we", "our",
    }

    if nltk is None:
        return fallback_stopwords, None, None

    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(package, quiet=True)
            except Exception:
                pass

    try:
        stop_words = set(stopwords.words("english"))
    except Exception:
        stop_words = fallback_stopwords

    try:
        stemmer = PorterStemmer()
    except Exception:
        stemmer = None

    try:
        lemmatizer = WordNetLemmatizer()
    except Exception:
        lemmatizer = None

    return stop_words, stemmer, lemmatizer


STOP_WORDS, STEMMER, LEMMATIZER = setup_nltk()


def regex_tokenize(text: str) -> List[str]:
    """Simple tokenizer fallback that keeps only alphanumeric word tokens."""
    return re.findall(r"[A-Za-z0-9]+", text)


def tokenize_text(text: str) -> List[str]:
    """Tokenize text using NLTK if available; fallback to regex tokenization."""
    if nltk is not None and word_tokenize is not None:
        try:
            return [token for token in word_tokenize(text)]
        except Exception:
            return regex_tokenize(text)
    return regex_tokenize(text)


# -----------------------------------------------------------------------------
# Preprocessing helpers
# -----------------------------------------------------------------------------
def normalize_text(text: str, lowercase: bool = True, hyphen_mode: str = "split") -> str:
    """Normalize text using lowercasing and configurable hyphen handling."""
    text = str(text)
    if lowercase:
        text = text.lower()

    if hyphen_mode == "split":
        text = re.sub(r"[-‐‑‒–—―]", " ", text)
    elif hyphen_mode == "remove":
        text = re.sub(r"[-‐‑‒–—―]", "", text)
    # hyphen_mode == "keep" leaves the text unchanged

    return text


def preprocess_tokens(
    text: str,
    lowercase: bool = True,
    hyphen_mode: str = "split",
    remove_stopwords: bool = True,
    method: str = "none",
) -> List[str]:
    """Return cleaned tokens after selected preprocessing method."""
    normalized = normalize_text(text, lowercase=lowercase, hyphen_mode=hyphen_mode)
    tokens = tokenize_text(normalized)
    tokens = [t.lower() if lowercase else t for t in tokens]
    tokens = [t for t in tokens if re.fullmatch(r"[A-Za-z0-9]+", t)]

    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]

    if method == "stemming" and STEMMER is not None:
        tokens = [STEMMER.stem(t) for t in tokens]
    elif method == "lemmatization" and LEMMATIZER is not None:
        tokens = [LEMMATIZER.lemmatize(t) for t in tokens]

    return tokens


def build_inverted_index(tokenized_docs: Sequence[Sequence[str]]) -> Dict[str, List[int]]:
    """Build inverted index: term -> sorted list of document IDs."""
    index: Dict[str, Set[int]] = {}
    for doc_id, tokens in enumerate(tokenized_docs):
        for term in set(tokens):
            index.setdefault(term, set()).add(doc_id)
    return {term: sorted(doc_ids) for term, doc_ids in sorted(index.items())}


def search_and_query(query: str, inverted_index: Dict[str, List[int]]) -> List[int]:
    """Boolean AND retrieval over an inverted index."""
    terms = regex_tokenize(query.lower())
    if not terms:
        return []

    postings: List[Set[int]] = []
    for term in terms:
        postings.append(set(inverted_index.get(term, [])))

    if not postings:
        return []
    result = set.intersection(*postings) if all(postings) else set()
    return sorted(result)


def get_snippets(documents: Sequence[str], doc_ids: Sequence[int], max_docs: int = 5) -> pd.DataFrame:
    """Return a dataframe of document IDs and short snippets."""
    rows = []
    for doc_id in list(doc_ids)[:max_docs]:
        snippet = documents[doc_id].replace("\n", " ")[:280]
        rows.append({"Doc ID": doc_id, "Snippet": snippet + ("..." if len(documents[doc_id]) > 280 else "")})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def prepare_indexes(
    documents_tuple: Tuple[str, ...],
    lowercase: bool,
    hyphen_mode: str,
    remove_stopwords: bool,
) -> Dict[str, object]:
    """Build all indexes required by the application."""
    docs = list(documents_tuple)

    tokens_none = [
        preprocess_tokens(d, lowercase, hyphen_mode, remove_stopwords, method="none") for d in docs
    ]
    tokens_stem = [
        preprocess_tokens(d, lowercase, hyphen_mode, remove_stopwords, method="stemming") for d in docs
    ]
    tokens_lemma = [
        preprocess_tokens(d, lowercase, hyphen_mode, remove_stopwords, method="lemmatization") for d in docs
    ]

    inverted_none = build_inverted_index(tokens_none)
    inverted_stem = build_inverted_index(tokens_stem)
    inverted_lemma = build_inverted_index(tokens_lemma)

    phrase_tokens = [
        preprocess_tokens(d, lowercase=True, hyphen_mode="split", remove_stopwords=False, method="none")
        for d in docs
    ]
    biword_index, positional_index = build_phrase_indexes(phrase_tokens)

    return {
        "tokens_none": tokens_none,
        "tokens_stem": tokens_stem,
        "tokens_lemma": tokens_lemma,
        "inverted_none": inverted_none,
        "inverted_stem": inverted_stem,
        "inverted_lemma": inverted_lemma,
        "phrase_tokens": phrase_tokens,
        "biword_index": biword_index,
        "positional_index": positional_index,
    }


# -----------------------------------------------------------------------------
# Phrase query helpers
# -----------------------------------------------------------------------------
def build_phrase_indexes(
    tokenized_docs: Sequence[Sequence[str]],
) -> Tuple[Dict[str, List[int]], Dict[str, Dict[int, List[int]]]]:
    """Build biword and positional indexes."""
    biword_index: Dict[str, Set[int]] = {}
    positional_index: Dict[str, Dict[int, List[int]]] = {}

    for doc_id, tokens in enumerate(tokenized_docs):
        for i in range(len(tokens) - 1):
            biword = f"{tokens[i]} {tokens[i + 1]}"
            biword_index.setdefault(biword, set()).add(doc_id)

        for pos, term in enumerate(tokens):
            positional_index.setdefault(term, {}).setdefault(doc_id, []).append(pos)

    return (
        {k: sorted(v) for k, v in sorted(biword_index.items())},
        {term: {doc: positions for doc, positions in postings.items()} for term, postings in sorted(positional_index.items())},
    )


def biword_phrase_search(query_tokens: List[str], biword_index: Dict[str, List[int]]) -> List[int]:
    """Search phrase using biword index by intersecting adjacent biword postings."""
    if len(query_tokens) < 2:
        return []

    biwords = [f"{query_tokens[i]} {query_tokens[i + 1]}" for i in range(len(query_tokens) - 1)]
    posting_sets = [set(biword_index.get(b, [])) for b in biwords]
    if not posting_sets or not all(posting_sets):
        return []
    return sorted(set.intersection(*posting_sets))


def positional_phrase_search(query_tokens: List[str], positional_index: Dict[str, Dict[int, List[int]]]) -> List[int]:
    """Search exact phrase using positional index."""
    if not query_tokens:
        return []
    if any(term not in positional_index for term in query_tokens):
        return []

    common_docs = set(positional_index[query_tokens[0]].keys())
    for term in query_tokens[1:]:
        common_docs &= set(positional_index[term].keys())

    results = []
    for doc_id in common_docs:
        first_positions = positional_index[query_tokens[0]][doc_id]
        for start_pos in first_positions:
            matched = True
            for offset, term in enumerate(query_tokens[1:], start=1):
                if start_pos + offset not in positional_index[term][doc_id]:
                    matched = False
                    break
            if matched:
                results.append(doc_id)
                break

    return sorted(results)


# -----------------------------------------------------------------------------
# Dictionary search data structures: BST and B-Tree
# -----------------------------------------------------------------------------
@dataclass
class BSTNode:
    key: str
    postings: List[int]
    left: Optional["BSTNode"] = None
    right: Optional["BSTNode"] = None


class BinarySearchTree:
    """Simple iterative Binary Search Tree for dictionary term lookup."""

    def __init__(self) -> None:
        self.root: Optional[BSTNode] = None

    def insert(self, key: str, postings: List[int]) -> None:
        if self.root is None:
            self.root = BSTNode(key, postings)
            return

        current = self.root
        while True:
            if key == current.key:
                current.postings = postings
                return
            if key < current.key:
                if current.left is None:
                    current.left = BSTNode(key, postings)
                    return
                current = current.left
            else:
                if current.right is None:
                    current.right = BSTNode(key, postings)
                    return
                current = current.right

    def search(self, key: str) -> Optional[List[int]]:
        current = self.root
        while current is not None:
            if key == current.key:
                return current.postings
            if key < current.key:
                current = current.left
            else:
                current = current.right
        return None


class BTreeNode:
    """Node used by BTree."""

    def __init__(self, leaf: bool = True) -> None:
        self.leaf = leaf
        self.keys: List[str] = []
        self.values: List[List[int]] = []
        self.children: List["BTreeNode"] = []


class BTree:
    """Small educational B-Tree implementation for dictionary lookup.

    min_degree controls node capacity. Each node can contain up to 2t - 1 keys.
    """

    def __init__(self, min_degree: int = 8) -> None:
        if min_degree < 2:
            raise ValueError("B-Tree min_degree must be >= 2")
        self.t = min_degree
        self.root = BTreeNode(leaf=True)

    def search(self, key: str, node: Optional[BTreeNode] = None) -> Optional[List[int]]:
        if node is None:
            node = self.root

        i = 0
        while i < len(node.keys) and key > node.keys[i]:
            i += 1

        if i < len(node.keys) and key == node.keys[i]:
            return node.values[i]

        if node.leaf:
            return None

        return self.search(key, node.children[i])

    def insert(self, key: str, value: List[int]) -> None:
        root = self.root
        if len(root.keys) == (2 * self.t - 1):
            new_root = BTreeNode(leaf=False)
            new_root.children.append(root)
            self._split_child(new_root, 0)
            self.root = new_root
            self._insert_non_full(new_root, key, value)
        else:
            self._insert_non_full(root, key, value)

    def _split_child(self, parent: BTreeNode, index: int) -> None:
        t = self.t
        full_child = parent.children[index]
        new_child = BTreeNode(leaf=full_child.leaf)

        median_key = full_child.keys[t - 1]
        median_value = full_child.values[t - 1]

        new_child.keys = full_child.keys[t:]
        new_child.values = full_child.values[t:]
        full_child.keys = full_child.keys[: t - 1]
        full_child.values = full_child.values[: t - 1]

        if not full_child.leaf:
            new_child.children = full_child.children[t:]
            full_child.children = full_child.children[:t]

        parent.children.insert(index + 1, new_child)
        parent.keys.insert(index, median_key)
        parent.values.insert(index, median_value)

    def _insert_non_full(self, node: BTreeNode, key: str, value: List[int]) -> None:
        i = len(node.keys) - 1

        if node.leaf:
            # Update existing key if present
            for existing_idx, existing_key in enumerate(node.keys):
                if existing_key == key:
                    node.values[existing_idx] = value
                    return

            node.keys.append("")
            node.values.append([])
            while i >= 0 and key < node.keys[i]:
                node.keys[i + 1] = node.keys[i]
                node.values[i + 1] = node.values[i]
                i -= 1
            node.keys[i + 1] = key
            node.values[i + 1] = value
        else:
            while i >= 0 and key < node.keys[i]:
                i -= 1
            i += 1

            if len(node.children[i].keys) == (2 * self.t - 1):
                self._split_child(node, i)
                if key > node.keys[i]:
                    i += 1
                elif key == node.keys[i]:
                    node.values[i] = value
                    return

            self._insert_non_full(node.children[i], key, value)


@st.cache_resource(show_spinner=False)
def build_dictionary_structures(index_items: Tuple[Tuple[str, Tuple[int, ...]], ...]) -> Tuple[BinarySearchTree, BTree]:
    """Build BST and B-Tree from inverted index items."""
    bst = BinarySearchTree()
    btree = BTree(min_degree=8)

    # Deterministic insertion order. This keeps experiments reproducible.
    for term, postings_tuple in index_items:
        postings = list(postings_tuple)
        bst.insert(term, postings)
        btree.insert(term, postings)

    return bst, btree


def time_lookup(structure, query: str, repeat: int = 1000) -> Tuple[bool, float, float, List[int]]:
    """Measure dictionary lookup time and posting-list retrieval time."""
    start = time.perf_counter()
    result = None
    for _ in range(repeat):
        result = structure.search(query)
    lookup_time = (time.perf_counter() - start) / repeat

    start = time.perf_counter()
    postings = result if result is not None else []
    for _ in range(repeat):
        _ = list(postings)
    retrieval_time = (time.perf_counter() - start) / repeat

    return result is not None, lookup_time, retrieval_time, list(postings)


# -----------------------------------------------------------------------------
# Tolerant retrieval helpers
# -----------------------------------------------------------------------------
def wildcard_to_regex(pattern: str) -> re.Pattern:
    """Convert wildcard pattern with * and ? to a regex."""
    escaped = re.escape(pattern.lower())
    escaped = escaped.replace(r"\*", ".*").replace(r"\?", ".")
    return re.compile(f"^{escaped}$")


def find_wildcard_matches(pattern: str, vocab: Sequence[str], max_terms: int = 20) -> List[str]:
    regex = wildcard_to_regex(pattern)
    return [term for term in vocab if regex.match(term)][:max_terms]


def correction_suggestions(query: str, vocab: Sequence[str], max_terms: int = 5) -> List[Tuple[str, int]]:
    """Return closest vocabulary terms based on edit distance."""
    query = query.lower().strip()
    if not query:
        return []

    scored = []
    for term in vocab:
        if abs(len(term) - len(query)) > 4:
            continue
        if edit_distance is not None:
            dist = edit_distance(query, term)
        else:
            dist = levenshtein_distance(query, term)
        scored.append((term, dist))
    scored.sort(key=lambda x: (x[1], x[0]))
    return scored[:max_terms]


def levenshtein_distance(a: str, b: str) -> int:
    """Fallback Levenshtein distance implementation."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            insert_cost = current[j - 1] + 1
            delete_cost = previous[j] + 1
            replace_cost = previous[j - 1] + (0 if ca == cb else 1)
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]


def union_postings(terms: Sequence[str], inverted_index: Dict[str, List[int]]) -> List[int]:
    doc_ids: Set[int] = set()
    for term in terms:
        doc_ids.update(inverted_index.get(term, []))
    return sorted(doc_ids)


# -----------------------------------------------------------------------------
# Sample dataset
# -----------------------------------------------------------------------------
def make_sample_dataset() -> pd.DataFrame:
    """Small built-in dataset for demonstration if no file is uploaded."""
    rows = [
        ("business", "The stock market moved higher after technology shares recovered from a weak start."),
        ("business", "Government policy on inflation influenced investor confidence in the economy."),
        ("business", "Banking leaders discussed interest rates, consumer spending, and economic growth."),
        ("technology", "Artificial intelligence systems are changing software development and data analysis."),
        ("technology", "Cyber security experts warned companies about cloud platform vulnerabilities."),
        ("technology", "Mobile phone makers launched new devices with better battery life and cameras."),
        ("sports", "The football team won the final match after a dramatic second half comeback."),
        ("sports", "Cricket fans celebrated after the captain scored a century in the tournament."),
        ("sports", "Tennis players prepared for the grand slam event with high intensity training."),
        ("politics", "The prime minister announced a new education reform during the parliament session."),
        ("politics", "Election campaign speeches focused on jobs, healthcare, and public transport."),
        ("politics", "Local government officials debated environmental policy and urban planning."),
        ("health", "Doctors recommended regular exercise, balanced diet, and early health screening."),
        ("health", "Medical researchers reported progress in vaccine development and clinical trials."),
        ("entertainment", "The film festival opened with a documentary about music and cultural history."),
        ("entertainment", "Streaming platforms released several comedy shows and drama series this month."),
        ("science", "Space scientists studied images from a telescope observing distant galaxies."),
        ("science", "Climate researchers measured changes in sea level and global temperature."),
        ("business", "Small-business owners adopted digital payment systems to improve customer service."),
        ("technology", "State-of-the-art language models can support search engines and retrieval systems."),
    ]
    return pd.DataFrame(rows, columns=["category", "text"])


# -----------------------------------------------------------------------------
# Sidebar: input and preprocessing controls
# -----------------------------------------------------------------------------
st.sidebar.header("Dataset and Options")
uploaded_file = st.sidebar.file_uploader("Upload CSV dataset", type=["csv"])
use_sample = st.sidebar.checkbox("Use built-in sample dataset if no CSV is uploaded", value=True)
max_docs = st.sidebar.slider("Maximum documents to process", min_value=20, max_value=1000, value=200, step=20)

st.sidebar.subheader("Preprocessing Options")
lowercase_opt = st.sidebar.checkbox("Lowercase text", value=True)
hyphen_mode_opt = st.sidebar.selectbox("Hyphen handling", ["split", "keep", "remove"], index=0)
remove_stopwords_opt = st.sidebar.checkbox("Remove stop words", value=True)

# Dataset loading
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        df = pd.read_csv(uploaded_file, encoding="latin-1")
else:
    if use_sample:
        df = make_sample_dataset()
    else:
        st.info("Upload a CSV file from the sidebar to begin.")
        st.stop()

if df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

if "text" in df.columns:
    default_text_col_idx = list(df.columns).index("text")
else:
    default_text_col_idx = 0

text_col = st.sidebar.selectbox("Select text column", options=list(df.columns), index=default_text_col_idx)

documents = df[text_col].dropna().astype(str).tolist()[:max_docs]

if not documents:
    st.error("No valid text documents found in the selected column.")
    st.stop()

st.success(f"Loaded {len(documents)} documents. Selected text column: `{text_col}`")
st.subheader("Uploaded Documents Preview")
st.dataframe(df.head(10), use_container_width=True)

indexes = prepare_indexes(tuple(documents), lowercase_opt, hyphen_mode_opt, remove_stopwords_opt)

inverted_none: Dict[str, List[int]] = indexes["inverted_none"]  # type: ignore[assignment]
inverted_stem: Dict[str, List[int]] = indexes["inverted_stem"]  # type: ignore[assignment]
inverted_lemma: Dict[str, List[int]] = indexes["inverted_lemma"]  # type: ignore[assignment]

vocab = sorted(inverted_none.keys())


# -----------------------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Text Preprocessing",
        "2. Phrase Query Processing",
        "3. Dictionary Search",
        "4. Tolerant Retrieval",
        "5. Inference and Discussion",
    ]
)


# -----------------------------------------------------------------------------
# Tab 1: Text Preprocessing
# -----------------------------------------------------------------------------
with tab1:
    st.header("Text Preprocessing")
    st.markdown(
        "This section shows the effect of lowercasing, hyphen handling, tokenization, "
        "stop-word removal, stemming, lemmatization, and inverted index creation."
    )

    doc_idx = st.selectbox("Select document ID to inspect", range(len(documents)), index=0)
    raw_text = documents[doc_idx]

    normalized_text = normalize_text(raw_text, lowercase=lowercase_opt, hyphen_mode=hyphen_mode_opt)
    raw_tokens = tokenize_text(normalized_text)
    cleaned_tokens = preprocess_tokens(raw_text, lowercase_opt, hyphen_mode_opt, remove_stopwords_opt, method="none")
    stemmed_tokens = preprocess_tokens(raw_text, lowercase_opt, hyphen_mode_opt, remove_stopwords_opt, method="stemming")
    lemmatized_tokens = preprocess_tokens(raw_text, lowercase_opt, hyphen_mode_opt, remove_stopwords_opt, method="lemmatization")

    st.subheader("Step-by-step preprocessing output")
    st.write("**Original document:**")
    st.info(raw_text)
    st.write("**After lowercasing and hyphen handling:**")
    st.code(normalized_text[:1200])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw tokens", len(raw_tokens))
    c2.metric("Cleaned tokens", len(cleaned_tokens))
    c3.metric("Stemmed tokens", len(stemmed_tokens))
    c4.metric("Lemmatized tokens", len(lemmatized_tokens))

    token_df = pd.DataFrame(
        {
            "Cleaned Tokens": pd.Series(cleaned_tokens[:30]),
            "Stemmed Tokens": pd.Series(stemmed_tokens[:30]),
            "Lemmatized Tokens": pd.Series(lemmatized_tokens[:30]),
        }
    )
    st.dataframe(token_df, use_container_width=True)

    st.subheader("Inverted index representation")
    st.markdown("The inverted index stores each term with the list of document IDs where it appears.")
    sample_terms = st.multiselect(
        "Select terms to view postings",
        options=vocab,
        default=vocab[: min(8, len(vocab))],
        max_selections=15,
    )
    inv_rows = [
        {"Term": term, "Posting List / Document IDs": inverted_none.get(term, [])} for term in sample_terms
    ]
    st.dataframe(pd.DataFrame(inv_rows), use_container_width=True)

    st.subheader("Stemming vs Lemmatization comparison")
    compare_query = st.text_input(
        "Enter a query to compare retrieval using stemming and lemmatization",
        value="economic growth",
    )

    query_stem_tokens = preprocess_tokens(
        compare_query, lowercase=True, hyphen_mode="split", remove_stopwords=True, method="stemming"
    )
    query_lemma_tokens = preprocess_tokens(
        compare_query, lowercase=True, hyphen_mode="split", remove_stopwords=True, method="lemmatization"
    )

    stem_query = " ".join(query_stem_tokens)
    lemma_query = " ".join(query_lemma_tokens)
    stem_docs = search_and_query(stem_query, inverted_stem)
    lemma_docs = search_and_query(lemma_query, inverted_lemma)

    comparison_df = pd.DataFrame(
        [
            {
                "Method": "Stemming",
                "Processed Query": stem_query,
                "Vocabulary Size": len(inverted_stem),
                "Retrieved Documents": len(stem_docs),
                "Document IDs": stem_docs[:20],
            },
            {
                "Method": "Lemmatization",
                "Processed Query": lemma_query,
                "Vocabulary Size": len(inverted_lemma),
                "Retrieved Documents": len(lemma_docs),
                "Document IDs": lemma_docs[:20],
            },
        ]
    )
    st.dataframe(comparison_df, use_container_width=True)

    if len(stem_docs) > len(lemma_docs):
        st.info(
            "Inference: Stemming retrieved more documents for this query because it aggressively "
            "reduces words to stems. This can improve recall, but may reduce interpretability."
        )
    elif len(lemma_docs) >= len(stem_docs):
        st.info(
            "Inference: Lemmatization is preferable for this dataset/query because it keeps valid "
            "dictionary forms and gives more interpretable tokens. For news/document datasets, "
            "lemmatization usually provides a better balance between retrieval quality and readability."
        )

    if lemma_docs:
        st.write("**Sample documents retrieved using lemmatization:**")
        st.dataframe(get_snippets(documents, lemma_docs), use_container_width=True)


# -----------------------------------------------------------------------------
# Tab 2: Phrase Query Processing
# -----------------------------------------------------------------------------
with tab2:
    st.header("Phrase Query Processing")
    st.markdown(
        "This section compares phrase search using a biword index and a positional index. "
        "The positional index is stricter because it verifies exact consecutive positions."
    )

    biword_index: Dict[str, List[int]] = indexes["biword_index"]  # type: ignore[assignment]
    positional_index: Dict[str, Dict[int, List[int]]] = indexes["positional_index"]  # type: ignore[assignment]

    st.subheader("Biword index representation")
    biword_sample = pd.DataFrame(
        [{"Biword": k, "Document IDs": v} for k, v in list(biword_index.items())[:15]]
    )
    st.dataframe(biword_sample, use_container_width=True)

    st.subheader("Positional index representation")
    pos_rows = []
    for term, postings in list(positional_index.items())[:15]:
        small_postings = {doc: positions[:8] for doc, positions in list(postings.items())[:5]}
        pos_rows.append({"Term": term, "Doc ID -> Positions": small_postings})
    st.dataframe(pd.DataFrame(pos_rows), use_container_width=True)

    phrase_query = st.text_input("Enter phrase query", value="economic growth")
    query_tokens = preprocess_tokens(
        phrase_query, lowercase=True, hyphen_mode="split", remove_stopwords=False, method="none"
    )

    if phrase_query:
        if len(query_tokens) < 2:
            st.warning("Please enter at least two words for phrase query processing.")
        else:
            b_results = biword_phrase_search(query_tokens, biword_index)
            p_results = positional_phrase_search(query_tokens, positional_index)
            false_positive_docs = sorted(set(b_results) - set(p_results))

            phrase_result_df = pd.DataFrame(
                [
                    {
                        "Index Type": "Biword Index",
                        "Result Count": len(b_results),
                        "Document IDs": b_results[:30],
                        "Comment": "Fast, but may produce false positives for longer phrases if adjacent biwords are not position-linked.",
                    },
                    {
                        "Index Type": "Positional Index",
                        "Result Count": len(p_results),
                        "Document IDs": p_results[:30],
                        "Comment": "More accurate because it checks exact consecutive positions of all phrase terms.",
                    },
                ]
            )
            st.dataframe(phrase_result_df, use_container_width=True)

            if false_positive_docs:
                st.warning(
                    f"Potential biword false positives found: {false_positive_docs}. "
                    "These documents matched the required biwords but failed exact positional verification."
                )
            else:
                st.success(
                    "For this query, both methods returned the same exact document set or no false positives were observed."
                )

            if p_results:
                st.write("**Sample exact phrase results from positional index:**")
                st.dataframe(get_snippets(documents, p_results), use_container_width=True)

            st.info(
                "Inference: The positional index is more accurate for phrase queries because it stores each term's position "
                "inside each document. The biword index is simpler and faster, but it is less reliable for longer phrase queries."
            )


# -----------------------------------------------------------------------------
# Tab 3: Dictionary Search
# -----------------------------------------------------------------------------
with tab3:
    st.header("Dictionary Search: Binary Search Tree vs B-Tree")
    st.markdown(
        "A term dictionary is created from the document collection. Each dictionary entry stores "
        "a posting list of document IDs. Search time and posting-list retrieval time are measured "
        "for both BST and B-Tree."
    )

    index_items = tuple((term, tuple(postings)) for term, postings in inverted_none.items())
    bst, btree = build_dictionary_structures(index_items)

    st.metric("Vocabulary size", len(vocab))

    default_queries = ", ".join(vocab[:5]) if len(vocab) >= 5 else ", ".join(vocab)
    query_text = st.text_input(
        "Enter multiple dictionary search terms separated by commas",
        value=default_queries,
    )
    repeat_count = st.slider("Timing repetitions per query", min_value=100, max_value=5000, value=1000, step=100)

    query_terms = [q.strip().lower() for q in query_text.split(",") if q.strip()]

    if st.button("Run BST vs B-Tree experiment") or query_terms:
        rows = []
        for term in query_terms:
            bst_found, bst_lookup, bst_retrieval, bst_postings = time_lookup(bst, term, repeat=repeat_count)
            bt_found, bt_lookup, bt_retrieval, bt_postings = time_lookup(btree, term, repeat=repeat_count)

            rows.append(
                {
                    "Query Term": term,
                    "Structure": "Binary Search Tree",
                    "Found": bst_found,
                    "Search Time (sec)": bst_lookup,
                    "Retrieval Time (sec)": bst_retrieval,
                    "Retrieved Doc Count": len(bst_postings),
                    "Doc IDs": bst_postings[:20],
                }
            )
            rows.append(
                {
                    "Query Term": term,
                    "Structure": "B-Tree",
                    "Found": bt_found,
                    "Search Time (sec)": bt_lookup,
                    "Retrieval Time (sec)": bt_retrieval,
                    "Retrieved Doc Count": len(bt_postings),
                    "Doc IDs": bt_postings[:20],
                }
            )

        perf_df = pd.DataFrame(rows)
        st.dataframe(perf_df, use_container_width=True)

        summary = (
            perf_df.groupby("Structure")[["Search Time (sec)", "Retrieval Time (sec)"]]
            .mean()
            .reset_index()
        )
        st.subheader("Average experimental result")
        st.dataframe(summary, use_container_width=True)

        fastest = summary.sort_values("Search Time (sec)").iloc[0]["Structure"] if not summary.empty else "N/A"
        st.info(
            f"Inference: In this run, `{fastest}` had the lower average search time. "
            "For large dictionaries, B-Trees are generally preferred in IR systems because their multi-way nodes "
            "reduce tree height and support efficient disk/page-based lookup. For very small datasets, timing may vary "
            "because Python overhead dominates."
        )


# -----------------------------------------------------------------------------
# Tab 4: Tolerant Retrieval
# -----------------------------------------------------------------------------
with tab4:
    st.header("Tolerant Retrieval")
    st.markdown(
        "This section demonstrates retrieval for imperfect queries using edit-distance spelling correction "
        "and wildcard matching. After correcting or expanding the query, the system retrieves matching documents."
    )

    tolerant_method = st.radio(
        "Select tolerant retrieval method",
        options=["Edit-distance spelling correction", "Wildcard query"],
        horizontal=True,
    )

    if tolerant_method == "Edit-distance spelling correction":
        imperfect_query = st.text_input("Enter a misspelled single-word query", value="goverment")
        if imperfect_query:
            suggestions = correction_suggestions(imperfect_query, vocab, max_terms=5)
            if suggestions:
                suggestion_df = pd.DataFrame(suggestions, columns=["Suggested Term", "Edit Distance"])
                st.dataframe(suggestion_df, use_container_width=True)

                best_term = suggestions[0][0]
                corrected_doc_ids = inverted_none.get(best_term, [])
                st.success(f"Best correction selected: `{best_term}`")
                st.write(f"**Retrieved document IDs:** {corrected_doc_ids}")
                if corrected_doc_ids:
                    st.dataframe(get_snippets(documents, corrected_doc_ids), use_container_width=True)
                else:
                    st.warning("The corrected term is present in vocabulary but has no retrieved documents.")

                st.info(
                    "Inference: Edit-distance correction improves tolerance for spelling mistakes. "
                    "However, it may produce wrong suggestions when the query is very short or when multiple vocabulary terms "
                    "have the same edit distance."
                )
            else:
                st.warning("No correction suggestions found.")

    else:
        wildcard_query = st.text_input("Enter wildcard query using * and ?", value="govern*")
        if wildcard_query:
            matched_terms = find_wildcard_matches(wildcard_query, vocab, max_terms=30)
            st.write("**Matched vocabulary terms:**", matched_terms)
            doc_ids = union_postings(matched_terms, inverted_none)
            st.write(f"**Retrieved document IDs:** {doc_ids}")
            if doc_ids:
                st.dataframe(get_snippets(documents, doc_ids), use_container_width=True)
            else:
                st.warning("No documents matched the wildcard expansion.")
            st.info(
                "Inference: Wildcard matching is useful when the user knows only part of a word. "
                "It improves recall, but broad patterns can match many unrelated terms."
            )


# -----------------------------------------------------------------------------
# Tab 5: Final inference and discussion
# -----------------------------------------------------------------------------
with tab5:
    st.header("Inference and Discussion")
    st.markdown(
        "This section summarizes the observations required for the assignment report. "
        "Use screenshots from each tab as demo evidence."
    )

    inference_table = pd.DataFrame(
        [
            {
                "Question": "Which preprocessing technique improved retrieval quality?",
                "Inference": "Lowercasing, stop-word removal, and hyphen splitting improved matching by normalizing word forms and removing noisy high-frequency terms.",
            },
            {
                "Question": "Was stemming or lemmatization better for this dataset?",
                "Inference": "Lemmatization is usually more suitable for news/document collections because it preserves valid dictionary forms. Stemming may improve recall but can reduce readability and sometimes merge unrelated terms.",
            },
            {
                "Question": "Which phrase query index was more accurate?",
                "Inference": "The positional index was more accurate because it verifies the exact positions of query terms. Biword indexing is faster but can give false positives for longer phrase queries.",
            },
            {
                "Question": "Which tree structure was faster?",
                "Inference": "The experimental table in the dictionary-search tab should be used for the exact result. In general, B-Trees scale better for large dictionaries because they reduce tree height.",
            },
            {
                "Question": "How tolerant was the retrieval model?",
                "Inference": "The system handled imperfect queries using edit-distance correction and wildcard expansion. It retrieved documents after correcting or expanding the query.",
            },
            {
                "Question": "Limitations of the system",
                "Inference": "The system uses lexical matching only. It does not understand deep semantic meaning, ranking is basic, and spelling correction may fail for very short or ambiguous queries.",
            },
            {
                "Question": "Possible improvements",
                "Inference": "Future improvements include TF-IDF/BM25 ranking, semantic embeddings, k-gram indexing, phonetic correction, query expansion, and evaluation using labelled relevance judgments.",
            },
        ]
    )
    st.dataframe(inference_table, use_container_width=True)

    st.subheader("Suggested screenshots for report")
    st.markdown(
        "1. Dataset upload and preview\n"
        "2. Preprocessing output with inverted index\n"
        "3. Stemming vs lemmatization comparison table\n"
        "4. Biword and positional index results\n"
        "5. BST vs B-Tree experimental table\n"
        "6. Tolerant retrieval correction and document retrieval\n"
        "7. Final inference tab"
    )
