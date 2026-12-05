"""Text extraction tools."""

import logging
import os.path as op
import re
from functools import lru_cache

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from nimare.utils import get_resource_path

LGR = logging.getLogger(__name__)


# The ACE rules use a bounded window around each term to look for prose.
_SPACE_TERMS = {
    term: re.compile(r"\b.{30,40}\b" + term + r".{30,40}\b")
    for term in ("mni", "talairach", "afni", "spm", "brainvoyager", "fsl")
}


def guess_space(text):
    """Guess an article's reported stereotactic coordinate space from its text.

    Parameters
    ----------
    text : str
        Article text. The heuristic needs prose around diagnostic terms, so
        isolated keywords or short abstracts may provide insufficient evidence.

    Returns
    -------
    str
        One of "MNI", "TAL", or "UNKNOWN". Mixed or absent evidence returns
        "UNKNOWN".

    Notes
    -----
    This implements the text heuristic from Neurosynth's Automated Coordinate
    Extraction (ACE). It scans the text for fixed context windows around
    template and software terms, with runtime proportional to text length.
    Software terms take precedence over template names. Context windows do
    not cross line breaks, and software defaults can differ from the space
    actually used in an article. Classification accuracy has not been
    established for an arbitrary corpus.

    References
    ----------
    .. [1] https://github.com/neurosynth/ACE/blob/4e1d8fa8f924547a41c6d8b79cbd9ef9ffef14c2/ace/extract.py
    """
    text = text.lower()
    mni_software = any(_SPACE_TERMS[term].search(text) for term in ("spm", "fsl"))
    tal_software = any(_SPACE_TERMS[term].search(text) for term in ("afni", "brainvoyager"))

    if mni_software or tal_software:
        mni, tal = mni_software, tal_software
    else:
        mni = bool(_SPACE_TERMS["mni"].search(text))
        tal = bool(_SPACE_TERMS["talairach"].search(text))

    if mni == tal:
        return "UNKNOWN"
    return "MNI" if mni else "TAL"


def _prepare_text_documents(text_df, text_column):
    """Validate text input and return filtered ids/text values."""
    if text_column not in text_df.columns:
        raise ValueError(f"Column '{text_column}' not found in DataFrame")

    orig_ids = text_df["id"].tolist()
    text_df = text_df.fillna("")
    keep_ids = text_df.loc[text_df[text_column] != "", "id"]
    text_df = text_df.loc[text_df["id"].isin(keep_ids)]

    if len(keep_ids) != len(orig_ids):
        LGR.info(f"Retaining {len(keep_ids)}/{len(orig_ids)} studies")

    ids = text_df["id"].tolist()
    text = text_df[text_column].tolist()
    return ids, text


@lru_cache(maxsize=1)
def _load_stop_words():
    """Load the default Neurosynth stop-word list."""
    stoplist = op.join(get_resource_path(), "neurosynth_stoplist.txt")
    with open(stoplist, "r") as fo:
        return fo.read().splitlines()


def _generate_weights(
    text_df,
    text_column="abstract",
    tfidf=True,
    min_df=50,
    max_df=0.5,
    dtype=None,
):
    """Generate a vectorized document-term matrix and associated metadata."""
    ids, text = _prepare_text_documents(text_df, text_column=text_column)
    stop_words = _load_stop_words()

    vectorizer_class = TfidfVectorizer if tfidf else CountVectorizer
    vectorizer_kwargs = {
        "min_df": min_df,
        "max_df": max_df,
        "ngram_range": (1, 2),
        "vocabulary": None,
        "stop_words": stop_words,
    }
    if dtype is not None:
        vectorizer_kwargs["dtype"] = dtype

    vectorizer = vectorizer_class(**vectorizer_kwargs)
    weights = vectorizer.fit_transform(text)

    if hasattr(vectorizer, "get_feature_names_out"):
        names = vectorizer.get_feature_names_out()
    else:
        names = vectorizer.get_feature_names()

    names = [str(name) for name in names]
    return weights, names, ids


def generate_counts(text_df, text_column="abstract", tfidf=True, min_df=50, max_df=0.5):
    """Generate tf-idf weights for unigrams/bigrams derived from textual data.

    Parameters
    ----------
    text_df : (D x 2) :obj:`pandas.DataFrame`
        A DataFrame with two columns ('id' and 'text'). D = document.

    Returns
    -------
    weights_df : (D x T) :obj:`pandas.DataFrame`
        A DataFrame where the index is 'id' and the columns are the
        unigrams/bigrams derived from the data. D = document. T = term.
    """
    weights, names, ids = _generate_weights(
        text_df,
        text_column=text_column,
        tfidf=tfidf,
        min_df=min_df,
        max_df=max_df,
    )
    weights = weights.toarray()
    weights_df = pd.DataFrame(weights, columns=names, index=ids)
    weights_df.index.name = "id"
    return weights_df
