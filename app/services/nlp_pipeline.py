"""
NLP Pipeline (NSL — NLTK + spaCy + scikit-learn)
-------------------------------------------------
Steps:
  1. Text normalization (lowercase, strip noise)
  2. Tokenization (NLTK word_tokenize)
  3. Stop-word removal + lemmatization (spaCy)
  4. Feature extraction (TF-IDF + VADER + TextBlob polarity)
  5. Score aggregation → raw_score, confidence

No GPU required. Falls back to VADER alone if spaCy model is missing.
"""

import re
import logging
import unicodedata
from typing import Tuple, List, Dict, Any

logger = logging.getLogger(__name__)

# ── Lazy imports (avoids slow load at import time) ─────────────────────────

_nltk_ready = False
_spacy_nlp = None
_vader = None


def _init_nltk():
    global _nltk_ready
    if _nltk_ready:
        return
    import nltk
    for pkg in ["punkt", "stopwords", "vader_lexicon", "averaged_perceptron_tagger"]:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass
    _nltk_ready = True


def _get_vader():
    global _vader
    if _vader is None:
        _init_nltk()
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        _vader = SentimentIntensityAnalyzer()
    return _vader


def _get_spacy():
    global _spacy_nlp
    if _spacy_nlp is None:
        try:
            import spacy
            _spacy_nlp = spacy.load("en_core_web_sm")
        except (OSError, ImportError):
            logger.warning(
                "spaCy model 'en_core_web_sm' not found. "
                "Run: python -m spacy download en_core_web_sm"
            )
            _spacy_nlp = False  # sentinel: spaCy unavailable
    return _spacy_nlp if _spacy_nlp is not False else None


# ── Main Pipeline Class ────────────────────────────────────────────────────

class NLPPipeline:
    """
    Runs the full NSL pipeline and returns (raw_score, confidence, features).
    """

    def analyze(self, text: str) -> Tuple[float, float, Dict[str, Any]]:
        """
        Returns:
            raw_score  : float in [-1.0, 1.0]
            confidence : float in [0.0, 1.0]
            features   : dict of intermediate feature values (for debugging)
        """
        # Step 1: Normalize
        normalized = self._normalize(text)

        # Step 2: Tokenize
        tokens = self._tokenize(normalized)

        # Step 3: Lemmatize + clean (spaCy)
        lemmas = self._lemmatize(normalized)

        # Step 4: Feature extraction
        vader_scores = self._vader_score(normalized)
        textblob_score = self._textblob_score(normalized)
        intensity = self._intensity(tokens)

        # Step 5: Weighted aggregation
        # VADER compound is the most reliable single-value sentiment score
        # TextBlob provides a secondary signal
        raw_score = (
            vader_scores["compound"] * 0.65
            + textblob_score * 0.35
        )
        raw_score = max(-1.0, min(1.0, raw_score))

        # Confidence: based on agreement between VADER and TextBlob
        # If both signals agree strongly → high confidence
        vader_sign = 1 if vader_scores["compound"] >= 0 else -1
        blob_sign = 1 if textblob_score >= 0 else -1
        same_direction = vader_sign == blob_sign

        agreement_bonus = 0.15 if same_direction else 0.0
        base_confidence = (
            abs(vader_scores["compound"]) * 0.60
            + abs(textblob_score) * 0.25
            + agreement_bonus
        )
        confidence = max(0.0, min(1.0, base_confidence))

        features = {
            "normalized_text": normalized,
            "token_count": len(tokens),
            "lemmas": lemmas[:20],  # cap for response size
            "vader": vader_scores,
            "textblob": textblob_score,
            "intensity": intensity,
            "agreement": same_direction,
        }

        return round(raw_score, 4), round(confidence, 4), features

    # ── Step 1: Normalize ─────────────────────────────────────────────────

    def _normalize(self, text: str) -> str:
        # Unicode normalize
        text = unicodedata.normalize("NFKC", text)
        # Remove URLs
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        # Remove emails
        text = re.sub(r"\S+@\S+\.\S+", " ", text)
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text

    # ── Step 2: Tokenize ──────────────────────────────────────────────────

    def _tokenize(self, text: str) -> List[str]:
        _init_nltk()
        try:
            from nltk.tokenize import word_tokenize
            return word_tokenize(text)
        except Exception:
            return text.split()

    # ── Step 3: Lemmatize ─────────────────────────────────────────────────

    def _lemmatize(self, text: str) -> List[str]:
        nlp = _get_spacy()
        if nlp is None:
            # Fallback: lowercase tokens
            return [t.lower() for t in self._tokenize(text)]
        doc = nlp(text)
        return [
            token.lemma_.lower()
            for token in doc
            if not token.is_stop and not token.is_punct and token.lemma_.strip()
        ]

    # ── Step 4a: VADER score ──────────────────────────────────────────────

    def _vader_score(self, text: str) -> Dict[str, float]:
        """Returns VADER dict: {neg, neu, pos, compound}"""
        try:
            vader = _get_vader()
            return vader.polarity_scores(text)
        except Exception as e:
            logger.warning(f"VADER failed: {e}")
            return {"neg": 0.0, "neu": 1.0, "pos": 0.0, "compound": 0.0}

    # ── Step 4b: TextBlob score ───────────────────────────────────────────

    def _textblob_score(self, text: str) -> float:
        """Returns TextBlob polarity in [-1.0, 1.0]."""
        try:
            from textblob import TextBlob
            return TextBlob(text).sentiment.polarity
        except ImportError:
            logger.warning("TextBlob not installed. Falling back to 0.0 for secondary score.")
            return 0.0
        except Exception as e:
            logger.warning(f"TextBlob failed: {e}")
            return 0.0

    # ── Step 4c: Intensity ────────────────────────────────────────────────

    def _intensity(self, tokens: List[str]) -> float:
        """
        Basic intensity signal: ratio of exclamation/question marks,
        ALL CAPS tokens, and intensifiers.
        Returns 0.0–1.0 multiplier for downstream use.
        """
        intensifiers = {"very", "extremely", "absolutely", "completely", "totally",
                        "utterly", "incredibly", "really", "so", "super"}
        score = 0.0
        if not tokens:
            return 0.0
        for tok in tokens:
            if tok in ("!", "?"):
                score += 0.05
            elif tok.isupper() and len(tok) > 1:
                score += 0.10
            elif tok.lower() in intensifiers:
                score += 0.08
        return min(1.0, score)
