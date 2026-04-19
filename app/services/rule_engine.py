"""
Rule Engine
-----------
Loads sentiment_rules.yaml and applies:
1. Context-specific threshold shifts
2. Keyword boost / penalize adjustments
3. Hard override pattern matching (sarcasm, profanity, ALL-CAPS)
4. Final label + tone lookup

All rule decisions are recorded in a RuleTrace list for full auditability.
"""

import re
import yaml
import logging
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

from app.models.schemas import RuleTrace
from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class RuleEngine:
    def __init__(self):
        self._rules: Dict[str, Any] = {}
        self._load_rules()

    def _load_rules(self) -> None:
        """Load (or reload) rules from YAML. Safe to call on every request for hot reload."""
        path = settings.rules_path
        if not path.exists():
            logger.warning(f"Rules file not found at {path}. Using defaults.")
            self._rules = self._default_rules()
            return
        with open(path, "r") as f:
            self._rules = yaml.safe_load(f)
        logger.info(f"Rules loaded from {path} (version {self._rules.get('version', 'unknown')})")

    def _default_rules(self) -> Dict[str, Any]:
        return {
            "thresholds": {
                "very_positive": 0.60, "positive": 0.15,
                "neutral_upper": 0.15, "neutral_lower": -0.15,
                "negative": -0.15, "very_negative": -0.60,
            },
            "labels": {
                "very_positive": "Very Positive", "positive": "Positive",
                "neutral": "Neutral", "negative": "Negative", "very_negative": "Very Negative",
            },
            "tone_map": {
                "very_positive": "enthusiastic", "positive": "appreciative",
                "neutral": "matter-of-fact", "negative": "dissatisfied",
                "very_negative": "frustrated",
            },
            "contexts": {},
            "hard_overrides": [],
            "confidence": {"min_confidence": 0.55, "uncertain_label": "Uncertain", "uncertain_tone": "ambiguous"},
        }

    def reload(self) -> None:
        """Hot-reload rules from disk."""
        self._load_rules()

    # ── Public API ─────────────────────────────────────────────────────────────

    def apply(
        self,
        raw_score: float,
        confidence: float,
        text: str,
        context: Optional[str] = None,
    ) -> Tuple[str, float, str, List[RuleTrace]]:
        """
        Apply all rules to raw_score and return:
            (label, adjusted_score, tone, rule_traces)
        """
        self._load_rules()  # hot reload on every call
        traces: List[RuleTrace] = []
        score = float(raw_score)

        # 1. Hard overrides (short-circuit if matched)
        for override in self._rules.get("hard_overrides", []):
            result = self._apply_hard_override(score, text, override)
            if result is not None:
                forced_label, forced_score, trace = result
                traces.append(trace)
                tone = self._rules.get("tone_map", {}).get(
                    self._band(forced_score), "ambiguous"
                )
                return forced_label, forced_score, tone, traces
            traces.append(RuleTrace(
                rule_id=override["id"],
                description=override["description"],
                applied=False,
            ))

        # 2. ALL CAPS check
        caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
        if caps_ratio > 0.5:
            score = min(1.0, score + 0.10)
            traces.append(RuleTrace(
                rule_id="all_caps_emphasis",
                description="ALL CAPS text — score boosted by 0.10",
                applied=True,
                adjustment=0.10,
            ))
        else:
            traces.append(RuleTrace(
                rule_id="all_caps_emphasis",
                description="ALL CAPS check — not triggered",
                applied=False,
            ))

        # 3. Context-specific adjustments
        if context and context in self._rules.get("contexts", {}):
            score, ctx_traces = self._apply_context(score, text, context)
            traces.extend(ctx_traces)

        # 4. Confidence gate
        conf_cfg = self._rules.get("confidence", {})
        if confidence < conf_cfg.get("min_confidence", 0.55):
            label = conf_cfg.get("uncertain_label", "Uncertain")
            tone = conf_cfg.get("uncertain_tone", "ambiguous")
            traces.append(RuleTrace(
                rule_id="confidence_gate",
                description=f"Confidence {confidence:.2f} below threshold {conf_cfg.get('min_confidence', 0.55)}",
                applied=True,
                override=label,
            ))
            return label, round(score, 4), tone, traces

        traces.append(RuleTrace(
            rule_id="confidence_gate",
            description=f"Confidence {confidence:.2f} passed threshold",
            applied=False,
        ))

        # 5. Final label + tone
        band = self._band(score)
        label = self._rules.get("labels", {}).get(band, "Neutral")
        tone = self._rules.get("tone_map", {}).get(band, "matter-of-fact")
        return label, round(score, 4), tone, traces

    # ── Private Helpers ────────────────────────────────────────────────────────

    def _band(self, score: float) -> str:
        t = self._rules.get("thresholds", {})
        if score >= t.get("very_positive", 0.60):
            return "very_positive"
        if score >= t.get("positive", 0.15):
            return "positive"
        if score > t.get("neutral_lower", -0.15):
            return "neutral"
        if score > t.get("very_negative", -0.60):
            return "negative"
        return "very_negative"

    def _apply_hard_override(
        self, score: float, text: str, override: Dict[str, Any]
    ) -> Optional[Tuple[str, float, RuleTrace]]:
        text_lower = text.lower()

        # Pattern: word match
        if "match_any" in override:
            for phrase in override["match_any"]:
                if phrase.lower() in text_lower:
                    if override.get("invert_polarity"):
                        new_score = -score
                        label = self._rules.get("labels", {}).get(self._band(new_score), "Neutral")
                        trace = RuleTrace(
                            rule_id=override["id"],
                            description=override["description"] + f" (matched: '{phrase}')",
                            applied=True,
                            adjustment=new_score - score,
                        )
                        return label, new_score, trace
                    elif "force_label" in override:
                        trace = RuleTrace(
                            rule_id=override["id"],
                            description=override["description"] + f" (matched: '{phrase}')",
                            applied=True,
                            override=override["force_label"],
                        )
                        return override["force_label"], override.get("force_score", score), trace
        return None

    def _apply_context(
        self, score: float, text: str, context: str
    ) -> Tuple[float, List[RuleTrace]]:
        traces: List[RuleTrace] = []
        ctx = self._rules["contexts"][context]
        boost = ctx.get("keyword_boost", 0.0)
        text_lower = text.lower()

        # Threshold shift
        shift = ctx.get("threshold_shift", 0.0)
        if shift != 0.0:
            score = max(-1.0, min(1.0, score + shift))
            traces.append(RuleTrace(
                rule_id=f"ctx_{context}_shift",
                description=f"Context '{context}' threshold shift: {shift:+.2f}",
                applied=True,
                adjustment=shift,
            ))

        # Context threshold override
        if "override_thresholds" in ctx:
            # Patch thresholds temporarily for this call
            orig = dict(self._rules["thresholds"])
            self._rules["thresholds"].update(ctx["override_thresholds"])
            traces.append(RuleTrace(
                rule_id=f"ctx_{context}_threshold_override",
                description=f"Context '{context}' threshold overrides applied",
                applied=True,
            ))
            # Will be reset naturally next reload; for safety, restore
            self._rules["thresholds"] = orig

        # Keyword boost
        for kw in ctx.get("boost_keywords", []):
            if kw.lower() in text_lower:
                score = min(1.0, score + boost)
                traces.append(RuleTrace(
                    rule_id=f"ctx_{context}_boost_{kw}",
                    description=f"Boost keyword '{kw}' matched in context '{context}'",
                    applied=True,
                    adjustment=boost,
                ))

        # Keyword penalize
        for kw in ctx.get("penalize_keywords", []):
            if kw.lower() in text_lower:
                score = max(-1.0, score - boost)
                traces.append(RuleTrace(
                    rule_id=f"ctx_{context}_penalize_{kw}",
                    description=f"Penalize keyword '{kw}' matched in context '{context}'",
                    applied=True,
                    adjustment=-boost,
                ))

        return score, traces

    def get_all_rules(self) -> List[Dict[str, Any]]:
        """Return serialisable rule list for the /rules endpoint."""
        self._load_rules()
        rules_list = []

        # Global thresholds as a rule
        rules_list.append({
            "rule_id": "global_thresholds",
            "description": "Global score threshold bands",
            "context": None,
            "enabled": True,
            "config": self._rules.get("thresholds", {}),
        })

        # Context rules
        for ctx_name, ctx_cfg in self._rules.get("contexts", {}).items():
            rules_list.append({
                "rule_id": f"context_{ctx_name}",
                "description": ctx_cfg.get("description", ctx_name),
                "context": ctx_name,
                "enabled": True,
                "config": {k: v for k, v in ctx_cfg.items() if k != "description"},
            })

        # Hard overrides
        for override in self._rules.get("hard_overrides", []):
            rules_list.append({
                "rule_id": override["id"],
                "description": override["description"],
                "context": None,
                "enabled": True,
                "config": {k: v for k, v in override.items() if k not in ("id", "description")},
            })

        return rules_list
