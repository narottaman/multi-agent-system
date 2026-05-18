"""
src/communication/router.py

Routing logic for the orchestrator.

Responsibilities:
1. Parse the orchestrator model's JSON routing output.
2. Validate the routing decision (allowed specialists, order, etc.).
3. Fall back gracefully if the model produces invalid JSON.
4. Map specialist name strings → AgentRole enums.
5. Provide RoutingResult — a clean typed object consumed by
   the orchestrator's run() method.

Separation of concerns:
- The orchestrator.py makes the LLM call that produces raw text.
- This module parses that raw text into a RoutingResult.
- This makes routing logic independently testable.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.communication.message import AgentRole
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# All valid specialist names and their corresponding AgentRoles
SPECIALIST_MAP: Dict[str, AgentRole] = {
    "math": AgentRole.MATH_SPECIALIST,
    "science": AgentRole.SCIENCE_SPECIALIST,
    "code": AgentRole.CODE_SPECIALIST,
}

VALID_SPECIALISTS = set(SPECIALIST_MAP.keys())


@dataclass
class RoutingResult:
    """
    Parsed and validated routing decision from the orchestrator.

    Attributes:
        specialists: ordered list of specialist names to call
        roles: corresponding AgentRole enums (in same order)
        confidence: orchestrator's self-reported confidence [0,1]
        reasoning: one-sentence routing explanation
        raw_output: the orchestrator model's unmodified text output
        parse_error: non-empty string if fallback routing was used
    """

    specialists: List[str]
    roles: List[AgentRole]
    confidence: float
    reasoning: str
    raw_output: str
    parse_error: str = ""

    @property
    def is_fallback(self) -> bool:
        return bool(self.parse_error)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "specialists": self.specialists,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "parse_error": self.parse_error,
            "is_fallback": self.is_fallback,
        }


class Router:
    """
    Parses orchestrator output → RoutingResult.

    Instantiate once and reuse across questions.
    """

    def __init__(
        self,
        max_specialists: int = 3,
        default_specialist: str = "science",
        confidence_threshold: float = 0.6,
    ) -> None:
        self.max_specialists = max_specialists
        self.default_specialist = default_specialist
        self.confidence_threshold = confidence_threshold

    def parse(self, raw_output: str, question: str = "") -> RoutingResult:
        """
        Parse the orchestrator's raw text output into a RoutingResult.

        Tries three extraction strategies in order:
        1. Direct JSON.loads() on the full string.
        2. Regex extraction of the JSON object from surrounding text.
        3. Keyword fallback — scan the output for specialist names.

        If all strategies fail, uses default_specialist with a low confidence.

        Args:
            raw_output: text from the orchestrator model
            question: original question (for keyword fallback)

        Returns:
            RoutingResult (always valid, never raises).
        """
        # Strategy 1: Direct JSON parse
        result, err = self._try_json_parse(raw_output)
        if result is not None:
            return result

        # Strategy 2: Extract JSON from text
        result, err2 = self._try_json_extract(raw_output)
        if result is not None:
            logger.debug("Router used JSON-extraction fallback")
            return result

        # Strategy 3: Keyword scan
        result = self._keyword_fallback(raw_output + " " + question)
        logger.warning(
            f"Router used keyword fallback. Parse errors: [{err}] [{err2}]"
        )
        result.parse_error = f"json_parse: {err} | json_extract: {err2}"
        return result

    def _try_json_parse(self, text: str) -> Tuple[Optional[RoutingResult], str]:
        """Attempt direct JSON.loads()."""
        text = text.strip()
        try:
            data = json.loads(text)
            return self._build_result(data, text), ""
        except json.JSONDecodeError as e:
            return None, str(e)

    def _try_json_extract(self, text: str) -> Tuple[Optional[RoutingResult], str]:
        """Extract JSON object from surrounding text using regex."""
        match = re.search(r'\{[^{}]*"specialists"[^{}]*\}', text, re.DOTALL)
        if not match:
            return None, "no JSON object found"
        try:
            data = json.loads(match.group())
            return self._build_result(data, text), ""
        except json.JSONDecodeError as e:
            return None, str(e)

    def _build_result(self, data: Dict[str, Any], raw: str) -> RoutingResult:
        """
        Build a RoutingResult from a parsed JSON dict.
        Validates specialist names and clamps list length.
        """
        specialists_raw = data.get("specialists", [])
        if not isinstance(specialists_raw, list):
            specialists_raw = [str(specialists_raw)]

        # Normalise and validate
        specialists: List[str] = []
        for s in specialists_raw:
            s_lower = s.lower().strip()
            if s_lower in VALID_SPECIALISTS:
                specialists.append(s_lower)
            else:
                logger.warning(f"Router: unknown specialist '{s}' — skipping")

        # Ensure at least one valid specialist
        if not specialists:
            specialists = [self.default_specialist]

        # Cap at max
        specialists = specialists[: self.max_specialists]

        confidence = float(data.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))
        reasoning = str(data.get("reasoning", ""))

        roles = [SPECIALIST_MAP[s] for s in specialists]

        return RoutingResult(
            specialists=specialists,
            roles=roles,
            confidence=confidence,
            reasoning=reasoning,
            raw_output=raw,
        )

    def _keyword_fallback(self, text: str) -> RoutingResult:
        """
        Last-resort: scan text for specialist keywords.
        Always returns at least the default specialist.
        """
        text_lower = text.lower()
        found: List[str] = []

        # Check in priority order
        for s in ["science", "math", "code"]:
            if s in text_lower and s not in found:
                found.append(s)

        if not found:
            found = [self.default_specialist]

        found = found[: self.max_specialists]
        roles = [SPECIALIST_MAP[s] for s in found]

        return RoutingResult(
            specialists=found,
            roles=roles,
            confidence=0.3,
            reasoning="keyword fallback — JSON parse failed",
            raw_output=text,
        )

    def validate_routing(self, result: RoutingResult) -> bool:
        """
        Return True if the routing result is trustworthy.
        Used by orchestrator to decide whether to add a default specialist.
        """
        return (
            len(result.specialists) > 0
            and result.confidence >= self.confidence_threshold
            and not result.is_fallback
        )
