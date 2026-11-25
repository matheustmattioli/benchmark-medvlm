import re

PENCTUATION_REGEX = re.compile(r"[^\w\s]")

_YESNO_QUESTION_WORDS = re.compile(
    r"^(is|are|does|do|has|have|was|were|will|can|could|should|would|did)\b",
    re.IGNORECASE,
)
_YESNO_TOKEN = re.compile(r"\b(yes|no)\b", re.IGNORECASE)

# Matches reasoning blocks produced by R1-style models, e.g. <think>…</think>
# or <thinking>…</thinking>.  DOTALL so newlines inside the block are captured.
_THINK_BLOCK_REGEX = re.compile(
    r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE
)

# Explicit answer-marker prefixes that reasoning models emit after their chain
# of thought, e.g. "The answer is: yes", "Answer: chest x-ray", "Final answer: no".
_ANSWER_MARKER_REGEX = re.compile(
    r"(?:the\s+)?(?:final\s+)?answer\s*(?:is\s*)?[:\-]?\s*(.+)",
    re.IGNORECASE,
)

_MAX_OPEN_WORDS = 10


def normalize_text(s: str) -> str:
    s = s.strip().lower()
    s = PENCTUATION_REGEX.sub("", s)
    s = " ".join(s.split())
    return s


def strip_thinking(pred: str) -> str:
    """Remove <think>…</think> / <thinking>…</thinking> blocks from *pred*.

    Safe to call on any model output: if no thinking tags are present the
    string is returned unchanged (after stripping leading/trailing whitespace).
    """
    return _THINK_BLOCK_REGEX.sub("", pred).strip()


def extract_answer(pred: str, question: str) -> str:
    """Extract the core answer from a verbose model prediction.

    First strips any reasoning-model thinking blocks (<think>…</think>), then
    looks for an explicit answer marker ("The answer is: …").  Falls back to
    the original yes/no and open-ended truncation logic on the cleaned text.

    For yes/no questions: returns the last 'yes' or 'no' token found (the
    final answer is more reliable than the first occurrence, which may appear
    inside a reasoning chain that was not fully stripped by the regex).
    For open-ended questions: truncates to the first _MAX_OPEN_WORDS words.
    """
    # 1. Strip thinking blocks produced by reasoning models (MedVLM-R1, etc.)
    cleaned = strip_thinking(pred)

    # 2. Look for an explicit answer marker in the cleaned text.
    marker_match = _ANSWER_MARKER_REGEX.search(cleaned)
    if marker_match:
        cleaned = marker_match.group(1).strip()

    q = question.strip()
    is_yesno = bool(_YESNO_QUESTION_WORDS.match(q))

    if is_yesno:
        # Use the *last* yes/no token: reasoning models that were not fully
        # stripped tend to conclude with the definitive answer.
        matches = list(_YESNO_TOKEN.finditer(cleaned))
        if matches:
            return normalize_text(matches[-1].group(0))

    # Open-ended or yes/no fallback: keep first _MAX_OPEN_WORDS words
    words = cleaned.split()
    truncated = " ".join(words[:_MAX_OPEN_WORDS])
    return normalize_text(truncated) or normalize_text(cleaned) or normalize_text(pred)
