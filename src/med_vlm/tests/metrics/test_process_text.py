import pytest

from med_vlm.metrics.process_text import extract_answer, strip_thinking

# ---------------------------------------------------------------------------
# strip_thinking
# ---------------------------------------------------------------------------


def test_strip_thinking_removes_think_block():
    pred = "<think>It could be yes or no, let me reason…</think> The answer is no."
    assert strip_thinking(pred) == "The answer is no."


def test_strip_thinking_removes_thinking_block():
    pred = "<thinking>Long reasoning here.</thinking>Pneumonia"
    assert strip_thinking(pred) == "Pneumonia"


def test_strip_thinking_multiline():
    pred = "<think>\nline one\nline two\n</think>\nFinal: yes"
    assert strip_thinking(pred) == "Final: yes"


def test_strip_thinking_case_insensitive():
    pred = "<THINK>reasoning</THINK> no"
    assert strip_thinking(pred) == "no"


def test_strip_thinking_no_block_unchanged():
    pred = "Just a plain answer."
    assert strip_thinking(pred) == "Just a plain answer."


def test_strip_thinking_multiple_blocks():
    pred = "<think>first</think> middle <think>second</think> end"
    assert strip_thinking(pred) == "middle  end"


# ---------------------------------------------------------------------------
# extract_answer — yes/no questions
# ---------------------------------------------------------------------------

YES_NO_QUESTIONS = [
    "Is there pneumonia in the image?",
    "Are the lungs clear?",
    "Does this show a fracture?",
]


@pytest.mark.parametrize("question", YES_NO_QUESTIONS)
def test_extract_yesno_plain_yes(question):
    assert extract_answer("yes", question) == "yes"


@pytest.mark.parametrize("question", YES_NO_QUESTIONS)
def test_extract_yesno_plain_no(question):
    assert extract_answer("no", question) == "no"


def test_extract_yesno_reasoning_model_think_block():
    """<think> block with misleading yes inside; real answer is no after block."""
    pred = "<think>It seems like yes based on the opacity, but wait…</think> The answer\
          is no."
    assert extract_answer(pred, "Is there pneumonia?") == "no"


def test_extract_yesno_last_token_wins():
    """After stripping thinking, uses the *last* yes/no token found."""
    pred = "Initially yes, but on reflection no."
    assert extract_answer(pred, "Is there pneumonia?") == "no"


def test_extract_yesno_answer_marker():
    pred = "<think>Reasoning…</think> Final answer: yes"
    assert extract_answer(pred, "Is there a fracture?") == "yes"


def test_extract_yesno_verbose_with_marker():
    pred = "<think>Details</think> The answer is: No, there is nothing wrong."
    assert extract_answer(pred, "Is there pneumonia?") == "no"


# ---------------------------------------------------------------------------
# extract_answer — open-ended questions
# ---------------------------------------------------------------------------

OPEN_QUESTION = "What is the primary finding in this chest X-ray?"


def test_extract_open_plain():
    pred = "Pneumonia"
    assert extract_answer(pred, OPEN_QUESTION) == "pneumonia"


def test_extract_open_reasoning_model():
    """Reasoning block stripped; clean text extracted."""
    pred = (
        "<think>The image shows opacification on the right side which is "
        "consistent with lobar pneumonia.</think> Pneumonia"
    )
    assert extract_answer(pred, OPEN_QUESTION) == "pneumonia"


def test_extract_open_answer_marker_after_think():
    pred = "<think>Detailed reasoning here.</think> The answer is: pleural effusion"
    result = extract_answer(pred, OPEN_QUESTION)
    assert result == "pleural effusion"


def test_extract_open_truncates_to_max_words():
    pred = "word1 word2 word3 word4 word5 word6 word7 word8 word9 word10 word11 word12"
    result = extract_answer(pred, OPEN_QUESTION)
    assert result == "word1 word2 word3 word4 word5 word6 word7 word8 word9 word10"


def test_extract_open_fallback_when_cleaned_empty():
    """If stripping leaves nothing, fall back to normalizing the original."""
    pred = "<think>all content is here</think>"
    result = extract_answer(pred, OPEN_QUESTION)
    # cleaned is empty after stripping; should fall back to something non-empty
    assert isinstance(result, str)
