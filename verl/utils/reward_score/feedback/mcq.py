import re


def extract_xml_answer(text: str) -> str:
    """Extract answer from XML-formatted text."""
    answer = text.split("<answer>")[-1]
    answer = answer.split("</answer>")[0]
    return answer.strip()

def is_correct_format(text: str, valid_labels: list[str] | None = None) -> bool:
    """
    Check if the text is in the correct XML format.

    The text should contain at the end of the text:
    <answer>
    (A|B|C|D)
    </answer>
    """
    labels = valid_labels if valid_labels is not None else ["A", "B", "C", "D"]
    label_pattern = "|".join(re.escape(label) for label in labels)
    pattern = rf"<answer>\s*({label_pattern})\s*</answer>$"
    return re.search(pattern, text) is not None

def is_strict_answer_only_format(text: str, valid_labels: list[str] | None = None) -> bool:
    """Return true only when the whole response is a single answer tag."""
    labels = valid_labels if valid_labels is not None else ["A", "B", "C", "D"]
    label_pattern = "|".join(re.escape(label) for label in labels)
    pattern = rf"^\s*<answer>\s*({label_pattern})\s*</answer>\s*$"
    return re.fullmatch(pattern, text, flags=re.DOTALL) is not None

def compute_score(solution: str, ground_truth: str, strict_answer_only: bool = False) -> dict:
    multiple_choice_answer = extract_xml_answer(solution)

    valid_labels = ["A", "B", "C", "D"]
    if isinstance(ground_truth, str) and len(ground_truth) == 1 and ground_truth.isalpha() and ground_truth not in valid_labels:
        valid_labels.append(ground_truth)
    incorrect_format = is_correct_format(solution, valid_labels=valid_labels)
    strict_format = is_strict_answer_only_format(solution, valid_labels=valid_labels)
    reward = float(multiple_choice_answer == ground_truth)
    if strict_answer_only and not strict_format:
        reward = 0.0

    return {
      "score": reward,
      "acc": reward,
      "pred": multiple_choice_answer,
      "incorrect_format": 1 if incorrect_format else 0,
      "strict_answer_only_format": 1 if strict_format else 0,
      "feedback": "",
    }
