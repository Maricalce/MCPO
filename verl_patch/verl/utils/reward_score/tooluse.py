import json
import re
from collections import Counter

from verl.utils.reward_score.reasoning_format import answer_for_verifier


def extract_actions(text: str) -> list[str]:
    """Extract all action names after 'Action:' occurrences."""
    actions = re.findall(r"Action:\s*(\w+)", text)
    return actions


def _extract_first_json_object(text: str, start_idx: int) -> tuple[str | None, int]:
    """
    Extract a single JSON object starting at the first '{' at/after start_idx.

    This is a small state machine that supports nested braces and strings with escapes.
    Returns (json_text, next_index). If not found/complete, returns (None, start_idx).
    """
    n = len(text)
    i = start_idx
    while i < n and text[i] != "{":
        i += 1
    if i >= n:
        return None, start_idx

    depth = 0
    in_str = False
    escape = False
    j = i
    while j < n:
        ch = text[j]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[i : j + 1], j + 1
        j += 1

    return None, start_idx


def extract_action_inputs(text: str) -> dict:
    """Extract and merge all JSON blocks following 'Action Input:'."""
    combined_dict: dict = {}
    # Find each "Action Input:" marker and parse the next JSON object robustly.
    for m in re.finditer(r"Action Input:\s*", text):
        block, _ = _extract_first_json_object(text, m.end())
        if not block:
            continue
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            combined_dict.update(parsed)
    return combined_dict


def merge_action_inputs(action_inputs_list: list[dict]) -> dict:
    """Merge a list of action input dicts into a single dict."""
    combined = {}
    for d in action_inputs_list:
        if d:
            combined.update(d)
    return combined


def is_correct_format(text: str) -> bool:
    """Check if the text contains the expected Action/Action Input format."""
    pattern = re.compile(r"Action:.*?\nAction Input:.*?", re.DOTALL)
    return pattern.search(text) is not None


def compute_score(solution: str, ground_truth: str) -> dict:
    """
    Compute score for tooluse task (no feedback field).

    Args:
        solution: The model's response text
        ground_truth: JSON string containing list of dicts with 'Action' and 'Action_Input' keys
                      e.g., '[{"Action": "search", "Action_Input": "{\"query\": \"test\"}"}]'

    Returns:
        dict with score, acc, pred, incorrect_format
    """
    answer, envelope_ok = answer_for_verifier(solution)
    if not envelope_ok:
        return {
            "score": -1.0,
            "acc": 0.0,
            "pred": "",
            "incorrect_format": 1,
        }
    
    # Parse ground truth
    try:
        gt_list = json.loads(ground_truth)
    except json.JSONDecodeError:
        if isinstance(ground_truth, list):
            gt_list = ground_truth
        else:
            return {
                "score": 0.0,
                "acc": 0.0,
                "pred": "",
                "incorrect_format": 1,
            }

    # Extract ground truth actions and action inputs
    gt_actions = [item["Action"] for item in gt_list]
    gt_action_inputs_list = []
    for item in gt_list:
        try:
            parsed_input = (
                json.loads(item["Action_Input"])
                if isinstance(item["Action_Input"], str)
                else item["Action_Input"]
            )
            gt_action_inputs_list.append(parsed_input)
        except (json.JSONDecodeError, KeyError):
            gt_action_inputs_list.append({})
    gt_action_inputs = merge_action_inputs(gt_action_inputs_list)

    # The verifier sees only the final answer; reasoning may discuss rejected tools.
    pred_actions = extract_actions(answer)
    pred_action_inputs = extract_action_inputs(answer)

    # Check correctness
    actions_correct = Counter(pred_actions) == Counter(gt_actions)
    action_inputs_correct = pred_action_inputs == gt_action_inputs

    is_correct = actions_correct and action_inputs_correct
    reward = 1.0 if is_correct else 0.0

    correct_format = is_correct_format(answer)
    prediction = f"Actions: {pred_actions}, Inputs: {pred_action_inputs}"

    return {
        "score": reward,
        "acc": reward,
        "pred": prediction,
        "incorrect_format": 0 if correct_format else 1,
    }

