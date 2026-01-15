"""
BBH boxed format utilities.
Supports configurable k for pass@k and accuracy@k metrics via 'repeats' parameter in YAML.
Each subset has customized answer choices in the prompt.
"""

import re


def bbh_doc_to_text(doc) -> str:
    """Format BBH question with boxed instruction and answer choices."""
    input_text = doc.get("input", "")
    target = doc.get("target", "")
    
    # Detect answer type from input and target
    has_options = "Options:" in input_text or re.search(r'\([A-Z]\)', input_text)
    
    if has_options:
        # Multiple choice - extract the choices
        choice_match = re.findall(r'\(([A-Z])\)', input_text)
        if choice_match:
            unique_choices = sorted(set(choice_match))
            choices_boxed = ", ".join([f"\\boxed{{({c})}}" for c in unique_choices])
            prompt = f"Let's reason step by step and output the final answer within \\boxed{{}}. Note that depending on the given options, the final answer must be a multiple-choice option among {choices_boxed}. No other format is allowed.\n\n"
        else:
            prompt = "Let's reason step by step and output the final answer within \\boxed{}.\n\n"
    elif "- Yes" in input_text and "- No" in input_text:
        # Yes/No format
        prompt = "Let's reason step by step and output the final answer within \\boxed{}. Note that the final answer must be either \\boxed{Yes} or \\boxed{No}. No other format is allowed.\n\n"
    elif target.lower() in ["true", "false"]:
        # Boolean expressions
        prompt = "Let's reason step by step and output the final answer within \\boxed{}. Note that the final answer must be either \\boxed{True} or \\boxed{False}. No other format is allowed.\n\n"
    elif target.lower() in ["valid", "invalid"]:
        # Formal fallacies
        prompt = "Let's reason step by step and output the final answer within \\boxed{}. Note that the final answer must be either \\boxed{valid} or \\boxed{invalid}. No other format is allowed.\n\n"
    elif target.lower() in ["yes", "no"]:
        # Yes/No answer
        prompt = "Let's reason step by step and output the final answer within \\boxed{}. Note that the final answer must be either \\boxed{Yes} or \\boxed{No}. No other format is allowed.\n\n"
    else:
        # Free-form answer (numbers, text, etc.)
        prompt = "Let's reason step by step and output the final answer within \\boxed{}.\n\n"
    
    prompt += f"Q: {input_text}\n"
    prompt += "A:"
    return prompt


def normalize_answer(answer: str) -> str:
    """Normalize answer for comparison"""
    if not answer:
        return ""
    answer = str(answer).strip()
    return answer.lower().strip()


def process_results_pass_at_k(doc, results):
    """
    Process results for pass@k and accuracy@k metrics.
    k is automatically determined by the number of results (set by 'repeats' in YAML).
    """
    target = doc.get("answer", doc.get("target", ""))
    target = normalize_answer(target)
    
    k = len(results) if results else 1
    
    if not results:
        return {"pass_at_k": 0, "accuracy_at_k": 0.0}
    
    num_correct = 0
    for res in results:
        res_clean = normalize_answer(res)
        if res_clean == target:
            num_correct += 1
    
    any_correct = 1 if num_correct > 0 else 0
    accuracy = num_correct / len(results)
    
    return {
        "pass_at_k": any_correct,
        "accuracy_at_k": accuracy,
    }


# Alias for backward compatibility
process_results_pass_at_8 = process_results_pass_at_k
