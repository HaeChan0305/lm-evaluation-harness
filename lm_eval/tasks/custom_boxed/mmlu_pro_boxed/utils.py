"""
MMLU-Pro boxed format utilities.
Supports configurable k for pass@k and accuracy@k metrics via 'repeats' parameter in YAML.
"""

import re
from functools import partial


mmlu_choices = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]


def mmlu_pro_doc_to_text(doc) -> str:
    """Format MMLU-Pro question with boxed instruction"""
    question = doc["question"]
    options = doc["options"]
    
    prompt = "Let's think step by step and output the final letter answer within \\boxed{}.\n\n"
    prompt += "Question:\n"
    prompt += question + "\n"
    prompt += "Options:\n"
    
    for i, opt in enumerate(options):
        if i >= len(mmlu_choices):
            break
        prompt += "{}. {}\n".format(mmlu_choices[i], opt)
    
    return prompt


def mmlu_pro_process_docs(dataset, subject):
    return dataset.filter(lambda x: x["category"] == subject)


mmlu_pro_process_biology = partial(mmlu_pro_process_docs, subject="biology")
mmlu_pro_process_business = partial(mmlu_pro_process_docs, subject="business")
mmlu_pro_process_chemistry = partial(mmlu_pro_process_docs, subject="chemistry")
mmlu_pro_process_computer_science = partial(mmlu_pro_process_docs, subject="computer science")
mmlu_pro_process_economics = partial(mmlu_pro_process_docs, subject="economics")
mmlu_pro_process_engineering = partial(mmlu_pro_process_docs, subject="engineering")
mmlu_pro_process_health = partial(mmlu_pro_process_docs, subject="health")
mmlu_pro_process_history = partial(mmlu_pro_process_docs, subject="history")
mmlu_pro_process_law = partial(mmlu_pro_process_docs, subject="law")
mmlu_pro_process_math = partial(mmlu_pro_process_docs, subject="math")
mmlu_pro_process_other = partial(mmlu_pro_process_docs, subject="other")
mmlu_pro_process_philosophy = partial(mmlu_pro_process_docs, subject="philosophy")
mmlu_pro_process_physics = partial(mmlu_pro_process_docs, subject="physics")
mmlu_pro_process_psychology = partial(mmlu_pro_process_docs, subject="psychology")


def normalize_answer(answer: str) -> str:
    """Normalize answer for comparison"""
    if not answer:
        return ""
    answer = str(answer).strip().upper()
    answer = answer.replace("(", "").replace(")", "")
    return answer


def process_results_pass_at_k(doc, results):
    """
    Process results for pass@k and accuracy@k metrics.
    k is automatically determined by the number of results (set by 'repeats' in YAML).
    
    Returns metrics with generic names: pass_at_k, accuracy_at_k
    The actual k value is printed in the console output.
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
