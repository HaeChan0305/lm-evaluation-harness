"""
GPQA boxed format utilities.
Supports configurable k for pass@k and accuracy@k metrics via 'repeats' parameter in YAML.
"""

import re
import random
import datasets


def gpqa_preprocess(text):
    if text is None:
        return " "
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def gpqa_process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc):
        choices = [
            gpqa_preprocess(doc["Incorrect Answer 1"]),
            gpqa_preprocess(doc["Incorrect Answer 2"]),
            gpqa_preprocess(doc["Incorrect Answer 3"]),
            gpqa_preprocess(doc["Correct Answer"]),
        ]
        
        random.shuffle(choices)
        correct_answer_index = choices.index(gpqa_preprocess(doc["Correct Answer"]))
        
        out_doc = {
            "choice1": choices[0],
            "choice2": choices[1],
            "choice3": choices[2],
            "choice4": choices[3],
            "choices": [choices[0], choices[1], choices[2], choices[3]],
            "answer": f"{chr(65 + correct_answer_index)}",
            "Question": doc["Question"],
        }
        return out_doc
    
    return dataset.map(_process_doc)


def gpqa_doc_to_text(doc) -> str:
    """Format GPQA question with boxed instruction"""
    prompt = "Let's think step by step and output the final letter answer within \\boxed{}.\n\n"
    prompt += f"Question: {doc['Question']}\n"
    prompt += "Choices:\n"
    prompt += f"(A) {doc['choice1']}\n"
    prompt += f"(B) {doc['choice2']}\n"
    prompt += f"(C) {doc['choice3']}\n"
    prompt += f"(D) {doc['choice4']}\n"
    return prompt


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
