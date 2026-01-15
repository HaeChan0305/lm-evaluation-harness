"""
Custom utilities for boxed answer extraction and pass@8/accuracy@8 metrics.
Used for MMLU-Pro, GPQA, and BBH benchmarks with \boxed{} answer format.
"""

import re
import random
from functools import partial
from typing import List

import datasets


# ============================================================
# MMLU-Pro specific functions
# ============================================================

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


# ============================================================
# GPQA specific functions  
# ============================================================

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
            "answer": f"{chr(65 + correct_answer_index)}",  # A, B, C, or D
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


# ============================================================
# BBH specific functions
# ============================================================

def bbh_doc_to_text(doc) -> str:
    """Format BBH question with boxed instruction"""
    prompt = "Let's think step by step and output the final answer within \\boxed{}.\n\n"
    prompt += f"Q: {doc['input']}\n"
    prompt += "A:"
    return prompt


# ============================================================
# Helper function to extract answer from boxed format
# ============================================================

def extract_boxed_answer(text: str) -> str:
    """Extract answer from \boxed{...} format"""
    # Try to extract from \boxed{...}
    pattern = r'\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}'
    matches = re.findall(pattern, text)
    if matches:
        answer = matches[-1].strip()
        # Extract just the letter if it's a choice
        letter_match = re.search(r'^([A-J])(?:\)|\.|\s|$)', answer, re.IGNORECASE)
        if letter_match:
            return letter_match.group(1).upper()
        if len(answer) == 1 and answer.upper() in 'ABCDEFGHIJ':
            return answer.upper()
        return answer
    
    # Fallback patterns
    match = re.search(r'answer\s+is\s*[:\s]*\(?([A-J])\)?', text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    
    matches = re.findall(r'\(([A-J])\)', text, re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    
    return "[invalid]"


def normalize_answer(answer: str) -> str:
    """Normalize answer for comparison"""
    if not answer:
        return ""
    answer = str(answer).strip().upper()
    # Remove parentheses
    answer = answer.replace("(", "").replace(")", "")
    return answer


# ============================================================
# Custom process_results functions for pass@8 and accuracy@8
# ============================================================

def process_results_pass_at_8(doc, results):
    """
    Process results for pass@8 and accuracy@8 metrics.
    
    Args:
        doc: The document containing the ground truth answer
        results: A list of 8 extracted answers for this document
    
    Returns:
        dict with pass@8 score (1 if any correct, 0 otherwise)
        and accuracy@8 (average correct out of 8)
    """
    target = doc.get("answer", doc.get("target", ""))
    target = normalize_answer(target)
    
    if not results:
        return {"pass@8": 0, "accuracy@8": 0.0}
    
    # Count correct responses
    num_correct = 0
    for res in results:
        res_clean = normalize_answer(res)
        if res_clean == target:
            num_correct += 1
    
    any_correct = 1 if num_correct > 0 else 0
    accuracy = num_correct / len(results)
    
    return {
        "pass@8": any_correct,
        "accuracy@8": accuracy,
    }
