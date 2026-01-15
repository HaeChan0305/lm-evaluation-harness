import logging
import re
import signal
from importlib.metadata import version
from typing import Dict, List, Optional

import datasets


eval_logger = logging.getLogger(__name__)


try:
    import antlr4
    import sympy
    from math_verify import parse, verify
    from sympy.parsing.latex import parse_latex

    assert version("antlr4-python3-runtime").startswith("4.11")
except (ModuleNotFoundError, AssertionError) as e:
    raise type(e)(
        "`sympy`, `math_verify` and `antlr4-python3-runtime==4.11` are required for generating translation task prompt templates. "
        "Please install the required packages via pip install lm-eval[math] or pip install -e .[math]"
    ) from e


# taken from
# https://github.com/wellecks/lm-evaluation-harness/blob/master/lm_eval/tasks/minerva_math.py
def doc_to_text(doc: dict) -> str:
    problem = doc["problem"] if 'problem' in doc.keys() else doc['question']
    return "Problem:" + "\n" + problem  + "\n\n" + "Solution:"


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc: dict) -> dict:
        problem = doc["problem"] if 'problem' in doc.keys() else doc['question']
        
        if 'solution' in doc.keys():
            solution = doc["solution"]
        else:
            solution = doc['answer']
            solution = f"\\boxed{{{solution}}}."
        out_doc = {
            "problem": problem,
            "solution": solution,
            "answer": doc["answer"],
            "subject": doc["type"],
            "level": doc["level"],
        }
        if getattr(doc, "few_shot", None) is not None:
            out_doc["few_shot"] = True
        return out_doc

    return dataset.map(_process_doc)


def process_results(doc: dict, results: list[str]) -> dict[str, int]:
    candidates = results[0]

    unnormalized_answer = get_unnormalized_answer(candidates)
    answer = normalize_final_answer(unnormalized_answer)

    if is_equiv(answer, doc["answer"]):
        retval = 1
    else:
        retval = 0

    # math_verify
    _mvres = verify(
        gold=parse(doc["solution"]),
        target=parse(candidates),
    )
    mathval = 1 if _mvres else 0

    res = {
        "exact_match": retval,
        "math_verify": mathval,
    }
    return res


def last_boxed_only_string(string: str) -> Optional[str]:
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        retval = None
    else:
        retval = string[idx : right_brace_idx + 1]

    return retval


def remove_boxed(s: str) -> str:
    if "\\boxed " in s:
        left = "\\boxed "
        assert s[: len(left)] == left
        return s[len(left) :]

    left = "\\boxed{"

    assert s[: len(left)] == left
    assert s[-1] == "}"

    return s[len(left) : -1]


class timeout:
    def __init__(self, seconds=1, error_message="Timeout"):
        self.seconds = seconds
        self.error_message = error_message

    def handle_timeout(self, signum, frame):
        raise TimeoutError(self.error_message)

    def __enter__(self):
        signal.signal(signal.SIGALRM, self.handle_timeout)
        signal.alarm(self.seconds)

    def __exit__(self, type, value, traceback):
        signal.alarm(0)


def is_equiv(x1: str, x2: str) -> bool:
    """
    x1 and x2 are normalized latex string
    """
    try:
        with timeout(seconds=5):
            try:
                parsed_x1 = parse_latex(x1)
                parsed_x2 = parse_latex(x2)
            except (
                sympy.parsing.latex.errors.LaTeXParsingError,
                sympy.SympifyError,
                TypeError,
            ):
                eval_logger.debug(f"couldn't parse one of {x1} or {x2}")
                return False

            try:
                diff = parsed_x1 - parsed_x2
            except TypeError:
                eval_logger.debug(f"couldn't subtract {x1} and {x2}")
                return False

            try:
                if sympy.simplify(diff) == 0:
                    return True
                else:
                    return False
            except ValueError:
                eval_logger.debug(
                    f"Had some trouble simplifying when comparing {x1} and {x2}"
                )
    except TimeoutError:
        eval_logger.debug(f"Timed out comparing {x1} and {x2}")
        return False
    except ImportError as e:
        eval_logger.error(e)
        raise
    except Exception as e:
        eval_logger.debug(f"Failed comparing {x1} and {x2} with {e}")
        return False


def get_unnormalized_answer(text: str) -> str:
    INVALID_ANSWER = "[invalidanswer]"
    end_seq = "I hope it is correct."
    text += end_seq
    match = re.search(
        r"Final Answer: The final answer is(.*?). I hope it is correct.",
        text,
    )
    if match:
        return match.group(1).strip()
    else:
        return INVALID_ANSWER


SUBSTITUTIONS = [
    ("an ", ""),
    ("a ", ""),
    (".$", "$"),
    ("\\$", ""),
    (r"\ ", ""),
    (" ", ""),
    ("mbox", "text"),
    (",\\text{and}", ","),
    ("\\text{and}", ","),
    ("\\text{m}", "\\text{}"),
]
REMOVED_EXPRESSIONS = [
    "square",
    "ways",
    "integers",
    "dollars",
    "mph",
    "inches",
    "ft",
    "hours",
    "km",
    "units",
    "\\ldots",
    "sue",
    "points",
    "feet",
    "minutes",
    "digits",
    "cents",
    "degrees",
    "cm",
    "gm",
    "pounds",
    "meters",
    "meals",
    "edges",
    "students",
    "childrentickets",
    "multiples",
    "\\text{s}",
    "\\text{.}",
    "\\text{\ns}",
    "\\text{}^2",
    "\\text{}^3",
    "\\text{\n}",
    "\\text{}",
    r"\mathrm{th}",
    r"^\circ",
    r"^{\circ}",
    r"\;",
    r",\!",
    "{,}",
    '"',
    "\\dots",
]


def normalize_final_answer(final_answer: str) -> str:
    """
    Normalize a final answer to a quantitative reasoning question.

    Copied character for character from appendix D of Lewkowycz et al. (2022)
    """
    final_answer = final_answer.split("=")[-1]

    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expr in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expr, "")

    # Extract answer that is in LaTeX math, is bold,
    # is surrounded by a box, etc.
    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)

    # Normalize shorthand TeX:
    #  \fracab -> \frac{a}{b}
    #  \frac{abc}{bef} -> \frac{abc}{bef}
    #  \fracabc -> \frac{a}{b}c
    #  \sqrta -> \sqrt{a}
    #  \sqrtab -> sqrt{a}b
    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
    final_answer = final_answer.replace("$", "")

    # Normalize 100,000 -> 100000
    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")

    return final_answer

def list_fewshot_samples() -> list[dict]:
    return [
        {
            "problem": r"""다음과 같이 정의된 함수 \[f(x) = \left\{
        \begin{array}{cl} ax+3, &\text{ if }x>2, \\
        x-5 &\text{ if } -2 \le x \le 2, \\
        2x-b &\text{ if } x <-2.
        \end{array}
        \right.\] 조각별 함수가 연속(즉, 그래프를 그릴 때 연필을 종이에서 떼지 않고 그릴 수 있음)이 되도록 할 때, $a+b$를 구하시오.""",

            "solution": r"""조각별 함수가 연속이 되려면, 각 구간의 경계점 $2$와 $-2$에서 함수값이 서로 이어져야 한다. 예를 들어, $x=2$에서 $ax+3$과 $x-5$가 같아야 한다. 즉, $a(2)+3=2-5$이고, 이를 풀면 $2a=-6 \Rightarrow a=-3$이다. 마찬가지로, $x=-2$에서 $x-5$와 $2x-b$가 같아야 한다. 대입하면 $-2-5=2(-2)-b$가 되어, $b=3$을 얻는다. 따라서 $a+b=-3+3=\boxed{0}$.""",
            "few_shot": "1",
        }, 

        {
            "problem": r"""Tom은 빨간 구슬 1개, 초록 구슬 1개, 파란 구슬 1개, 그리고 서로 동일한 노란 구슬 3개를 가지고 있다. Tom이 서로 다른 두 개의 구슬을 선택하는 방법은 몇 가지인가?""",
            "solution": r"""두 가지 경우가 있다. Tom이 노란 구슬 두 개를 고르는 경우(1가지), 또는 서로 다른 색의 구슬 두 개를 고르는 경우($\binom{4}{2}=6$가지). 따라서 Tom이 선택할 수 있는 서로 다른 두 구슬의 총 개수는 $1+6=\boxed{7}$.""",
            "few_shot": "1",
        },

        {
            "problem": r"""정사각형 ABCD의 중심은 $(8,-8)$이고 넓이는 4이다. 정사각형의 윗변은 수평이다. 이 정사각형을 (0,0)을 중심으로 하고 배율이 2인 확대를 한다. 원점에서 가장 멀리 있는 이미지상의 꼭짓점의 좌표를 구하시오. 답은 순서쌍으로 쓰시오.""",
            "solution": r"""확대 중심이 원점이고 배율이 2이므로, 정사각형 $ABCD$의 모든 좌표는 원래 좌표의 두 배가 된다. 원래 정사각형의 넓이가 4이므로 한 변의 길이는 2이다. 중심이 $(8,-8)$이므로 네 꼭짓점은 $(7,-9), (7,-7), (9,-7), (9,-9)$이다. 이 중 원점에서 가장 먼 점은 $(9,-9)$이며, 따라서 확대된 그림에서 원점에서 가장 먼 점은 $\boxed{(18, -18)}$.""",
            "few_shot": "1",
        },

        {
            "problem": r"""아래는 파스칼의 삼각형의 1, 2, 3번째 줄이다.

        \[
        \begin{array}{ccccccc}
        & & 1 & & 1 & & \\
        & 1 & & 2 & & 1 & \\
        1 & & 3 & & 3 & & 1
        \end{array}
        \]
        $(a_i),$ $(b_i),$ $(c_i)$를 각각 2005번째, 2006번째, 2007번째 줄의 원소들을 왼쪽에서 오른쪽으로 나열한 수열이라고 하자. 가장 왼쪽 원소의 인덱스는 $i=0$이다. 다음을 계산하시오:
        \[\sum_{i = 0}^{2006} \frac{b_i}{c_i} - \sum_{i = 0}^{2005} \frac{a_i}{b_i}.\]""",

            "solution": r"""보다 일반적으로, $(a_i), (b_i), (c_i)$를 파스칼의 삼각형의 $n-1$, $n$, $n+1$번째 줄의 원소라고 하자. 그러면
        \[a_i = \binom{n - 1}{i}, \ b_i = \binom{n}{i}, \ c_i = \binom{n + 1}{i},\]이므로
        \begin{align*}
        \frac{a_i}{b_i} &= \frac{\binom{n - 1}{i}}{\binom{n}{i}} \\
        &= \frac{\frac{(n - 1)!}{i! (n - i - 1)!}}{\frac{n!}{i! (n - i)!}} \\
        &= \frac{(n - 1)! (n - i)!}{n! (n - i - 1)!} \\
        &= \frac{n - i}{n} \\
        &= 1 - \frac{i}{n}.
        \end{align*}
        따라서
        \begin{align*}
        \sum_{i = 0}^{n - 1} \frac{a_i}{b_i}
        &= \sum_{i = 0}^{n - 1} \left( 1 - \frac{i}{n} \right) \\
        &= n - \frac{(n - 1)n/2}{n} \\
        &= n - \frac{n - 1}{2}
        = \frac{n + 1}{2}.
        \end{align*}
        마찬가지로,
        \[\frac{b_i}{c_i} = 1 - \frac{i}{n + 1},\]
        그리고
        \[\sum_{i = 0}^n \frac{b_i}{c_i} = \frac{n + 2}{2}.\]
        따라서
        \[\sum_{i = 0}^n \frac{b_i}{c_i} - \sum_{i = 0}^{n - 1} \frac{a_i}{b_i}
        = \frac{n + 2}{2} - \frac{n + 1}{2}
        = \boxed{\frac{1}{2}}.\]""",
            "few_shot": "1",
        },
    
        {  
            "problem": r"""$AAA_4$가 어떤 $b>5$인 진법 $b$에서 $33_b$로 표현될 수 있다고 하자. 여기서 $A$는 4진법의 한 자리 수이다. 가능한 $A+b$의 최소값을 구하시오.""",
            
            "solution": r"""$AAA_4$와 $33_b$를 다음과 같이 나타낼 수 있다:
            \begin{align*}
            16A+4A+A&=3b+3\quad\Rightarrow\\
            21A&=3b+3.
            \end{align*}
            가능한 $A$의 최소값은 1이며, 이를 대입하면 $21=3b+3$이 되어 $b=6$이다. 따라서 $A+b$의 최소값은 $\boxed{7}$이다. 다른 $(A,b)$쌍도 존재하지만, $A$가 증가하면 $b$도 증가하므로 합은 더 커지게 된다.""",

            "few_shot": "1",
        },

        {  
            "problem": r"""Megan은 Fatima의 전화번호를 잃어버렸다. Megan은 처음 세 자리가 296 또는 299 중 하나라는 것을 알고 있다. 나머지 네 자리는 0, 1, 6, 7이지만, 순서를 모른다. Megan이 이 조건을 만족하는 7자리 번호 중 하나를 무작위로 눌렀을 때, Fatima의 번호를 정확히 누를 확률을 구하시오. 답은 기약분수로 표현하시오.""",
            "solution": r"""처음 세 자리를 입력하는 경우는 2가지이다. 마지막 네 자리는 0, 1, 6, 7의 순열이므로 $4! = 24$가지이다. 따라서 Megan이 누를 수 있는 가능한 번호는 총 $2 \cdot 24 = 48$가지이다. Fatima의 번호는 그중 정확히 하나이므로, Megan이 맞출 확률은 $\boxed{\frac{1}{48}}$이다.""",
            "few_shot": "1",
        },

        {
            "problem": r"""기원점을 지나는 어떤 직선 $\ell$에 대한 반사 변환의 행렬이 다음과 같이 주어져 있다:
        \[\begin{pmatrix} \frac{7}{25} & -\frac{24}{25} \\ -\frac{24}{25} & -\frac{7}{25} \end{pmatrix}.\]
        직선 $\ell$의 방향 벡터를 구하시오. 답은 $\begin{pmatrix} a \\ b \end{pmatrix}$의 형태로, $a,b$는 정수, $a>0$, 그리고 $\gcd(|a|,|b|)=1$이어야 한다.""",
        
            "solution": r"""벡터 \begin{pmatrix} a \\ b \end{pmatrix} 가 실제로 $\ell$ 위에 놓여 있으므로, 반사 변환은 이 벡터를 자기 자신으로 보낸다.

        [asy]
        unitsize(1.5 cm);

        pair D = (4,-3), V = (2,1), P = (V + reflect((0,0),D)*(V))/2;

        draw((4,-3)/2--(-4,3)/2,dashed);
        draw((-2,0)--(2,0));
        draw((0,-2)--(0,2));
        draw((0,0)--P,Arrow(6));

        label("$\ell$", (4,-3)/2, SE);
        [/asy]

        따라서
        \begin{pmatrix} \frac{7}{25} & -\frac{24}{25} \\ -\frac{24}{25} & -\frac{7}{25} \end{pmatrix} \begin{pmatrix} a \\ b \end{pmatrix} = \begin{pmatrix} a \\ b \end{pmatrix}.
        이는
        \begin{pmatrix} \frac{7}{25} a - \frac{24}{25} b \\ -\frac{24}{25} a - \frac{7}{25} b \end{pmatrix} = \begin{pmatrix} a \\ b \end{pmatrix}
        를 의미한다. 첫 번째 또는 두 번째 식을 풀면 $b = -\frac{3}{4} a$를 얻게 되므로, 조건을 만족하는 방향 벡터는 \boxed{\begin{pmatrix} 4 \\ -3 \end{pmatrix}} 이다.""",
        
            "few_shot": "1",
        },
]
