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
    return "Problem:" + "\n" + doc["problem"] + "\n\n" + "Solution:"


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc: dict) -> dict:
        out_doc = {
            "problem": doc["problem"],
            "solution": doc["solution"],
            "answer": doc["answer"],
            "subject": doc["subject"],
            "level": doc["level"],
            "unique_id": doc["unique_id"],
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
            "problem": r"""Let \[f(x) = \left\{
        \begin{array}{cl} ax+3, &\text{ if }x>2, \\
        x-5 &\text{ if } -2 \le x \le 2, \\
        2x-b &\text{ if } x <-2.
        \end{array}
        \right.\]Find $a+b$ if the piecewise function is continuous (which means that its graph can be drawn without lifting your pencil from the paper).""",

            "solution": r"""For the piecewise function to be continuous, the cases must "meet" at $2$ and $-2$. For example, $ax+3$ and $x-5$ must be equal when $x=2$. This implies $a(2)+3=2-5$, which we solve to get $2a=-6 \Rightarrow a=-3$. Similarly, $x-5$ and $2x-b$ must be equal when $x=-2$. Substituting, we get $-2-5=2(-2)-b$, which implies $b=3$. So $a+b=-3+3=\boxed{0}$.""",
            "few_shot": "1",
        }, 

        {
            "problem": r"""Tom has a red marble, a green marble, a blue marble, and three identical yellow marbles. How many different groups of two marbles can Tom choose?""",
            "solution": r"""There are two cases here, either Tom chooses two yellow marbles (1 result), or he chooses two marbles of different colors ($\binom{4}{2}=6$ results). The total number of distinct pairs of marbles Tom can choose is $1+6=\boxed{7}$.""",
            "few_shot": "1",
        },

        {
            "problem": r"""Square ABCD has its center at $(8,-8)$ and has an area of 4 square units. The top side of the square is horizontal. The square is then dilated with the dilation center at (0,0) and a scale factor of 2. What are the coordinates of the vertex of the image of square ABCD that is farthest from the origin? Give your answer as an ordered pair.""",
            "solution": r"""With the center of dilation at the origin and a scale factor of 2, all the coordinates of square $ABCD$ are twice the coordinates of its preimage. The preimage has an area of 4 square units, so its side length is 2 units. Since the center of the preimage is at $(8, -8)$, the four vertices of the preimage are at $(7, -9), (7, -7), (9, -7)$ and $(9, -9)$. The point $(9, -9)$ is the farthest from the origin on the preimage, so the point farthest from the origin on the image of square $ABCD$ is $\boxed{(18, -18)}.$""",
            "few_shot": "1",
        },

        {
            "problem": r"""Shown below are rows 1, 2, and 3 of Pascal's triangle.

        \[
        \begin{array}{ccccccc}
        & & 1 & & 1 & & \\
        & 1 & & 2 & & 1 & \\
        1 & & 3 & & 3 & & 1
        \end{array}
        \]Let $(a_i),$ $(b_i),$ $(c_i)$ be the sequence, from left to right, of elements in the 2005th, 2006th, and 2007th rows, respectively, with the leftmost element occurring at $i = 0.$ Compute
        \[\sum_{i = 0}^{2006} \frac{b_i}{c_i} - \sum_{i = 0}^{2005} \frac{a_i}{b_i}.\]""",

            "solution": r"""More generally, suppose $(a_i),$ $(b_i),$ $(c_i)$ represent the entries in rows $n - 1,$ $n,$ $n + 1$ of Pascal's triangle. Then
        \[a_i = \binom{n - 1}{i}, \ b_i = \binom{n}{i}, \ c_i = \binom{n + 1}{i},\]so
        \begin{align*}
        \frac{a_i}{b_i} &= \frac{\binom{n - 1}{i}}{\binom{n}{i}} \\
        &= \frac{\frac{(n - 1)!}{i! (n - i - 1)!}}{\frac{n!}{i! (n - i)!}} \\
        &= \frac{(n - 1)! (n - i)!}{n! (n - i - 1)!} \\
        &= \frac{n - i}{n} \\
        &= 1 - \frac{i}{n}.
        \end{align*}Hence,
        \begin{align*}
        \sum_{i = 0}^{n - 1} \frac{a_i}{b_i} &= \sum_{i = 0}^{n - 1} \left( 1 - \frac{i}{n} \right) \\
        &= n - \frac{(n - 1)n/2}{n} \\
        &= n - \frac{n - 1}{2} = \frac{n + 1}{2}.
        \end{align*}Likewise,
        \[\frac{b_i}{c_i} = 1 - \frac{i}{n + 1},\]and
        \[\sum_{i = 0}^n \frac{b_i}{c_i} = \frac{n + 2}{2}.\]Hence,
        \[\sum_{i = 0}^n \frac{b_i}{c_i} - \sum_{i = 0}^{n - 1} \frac{a_i}{b_i} = \frac{n + 2}{2} - \frac{n + 1}{2} = \boxed{\frac{1}{2}}.\]""",

        "few_shot": "1",
        },
    
        {  
            "problem": r"""If $AAA_4$ can be expressed as $33_b$, where $A$ is a digit in base 4 and $b$ is a base greater than 5, what is the smallest possible sum $A+b$?""",
            
            "solution": r"""We can rewrite $AAA_4$ and $33_b$ to get \begin{align*}
            16A+4A+A&=3b+3\quad\Rightarrow\\
            21A&=3b+3.
            \end{align*}The smallest possible value for $A$ is 1, which gives us $21=3b+3$ and $b=6$. So the smallest sum $A+b=\boxed{7}$. While there are other values for $A$ and $b$ that work, increasing $A$ will increase $b$, resulting in a larger sum.""",

            "few_shot": "1",
        },

        {  
            "problem": r"""Megan has lost Fatima's phone number. Megan knows that the first three digits are either 296 or 299. The remaining four digits are 0, 1, 6 and 7, but she isn't sure of the order of these digits. If Megan randomly dials a seven-digit number that meets these conditions, what is the probability that she dials Fatima's correct number? Express your answer as a common fraction.""",
            "solution": r"""There are 2 different ways in which Megan can type the first three numbers. There are $4! = 24$ different orderings of the digits 0, 1, 6 and 7 for the last four digits. So, there are $2 \cdot 24 = 48$ different numbers she can dial. Since exactly one number will be Fatima's, there is a $\boxed{\frac{1}{48}}$ probability of Megan guessing it right.""",
            "few_shot": "1",
        },

        {
            "problem": r"""The matrix for reflecting over a certain line $\ell,$ which passes through the origin, is given by
        \[\begin{pmatrix} \frac{7}{25} & -\frac{24}{25} \\ -\frac{24}{25} & -\frac{7}{25} \end{pmatrix}.\]Find the direction vector of line $\ell.$ Enter your answer in the form $\begin{pmatrix} a \\ b \end{pmatrix},$ where $a,$ and $b$ are integers, $a > 0,$ and $\gcd(|a|,|b|) = 1.$""",
        
            "solution": r"""Since $\begin{pmatrix} a \\ b \end{pmatrix}$ actually lies on $\ell,$ the reflection takes this vector to itself.

        [asy]
        unitsize(1.5 cm);

        pair D = (4,-3), V = (2,1), P = (V + reflect((0,0),D)*(V))/2;

        draw((4,-3)/2--(-4,3)/2,dashed);
        draw((-2,0)--(2,0));
        draw((0,-2)--(0,2));
        draw((0,0)--P,Arrow(6));

        label("$\ell$", (4,-3)/2, SE);
        [/asy]

        Then
        \[\begin{pmatrix} \frac{7}{25} & -\frac{24}{25} \\ -\frac{24}{25} & -\frac{7}{25} \end{pmatrix} \begin{pmatrix} a \\ b \end{pmatrix} = \begin{pmatrix} a \\ b \end{pmatrix}.\]This gives us
        \[\begin{pmatrix} \frac{7}{25} a - \frac{24}{25} b \\ -\frac{24}{25} a - \frac{7}{25} b \end{pmatrix} = \begin{pmatrix} a \\ b \end{pmatrix}.\]Then $\frac{7}{25} a - \frac{24}{25} b = a$ and $-\frac{24}{25} a - \frac{7}{25} b = b.$ Either equation reduces to $b = -\frac{3}{4} a,$ so the vector we seek is $\boxed{\begin{pmatrix} 4 \\ -3 \end{pmatrix}}.$""",
        
            "few_shot": "1",
        },
    ]