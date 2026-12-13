"""
Qubix solver engine (no user interface in this file).

Focused scope:
  * Minors, cofactors, and cofactor expansion
  * Inverse existence (det(A) != 0, invertible / non-singular) and
    adjugate method: A^(-1) = adj(A) / det(A)
  * Matrix transformations T(x) = Ax and 1-2 vector plotting prompts
"""

import os
import re

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication,
    parse_expr,
    standard_transformations,
)

try:
    import streamlit as st
except ImportError:
    st = None

try:
    from groq import Groq
except ImportError:
    Groq = None

MODEL = "openai/gpt-oss-120b"
DEFER_AI = False
LAST = {"op": None, "defer_q": None, "card": None}


def _get_groq_key():
    if st is not None:
        try:
            if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"]:
                return str(st.secrets["GROQ_API_KEY"]).strip()
        except Exception:
            pass
    env_key = os.getenv("GROQ_API_KEY")
    return env_key.strip() if env_key else None


def _get_groq_client():
    api_key = _get_groq_key()
    if Groq is None or not api_key:
        return None
    return Groq(api_key=api_key)

TAKEAWAYS = {
    "cofactor": "Minor Mᵢⱼ is the det after deleting row i and col j; cofactor Cᵢⱼ = (−1)^(i+j)Mᵢⱼ.",
    "adjugate": "adj(A) is the transpose of the cofactor matrix; when det(A) ≠ 0, A⁻¹ = adj(A) / det(A).",
    "inverse": "A square matrix A is invertible (non-singular) iff det(A) ≠ 0; when det(A) ≠ 0, A⁻¹ = adj(A) / det(A).",
    "transform": "A matrix transformation T(x) = Ax maps input x to output Ax.",
    "vector": "A vector from the origin has components, magnitude (length), and direction.",
}

SUPPORTED_REMINDER = (
    "Right now, Qubix covers **minors, cofactors, and cofactor expansion**, "
    "**inverse existence ($\\det(A) \\neq 0$, invertible / non-singular)** and the "
    "**adjugate method ($A^{-1} = \\operatorname{adj}(A)/\\det(A)$)**, and "
    "**matrix / vector transformations**.\n\n"
    "Try one of these instead:\n"
    "- `cofactor [[2, 0, 1], [1, 3, 2], [1, 1, 1]]`\n"
    "- `cofactor along col 2 [[2, 0, 1], [1, 3, 2], [1, 1, 1]]`\n"
    "- `adjugate [[1, 2], [3, 4]]`\n"
    "- `inverse [[1, 2], [3, 4]]`\n"
    "- `transform [[0, -1], [1, 0]] on vector [1, 2]`\n"
    "- `plot vector [1, 2, 3]`\n"
    "- `plot vectors [1, 2] and [2, -1]`"
)


def _hint(example):
    return f"\n\n**Example:** `{example}`"


TRANSFORMS = standard_transformations + (implicit_multiplication, convert_xor)
MATRIX_RE = re.compile(r"\[\s*\[.*?\]\s*\]", re.DOTALL)
VECTOR_RE = re.compile(r"\[[^\[\]]*\]")
SAFE_RE = re.compile(r"^[\d\s\[\],.+\-*/()^a-zA-Z]*$")

HELP_TEXT = """
I can currently help with:

**Minors, Cofactors & Cofactor Expansion**
- `cofactor [[1, 2, 3], [0, 4, 5], [1, 0, 6]]`
- `cofactor along row 2 [[1, 2, 3], [0, 4, 5], [1, 0, 6]]`
- `cofactor along col 3 [[1, 2, 3], [0, 4, 5], [1, 0, 6]]`

**Inverse Existence & Adjugate Method**
- `adjugate [[1, 2], [3, 4]]`
- `inverse [[1, 2], [3, 4]]`  *(checks $\\det(A) \\neq 0$ and computes $A^{-1} = \\operatorname{adj}(A)/\\det(A)$)*

**Transformations & Vectors**
- `transform [[0, -1], [1, 0]] on vector [1, 2]`
- `plot vector [1, 2, 3]`
- `plot vectors [1, 2] and [2, -1]`
"""

EXAMPLES = [
    "cofactor [[1, 2, 3], [0, 4, 5], [1, 0, 6]]",
    "cofactor along col 2 [[1, 2, 3], [0, 4, 5], [1, 0, 6]]",
    "adjugate [[1, 2], [3, 4]]",
    "inverse [[1, 2], [3, 4]]",
    "transform [[0, -1], [1, 0]] on vector [1, 2]",
    "plot vector [1, 2, 3]",
    "plot vectors [1, 2] and [2, -1]",
    "What is the difference between a singular and a non-singular matrix?",
]


# ---------------------------------------------------------------------------
# Chat context helpers
# ---------------------------------------------------------------------------
def _split_follow_up_context(text):
    """Return (history_block, current_message) when wrapped by build_chat_context()."""
    raw = text or ""
    marker = "Current follow-up message: "
    if "Conversation so far in this chat:" in raw and marker in raw:
        prefix, current = raw.rsplit(marker, 1)
        history = prefix.split("Conversation so far in this chat:", 1)[1].strip()
        return history, current.strip()
    return "", raw.strip()


def _extract_history_inputs(history_block):
    """Safely pull matrices and vectors from prior turns as fallback for follow-ups."""
    if not history_block:
        return [], []
    normalized = normalize_input(history_block)
    mats = []
    for raw_mat in MATRIX_RE.findall(normalized):
        try:
            mats.append(parse_matrix(raw_mat))
        except Exception:
            continue
    rest = MATRIX_RE.sub(" M ", normalized)
    vecs = []
    for v in VECTOR_RE.findall(rest):
        if not SAFE_RE.match(v):
            continue
        try:
            items = [to_number(x) for x in v[1:-1].split(",") if x.strip()]
            if items:
                vecs.append(sp.Matrix(items))
        except Exception:
            continue
    return mats, vecs


def _detect_history_topic(history_block):
    """Identify the most recent supported topic mentioned in prior chat turns."""
    hl = (history_block or "").lower()
    if not hl:
        return None
    for topic, pat in reversed(_TOPIC_PATTERNS):
        if re.search(pat, hl):
            return topic
    if "vector" in hl:
        return "vector"
    return None


def _fallback_follow_up_explanation(history_block, current_q):
    """Deterministic explanation when Cloud AI is unavailable during a follow-up."""
    topic = _detect_history_topic(history_block)
    hist_mats, _ = _extract_history_inputs(history_block)
    mat_note = ""
    if hist_mats:
        A = hist_mats[-1]
        mat_note = f" For your {A.rows}×{A.cols} matrix `{A.tolist()}`,"

    if topic in ("inverse", "adjugate"):
        return (
            f"**Simple recap:**{mat_note} first check $\\det(A) \\neq 0$ "
            "(if $\\det(A) = 0$, the matrix is singular and has no inverse). "
            "Build cofactors $C_{ij} = (-1)^{i+j}M_{ij}$, transpose to get $\\operatorname{adj}(A) = C^T$, "
            "and divide by $\\det(A)$: $A^{-1} = \\frac{1}{\\det(A)}\\operatorname{adj}(A)$.\n\n"
            "**Common mistake:** forgetting to transpose $C$ when forming $\\operatorname{adj}(A)$."
        )
    if topic in ("cofactor", "minor", "expansion"):
        return (
            f"**Simple recap:**{mat_note} to find minor $M_{ij}$, delete row $i$ and "
            "column $j$ and take the determinant of what remains. Multiply by the checkerboard sign "
            "$(-1)^{i+j}$ (`+`, `-`, `...`) to get cofactor $C_{ij}$, then expand along a row or column.\n\n"
            "**Common mistake:** mixing up row/column indices or dropping a negative sign in $(-1)^{i+j}$."
        )
    if topic == "transform":
        return (
            f"**Simple recap:**{mat_note} a linear transformation "
            "$T(\\mathbf{x}) = A\\mathbf{x}$ takes the dot product of each row of $A$ with vector "
            "$\\mathbf{x}$ (or combines the columns of $A$ weighted by the entries of $\\mathbf{x}$).\n\n"
            "**Common mistake:** multiplying when the column count of $A$ does not match the length of $\\mathbf{x}$."
        )
    return (
        f"AI explanations are unavailable right now for `{current_q}` (check `GROQ_API_KEY` in Streamlit Secrets), "
        "but exact symbolic calculations still work.\n\n" + SUPPORTED_REMINDER
    )


def _format_ai_user_prompt(question, history_block=""):
    q = (question or "").strip()
    if not history_block:
        return q
    return (
        f"Previous turn in chat:\n{history_block[-1400:]}\n\n"
        f"User follow-up: {q}\n"
        "Give a brief 3-bullet plain-English explanation using only the verified "
        "numbers above. Do not re-derive all steps."
    )


# ---------------------------------------------------------------------------
# AI helpers (Groq Cloud API)
# ---------------------------------------------------------------------------
TUTOR_SYSTEM = (
    "You are a concise linear algebra tutor for Qubix. Only answer theory "
    "questions about: (1) minors, cofactors, and cofactor expansion, "
    "(2) inverse existence (det(A) != 0, invertible / non-singular) and the "
    "adjugate formula A^(-1) = adj(A) / det(A), and (3) matrix/vector "
    "transformations T(x) = Ax. If asked anything outside these topics, "
    "politely decline and redirect to those topics. When the user says they "
    "don't understand or asks to explain a previous step more simply, DO NOT "
    "recalculate or repeat all steps—explain the idea in 3 short plain-English "
    "bullet points using the exact numbers already shown in the previous answer. "
    "Keep responses under 130 words, never write code, close every $...$ pair "
    "on the same line, and never use \\begin{matrix}, \\left[, \\right], "
    "\\textcolor, or \\cancel."
)
EXPLAIN_SYSTEM = (
    "You are a linear algebra tutor. In at most 55 words, explain the IDEA of the "
    "method in plain words and give one tip to avoid a common mistake. Do NOT "
    "recalculate or change any numbers. Write inline vectors/scalars simply "
    "(like `[-2, 1]`, `A`, `T(x) = Ax`) and keep any `$...$` expression short, "
    "closed on the same line, with NO \\begin{matrix}, \\left[, or \\right]."
)

_THEORY_KEYWORDS = (
    "minor", "cofactor", "adjugate", "adjoint", "inverse", "invertible",
    "singular", "non-singular", "nonsingular", "transform", "transformation",
    "mapping", "image", "vector", "determinant", "det",
)

_FOLLOW_UP_EXPLAIN_RE = re.compile(
    r"\b(explain|simpler|simply|clarify|break\s+it\s+down|why|how|"
    r"that\s+step|previous\s+step|last\s+step|steps?|"
    r"don'?t\s+get|dont\s+get|didn'?t\s+get|didnt\s+get|"
    r"don'?t\s+understand|dont\s+understand|confused|confusing|"
    r"elaborate|walk\s+me\s+through|what\s+happened|meaning)\b",
    re.I,
)

_ENVS = r"(?:[pbBvV]?matrix|array|cases|aligned)"
_BLOCK_RE = r"\\begin\{" + _ENVS + r"\}.*?\\end\{" + _ENVS + r"\}"
_ENV = re.compile(r"\\begin\{(" + _ENVS + r")\}(.*?)\\end\{\1\}", re.S)
_MATH_SPAN = re.compile(r"(\$\$.*?\$\$|\$[^$\n]+?\$)", re.S)


def _fix_rows(m):
    body = re.sub(r"(?<!\\)\\(?=\s)", lambda _: "\\\\", m.group(2))
    return "\\begin{%s}%s\\end{%s}" % (m.group(1), body, m.group(1))


def fix_math(text):
    if not text or "\\" not in text:
        return text
    text = re.sub(r"\\\[(.+?)\\\]", lambda m: "$$" + m.group(1) + "$$", text, flags=re.S)
    text = re.sub(r"\\\((.+?)\\\)", lambda m: "$" + m.group(1) + "$", text, flags=re.S)
    text = _ENV.sub(_fix_rows, text)
    parts = _MATH_SPAN.split(text)
    for i in range(0, len(parts), 2):
        seg = re.sub(r"\(\s*(" + _BLOCK_RE + r")\s*\)", r"\1", parts[i], flags=re.S)
        parts[i] = re.sub(_BLOCK_RE, lambda m: "$\\displaystyle " + m.group(0) + "$", seg, flags=re.S)
    return "".join(parts)


def fix_math_stream(text):
    t = text or ""
    for open_delim, close_delim in (("\\begin{", "\\end{"), ("\\(", "\\)"), ("\\[", "\\]")):
        i = t.rfind(open_delim)
        if i != -1 and t.find(close_delim, i) == -1:
            t = t[:i]
    open_at, k = None, 0
    while k < len(t):
        if t[k] == "$":
            tok = "$$" if t.startswith("$$", k) else "$"
            if open_at is None:
                open_at, open_tok = k, tok
            elif tok == open_tok:
                open_at = None
            k += len(tok)
        else:
            k += 1
    if open_at is not None:
        t = t[:open_at]
    t = re.sub(r"\\[A-Za-z]*$", "", t)
    t = re.sub(r"\(\s*$", "", t)
    return fix_math(t)


def _yield_sanitized_stream(raw_chunks):
    """Yield incremental deltas so incomplete trailing LaTeX never stays unclosed."""
    accumulated = ""
    emitted = ""
    for piece in raw_chunks:
        if not piece:
            continue
        accumulated += piece
        safe = fix_math_stream(accumulated)
        if safe.startswith(emitted):
            delta = safe[len(emitted):]
            if delta:
                emitted = safe
                yield delta
        else:
            emitted = safe
            yield safe


def _messages(system, user):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _chat(system, user, temperature=0.2, max_tokens=250):
    client = _get_groq_client()
    if client is None:
        raise RuntimeError("GROQ_API_KEY is not configured or 'groq' package is missing.")
    response = client.chat.completions.create(
        model=MODEL,
        messages=_messages(system, user),
        temperature=temperature,
        max_tokens=max_tokens,
    )
    content = response.choices[0].message.content or ""
    return fix_math(content)


def _stream(system, user, temperature=0.2, max_tokens=250):
    client = _get_groq_client()
    if client is None:
        raise RuntimeError("GROQ_API_KEY is not configured or 'groq' package is missing.")
    stream = client.chat.completions.create(
        model=MODEL,
        messages=_messages(system, user),
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def _ai_error(exc=None, history_block="", current_q=""):
    if history_block and _FOLLOW_UP_EXPLAIN_RE.search((current_q or "").lower()):
        return _fallback_follow_up_explanation(history_block, current_q)
    if Groq is None:
        why = "The `groq` Python package is not installed (`pip install groq`)."
    elif not _get_groq_key():
        why = "AI explanations require `GROQ_API_KEY` in Streamlit Secrets."
    else:
        why = f"Cloud AI is temporarily unavailable ({exc})."
    return why + "\n\n" + SUPPORTED_REMINDER


def _explain_prompt(question, solved_text):
    i = solved_text.find("### Final answer")
    short = solved_text[i:] if i >= 0 else solved_text
    return f"Question: {question[:600]}\n\nSolver output:\n{short[:500]}"


def warm_up():
    """No local daemon warm-up needed when using Groq Cloud API."""
    return None


def is_supported_theory_question(question, history_block=""):
    ql = (question or "").lower()
    if re.match(r"^\s*(?:why|how)\b", ql):
        return True
    if any(k in ql for k in _THEORY_KEYWORDS):
        return True
    if "exist" in ql and ("inverse" in ql or "det" in ql):
        return True
    if history_block and _FOLLOW_UP_EXPLAIN_RE.search(ql):
        if any(k in history_block.lower() for k in _THEORY_KEYWORDS):
            return True
    return False


def ask_ollama(question):
    """Answer theory questions on supported topics; gently remind for anything else."""
    history_block, current_q = _split_follow_up_context(question)
    card = None if history_block else theory_card(current_q)
    if card:
        LAST["defer_q"] = None
        LAST["card"] = {"expansion": "cofactor", "minor": "cofactor"}.get(_card_topic(current_q), _card_topic(current_q))
        return card
    if not is_supported_theory_question(current_q, history_block):
        LAST["defer_q"] = None
        return SUPPORTED_REMINDER
    if DEFER_AI:
        LAST["defer_q"] = question
        return ""
    if _get_groq_client() is None and history_block and _FOLLOW_UP_EXPLAIN_RE.search(current_q.lower()):
        return _fallback_follow_up_explanation(history_block, current_q)
    max_toks = 450 if history_block else 350
    try:
        return _chat(TUTOR_SYSTEM, _format_ai_user_prompt(current_q, history_block), max_tokens=max_toks)
    except Exception as exc:
        return _ai_error(exc, history_block=history_block, current_q=current_q)


def stream_tutor(question):
    history_block, current_q = _split_follow_up_context(question)
    card = None if history_block else theory_card(current_q)
    if card:
        LAST["card"] = {"expansion": "cofactor", "minor": "cofactor"}.get(_card_topic(current_q), _card_topic(current_q))
        yield card
        return
    if not is_supported_theory_question(current_q, history_block):
        yield SUPPORTED_REMINDER
        return
    if _get_groq_client() is None and history_block and _FOLLOW_UP_EXPLAIN_RE.search(current_q.lower()):
        yield _fallback_follow_up_explanation(history_block, current_q)
        return
    max_toks = 450 if history_block else 350
    try:
        yield from _yield_sanitized_stream(
            _stream(TUTOR_SYSTEM, _format_ai_user_prompt(current_q, history_block), max_tokens=max_toks)
        )
    except Exception as exc:
        yield _ai_error(exc, history_block=history_block, current_q=current_q)


def explain_with_ai(question, solved_text):
    if _get_groq_client() is None:
        return None
    history_block, current_q = _split_follow_up_context(question)
    prompt_q = _format_ai_user_prompt(current_q, history_block)
    try:
        return _chat(EXPLAIN_SYSTEM, _explain_prompt(prompt_q, solved_text), max_tokens=130)
    except Exception:
        return None


def stream_explain(question, solved_text):
    if _get_groq_client() is None:
        return
    history_block, current_q = _split_follow_up_context(question)
    prompt_q = _format_ai_user_prompt(current_q, history_block)
    try:
        yield from _yield_sanitized_stream(
            _stream(EXPLAIN_SYSTEM, _explain_prompt(prompt_q, solved_text), max_tokens=130)
        )
    except Exception:
        return


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def to_number(text):
    expr = parse_expr(text.strip(), transformations=TRANSFORMS)
    return sp.nsimplify(expr, rational=True)


def parse_matrix(text):
    if not SAFE_RE.match(text):
        raise ValueError("The matrix contains unsupported characters.")
    rows = re.findall(r"\[([^\[\]]*)\]", text)
    data = [[to_number(x) for x in row.split(",") if x.strip()] for row in rows]
    if not data or not data[0]:
        raise ValueError("The matrix cannot be empty.")
    if len({len(r) for r in data}) != 1:
        raise ValueError("All rows of a matrix must have the same number of entries.")
    return sp.Matrix(data)


# ---------------------------------------------------------------------------
# Flexible matrix / vector typing:  [1 2; 3 4]   1 2 / 3 4   1 2 . 3 4   (new lines too)
# Everything is turned into the standard [[1, 2], [3, 4]] form first.
# ---------------------------------------------------------------------------
_NUM = r"-?\d+(?:\.\d+)?(?:/\d+)?"
_ROW = rf"{_NUM}(?:[ \t,]+{_NUM})*"
_RSEP = r"(?:[ \t]*[;|][ \t]*|[ \t]+/[ \t]+|[ \t]+\.[ \t]+|[ \t]*\n[ \t]*)"
_LOOSE_MAT = re.compile(rf"(?<![\w\[.]){_ROW}(?:{_RSEP}{_ROW})+(?![\w\]])")
_BRACKET_MAT = re.compile(rf"\[\s*({_ROW}(?:{_RSEP}{_ROW})+)\s*\]")
_VEC_WORD = re.compile(rf"(\bvectors?\s+)({_ROW}(?:\s+and\s+{_ROW})*)", re.I)


def _rows_to_text(block):
    rows = [r for r in re.split(_RSEP, block.strip()) if r.strip()]
    return "[" + ", ".join("[" + ", ".join(re.findall(_NUM, r)) + "]" for r in rows) + "]"


def normalize_input(question):
    """Turn loose ways of typing matrices/vectors into [[..],[..]] and [..]. Safe to call twice."""
    q = question or ""
    q = _BRACKET_MAT.sub(lambda m: _rows_to_text(m.group(1)), q)   # [1 2; 3 4]
    q = _LOOSE_MAT.sub(lambda m: _rows_to_text(m.group(0)), q)     # 1 2 / 3 4

    def vec(m):
        parts = re.split(r"\s+and\s+", m.group(2), flags=re.I)
        return m.group(1) + " and ".join("[" + ", ".join(re.findall(_NUM, p)) + "]" for p in parts)

    return _VEC_WORD.sub(vec, q)                                   # vector 1 2 3


def extract_inputs(question):
    question = normalize_input(question)
    mats = [parse_matrix(m) for m in MATRIX_RE.findall(question)]
    rest = MATRIX_RE.sub(" M ", question)
    vecs = []
    for v in VECTOR_RE.findall(rest):
        if not SAFE_RE.match(v):
            continue
        items = [to_number(x) for x in v[1:-1].split(",") if x.strip()]
        if items:
            vecs.append(sp.Matrix(items))
    rest = VECTOR_RE.sub(" V ", rest)
    return mats, vecs, rest


def mx(M, label=None):
    has_frac = any(isinstance(entry, sp.Rational) and entry.q != 1 for entry in M)
    if has_frac or M.rows >= 4:
        rows = []
        for r in range(M.rows):
            items = [sp.latex(M[r, c]).replace(r"\frac", r"\dfrac") for c in range(M.cols)]
            rows.append(" & ".join(items))
        pad = r"\\[8pt]" if has_frac else r"\\[4pt]"
        tex = r"\begin{bmatrix}" + f" {pad} ".join(rows) + r"\end{bmatrix}"
    else:
        tex = sp.latex(M)
    return f"$$\n{label} = {tex}\n$$" if label else f"$$\n{tex}\n$$"


def need_2x2_or_3x3(A, what):
    if not A.is_square:
        return (
            f"{what} needs a **square** matrix (same number of rows and columns), "
            f"but your matrix is {A.rows}×{A.cols}.\n\n"
            "Why? A minor deletes one row and one column and then takes a determinant, "
            "and a determinant only exists for square matrices. "
            "So a non-square matrix has no cofactors, no adjugate and no inverse."
            + _hint("cofactor [[1, 2, 3], [4, 5, 6], [7, 8, 10]]")
        )
    if A.rows > 6:
        return (
            f"Your matrix is {A.rows}×{A.cols}. For step-by-step working Qubix handles up to **6×6** "
            "(bigger ones create too many minors to show)."
        )
    return None


# ---------------------------------------------------------------------------
# Focused Operations: Minors/Cofactors, Cofactor Expansion, Adjugate/Inverse,
# Matrix Transformations, and 1-2 Vectors
# ---------------------------------------------------------------------------
def _crossed_out_matrix_tex(A, del_r, del_c):
    """Render matrix A with row del_r and col del_c crossed out and remaining bold."""
    rows_tex = []
    for r in range(A.rows):
        cells = []
        for c in range(A.cols):
            val = sp.latex(sp.simplify(A[r, c]))
            if r == del_r or c == del_c:
                cells.append(r"{\color{#94A3B8}\cancel{" + val + r"}}")
            else:
                cells.append(r"{\mathbf{" + val + r"}}")
        rows_tex.append(" & ".join(cells))
    return r"\begin{bmatrix}" + r" \\ ".join(rows_tex) + r"\end{bmatrix}"


def _minor_step_line(A, i, j):
    """Build bullet line showing crossed-out matrix + submatrix determinant for minor M_{i,j}."""
    sub = A.minor_submatrix(i, j)
    crossed = _crossed_out_matrix_tex(A, i, j)
    if A.rows == 2:
        val = sp.simplify(sub[0, 0])
        return (
            f"- $M_{{{i+1},{j+1}}}$: delete row {i+1}, col {j+1} "
            f"$\\displaystyle {crossed} \\implies M_{{{i+1},{j+1}}} = {sp.latex(val)}$"
        )
    if A.rows == 3:
        a, b = sp.simplify(sub[0, 0]), sp.simplify(sub[0, 1])
        c, d = sp.simplify(sub[1, 0]), sp.simplify(sub[1, 1])
        val = sp.simplify(a * d - b * c)
        return (
            f"- $M_{{{i+1},{j+1}}}$: delete row {i+1}, col {j+1} "
            f"$\\displaystyle {crossed} \\implies "
            f"\\det\\begin{{bmatrix}}{sp.latex(a)} & {sp.latex(b)} \\\\ "
            f"{sp.latex(c)} & {sp.latex(d)}\\end{{bmatrix}} "
            f"= ({sp.latex(a)})({sp.latex(d)}) - ({sp.latex(b)})({sp.latex(c)}) = {sp.latex(val)}$"
        )
    val = sp.simplify(A.minor(i, j))
    return (
        f"- $M_{{{i+1},{j+1}}}$: delete row {i+1}, col {j+1} "
        f"$\\displaystyle {crossed} \\implies \\det{sp.latex(sub)} = {sp.latex(val)}$"
    )


def _signed_sum_tex(vals):
    if not vals:
        return "0"
    out = sp.latex(vals[0])
    for v in vals[1:]:
        sv = sp.simplify(v)
        if sv.could_extract_minus_sign():
            out += f" - {sp.latex(-sv)}"
        else:
            out += f" + {sp.latex(sv)}"
    return out


def op_cofactor(A, adjugate=False, include_inverse=False, expand_axis="row", expand_index=0):
    err = need_2x2_or_3x3(A, "Cofactor and adjugate calculations")
    if err:
        return err
    n = A.rows
    if n == 1:
        a = sp.simplify(A[0, 0])
        text = (f"### Given Matrix\n\n{mx(A, 'A')}\n\n"
                "### 1×1 matrix\n\nDeleting the only row and column leaves nothing, "
                "so by convention the minor is $M_{1,1} = 1$ and the cofactor is $C_{1,1} = (+1)(1) = 1$.\n\n"
                f"$$\\det(A) = a_{{1,1}}C_{{1,1}} = ({sp.latex(a)})(1) = {sp.latex(a)}$$\n\n"
                "$$\\operatorname{adj}(A) = [1]$$\n\n")
        if include_inverse:
            text += ("### Final answer\n\nBecause $\\det(A) = 0$, $A$ is **singular** and $A^{-1}$ **does not exist**."
                     if a == 0 else
                     f"### Final answer\n\n$$A^{{-1}} = \\left[\\frac{{1}}{{{sp.latex(a)}}}\\right] = [{sp.latex(sp.simplify(1 / a))}]$$")
        elif adjugate:
            text += "### Final answer\n\n$$\\operatorname{adj}(A) = [1]$$"
        else:
            text += f"### Final answer\n\n$$C = [1]$$\n**Determinant:** $\\det(A) = {sp.latex(a)}$"
        return text
    idx = max(0, min(n - 1, expand_index))
    minors = sp.Matrix(n, n, lambda i, j: sp.simplify(A.minor(i, j)))
    cof = sp.Matrix(n, n, lambda i, j: sp.simplify(((-1) ** (i + j)) * A.minor(i, j)))
    adj = cof.T
    d = sp.simplify(A.det())

    if expand_axis == "col":
        pairs = [(i, idx) for i in range(n)]
        exp_label = f"column {idx + 1}"
    else:
        pairs = [(idx, j) for j in range(n)]
        exp_label = f"row {idx + 1}"

    text = f"### Given Matrix\n\n{mx(A, 'A')}\n\n"

    text += "### Step 1: Minors $M_{ij}$ (delete row $i$ and column $j$, then take determinant)\n\n"
    text += "In each matrix below, the **crossed-out** entries are deleted and the **bold** entries remain.\n\n"
    for i in range(n):
        for j in range(n):
            text += _minor_step_line(A, i, j) + "\n"
    text += f"\nMinors matrix:\n\n{mx(minors, 'M')}\n"

    text += "### Step 2: Cofactors $C_{ij} = (-1)^{i+j} M_{ij}$\n\n"
    for i in range(n):
        row_bits = []
        for j in range(n):
            sgn = (-1) ** (i + j)
            sgn_str = "+" if sgn > 0 else "-"
            row_bits.append(f"$C_{{{i+1},{j+1}}} = ({sgn_str}1)({sp.latex(minors[i, j])}) = {sp.latex(cof[i, j])}$")
        text += f"- **Row {i+1}:** " + ", ".join(row_bits) + "\n"
    text += f"\nCofactor matrix:\n\n{mx(cof, 'C')}\n"

    term_vals = []
    term_bullets = []
    exp_terms = []
    for i, j in pairs:
        a_ij = sp.simplify(A[i, j])
        c_ij = cof[i, j]
        val = sp.simplify(a_ij * c_ij)
        term_vals.append(val)
        exp_terms.append(f"({sp.latex(a_ij)})({sp.latex(c_ij)})")
        term_bullets.append(
            f"- $a_{{{i+1},{j+1}}} C_{{{i+1},{j+1}}} = ({sp.latex(a_ij)})({sp.latex(c_ij)}) = {sp.latex(val)}$"
        )

    expansion_sum = sp.simplify(sum(term_vals))
    sum_line = " + ".join(exp_terms)
    signed_sum = _signed_sum_tex(term_vals)
    text += f"### Step 3: Cofactor expansion along {exp_label}\n\n"
    text += "\n".join(term_bullets) + "\n\n"
    text += (
        f"$$\\det(A) = {sum_line} = {signed_sum} = {sp.latex(expansion_sum)}$$\n\n"
    )

    step_num = 4
    adj_label = "\\operatorname{adj}(A)"
    if adjugate or include_inverse:
        text += (
            f"### Step {step_num}: Adjugate matrix ${adj_label} = C^T$\n\n"
            f"{mx(adj, adj_label)}\n\n"
        )
        step_num += 1
    if include_inverse:
        text += f"### Step {step_num}: Check invertibility ($\\det(A) \\neq 0$)\n\n$$\\det(A) = {sp.latex(d)}$$\n\n"
        if d == 0:
            text += "### Final answer\n\nBecause $\\det(A) = 0$, $A$ is **singular** and $A^{-1}$ **does not exist**."
        else:
            inv = sp.simplify(adj / d)
            verified = sp.simplify(A * inv - sp.eye(n)) == sp.zeros(n, n)
            text += (
                "### Final answer\n\n"
                f"$$\nA^{{-1}} = \\frac{{1}}{{\\det(A)}}\\operatorname{{adj}}(A) = \\frac{{1}}{{{sp.latex(d)}}}{sp.latex(adj)}\n$$\n\n"
                f"{mx(inv, 'A^{-1}')}\n\n"
                f"**Verification:** $A \\cdot A^{{-1}} = I_{{{n}}}$ holds (**{verified}**)."
            )
    elif adjugate:
        text += f"### Final answer\n\n{mx(adj, adj_label)}"
    else:
        text += (
            "### Final answer\n\n"
            f"{mx(cof, 'C')}\n\n"
            f"**Cofactor expansion determinant ({exp_label}):** $\\det(A) = {sp.latex(expansion_sum)}$"
        )
    return text


def op_transform(A, v):
    if A.cols != v.rows:
        return (
            f"Cannot compute $A\\mathbf{{x}}$: matrix $A$ is {A.rows}×{A.cols}, so it needs a vector with "
            f"**{A.cols}** entries, but your vector has **{v.rows}**.\n\n"
            "Rule: (m×n matrix) × (n×1 vector) works only when the two **n** match."
            + _hint(f"transform {sp.latex(A).count('&') and ''}[[1, 2], [3, 4]] on vector [1, 2]")
        )
    if A.rows > 6 or A.cols > 6:
        return "Qubix handles transformations up to 6×6."
    R = sp.simplify(A * v)
    x_label = "\\mathbf{x}"
    tx_label = "T(\\mathbf{x})"
    text = (
        "### Step 1: Linear transformation $T(\\mathbf{x}) = A\\mathbf{x}$\n\n"
        f"{mx(A, 'A')}\n\n"
        f"{mx(v, x_label)}\n\n"
        "### Step 2: Compute $T(\\mathbf{x}) = A\\mathbf{x}$\n\n"
        f"{mx(R, tx_label)}"
    )
    if A.is_square:
        d = sp.simplify(A.det())
        text += (
            f"\n\nExistence check: $\\det(A) = {sp.latex(d)}$, "
            f"{'invertible (non-singular)' if d != 0 else 'singular (not invertible)'}."
        )
    return text


def op_vectors(vecs):
    parts = []
    for idx, v in enumerate(vecs, start=1):
        norm = sp.sqrt(sum(c ** 2 for c in v))
        label = f"\\mathbf{{v}}_{idx}" if len(vecs) > 1 else "\\mathbf{v}"
        parts.append(
            f"### Vector {idx} ({v.rows}D)\n\n"
            f"{mx(v, label)}\n\n"
            f"**Magnitude:** $\\|{label}\\| = {sp.latex(norm)} \\approx {sp.N(norm, 5)}$"
        )
    return "\n\n---\n\n".join(parts)


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
GREETING_RE = re.compile(
    r"^\s*(?:aoa|a\.o\.a\.?|salam|assalam[\w\s'-]*|hi+|hello+|hey+|hola|yo|"
    r"good\s+(?:morning|afternoon|evening|day)|greetings)"
    r"(?:\s+(?:there|qubix|bot|sir|madam))?\s*[!.?]*\s*$",
    re.I,
)
GREETING_TEXT = (
    "Hi! I'm Qubix. Ask me about **minors, cofactors, and cofactor expansion**, "
    "**inverse existence ($\\det(A) \\neq 0$, non-singular) and the adjugate method** "
    "($A^{-1} = \\operatorname{adj}(A)/\\det(A)$), or **matrix / vector transformations**."
)


# ---------------------------------------------------------------------------
# Fixed "what is ...?" answers: definition + a worked example (numbers from sympy)
# ---------------------------------------------------------------------------
_DEFINE_RE = re.compile(
    r"\b(what|define|definition|explain|meaning|means?|describe|tell me about|example|examples|introduce)\b", re.I)

_LEADING_DEF_RE = re.compile(
    r"^\s*(?:what|define|explain|meaning\s+of|tell\s+me\s+(?:about|what))\b",
    re.I,
)
_CALC_VERB_RE = re.compile(
    r"\b(calculate|compute|find|solve|expand|along\s+(?:row|col)|inverse|adjugate)\b",
    re.I,
)


_PURE_WHY_RE = re.compile(
    r"^\s*(?:why|how\s+does|how\s+can|how\s+do|can\s+you\s+explain)\b",
    re.I,
)


def _maybe_definition_first(question, text_lower):
    """Return a theory card if the prompt is a definition question and does not ask to compute."""
    if MATRIX_RE.search(question or "") or MATRIX_RE.search(normalize_input(question or "")):
        return None
    first_line = (question or "").strip().splitlines()[0] if (question or "").strip() else ""
    if _LEADING_DEF_RE.match(first_line) and not _CALC_VERB_RE.search(text_lower):
        card = theory_card(first_line) or theory_card(question)
        if card:
            LAST["defer_q"] = None
            LAST["card"] = {"expansion": "cofactor", "minor": "cofactor"}.get(
                _card_topic(first_line or question),
                _card_topic(first_line or question),
            )
            return card, False
    return None


_TOPIC_PATTERNS = [
    ("expansion", r"expansion|laplace"),
    ("cofactor", r"cofactors?(?!\s+expansion)"),
    ("minor", r"minors?"),
    ("adjugate", r"\b(?:adjugate|adjoint|adj)\b"),
    ("inverse", r"\b(?:inverse|invertible|singular|non-?singular)\b"),
    ("transform", r"\b(?:transform|transformation|transformations|mapping|map)\b"),
]


def _card_topics(q):
    """All topics mentioned in the question, in the order they were asked."""
    t = (q or "").lower()
    found = []
    for name, pat in _TOPIC_PATTERNS:
        m = re.search(pat, t)
        if m:
            found.append((m.start(), name))
    found.sort()
    return [name for _, name in found]


def _card_topic(q):
    topics = _card_topics(q)
    return topics[0] if topics else None


def theory_card(question):
    q = (question or "").strip()
    norm_q = normalize_input(q)
    topics = _card_topics(q)
    if not topics or MATRIX_RE.search(q) or MATRIX_RE.search(norm_q):
        return None
    if re.match(r"\s*(why|how|when|can|could|does|do|did|should)\b", q, re.I):
        return None  # reasoning questions -> AI tutor
    if not (_DEFINE_RE.search(q) or len(q.split()) <= 6 or len(topics) > 1):
        return None  # a harder 'why / how' question -> let the AI tutor answer
    return "\n\n---\n\n".join(_single_card(t) for t in topics)


def _single_card(topic):
    A = sp.Matrix([[1, 2], [3, 4]])
    cof = sp.Matrix([[4, -3], [-2, 1]])
    if topic == "transform":
        T = sp.Matrix([[0, -1], [1, 0]])
        x = sp.Matrix([1, 2])
        R = T * x
        return (
            "**Matrix transformation**\n\n"
            "A matrix transformation takes a vector $\\mathbf{x}$, multiplies it by a matrix $A$, "
            "and gives a new vector: $T(\\mathbf{x}) = A\\mathbf{x}$. "
            "It is *linear*, so it keeps lines straight and keeps the origin fixed. "
            "An $m \\times n$ matrix sends vectors with $n$ entries to vectors with $m$ entries.\n\n"
            "Think of two basic steps. "
            "$\\mathbf{e}_1 = \\begin{bmatrix}1\\\\0\\end{bmatrix}$ means *one step right* and "
            "$\\mathbf{e}_2 = \\begin{bmatrix}0\\\\1\\end{bmatrix}$ means *one step up*. "
            "When $A$ multiplies them, you just get the columns of $A$: "
            "$A\\mathbf{e}_1$ = column 1 and $A\\mathbf{e}_2$ = column 2. "
            "So **the columns of $A$ tell you where 'right' and 'up' land after the transformation.** "
            "Any vector $(x, y)$ is just $x$ steps right + $y$ steps up, so it lands at "
            "$x\\cdot(\\text{column 1}) + y\\cdot(\\text{column 2})$.\n\n"
            "**Example (rotate by 90°):**\n\n"
            f"{mx(T, 'A')}\n\n{mx(x, 'x_label')}\n\n".replace("x_label", "\\mathbf{x}")
            + "Here column 1 is $(0, 1)$, so *right* lands on *up*. Column 2 is $(-1, 0)$, so *up* lands on *left*. "
            "Our vector $(1, 2)$ is 1 step right + 2 steps up, so:\n\n"
            + "$$T(\\mathbf{x}) = A\\mathbf{x} = 1\\begin{bmatrix}0\\\\1\\end{bmatrix} + 2\\begin{bmatrix}-1\\\\0\\end{bmatrix} = "
            + sp.latex(R) + "$$\n\n"
            "So the point $(1, 2)$ moves to $(-2, 1)$.\n\n"
            "**Other common ones:** scaling $\\begin{bmatrix}2&0\\\\0&3\\end{bmatrix}$, "
            "reflection $\\begin{bmatrix}1&0\\\\0&-1\\end{bmatrix}$, "
            "shear $\\begin{bmatrix}1&1\\\\0&1\\end{bmatrix}$.\n\n"
            "Try it: `transform [[0, -1], [1, 0]] on vector [1, 2]`"
        )
    if topic == "minor":
        return (
            "**Minor $M_{ij}$**\n\n"
            "The minor $M_{ij}$ of an entry $a_{ij}$ is the determinant of the smaller matrix left after "
            "deleting **row $i$** and **column $j$**.\n\n"
            f"**Example:**\n\n{mx(A, 'A')}\n\n"
            "Delete row 1 and column 1, only $4$ is left, so $M_{1,1} = 4$. "
            "Delete row 1 and column 2, only $3$ is left, so $M_{1,2} = 3$. "
            "In the same way $M_{2,1} = 2$ and $M_{2,2} = 1$.\n\n"
            f"{mx(sp.Matrix([[4, 3], [2, 1]]), 'M')}\n\n"
            "Try it: `cofactor [[1, 2], [3, 4]]`"
        )
    if topic == "cofactor":
        return (
            "**Cofactor $C_{ij}$**\n\n"
            "A cofactor is a minor with a sign: $C_{ij} = (-1)^{i+j} M_{ij}$. "
            "The signs follow a checkerboard: $+\\ -\\ +\\ \\dots$ starting with $+$ at the top-left.\n\n"
            f"**Example:**\n\n{mx(A, 'A')}\n\n"
            "Minors are $M_{1,1}=4,\\ M_{1,2}=3,\\ M_{2,1}=2,\\ M_{2,2}=1$. "
            "So $C_{1,1}=(+1)(4)=4$, $C_{1,2}=(-1)(3)=-3$, $C_{2,1}=(-1)(2)=-2$, $C_{2,2}=(+1)(1)=1$.\n\n"
            f"{mx(cof, 'C')}\n\n"
            "Try it: `cofactor [[1, 2], [3, 4]]`"
        )
    if topic == "expansion":
        return (
            "**Cofactor expansion (Laplace expansion)**\n\n"
            "You can find $\\det(A)$ by picking one row (or column), multiplying each entry by its cofactor, "
            "and adding: $\\det(A) = a_{i1}C_{i1} + a_{i2}C_{i2} + \\dots + a_{in}C_{in}$.\n\n"
            "**Tip:** choose the row or column with the most zeros, because those terms vanish.\n\n"
            f"**Example (row 1):**\n\n{mx(A, 'A')}\n\n"
            "$$\\det(A) = (1)(4) + (2)(-3) = 4 - 6 = -2$$\n\n"
            "Try it: `cofactor along col 2 [[2, 0, 1], [1, 3, 2], [1, 1, 1]]`"
        )
    if topic == "adjugate":
        return (
            "**Adjugate (adjoint)**\n\n"
            "The adjugate is the **transpose of the cofactor matrix**: $\\operatorname{adj}(A) = C^T$. "
            "It is the key piece in $A^{-1} = \\operatorname{adj}(A)/\\det(A)$.\n\n"
            f"**Example:**\n\n{mx(A, 'A')}\n\n"
            f"Cofactor matrix:\n\n{mx(cof, 'C')}\n\n"
            f"Flip rows and columns:\n\n{mx(cof.T, chr(92) + 'operatorname{adj}(A)')}\n\n"
            "Try it: `adjugate [[1, 2], [3, 4]]`"
        )
    inv = A.inv()
    return (
        "**Inverse, invertible and singular**\n\n"
        "$A^{-1}$ is the matrix that undoes $A$: $AA^{-1} = A^{-1}A = I$. "
        "It exists only when $\\det(A) \\neq 0$ (A is **invertible / non-singular**). "
        "If $\\det(A) = 0$, A is **singular** and has no inverse. "
        "Formula: $A^{-1} = \\dfrac{1}{\\det(A)}\\operatorname{adj}(A)$.\n\n"
        f"**Example 1 (invertible):**\n\n{mx(A, 'A')}\n\n"
        f"$\\det(A) = -2 \\neq 0$, so\n\n{mx(inv, 'A^{-1}')}\n\n"
        "**Example 2 (singular):** $B = \\begin{bmatrix}1&2\\\\2&4\\end{bmatrix}$, "
        "$\\det(B) = (1)(4) - (2)(2) = 0$, so $B^{-1}$ does not exist.\n\n"
        "Try it: `inverse [[1, 2], [3, 4]]`"
    )


def _solve_question_inner(question):
    """Returns (markdown_answer, solved_by_calculator: bool)."""
    LAST["op"] = None
    LAST["defer_q"] = None
    LAST["card"] = None

    history_block, q = _split_follow_up_context(question)
    if not q:
        return SUPPORTED_REMINDER, False
    if GREETING_RE.match(q):
        return GREETING_TEXT, False
    if q.lower() in {"help", "?", "commands"}:
        return HELP_TEXT, False

    try:
        mats, vecs, rest = extract_inputs(q)
    except ValueError as err:
        return (f"**Problem with your matrix:** {err}\n\n"
                "Check that every row has the same number of numbers, e.g. a 2×2 matrix needs 2 numbers in each of 2 rows."
                + _hint("inverse [[1, 2], [3, 4]]")), False
    except Exception:
        return ("I could not read the numbers in your matrix. Use only numbers (or letters like a, b), "
                "commas, and square brackets, one bracket per row."
                + _hint("inverse [[1, 2], [3, 4]]")), False

    t = rest.lower()
    is_pure_why = bool(_PURE_WHY_RE.match(q)) and not _CALC_VERB_RE.search(t)

    if (is_pure_why or re.match(r"^\s*(?:why|how)\b", q, re.I)) and not mats:
        if DEFER_AI:
            LAST["defer_q"] = question
            return "", False
        return ask_ollama(question), False

    if not mats and history_block and not is_pure_why and re.search(
        r"\b(cofactor|minor|adjugate|adjoint|adj|inverse|invert|invertible|singular|non-?singular|transform|map|mapping|image)\b",
        q,
        re.I,
    ):
        hist_mats, hist_vecs = _extract_history_inputs(history_block)
        if hist_mats:
            mats = [hist_mats[-1]]
        if not vecs and hist_vecs:
            vecs = [hist_vecs[-1]]

    def_result = _maybe_definition_first(q, t)
    if def_result is not None:
        return def_result

    same_dim = len({v.rows for v in vecs}) == 1
    if (
        not mats
        and 1 <= len(vecs) <= 2
        and same_dim
        and vecs[0].rows in (2, 3)
        and re.search(r"\b(vector|vectors|plot|draw|graph|show)\b", t)
    ):
        LAST["op"] = "vector"
        return op_vectors(vecs), True

    if not mats:
        m_op = re.match(r"^\s*(cofactor|minor|adjugate|adjoint|adj|inverse|transform)\b[\s\(\)\[\]]*$", q, re.I)
        if m_op:
            word = m_op.group(1).lower()
            ex = {"transform": "transform [[0, -1], [1, 0]] on vector [1, 2]"}.get(word, f"{word} [[1, 2], [3, 4]]")
            return (f"You wrote **{word}** but gave no matrix. Put the matrix after the word, row by row inside brackets."
                    + _hint(ex)), False
        return ask_ollama(question), False

    A = mats[0]

    if re.search(r"\b(transform(?:ation|ations)?|map(?:ping)?|image|apply|visualize|plot|graph)\b", t):
        if vecs:
            LAST["op"] = "transform"
            return op_transform(A, vecs[0]), True
        return ("A transformation $T(\\mathbf{x}) = A\\mathbf{x}$ needs a vector to act on, but I found only a matrix."
                + _hint("transform [[0, -1], [1, 0]] on vector [1, 2]")), False

    if re.search(r"\b(inverse|invert|invertible|singular|nonsingular|non-singular)\b", t):
        LAST["op"] = "inverse"
        return op_cofactor(A, adjugate=True, include_inverse=True), True

    if re.search(r"\b(adjugate|adjoint|adj)\b", t):
        LAST["op"] = "adjugate"
        return op_cofactor(A, adjugate=True, include_inverse=False), True

    if re.search(r"\b(cofactors?|minors?)\b", t):
        LAST["op"] = "cofactor"
        col_m = re.search(r"\b(?:col|column)\s*([1-6])\b", t)
        row_m = re.search(r"\brow\s*([1-6])\b", t)
        if col_m:
            return op_cofactor(A, expand_axis="col", expand_index=int(col_m.group(1)) - 1), True
        if row_m:
            return op_cofactor(A, expand_axis="row", expand_index=int(row_m.group(1)) - 1), True
        return op_cofactor(A, adjugate=False, include_inverse=False), True

    return SUPPORTED_REMINDER, False


def solve_question(question):
    """Ensure valid calculator outputs with an active op stay marked solved=True."""
    out, solved = _solve_question_inner(question)
    if out and LAST.get("op") in TAKEAWAYS:
        solved = True
    if solved and not str(out).lstrip().startswith("###"):
        solved = False
    if not solved:
        LAST["op"] = None
    return out, solved

try:
    from cofactor_steps import op_cofactor
except ImportError:
    pass
