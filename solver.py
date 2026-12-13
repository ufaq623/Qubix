"""
Qubix solver engine (no user interface in this file).

Focused scope:
  * Minors, cofactors, and cofactor expansion
  * Inverse existence (det(A) != 0, invertible / non-singular) and
    adjugate method: A^(-1) = adj(A) / det(A)
  * Matrix transformations T(x) = Ax and 1-2 vector plotting prompts
"""

import json
import os
import re

import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication,
    convert_xor,
)

from cofactor_steps import op_cofactor

try:
    import ollama
except ImportError:
    ollama = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

MODEL = "qwen2.5:3b"
GROK_MODEL = os.environ.get("GROK_MODEL", "grok-4.7")
GROK_BASE_URL = os.environ.get("GROK_BASE_URL", "https://api.x.ai/v1")
KEEP_ALIVE = "2h"
NUM_CTX = 1536
DEFER_AI = False
LAST = {"op": None, "defer_q": None, "card": None, "last_solved": None, "last_matrix": None}

DEFAULT_SAMPLE_MATRIX = sp.Matrix([[1, 2], [3, 4]])
DEFAULT_ALT_MATRIX = sp.Matrix([[2, 1], [1, 1]])
DEFAULT_SAMPLE_VECTOR = sp.Matrix([1, 2])
_SELF_PICK_RE = re.compile(
    r"\b(?:take|took|pick|picked|choose|use)\b.*\b(?:yourself|any|other|another|one|matrix|vector)\b"
    r"|\b(?:from\s+yourself|you\s+choose|your\s+choice|any\s+(?:matrix|vector|other))\b",
    re.I,
)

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
# Chat context & follow-up helpers
# ---------------------------------------------------------------------------
def _split_follow_up_context(text):
    raw = text or ""
    marker = "Current follow-up message: "
    if "Conversation so far in this chat:" in raw and marker in raw:
        prefix, current = raw.rsplit(marker, 1)
        history = prefix.split("Conversation so far in this chat:", 1)[1].strip()
        return history, current.strip()
    return "", raw.strip()


def _extract_history_inputs(history_block):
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


_TOPIC_PATTERNS = [
    ("expansion", r"expansion|laplace"),
    ("cofactor", r"cofactors?(?!\s+expansion)"),
    ("minor", r"minors?"),
    ("adjugate", r"\b(?:adjugate|adjoint|adj)\b"),
    ("inverse", r"\b(?:inverse|invertible|singular|non-?singular)\b"),
    ("transform", r"\b(?:transform|transformation|transformations|mapping|map)\b"),
]

_FOLLOW_UP_EXPLAIN_RE = re.compile(
    r"\b(explain|simpler|simply|clarify|break\s+it\s+down|why|how|that\s+step|previous\s+step|last\s+step)\b",
    re.I,
)

_EXPLAIN_MORE_RE = re.compile(
    r"\b(explain\s+more|more\s+detail|more\s+details|in\s+detail|go\s+deeper|deeper|intuition|elaborate|expand\s+on\s+that|why\s+does\s+that)\b",
    re.I,
)


def _detect_history_topic(history_block):
    hl = (history_block or "").lower()
    if not hl:
        return None
    for topic, pat in reversed(_TOPIC_PATTERNS):
        if re.search(pat, hl):
            return topic
    if "vector" in hl:
        return "vector"
    return None


def _clean_history_for_prompt(history_block):
    cleaned = re.split(
        r"\n(?:Key takeaway|AI explanation|Want to see this in 3D\?)",
        history_block or "",
    )[0].strip()
    return cleaned[-2400:]


def _format_ollama_user_prompt(question, history_block=""):
    q = (question or "").strip()
    if not history_block:
        return q
    cleaned = _clean_history_for_prompt(history_block)
    style_hint = (
        "Provide a clear, thorough intuition and step-by-step walkthrough grounded strictly in the verified numbers above."
        if _EXPLAIN_MORE_RE.search(q)
        else "Explain the requested step in 3 short plain-English bullet points using ONLY the exact numbers shown above. Do NOT alter any numbers or write matrix brackets."
    )
    return (
        f"Verified solution from earlier in chat:\n{cleaned}\n\n"
        f"User follow-up: {q}\n"
        f"{style_hint}"
    )


def _fallback_follow_up_explanation(history_block, current_q):
    topic = _detect_history_topic(history_block)
    hist_mats, _ = _extract_history_inputs(history_block)
    mat_note = f" For your `{hist_mats[-1].rows}×{hist_mats[-1].cols}` matrix `{hist_mats[-1].tolist()}`," if hist_mats else ""

    if topic in ("inverse", "adjugate"):
        return (
            f"**Detailed recap:**{mat_note} first compute $\\det(A)$. If $\\det(A) = 0$, $A$ is singular and has no inverse. "
            "Otherwise find each minor $M_{ij}$ and cofactor $C_{ij} = (-1)^{i+j}M_{ij}$, transpose the cofactor matrix to get "
            "$\\operatorname{adj}(A) = C^T$, and multiply by $\\frac{1}{\\det(A)}$: $A^{-1} = \\frac{1}{\\det(A)}\\operatorname{adj}(A)$.\n\n"
            "**Common mistake:** forgetting to transpose $C$ into $\\operatorname{adj}(A)$ or flipping the sign of $\\det(A)$."
        )
    if topic in ("cofactor", "minor", "expansion"):
        return (
            f"**Detailed recap:**{mat_note} minor $M_{ij}$ is the determinant after deleting row $i$ and column $j$. "
            "Cofactor $C_{ij} = (-1)^{i+j}M_{ij}$ applies the alternating sign grid (`+`, `-`, ...). "
            "Cofactor expansion along any row or column sums $a_{ij}C_{ij}$ across that line to give $\\det(A)$."
        )
    if topic == "transform":
        return (
            f"**Detailed recap:**{mat_note} $T(\\mathbf{x}) = A\\mathbf{x}$ applies linear matrix multiplication to vector $\\mathbf{x}$, "
            "combining the columns of $A$ with weights from $\\mathbf{x}$ (or taking row-by-vector dot products)."
        )
    return (
        f"AI explanation is currently offline for `{current_q}`, while exact SymPy calculations remain active.\n\n"
        + SUPPORTED_REMINDER
    )


# ---------------------------------------------------------------------------
# AI Backend: Grok (xAI) + Local Ollama Fallback
# ---------------------------------------------------------------------------
TUTOR_SYSTEM = (
    "You are a clear, accurate linear algebra tutor for Qubix. Only answer theory "
    "and explanation questions about: (1) minors, cofactors, and cofactor expansion, "
    "(2) inverse existence (det(A) != 0, invertible / non-singular) and the "
    "adjugate formula A^(-1) = adj(A) / det(A), and (3) matrix/vector "
    "transformations T(x) = Ax. Never alter numbers from a verified calculation. "
    "Never write plotting code. Close every $...$ pair on the same line, and "
    "never use \\begin{matrix}, \\left[, \\right], \\textcolor, or \\cancel."
)

EXPLAIN_SYSTEM = (
    "You are a linear algebra tutor. Explain the IDEA clearly and concisely, "
    "preserving all exact numbers from the solver output, and give one practical tip "
    "to avoid common sign/index/dimension mistakes. Close every $...$ pair on the same line."
)

_ROUTE_SYSTEM = (
    "You are the intent router for Qubix. Read the chat Context and the latest user Prompt together. "
    "Check whether the user's request is in Qubix's allowed scope ONLY: "
    "minors, cofactors, cofactor expansion, inverse existence (det(A) != 0, invertible / non-singular), "
    "adjugate method A^-1 = adj(A)/det(A), and matrix/vector transformations T(x) = Ax or 1-2 vector plotting. "
    "Return ONLY strict JSON with keys: "
    '{"in_scope": bool, "kind": "command"|"theory"|"ambiguous"|"out_of_scope", '
    '"keywords": [str], "command": str, "explain_more": bool, "clarify": str, "used_sample": bool}. '
    "If the prompt is outside allowed scope (for example eigenvalues, determinants alone without inverse/cofactor/adjugate, "
    "row reduction, dot/cross product alone, calculus, etc.), set in_scope=false and kind='out_of_scope'. "
    "If the user is asking to compute something in scope (including follow-ups like 'take any from yourself' or "
    "'take any other matrix' referring to an earlier operation like inverse/adjugate/cofactor/transform) "
    "but omitted the numbers, pick a clean small example matrix/vector (different from any already used if they asked "
    "for 'another'/'other'), set used_sample=true, and put the full runnable command in 'command' using "
    "('cofactor ...', 'cofactor along row k ...', 'cofactor along col k ...', 'adjugate ...', "
    "'inverse ...', 'transform ... on vector ...', 'plot vector ...'). "
    "Only set kind='ambiguous' with a short question in 'clarify' if it is genuinely unclear which operation or "
    "input is wanted even after reading Context. "
    "Set explain_more=true if the user asks for deeper explanation, intuition, or more detail."
)


def _get_grok_key():
    for env_name in ("XAI_API_KEY", "GROK_API_KEY", "OPENAI_API_KEY"):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val
    try:
        import streamlit as st
        for sec_name in ("XAI_API_KEY", "GROK_API_KEY", "OPENAI_API_KEY"):
            val = str(st.secrets.get(sec_name, "")).strip()
            if val:
                return val
    except Exception:
        pass
    return None


def _grok_client():
    key = _get_grok_key()
    if not key or OpenAI is None:
        return None
    return OpenAI(api_key=key, base_url=GROK_BASE_URL)


def _grok_chat(system, user, temperature=0.15, max_tokens=450):
    client = _grok_client()
    if client is None:
        raise RuntimeError("Grok API key or openai package unavailable.")
    resp = client.chat.completions.create(
        model=GROK_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return fix_math(resp.choices[0].message.content or "")


def _grok_stream(system, user, temperature=0.15, max_tokens=450):
    client = _grok_client()
    if client is None:
        raise RuntimeError("Grok API key or openai package unavailable.")
    stream = client.chat.completions.create(
        model=GROK_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )
    for chunk in stream:
        piece = chunk.choices[0].delta.content if chunk.choices else None
        if piece:
            yield piece


def _options(temperature, max_tokens):
    return {"temperature": temperature, "num_predict": max_tokens, "num_ctx": NUM_CTX}


def _messages(system, user):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _chat(system, user, temperature=0.2, max_tokens=350):
    if _grok_client() is not None:
        try:
            return _grok_chat(system, user, temperature=temperature, max_tokens=max_tokens)
        except Exception:
            if ollama is None:
                raise
    if ollama is None:
        raise RuntimeError("Neither Grok API nor Ollama is available.")
    response = ollama.chat(
        model=MODEL,
        messages=_messages(system, user),
        options=_options(temperature, max_tokens),
        keep_alive=KEEP_ALIVE,
    )
    return fix_math(response["message"]["content"])


def _stream(system, user, temperature=0.2, max_tokens=350):
    if _grok_client() is not None:
        try:
            yield from _grok_stream(system, user, temperature=temperature, max_tokens=max_tokens)
            return
        except Exception:
            if ollama is None:
                raise
    if ollama is None:
        raise RuntimeError("Neither Grok API nor Ollama is available.")
    for part in ollama.chat(
        model=MODEL,
        messages=_messages(system, user),
        options=_options(temperature, max_tokens),
        keep_alive=KEEP_ALIVE,
        stream=True,
    ):
        piece = part["message"]["content"]
        if piece:
            yield piece


def _normalize_with_ai(question, history_block=""):
    """Use Grok/Ollama with conversation context to check scope, extract keywords, and build commands."""
    if _grok_client() is None and ollama is None:
        return None
    ctx_snippet = _clean_history_for_prompt(history_block)[-1400:] if history_block else ""
    user_payload = (
        f"Context:\n{ctx_snippet}\n\nPrompt: {question}"
        if ctx_snippet
        else f"Prompt: {question}"
    )
    try:
        raw = _chat(_ROUTE_SYSTEM, user_payload, temperature=0.0, max_tokens=220)
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            return None
        data = json.loads(match.group(0))
        if isinstance(data, dict):
            return data
    except Exception:
        return None
    return None


def _ai_error(exc=None, history_block="", current_q=""):
    if history_block and (_FOLLOW_UP_EXPLAIN_RE.search((current_q or "").lower()) or _EXPLAIN_MORE_RE.search((current_q or "").lower())):
        return _fallback_follow_up_explanation(history_block, current_q)
    if _grok_client() is None and ollama is None:
        if _get_grok_key() and OpenAI is None:
            why = "`XAI_API_KEY` is set, but the `openai` Python package is not installed. Add `openai` to `requirements.txt`."
        else:
            why = "No AI backend configured. Set `XAI_API_KEY` (or `GROK_API_KEY`) in Streamlit Secrets or run local Ollama."
    else:
        why = f"AI service is temporarily unavailable ({exc})." if exc else "AI service is temporarily unavailable."
    return why + "\n\n" + SUPPORTED_REMINDER


def _explain_prompt(question, solved_text):
    i = solved_text.find("### Final answer")
    short = solved_text[i:] if i >= 0 else solved_text
    detail_mode = "Provide a thorough, beginner-friendly explanation with intuition and step reasoning." if _EXPLAIN_MORE_RE.search(question or "") else "In at most 65 words, explain the IDEA in plain words and give one tip."
    return f"{detail_mode}\nQuestion: {question[:600]}\n\nSolver output:\n{short[:800]}"


def warm_up():
    if _grok_client() is not None or ollama is None:
        return
    try:
        ollama.generate(model=MODEL, prompt="", keep_alive=KEEP_ALIVE)
    except Exception:
        pass


_THEORY_KEYWORDS = (
    "minor", "cofactor", "adjugate", "adjoint", "inverse", "invertible",
    "singular", "non-singular", "nonsingular", "transform", "transformation",
    "mapping", "image", "vector",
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


def is_supported_theory_question(question, history_block=""):
    ql = (question or "").lower()
    if any(k in ql for k in _THEORY_KEYWORDS):
        return True
    if "exist" in ql and ("inverse" in ql or "det" in ql):
        return True
    if history_block and (_FOLLOW_UP_EXPLAIN_RE.search(ql) or _EXPLAIN_MORE_RE.search(ql)):
        if any(k in history_block.lower() for k in _THEORY_KEYWORDS):
            return True
    return False


def ask_ollama(question):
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
    if _grok_client() is None and ollama is None and history_block and (_FOLLOW_UP_EXPLAIN_RE.search(current_q.lower()) or _EXPLAIN_MORE_RE.search(current_q.lower())):
        return _fallback_follow_up_explanation(history_block, current_q)
    max_toks = 600 if _EXPLAIN_MORE_RE.search(current_q) else (450 if history_block else 350)
    try:
        return _chat(TUTOR_SYSTEM, _format_ollama_user_prompt(current_q, history_block), max_tokens=max_toks)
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
    if _grok_client() is None and ollama is None and history_block and (_FOLLOW_UP_EXPLAIN_RE.search(current_q.lower()) or _EXPLAIN_MORE_RE.search(current_q.lower())):
        yield _fallback_follow_up_explanation(history_block, current_q)
        return
    max_toks = 600 if _EXPLAIN_MORE_RE.search(current_q) else (450 if history_block else 350)
    try:
        yield from _yield_sanitized_stream(
            _stream(TUTOR_SYSTEM, _format_ollama_user_prompt(current_q, history_block), max_tokens=max_toks)
        )
    except Exception as exc:
        yield _ai_error(exc, history_block=history_block, current_q=current_q)


def explain_with_ai(question, solved_text):
    if _grok_client() is None and ollama is None:
        return None
    history_block, current_q = _split_follow_up_context(question)
    prompt_q = _format_ollama_user_prompt(current_q, history_block)
    max_toks = 280 if _EXPLAIN_MORE_RE.search(current_q) else 120
    try:
        return _chat(EXPLAIN_SYSTEM, _explain_prompt(prompt_q, solved_text), max_tokens=max_toks)
    except Exception:
        return None


def stream_explain(question, solved_text):
    if _grok_client() is None and ollama is None:
        return
    history_block, current_q = _split_follow_up_context(question)
    prompt_q = _format_ollama_user_prompt(current_q, history_block)
    max_toks = 280 if _EXPLAIN_MORE_RE.search(current_q) else 120
    try:
        yield from _yield_sanitized_stream(
            _stream(EXPLAIN_SYSTEM, _explain_prompt(prompt_q, solved_text), max_tokens=max_toks)
        )
    except Exception:
        return


# ---------------------------------------------------------------------------
# Parsing & SymPy Dispatch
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
    q = question or ""
    q = _BRACKET_MAT.sub(lambda m: _rows_to_text(m.group(1)), q)
    q = _LOOSE_MAT.sub(lambda m: _rows_to_text(m.group(0)), q)

    def vec(m):
        parts = re.split(r"\s+and\s+", m.group(2), flags=re.I)
        return m.group(1) + " and ".join("[" + ", ".join(re.findall(_NUM, p)) + "]" for p in parts)

    return _VEC_WORD.sub(vec, q)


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


def op_transform(A, v):
    if A.cols != v.rows:
        return (
            f"Cannot compute $A\\mathbf{{x}}$: matrix $A$ is {A.rows}×{A.cols}, so it needs a vector with "
            f"**{A.cols}** entries, but your vector has **{v.rows}**."
            + _hint("transform [[0, -1], [1, 0]] on vector [1, 2]")
        )
    R = sp.simplify(A * v)
    text = (
        "### Step 1: Linear transformation $T(\\mathbf{x}) = A\\mathbf{x}$\n\n"
        f"{mx(A, 'A')}\n\n"
        f"{mx(v, '\\\\mathbf{x}')}\n\n"
        "### Step 2: Compute $T(\\mathbf{x}) = A\\mathbf{x}$\n\n"
        f"{mx(R, 'T(\\\\mathbf{x})')}"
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


GREETING_RE = re.compile(
    r"^\s*(?:aoa|a\.o\.a\.?|salam|assalam[\w\s'-]*|hi+|hello+|hey+|hola|yo|"
    r"good\s+(?:morning|afternoon|evening|day)|greetings)"
    r"(?:\s+(?:there|qubix|bot|sir|madam))?\s*[!.?]*\s*$",
    re.I,
)
GREETING_TEXT = (
    "Hi! I'm Qubix. Ask me about **minors, cofactors, and cofactor expansion**, "
    "**inverse existence ($\\det(A) \\neq 0$, non-singular) and the adjugate method** "
    "($A^{-1} = \\
