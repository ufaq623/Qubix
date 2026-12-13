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
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_BASE_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
KEEP_ALIVE = "2h"
NUM_CTX = 1536
DEFER_AI = False
LAST = {"op": None, "defer_q": None, "card": None, "last_solved": None, "last_matrix": None}
 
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
 
 
# Topic groups shown in the "Topics" popup of app.py (one place to edit them)
TOPIC_GROUPS = {
    "Minors, cofactors & expansion": [
        "cofactor [[1, 2, 3], [0, 4, 5], [1, 0, 6]]",
        "cofactor along col 2 [[1, 2, 3], [0, 4, 5], [1, 0, 6]]",
    ],
    "Inverse & adjugate": [
        "inverse [[1, 2], [3, 4]]",
        "adjugate [[1, 2], [3, 4]]",
    ],
    "Transformations & vectors": [
        "transform [[0, -1], [1, 0]] on vector [1, 2]",
        "plot vectors [1, 2] and [2, -1]",
    ],
}
THEORY_EXAMPLES = [
    "Why is a singular matrix not invertible?",
    "Why does cofactor expansion work along any row?",
]
 
OUT_OF_TOPIC_TEXT = (
    "That question is **outside my topic**. 🙏 "
    "Open **📚 Topics** near the chat box to see what I can help with.\n\n"
    "For example: `inverse [[1, 2], [3, 4]]` or *why is a singular matrix not invertible?*"
)
 
ROUTER_ENABLED = True            # app.py turns this off for its quick first pass (no AI call)
APPROVED_MARK = "[[router-ok]] "  # tells stream_tutor: Groq already checked this question is on-topic
 
 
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
 
TOPICS_TEXT = (
    HELP_TEXT
    + "\nYou can also ask theory questions, for example: *why is a singular matrix not invertible?* "
    "You can also open **📚 Topics** near the chat box and click an example."
)

_TOPIC_WORDS_RE = re.compile(r"\b(cofactor|cofactors|inverse|adjugate|minor|minors|transform|transformation|singular|vector|determinant)\b", re.I)


def _asks_for_topics(q):
    """'what are your topics', 'what can you do', 'topics', 'show commands' ... -> show the topic list."""
    t = re.sub(r"[?!.]+", " ", (q or "").lower()).strip()
    if not t or len(t.split()) > 9 or _TOPIC_WORDS_RE.search(t):
        return False
    if re.fullmatch(r"(?:topics?|menu|options|features|scope|syllabus|capabilities)", t):
        return True
    if re.search(r"\b(?:topics?|syllabus|scope|features|capabilities|commands)\b", t) and re.search(
        r"\b(?:what|which|show|list|tell|give|see|your|ur|you|u|supported|available|cover|covered)\b", t
    ):
        return True
    if re.search(r"\bwhat\s+(?:can|could|do)\s+(?:you|u)\s+(?:do|cover|know|support|help(?:\s+with)?)\s*$", t):
        return True
    if re.search(r"\bhow\s+(?:can|could)\s+(?:you|u)\s+help\b", t):
        return True
    return False


def _sample_matrix_reply(q):
    """'give me any matrix' / 'show a 3x3 matrix' -> a sample matrix right away (no clarifying questions)."""
    t = (q or "").lower()
    if MATRIX_RE.search(t) or len(t.split()) > 10:
        return None
    if not re.search(r"\bmatri(?:x|ces)\b", t):
        return None
    if not re.search(r"\b(?:give|show|generate|make|create|suggest|provide|any|random|sample|example)\b", t):
        return None
    if re.search(r"\b(?:inverse|adjugate|adjoint|cofactor|minor|transform|vector|determinant|singular|invertible|expansion|what|why|how|explain|define)\b", t):
        return None
    if re.search(r"\b3\s*[x×*]\s*3\b", t):
        M = sp.Matrix([[1, 2, 3], [0, 4, 5], [1, 0, 6]])
    else:
        M = sp.Matrix([[1, 2], [3, 4]])
    txt = str(M.tolist())
    return (
        f"Here is a {M.rows}×{M.cols} matrix you can use:\n\n{mx(M, 'A')}\n\n"
        f"Try: `inverse {txt}` or `cofactor {txt}`"
    )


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
    # Only read numbers the USER typed. The bot's own replies contain example
    # matrices (the "Try one of these" list) that must never be reused.
    chunks = re.split(r"(?m)^(User|Assistant):\s*", history_block)
    if len(chunks) > 1:
        history_block = "\n".join(
            chunks[i + 1] for i in range(1, len(chunks) - 1, 2) if chunks[i] == "User"
        )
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
 
# A question that starts like this is a THEORY question: it must never "borrow" a matrix from earlier chat
_THEORY_START_RE = re.compile(
    r"\s*(why|what|how|when|which|where|who|can|could|does|do|did|is|are|should|explain|define|describe|compare)\b",
    re.I,
)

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
            f"**Detailed recap:**{mat_note} $T(\\mathbf{{x}}) = A\\mathbf{{x}}$ applies linear matrix multiplication to vector $\\mathbf{{x}}$, "
            "combining the columns of $A$ with weights from $\\mathbf{x}$ (or taking row-by-vector dot products)."
        )
    return (
        f"AI explanation is currently offline for `{current_q}`, while exact SymPy calculations remain active.\n\n"
        + SUPPORTED_REMINDER
    )
 
 
# ---------------------------------------------------------------------------
# AI Backend: Groq (cloud) + Local Ollama Fallback
# ---------------------------------------------------------------------------
TUTOR_SYSTEM = (
    "You are a clear, accurate linear algebra tutor for Qubix. Only answer theory "
    "and explanation questions about: (1) minors, cofactors, and cofactor expansion, "
    "(2) inverse existence (det(A) != 0, invertible / non-singular) and the "
    "adjugate formula A^(-1) = adj(A) / det(A), and (3) matrix/vector "
    "transformations T(x) = Ax. Never alter numbers from a verified calculation. "
    "For a general question (which row or column, why, when), state the general rule first; "
    "use numbers from the chat only if they clearly help. "
    "Never write plotting code. Close every $...$ pair on the same line, and "
    "never use \\begin{matrix}, \\left[, \\right], \\textcolor, or \\cancel."
)
 
EXPLAIN_SYSTEM = (
    "You are a linear algebra tutor. Explain the main idea clearly and concisely in plain words. "
    "Never invent acronyms or names for the method. Prefer plain numbers over big matrices, and always finish your last sentence. "
    "Preserve all exact numbers from the solver output. Describe ONLY what the solver output shows; never describe steps that are not shown. "
    "Give one practical tip "
    "to avoid common sign/index/dimension mistakes. Close every $...$ pair on the same line."
)
 
_ROUTE_SYSTEM = (
    "You are the intent router for Qubix, a linear algebra tutor bot. Read the chat Context and the latest "
    "user Prompt together, then reply with ONE JSON object and nothing else.\n"
    "IN SCOPE: minors; cofactors; cofactor expansion (Laplace), including finding a determinant that way; "
    "inverse existence (det(A) != 0, singular / non-singular, invertible); the adjugate method "
    "A^-1 = adj(A)/det(A); matrix and vector transformations T(x) = Ax (rotation, reflection, scaling, shear, "
    "image of a vector); vectors (components, magnitude, plotting 1-2 vectors). Conceptual questions "
    "(what / why / how / explain / compare / example) about these topics are in scope too.\n"
    "OUT OF SCOPE: everything else (general matrix arithmetic such as addition, subtraction, scalar multiples, "
    "matrix-matrix products, transpose and trace; eigenvalues, row reduction, rank, dot/cross product, calculus, "
    "programming, general chat, other subjects). A request to write code is out of scope.\n"
    'JSON keys: {"in_scope": bool, "kind": "command"|"theory"|"ambiguous"|"out_of_scope", '
    '"keywords": [1-4 short topic words], "command": str, "explain_more": bool, "clarify": str, "used_sample": bool}.\n'
    "kind rules:\n"
    "- out_of_scope: set in_scope=false.\n"
    "- command: the user wants something computed. Put a runnable command in 'command' using ONLY these forms: "
    "'cofactor ...', 'cofactor along row k ...', 'cofactor along col k ...', 'adjugate ...', 'inverse ...', "
    "'transform ... on vector ...', 'plot vector ...', 'plot vectors ... and ...' (matrices like [[1, 2], [3, 4]]). "
    "Use numbers the USER typed in the Context. If numbers are missing, pick a small clean sample "
    "(different from earlier ones if they said another/other) and set used_sample=true. "
    "The assistant's own example commands in the Context are NOT the user's numbers.\n"
    "- theory: an explanation / definition / why / how / comparison question about an allowed topic.\n"
    "- ambiguous: only if it is truly unclear what is wanted even after reading the Context; "
    "put one short question in 'clarify'.\n"
    "Set explain_more=true if the user asks for deeper explanation, intuition, or more detail."
)
 
 
def _router_context(history_block, max_chars=1200):
    """Short, clean chat context for the router: user lines in full, bot lines trimmed."""
    if not history_block:
        return ""
    chunks = re.split(r"(?m)^(User|Assistant):\s*", history_block)
    if len(chunks) < 3:
        return _clean_history_for_prompt(history_block)[-max_chars:]
    lines = []
    for i in range(1, len(chunks) - 1, 2):
        who, text = chunks[i], chunks[i + 1].strip()
        if who == "Assistant":
            if "Try one of these" in text or "outside my topic" in text:
                text = "(the bot listed the supported topics)"
            else:
                head = re.split(r"\n(?:Key takeaway|AI explanation)", text)[0]
                text = re.sub(r"\s+", " ", head)[:160]
        lines.append(f"{who}: {text}")
    return "\n".join(lines)[-max_chars:]
 
 
def _get_groq_key():
    for env_name in ("GROQ_API_KEY",):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val
    try:
        import streamlit as st
        for sec_name in ("GROQ_API_KEY",):
            val = str(st.secrets.get(sec_name, "")).strip()
            if val:
                return val
    except Exception:
        pass
    return None
 
 
def _groq_client():
    key = _get_groq_key()
    if not key or OpenAI is None:
        return None
    return OpenAI(api_key=key, base_url=GROQ_BASE_URL)
 
 
def _groq_kwargs(max_tokens):
    """gpt-oss models think before answering, so give them extra room and ask for light thinking."""
    if "gpt-oss" in GROQ_MODEL:
        return {"max_tokens": max_tokens + 500, "extra_body": {"reasoning_effort": "low"}}
    return {"max_tokens": max_tokens}
 
 
def _groq_chat(system, user, temperature=0.15, max_tokens=450):
    client = _groq_client()
    if client is None:
        raise RuntimeError("Groq API key or openai package unavailable.")
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        **_groq_kwargs(max_tokens),
    )
    return fix_math(resp.choices[0].message.content or "")
 
 
def _groq_stream(system, user, temperature=0.15, max_tokens=450):
    client = _groq_client()
    if client is None:
        raise RuntimeError("Groq API key or openai package unavailable.")
    stream = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        stream=True,
        **_groq_kwargs(max_tokens),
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
    if _groq_client() is not None:
        try:
            return _groq_chat(system, user, temperature=temperature, max_tokens=max_tokens)
        except Exception:
            if ollama is None:
                raise
    if ollama is None:
        raise RuntimeError("Neither Groq API nor Ollama is available.")
    response = ollama.chat(
        model=MODEL,
        messages=_messages(system, user),
        options=_options(temperature, max_tokens),
        keep_alive=KEEP_ALIVE,
    )
    return fix_math(response["message"]["content"])
 
 
def _stream(system, user, temperature=0.2, max_tokens=350):
    if _groq_client() is not None:
        try:
            yield from _groq_stream(system, user, temperature=temperature, max_tokens=max_tokens)
            return
        except Exception:
            if ollama is None:
                raise
    if ollama is None:
        raise RuntimeError("Neither Groq API nor Ollama is available.")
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
    """Use Groq/Ollama with conversation context to check scope, extract keywords, and build commands."""
    if _groq_client() is None and ollama is None:
        return None
    ctx_snippet = _router_context(history_block)
    user_payload = (
        f"Context:\n{ctx_snippet}\n\nPrompt: {question}"
        if ctx_snippet
        else f"Prompt: {question}"
    )
    try:
        raw = _chat(_ROUTE_SYSTEM, user_payload, temperature=0.0, max_tokens=300)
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
    if _groq_client() is None and ollama is None:
        if _get_groq_key() and OpenAI is None:
            why = "`GROQ_API_KEY` is set, but the `openai` Python package is not installed. Add `openai` to `requirements.txt`."
        else:
            why = "No AI backend configured. Set `GROQ_API_KEY` in Streamlit Secrets (or run local Ollama)."
    else:
        why = f"AI service is temporarily unavailable ({str(exc)[:160]})." if exc else "AI service is temporarily unavailable."
    return why + "\n\n" + SUPPORTED_REMINDER
 
 
def _explain_prompt(question, solved_text):
    i = solved_text.find("### Final answer")
    short = solved_text[i:] if i >= 0 else solved_text
    detail_mode = "Provide a thorough, beginner-friendly explanation with intuition and step reasoning." if _EXPLAIN_MORE_RE.search(question or "") else "In at most 65 words, explain the main idea in plain words and give one tip. Finish every sentence."
    return f"{detail_mode}\nQuestion: {question[:600]}\n\nSolver output:\n{short[:800]}"
 
 
def warm_up():
    if _groq_client() is not None or ollama is None:
        return
    try:
        ollama.generate(model=MODEL, prompt="", keep_alive=KEEP_ALIVE)
    except Exception:
        pass
 
 
_THEORY_KEYWORDS = (
    "minor", "cofactor", "adjugate", "adjoint", "inverse", "invertible",
    "singular", "non-singular", "nonsingular", "transform", "transformation",
    "mapping", "image", "vector", "expansion", "laplace", "square matrix",
    "linear map", "rotation", "reflection", "scaling", "shear", "magnitude",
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
 
 
def _strip_approval(question, approved=False):
    q = question or ""
    if q.startswith(APPROVED_MARK):
        return q[len(APPROVED_MARK):], True
    return q, approved
 
 
_REFUSAL_RE = re.compile(
    r"^\s*(?:i['’]m sorry|i am sorry|sorry|i can['’]t help|i cannot help|i can['’]t assist|i cannot assist|out_of_scope)",
    re.I,
)


def _guard_refusal(chunks):
    """If the model answers with its own refusal ("I'm sorry, but I can't help..."), show the out-of-topic message."""
    buf, decided = "", False
    for piece in chunks:
        if decided:
            yield piece
            continue
        buf += piece
        if len(buf) >= 40:
            decided = True
            if _REFUSAL_RE.match(buf):
                yield OUT_OF_TOPIC_TEXT
                return
            yield buf
    if not decided and buf:
        yield OUT_OF_TOPIC_TEXT if _REFUSAL_RE.match(buf) else buf


def ask_ollama(question, approved=False):
    question, approved = _strip_approval(question, approved)
    history_block, current_q = _split_follow_up_context(question)
    card = None if history_block else theory_card(current_q)
    if card:
        LAST["defer_q"] = None
        LAST["card"] = {"expansion": "cofactor", "minor": "cofactor"}.get(_card_topic(current_q), _card_topic(current_q))
        return card
    if not approved and not is_supported_theory_question(current_q, history_block):
        LAST["defer_q"] = None
        return SUPPORTED_REMINDER
    if DEFER_AI:
        LAST["defer_q"] = (APPROVED_MARK + question) if approved else question
        return ""
    if _groq_client() is None and ollama is None and history_block and (_FOLLOW_UP_EXPLAIN_RE.search(current_q.lower()) or _EXPLAIN_MORE_RE.search(current_q.lower())):
        return _fallback_follow_up_explanation(history_block, current_q)
    max_toks = 600 if _EXPLAIN_MORE_RE.search(current_q) else (450 if history_block else 350)
    try:
        out = _chat(TUTOR_SYSTEM, _format_ollama_user_prompt(current_q, history_block), max_tokens=max_toks)
        return OUT_OF_TOPIC_TEXT if _REFUSAL_RE.match(out or "") else out
    except Exception as exc:
        return _ai_error(exc, history_block=history_block, current_q=current_q)
 
 
def stream_tutor(question):
    question, approved = _strip_approval(question)
    history_block, current_q = _split_follow_up_context(question)
    card = None if history_block else theory_card(current_q)
    if card:
        LAST["card"] = {"expansion": "cofactor", "minor": "cofactor"}.get(_card_topic(current_q), _card_topic(current_q))
        yield card
        return
    if not approved and not is_supported_theory_question(current_q, history_block):
        yield SUPPORTED_REMINDER
        return
    if _groq_client() is None and ollama is None and history_block and (_FOLLOW_UP_EXPLAIN_RE.search(current_q.lower()) or _EXPLAIN_MORE_RE.search(current_q.lower())):
        yield _fallback_follow_up_explanation(history_block, current_q)
        return
    max_toks = 600 if _EXPLAIN_MORE_RE.search(current_q) else (450 if history_block else 350)
    try:
        yield from _yield_sanitized_stream(
            _guard_refusal(_stream(TUTOR_SYSTEM, _format_ollama_user_prompt(current_q, history_block), max_tokens=max_toks))
        )
    except Exception as exc:
        yield _ai_error(exc, history_block=history_block, current_q=current_q)
 
 
def explain_with_ai(question, solved_text):
    if _groq_client() is None and ollama is None:
        return None
    history_block, current_q = _split_follow_up_context(question)
    prompt_q = _format_ollama_user_prompt(current_q, history_block)
    max_toks = 500 if _EXPLAIN_MORE_RE.search(current_q) else 260
    try:
        return _chat(EXPLAIN_SYSTEM, _explain_prompt(prompt_q, solved_text), max_tokens=max_toks)
    except Exception:
        return None
 
 
def stream_explain(question, solved_text):
    if _groq_client() is None and ollama is None:
        return
    history_block, current_q = _split_follow_up_context(question)
    prompt_q = _format_ollama_user_prompt(current_q, history_block)
    max_toks = 500 if _EXPLAIN_MORE_RE.search(current_q) else 260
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
 
 
# LaTeX labels (single backslash!) kept outside f-strings so the file also works on Python 3.11
X_LABEL = r"\mathbf{x}"
TX_LABEL = r"T(\mathbf{x})"
ADJ_LABEL = r"\operatorname{adj}(A)"
 
 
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
        f"{mx(v, X_LABEL)}\n\n"
        "### Step 2: Compute $T(\\mathbf{x}) = A\\mathbf{x}$\n\n"
        f"{mx(R, TX_LABEL)}"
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
    "($A^{-1} = \\operatorname{adj}(A)/\\det(A)$), or **matrix / vector transformations**."
)
 
_DEFINE_RE = re.compile(
    r"\b(what|define|definition|explain|meaning|means?|describe|tell me about|example|examples|introduce)\b",
    re.I,
)
 
 
def _card_topics(q):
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
    topics = _card_topics(q)
    if not topics or MATRIX_RE.search(q):
        return None
    if re.match(r"\s*(why|how|when|can|could|does|do|did|should|find|compute|calculate|solve)\b", q, re.I):
        return None
    if not (_DEFINE_RE.search(q) or len(q.split()) <= 4 or len(topics) > 1):
        return None
    # A long, specific question deserves a real AI answer, not a short generic card
    # (the card is still the fallback when no AI is available).
    if len(q.split()) > 6 and (_groq_client() is not None or ollama is not None):
        return None
    return "\n\n---\n\n".join(_single_card(t) for t in topics)
 
 
def _single_card(topic):
    A = sp.Matrix([[1, 2], [3, 4]])
    C = sp.Matrix([[4, -3], [-2, 1]])
    example = "**Example:**\n\n" + mx(A, "A") + "\n\n"

    if topic == "transform":
        T = sp.Matrix([[0, -1], [1, 0]])
        x = sp.Matrix([1, 2])
        return (
            "**Matrix transformation**\n\n"
            r"A matrix transformation is a function $T: \mathbb{R}^n \to \mathbb{R}^m$ "
            r"defined by $T(\mathbf{x}) = A\mathbf{x}$, where $A$ is an $m \times n$ matrix. "
            "It takes an input vector with $n$ entries and gives an output vector with $m$ entries.\n\n"
            r"It is always linear: $T(\mathbf{u} + \mathbf{v}) = T(\mathbf{u}) + T(\mathbf{v})$ "
            r"and $T(c\mathbf{u}) = cT(\mathbf{u})$." "\n\n"
            "**Example** (rotation by 90° counterclockwise):\n\n"
            + mx(T, "A") + "\n\n" + mx(x, X_LABEL) + "\n\n" + mx(T * x, TX_LABEL)
        )
    if topic == "minor":
        return (
            "**Minor**\n\n"
            "The minor $M_{ij}$ of a square matrix $A$ is the determinant of the smaller matrix "
            "left after deleting row $i$ and column $j$ of $A$.\n\n"
            + example + "Deleting row 1 and column 1 leaves 4, so $M_{11} = 4$."
        )
    if topic == "cofactor":
        return (
            "**Cofactor**\n\n"
            "The cofactor $C_{ij}$ of an entry $a_{ij}$ is its minor $M_{ij}$ with a sign attached: "
            "$C_{ij} = (-1)^{i+j}M_{ij}$. The sign is positive when $i+j$ is even and negative when it is odd.\n\n"
            + example + "Its cofactor matrix is:\n\n" + mx(C, "C")
        )
    if topic == "expansion":
        return (
            "**Cofactor expansion**\n\n"
            "Cofactor expansion is a method of finding a determinant: choose any one row or column, "
            "multiply each entry by its cofactor, and add the results. "
            r"Along row $i$: $\det(A) = \sum_{j=1}^{n} a_{ij}C_{ij}$." "\n\n"
            + example + r"Along row 1: $\det(A) = (1)(4) + (2)(-3) = -2$."
        )
    if topic == "adjugate":
        return (
            "**Adjugate (adjoint)**\n\n"
            "The adjugate of a square matrix $A$ is the transpose of its cofactor matrix: "
            r"$\operatorname{adj}(A) = C^T$. It satisfies $A\,\operatorname{adj}(A) = \det(A)\,I$." "\n\n"
            + example + mx(C.T, ADJ_LABEL)
        )
    return (
        "**Inverse of a matrix**\n\n"
        "The inverse of a square matrix $A$ is the matrix $A^{-1}$ such that "
        "$AA^{-1} = A^{-1}A = I$. It exists only when "
        r"$\det(A) \neq 0$, and then $A^{-1} = \frac{1}{\det(A)}\operatorname{adj}(A)$." "\n\n"
        + example + mx(A.inv(), "A^{-1}")
    )


def _execute_command(cmd_text, mats, vecs):
    t = cmd_text.lower()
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
        return None, False
 
    A = mats[0]
    LAST["last_matrix"] = A
 
    if re.search(r"\b(transform|map|mapping|image|apply)\b", t):
        if vecs:
            LAST["op"] = "transform"
            return op_transform(A, vecs[0]), True
        return (
            "A transformation $T(\\mathbf{x}) = A\\mathbf{x}$ needs a vector to act on."
            + _hint("transform [[0, -1], [1, 0]] on vector [1, 2]")
        ), False
 
    if re.search(r"\b(inverse|invert|invertible|singular|nonsingular|non-singular)\b", t):
        LAST["op"] = "inverse"
        return op_cofactor(A, adjugate=True, include_inverse=True), True
 
    if re.search(r"\b(adjugate|adjoint|adj)\b", t):
        LAST["op"] = "adjugate"
        return op_cofactor(A, adjugate=True, include_inverse=False), True
 
    if re.search(r"\b(cofactor|minor|expansion|laplace)\b", t):
        LAST["op"] = "cofactor"
        col_m = re.search(r"\b(?:col|column)\s*([1-6])\b", t)
        row_m = re.search(r"\brow\s*([1-6])\b", t)
        if col_m:
            return op_cofactor(A, expand_axis="col", expand_index=int(col_m.group(1)) - 1), True
        if row_m:
            return op_cofactor(A, expand_axis="row", expand_index=int(row_m.group(1)) - 1), True
        return op_cofactor(A, adjugate=False, include_inverse=False), True
 
    return None, False
 
 
def _solve_question_inner(question):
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
    if _asks_for_topics(q):
        return TOPICS_TEXT, False
    sample_reply = _sample_matrix_reply(q)
    if sample_reply:
        return sample_reply, False
 
    try:
        mats, vecs, _ = extract_inputs(q)
    except ValueError as err:
        return (
            f"**Problem with your matrix:** {err}"
            + _hint("inverse [[1, 2], [3, 4]]")
        ), False
    except Exception:
        return (
            "I could not read the numbers in your matrix."
            + _hint("inverse [[1, 2], [3, 4]]")
        ), False
 
    # Inherit matrix/vector from prior conversation turns when omitted in follow-ups
    if not mats and history_block and not _THEORY_START_RE.match(q) and re.search(
        r"\b(cofactor|minor|adjugate|adjoint|adj|inverse|invert|invertible|singular|non-?singular|transform|map|mapping|image|apply|det|determinant)\b",
        q,
        re.I,
    ):
        hist_mats, hist_vecs = _extract_history_inputs(history_block)
        if hist_mats:
            mats = [hist_mats[-1]]
        if not vecs and hist_vecs:
            vecs = [hist_vecs[-1]]
 
    # 1. Direct keyword/SymPy execution when explicit inputs + operation are present
    out, solved = _execute_command(q, mats, vecs)
    if out is not None:
        if solved:
            LAST["last_solved"] = out
        return out, solved
 
    # 2. Route prompt + conversation context through Groq/Ollama for scope, context & keyword extraction
    route = _normalize_with_ai(q, history_block) if ROUTER_ENABLED else None
    wants_more = bool(_EXPLAIN_MORE_RE.search(q))
    approved = False
    if isinstance(route, dict):
        if route.get("explain_more"):
            wants_more = True
        if route.get("in_scope") is False or route.get("kind") == "out_of_scope":
            return OUT_OF_TOPIC_TEXT, False
        if route.get("kind") == "ambiguous":
            clarify_msg = (str(route.get("clarify") or "")).strip()
            if clarify_msg:
                return clarify_msg, False
        if route.get("kind") == "command":
            kw_list = route.get("keywords") if isinstance(route.get("keywords"), list) else []
            kw_text = " ".join(str(k) for k in kw_list if k).strip()
            norm_cmd = (str(route.get("command") or "")).strip() or kw_text
            if norm_cmd:
                try:
                    n_mats, n_vecs, _ = extract_inputs(norm_cmd)
                except Exception:
                    n_mats, n_vecs = [], []
                use_mats = n_mats or mats
                use_vecs = n_vecs or vecs
                if not use_mats and history_block and not route.get("used_sample"):
                    h_mats, h_vecs = _extract_history_inputs(history_block)
                    use_mats = h_mats[-1:] if h_mats else []
                    use_vecs = use_vecs or (h_vecs[-1:] if h_vecs else [])
                out2, solved2 = _execute_command(norm_cmd, use_mats, use_vecs)
                if out2 is not None:
                    if solved2:
                        if route.get("used_sample") and use_mats:
                            note = f"\n\n*Using sample matrix `{use_mats[0].tolist()}`.*\n\n"
                            if "\n\n" in out2:
                                head, rest = out2.split("\n\n", 1)
                                out2 = head + note + rest
                            else:
                                out2 = out2 + note
                        LAST["last_solved"] = out2
                    return out2, solved2
        # Groq accepted the topic (a theory question, or a command we could not run): the tutor may answer
        if route.get("in_scope") is True or route.get("kind") in ("theory", "command"):
            approved = True
 
    # If AI is offline and a calculation needs a matrix/vector that wasn't given, ask cleanly
    if _groq_client() is None and ollama is None and not mats and not vecs and re.search(
        r"\b(find|compute|calculate|solve|plot|draw|graph)\b.*\b(inverse|adjugate|adjoint|adj|cofactor|minor|expansion|transform|vector)\b",
        q,
        re.I,
    ):
        return (
            "Which matrix or vector would you like me to use?"
            + _hint("inverse [[1, 2], [3, 4]]")
        ), False
 
    # 3. Theory / "explain more" / follow-up explanation
    explain_q = f"{q} (explain more in detail)" if (wants_more and not _EXPLAIN_MORE_RE.search(q)) else q
    if history_block:
        explain_q = f"Conversation so far in this chat:\n{history_block}\n\nCurrent follow-up message: {explain_q}"
    return ask_ollama(explain_q, approved=approved), False
 
 
def solve_question(question):
    out, solved = _solve_question_inner(question)
    if solved and not str(out).lstrip().startswith("###"):
        solved = False
    if not solved:
        LAST["op"] = None
    return out, solved
