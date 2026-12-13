"""Qubix solver patch: specific reasons instead of the 'Try one of these' menu,
and cofactor/adjugate/inverse for ANY square size (1x1, 4x4, 5x5...).
Run in the SAME folder as solver.py:  python patch_solver.py
Backup is saved as solver_backup.py"""
from pathlib import Path
import shutil
P = Path(__file__).with_name("solver.py")
src = P.read_bytes().decode("utf-8").replace("\r\n", "\n")
if "def _hint(" in src:
    print("Already patched."); raise SystemExit

def rep(old, new):
    global src
    if old not in src:
        print("Could not find block:\n", old[:80]); raise SystemExit
    src = src.replace(old, new, 1)

# 1) small helper that gives ONE relevant example (not the whole menu)
rep("TRANSFORMS = standard_transformations",
'''def _hint(example):
    return f"\\n\\n**Example:** `{example}`"


TRANSFORMS = standard_transformations''')

# 2) square-only rule, with a real reason
rep(src[src.index("def need_2x2_or_3x3"):src.index("# ----", src.index("def need_2x2_or_3x3"))],
'''def need_2x2_or_3x3(A, what):
    if not A.is_square:
        return (
            f"{what} needs a **square** matrix (same number of rows and columns), "
            f"but your matrix is {A.rows}×{A.cols}.\\n\\n"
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


''')

# 3) any n: 1x1 shortcut + generic minors for n>=4
rep('''    n = A.rows
    idx = max(0, min(n - 1, expand_index))''',
'''    n = A.rows
    if n == 1:
        a = sp.simplify(A[0, 0])
        text = (f"### Given Matrix\\n\\n{mx(A, 'A')}\\n\\n"
                "### 1×1 matrix\\n\\nDeleting the only row and column leaves nothing, "
                "so by convention the minor is $M_{1,1} = 1$ and the cofactor is $C_{1,1} = (+1)(1) = 1$.\\n\\n"
                f"$$\\\\det(A) = a_{{1,1}}C_{{1,1}} = ({sp.latex(a)})(1) = {sp.latex(a)}$$\\n\\n"
                "$$\\\\operatorname{adj}(A) = [1]$$\\n\\n")
        if include_inverse:
            text += ("### Final answer\\n\\nBecause $\\\\det(A) = 0$, $A$ is **singular** and $A^{-1}$ **does not exist**."
                     if a == 0 else
                     f"### Final answer\\n\\n$$A^{{-1}} = \\\\left[\\\\frac{{1}}{{{sp.latex(a)}}}\\\\right] = [{sp.latex(sp.simplify(1 / a))}]$$")
        elif adjugate:
            text += "### Final answer\\n\\n$$\\\\operatorname{adj}(A) = [1]$$"
        else:
            text += f"### Final answer\\n\\n$$C = [1]$$\\n**Determinant:** $\\\\det(A) = {sp.latex(a)}$"
        return text
    idx = max(0, min(n - 1, expand_index))''')

rep('''    else:
        for i in range(3):
            for j in range(3):
                sub = A.minor_submatrix(i, j)
                det_tex = _det2_tex(sub)
                text += f"- $M_{{{i+1},{j+1}}}$: ${det_tex}$\\n"''',
'''    elif n == 3:
        for i in range(3):
            for j in range(3):
                sub = A.minor_submatrix(i, j)
                det_tex = _det2_tex(sub)
                text += f"- $M_{{{i+1},{j+1}}}$: ${det_tex}$\\n"
    else:
        for i in range(n):
            for j in range(n):
                sub = A.minor_submatrix(i, j)
                text += (f"- $M_{{{i+1},{j+1}}}$: $\\\\det{sp.latex(sub)} = {sp.latex(minors[i, j])}$\\n")''')

# 4) honest verification (works for symbols too)
rep("{A * inv == sp.eye(n)}", "{sp.simplify(A * inv - sp.eye(n)) == sp.zeros(n, n)}")

# 5) transform: say exactly what is wrong
rep(src[src.index("def op_transform"):src.index("    R = sp.simplify(A * v)")],
'''def op_transform(A, v):
    if A.cols != v.rows:
        return (
            f"Cannot compute $A\\\\mathbf{{x}}$: matrix $A$ is {A.rows}×{A.cols}, so it needs a vector with "
            f"**{A.cols}** entries, but your vector has **{v.rows}**.\\n\\n"
            "Rule: (m×n matrix) × (n×1 vector) works only when the two **n** match."
            + _hint(f"transform {sp.latex(A).count('&') and ''}[[1, 2], [3, 4]] on vector [1, 2]")
        )
    if A.rows > 6 or A.cols > 6:
        return "Qubix handles transformations up to 6×6."
''')

# 6) parse errors + missing pieces: reason, one example, no menu
rep('''        return f"**Note:** {err}\\n\\n{SUPPORTED_REMINDER}", False''',
'''        return (f"**Problem with your matrix:** {err}\\n\\n"
                "Check that every row has the same number of numbers, e.g. a 2×2 matrix needs 2 numbers in each of 2 rows."
                + _hint("inverse [[1, 2], [3, 4]]")), False
    except Exception:
        return ("I could not read the numbers in your matrix. Use only numbers (or letters like a, b), "
                "commas, and square brackets, one bracket per row."
                + _hint("inverse [[1, 2], [3, 4]]")), False''')

rep('''    if not mats:
        return ask_ollama(q), False''',
'''    if not mats:
        m_op = re.match(r"^\\s*(cofactor|minor|adjugate|adjoint|adj|inverse|transform)\\b[\\s\\(\\)\\[\\]]*$", q, re.I)
        if m_op:
            word = m_op.group(1).lower()
            ex = {"transform": "transform [[0, -1], [1, 0]] on vector [1, 2]"}.get(word, f"{word} [[1, 2], [3, 4]]")
            return (f"You wrote **{word}** but gave no matrix. Put the matrix after the word, row by row inside brackets."
                    + _hint(ex)), False
        return ask_ollama(q), False''')

rep('''        return (
            "Please include a vector for the transformation, for example:\\n\\n"
            "`transform [[0, -1], [1, 0]] on vector [1, 2]`"
        ), False''',
'''        return ("A transformation $T(\\\\mathbf{x}) = A\\\\mathbf{x}$ needs a vector to act on, but I found only a matrix."
                + _hint("transform [[0, -1], [1, 0]] on vector [1, 2]")), False''')

rep('''(?:col|column)\\s*([1-3])''', '''(?:col|column)\\s*([1-9])''') if False else None
src = src.replace(r'(?:col|column)\s*([1-3])', r'(?:col|column)\s*([1-6])').replace(r'\brow\s*([1-3])', r'\brow\s*([1-6])')

shutil.copy(P, P.with_name("solver_backup.py"))
P.write_bytes(src.replace("\n", "\r\n").encode("utf-8"))
print("Done! Backup: solver_backup.py")