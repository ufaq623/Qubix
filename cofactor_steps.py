"""
Qubix - nicer step-by-step answers for minors, cofactors, adjugate and inverse.

solver.py loads this file at the end with:
    from cofactor_steps import op_cofactor
"""

import sympy as sp

GREY = "#b6bccb"
BLUE = "#1b365d"


def _hint(example):
    return f"\n\n**Example:** `{example}`"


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


def _det2_tex(sub):
    a, b = sp.simplify(sub[0, 0]), sp.simplify(sub[0, 1])
    c, d = sp.simplify(sub[1, 0]), sp.simplify(sub[1, 1])
    val = sp.simplify(a * d - b * c)
    return (
        f"\\det\\begin{{bmatrix}}{sp.latex(a)} & {sp.latex(b)} \\\\ "
        f"{sp.latex(c)} & {sp.latex(d)}\\end{{bmatrix}} "
        f"= ({sp.latex(a)})({sp.latex(d)}) - ({sp.latex(b)})({sp.latex(c)}) = {sp.latex(val)}"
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


def _crossed_tex(A, di, dj):
    rows = []
    for i in range(A.rows):
        cells = []
        for j in range(A.cols):
            v = sp.latex(sp.simplify(A[i, j]))
            if i == di or j == dj:
                cells.append(r"\textcolor{%s}{\cancel{%s}}" % (GREY, v))
            else:
                cells.append(r"\textcolor{%s}{\mathbf{%s}}" % (BLUE, v))
        rows.append(" & ".join(cells))
    return r"\begin{bmatrix}" + r" \\ ".join(rows) + r"\end{bmatrix}"


def _sign_grid_md(n):
    header = "| Row \\ Col | " + " | ".join(f"Col {j + 1}" for j in range(n)) + " |"
    sep = "|---" * (n + 1) + "|"
    body = []
    for i in range(n):
        row_cells = []
        for j in range(n):
            sgn_val = (-1) ** (i + j)
            sym = "**+**" if sgn_val > 0 else "**−**"
            row_cells.append(f"{sym} `(-1)^{i+1}+{j+1}`")
        body.append(f"| **Row {i + 1}** | " + " | ".join(row_cells) + " |")
    return "\n".join([header, sep] + body)


def op_cofactor(A, adjugate=False, include_inverse=False, expand_axis="row", expand_index=0):
    err = need_2x2_or_3x3(A, "Finding cofactors, adjugates or inverses")
    if err:
        return err
    n = A.rows
    if n == 1:
        a = sp.simplify(A[0, 0])
        text = (
            f"### Given Matrix\n\n{mx(A, 'A')}\n\n"
            "### 1×1 matrix\n\nDeleting the only row and column leaves nothing, "
            "so by convention the minor is $M_{1,1} = 1$ and the cofactor is $C_{1,1} = (+1)(1) = 1$.\n\n"
            f"$$\\det(A) = a_{{1,1}}C_{{1,1}} = ({sp.latex(a)})(1) = {sp.latex(a)}$$\n\n"
            "$$\\operatorname{adj}(A) = [1]$$\n\n"
        )
        if include_inverse:
            text += (
                "### Final answer\n\nBecause $\\det(A) = 0$, $A$ is **singular** and $A^{-1}$ **does not exist**."
                if a == 0
                else f"### Final answer\n\n$$A^{{-1}} = \\left[\\frac{{1}}{{{sp.latex(a)}}}\\right] = [{sp.latex(sp.simplify(1 / a))}]$$"
            )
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
    text += (
        "In each picture below, the **grey crossed-out** numbers are deleted. "
        "The **bold blue** numbers are what is left.\n\n"
    )
    for i in range(n):
        for j in range(n):
            pic = _crossed_tex(A, i, j)
            if n == 2:
                rem = sp.simplify(A[1 - i, 1 - j])
                text += (
                    f"- $M_{{{i+1},{j+1}}}$: delete row {i+1}, col {j+1} "
                    f"$\\;{pic}\\;\\implies M_{{{i+1},{j+1}}} = {sp.latex(rem)}$\n"
                )
            elif n == 3:
                sub = A.minor_submatrix(i, j)
                text += (
                    f"- $M_{{{i+1},{j+1}}}$: delete row {i+1}, col {j+1} "
                    f"$\\;{pic}\\;\\implies {_det2_tex(sub)}$\n"
                )
            else:
                sub = A.minor_submatrix(i, j)
                text += (
                    f"- $M_{{{i+1},{j+1}}}$: delete row {i+1}, col {j+1} "
                    f"$\\;{pic}\\;\\implies \\det{sp.latex(sub)} = {sp.latex(minors[i, j])}$\n"
                )
    text += f"\nMinors matrix:\n\n{mx(minors, 'M')}\n"

    text += "### Step 2: Cofactors $C_{ij} = (-1)^{i+j} M_{ij}$\n\n"
    text += (
        "**Sign pattern** $(-1)^{i+j}$: a checkerboard starting with **+** in the top-left corner.\n\n"
        + _sign_grid_md(n)
        + "\n\n"
    )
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
    text += f"$$\\det(A) = {sum_line} = {signed_sum} = {sp.latex(expansion_sum)}$$\n\n"

    step_num = 4
    adj_label = "\\operatorname{adj}(A)"
    if adjugate or include_inverse:
        text += (
            f"### Step {step_num}: Adjugate matrix ${adj_label} = C^T$\n\n"
            "Flip the cofactor matrix: rows become columns.\n\n"
            f"{mx(adj, adj_label)}\n\n"
        )
        step_num += 1
    if include_inverse:
        text += f"### Step {step_num}: Check invertibility ($\\det(A) \\neq 0$)\n\n$$\\det(A) = {sp.latex(d)}$$\n\n"
        if d == 0:
            text += "### Final answer\n\nBecause $\\det(A) = 0$, $A$ is **singular** and $A^{-1}$ **does not exist**."
        else:
            inv = sp.simplify(adj / d)
            prod = sp.simplify(A * inv)
            verified = prod == sp.eye(n)
            text += (
                "### Final answer\n\n"
                f"$$\nA^{{-1}} = \\frac{{1}}{{\\det(A)}}\\operatorname{{adj}}(A) = \\frac{{1}}{{{sp.latex(d)}}}{sp.latex(adj)}\n$$\n\n"
                f"{mx(inv, 'A^{-1}')}\n\n"
            )
            text += "**Verification:** multiply $A$ by $A^{-1}$. You should get the identity matrix $I$.\n\n"
            text += (
                "$$\nA \\cdot A^{-1} = " + sp.latex(A) + sp.latex(inv) + " = " + sp.latex(prod)
                + (f" = I_{{{n}}}" if verified else "") + "\n$$\n\n"
            )
            text += (
                "Check passed: $A \\cdot A^{-1} = I$, so the inverse is correct."
                if verified
                else "Check failed: $A \\cdot A^{-1} \\neq I$. Please recheck the input."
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
