"""
Qubix visuals: interactive 2D / 3D drawings for linear algebra questions.
Needs:  pip install plotly numpy
Used by app.py:  visuals.options(question) -> buttons,  visuals.figure(question, kind, dim) -> plotly figure
"""

import re
from fractions import Fraction
from functools import lru_cache

import numpy as np
import plotly.graph_objects as go

INK, RED, BLUE, GREEN, PURPLE = "#1f2a44", "#d9534f", "#2f6fed", "#2e9e6b", "#7c5cd6"
PAPER, GRID = "#ffffff", "#e8ebf3"
FONT = dict(family="Inter, sans-serif", color=INK, size=13)


# ---------------------------------------------------------------------------
# Reading numbers out of the question text
# ---------------------------------------------------------------------------
def _num(s):
    try:
        return float(Fraction(str(s).strip()))
    except Exception:
        return None


def matrices(text):
    out = []
    for m in re.finditer(r"\[\s*\[.*?\]\s*\]", text, re.S):
        rows = re.findall(r"\[([^\[\]]*)\]", m.group(0))
        data = [[_num(x) for x in re.split(r"[,\s]+", r.strip()) if x] for r in rows]
        if data and data[0] and all(len(r) == len(data[0]) and None not in r for r in data):
            out.append(np.array(data, float))
    return out


def vectors(text):
    stripped = re.sub(r"\[\s*\[.*?\]\s*\]", " ", text, flags=re.S)
    out = []
    for m in re.finditer(r"\[([^\[\]]+)\]", stripped):
        v = [_num(x) for x in re.split(r"[,\s]+", m.group(1).strip()) if x]
        if v and None not in v and len(v) in (2, 3):
            out.append(np.array(v, float))
    return out


_CMD = re.compile(r"^\s*(solve|cramer'?s?|find|the|system|of|equations?|for|using|rule)\b[\s:]*", re.I)


def _coef(expr, v):
    total, found = 0.0, False
    pat = r"([+-]?)\s*(\d*\.?\d+(?:/\d+)?)?\s*\*?\s*(?<![A-Za-z])" + v + r"(?![A-Za-z])"
    for m in re.finditer(pat, expr):
        c = _num(m.group(2)) if m.group(2) else 1.0
        total += -c if m.group(1) == "-" else c
        found = True
    return total, found


def equations(text):
    rows, rhs, names = [], [], []
    parts = [p for p in re.split(r"[;\n]", text) if "=" in p]
    for p in parts:
        lhs, r = p.rsplit("=", 1)
        prev = None
        while prev != lhs:
            prev, lhs = lhs, _CMD.sub("", lhs)
        rv = _num(r)
        if rv is None:
            return None
        co = {v: _coef(lhs, v) for v in "xyz"}
        rows.append({v: c[0] for v, c in co.items()})
        rhs.append(rv)
        names += [v for v, c in co.items() if c[1]]
    vs = [v for v in "xyz" if v in names]
    if len(parts) < 2 or len(vs) not in (2, 3):
        return None
    return np.array([[r[v] for v in vs] for r in rows], float), np.array(rhs, float), vs


def system_from(text):
    eq = equations(text)
    if eq:
        return eq
    ql = text.lower()
    if "solve" in ql or "cramer" in ql:
        ms = matrices(text)
        if ms and ms[0].shape[0] >= 2 and ms[0].shape[1] in (3, 4):
            m = ms[0]
            return m[:, :-1], m[:, -1], list("xyz")[: m.shape[1] - 1]
    return None


_NOT_TRANSFORM = ("rref", "echelon", "lu ", "elementary", "rank", "equivalent", "interpolat", "solve", "cramer")


def first_square(text):
    for m in matrices(text):
        if m.shape in ((2, 2), (3, 3)):
            return m
    return None


def first_matrix(text):
    ms = matrices(text)
    for m in ms:
        if m.shape[0] in (2, 3) and m.shape[1] in (2, 3):
            return m
    return None


def is_single_vector_prompt(text):
    ql = text.lower()
    vs = vectors(text)
    if len(vs) != 1 or matrices(text):
        return False
    return any(w in ql for w in ("vector", "plot", "draw", "graph", "show"))


# ---------------------------------------------------------------------------
# Which visuals can we offer for this question?
# ---------------------------------------------------------------------------
@lru_cache(maxsize=512)          # remembered, so old messages are not re-parsed on every page refresh
def options(q):
    ql = q.lower()
    sysd = system_from(q)
    if sysd:
        k = sysd[0].shape[1]
        return [dict(kind="system", dim=k, label="See in 3D" if k == 3 else "See graph (2D)")]
    vs = vectors(q)
    M = first_matrix(q)
    if M is not None and vs and not any(w in ql for w in _NOT_TRANSFORM):
        if M.shape[1] == len(vs[0]):
            return [dict(kind="map_pair", dim=0, label="See transformation")]
    if is_single_vector_prompt(q):
        d = len(vs[0])
        return [dict(kind="single_vec", dim=d, label=f"See in {d}D")]
    if len(vs) >= 2 and len(vs[0]) == len(vs[1]) and not matrices(q):
        if len(vs[0]) == 2:
            return [dict(kind="vectors", dim=2, label="See in 2D"), dict(kind="vectors", dim=3, label="See in 3D")]
        return [dict(kind="vectors", dim=3, label="See in 3D")]
    A = first_square(q)
    if A is not None and not any(w in ql for w in _NOT_TRANSFORM):
        if A.shape[0] == 2:
            return [dict(kind="transform", dim=2, label="See in 2D"), dict(kind="transform", dim=3, label="See in 3D")]
        return [dict(kind="transform", dim=3, label="See in 3D")]
    return []


@lru_cache(maxsize=64)           # a graph is built once; showing it again is instant
def figure(q, kind, dim):
    if kind == "map_pair":
        M = first_matrix(q)
        x = vectors(q)[0]
        return transform_pair(M, x)
    if kind == "single_vec":
        vec = vectors(q)[0]
        coords = ", ".join(f"{v:g}" for v in vec)
        return single_vector_fig(vec, "v", BLUE, f"Vector ({len(vec)}D): v = ({coords})")
    if kind == "system":
        A, b, vs = system_from(q)
        return (system2d if dim == 2 else system3d)(A, b, vs)
    if kind == "vectors":
        return vectors_fig(vectors(q)[:2], dim)
    A = first_square(q)
    if dim == 2:
        return transform2d(A)
    if A.shape[0] == 2:
        A = np.block([[A, np.zeros((2, 1))], [np.zeros((1, 2)), np.eye(1)]])
    return transform3d(A)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def _base(fig, title, three=False, legend=True):
    fig.update_layout(title=dict(text=title, x=0.01, xanchor="left", font=dict(family=FONT["family"], color=INK, size=15)),
                      paper_bgcolor=PAPER, plot_bgcolor=PAPER, font=FONT, height=460,
                      margin=dict(l=16, r=16, t=64, b=84 if not three else 64), showlegend=legend,
                      legend=dict(orientation="h", yanchor="top", y=-0.1 if not three else 0.0, xanchor="left", x=0))
    if three:
        ax = dict(gridcolor=GRID, zerolinecolor=INK, backgroundcolor=PAPER, showbackground=True)
        fig.update_layout(scene=dict(
            xaxis=dict(**ax, title=dict(text="x")),
            yaxis=dict(**ax, title=dict(text="y")),
            zaxis=dict(**ax, title=dict(text="z")),
            aspectmode="cube",
        ))
    else:
        fig.update_xaxes(gridcolor=GRID, zerolinecolor=INK, zerolinewidth=1.5, title_text="x")
        fig.update_yaxes(gridcolor=GRID, zerolinecolor=INK, zerolinewidth=1.5, scaleanchor="x", title_text="y")
    return fig


def _eq(row, vs, rhs):
    parts = []
    for c, v in zip(row, vs):
        if abs(c) < 1e-12:
            continue
        parts.append(("-" if c < 0 else "+", ("" if abs(abs(c) - 1) < 1e-12 else f"{abs(c):g}") + v))
    s = ""
    for n, (sg, t) in enumerate(parts):
        s += (("-" if sg == "-" else "") + t) if n == 0 else f" {sg} {t}"
    return f"{s or '0'} = {rhs:g}"


def single_vector_fig(vec, label, color, title):
    dim = len(vec)
    fig = go.Figure()
    lim = max(2.0, float(np.abs(vec).max()) * 1.35 + 0.5)
    coords = ", ".join(f"{v:g}" for v in vec)
    if dim == 3:
        fig.add_trace(go.Scatter3d(
            x=[0, vec[0]], y=[0, vec[1]], z=[0, vec[2]],
            mode="lines+markers+text",
            line=dict(color=color, width=7),
            marker=dict(size=[0, 7], color=color),
            text=["", f"{label} ({coords})"],
            textposition="top center",
            name=label,
        ))
        _base(fig, title, three=True)
        fig.update_layout(scene=dict(xaxis_range=[-lim, lim], yaxis_range=[-lim, lim], zaxis_range=[-lim, lim]))
        return fig

    fig.add_trace(go.Scatter(
        x=[0, vec[0]], y=[0, vec[1]],
        mode="lines", line=dict(color=color, width=4), name=label,
    ))
    fig.add_annotation(
        x=vec[0], y=vec[1], ax=0, ay=0,
        xref="x", yref="y", axref="x", ayref="y",
        showarrow=True, arrowhead=3, arrowwidth=3, arrowcolor=color, text="",
    )
    fig.add_trace(go.Scatter(
        x=[vec[0]], y=[vec[1]], mode="text",
        text=[f"<b>{label}</b> ({coords})"],
        textposition="top right",
        textfont=dict(color=color, size=14),
        showlegend=False, hoverinfo="skip",
    ))
    _base(fig, title, three=False)
    fig.update_xaxes(range=[-lim, lim])
    fig.update_yaxes(range=[-lim, lim])
    return fig


def transform_pair(A, x):
    y = A @ x
    x_coords = ", ".join(f"{v:g}" for v in x)
    y_coords = ", ".join(f"{v:g}" for v in y)
    fig_in = single_vector_fig(x, "x", BLUE, f"Input ({len(x)}D): x = ({x_coords})")
    fig_out = single_vector_fig(y, "T(x)", RED, f"Transformed ({len(y)}D): T(x) = ({y_coords})")
    return (fig_in, fig_out)


# ---------------------------------------------------------------------------
# Transformations and determinants
# ---------------------------------------------------------------------------
def _det_note(det, unit):
    note = f"det = {det:.3g}, so the {unit} is scaled by |det| = {abs(det):.3g}"
    if abs(det) < 1e-9:
        return note + " (it collapses: the matrix is singular)"
    return note + (" and flipped" if det < 0 else "")


def transform2d(A):
    det = float(np.linalg.det(A))
    fig = go.Figure()

    def grid(M, color, name):
        xs, ys = [], []
        for k in range(-4, 5):
            for a, b in (((k, -4), (k, 4)), ((-4, k), (4, k))):
                p, q = M @ np.array(a, float), M @ np.array(b, float)
                xs += [p[0], q[0], None]
                ys += [p[1], q[1], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=1), name=name, hoverinfo="skip"))

    grid(np.eye(2), "#d5d9e6", "original grid")
    grid(A, "#8fb0f0", "transformed grid")
    sq = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], float)
    fig.add_trace(go.Scatter(x=sq[0], y=sq[1], mode="lines", line=dict(color=INK, dash="dash", width=2), name="unit square"))
    Q = A @ sq
    fig.add_trace(go.Scatter(x=Q[0], y=Q[1], fill="toself", fillcolor="rgba(47,111,237,.18)",
                             line=dict(color=RED, width=3), name=f"area = {abs(det):.3g}"))
    for col, name, c in ((A[:, 0], "î", RED), (A[:, 1], "ĵ", BLUE)):
        fig.add_annotation(x=col[0], y=col[1], ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowwidth=3, arrowcolor=c, text="")
        fig.add_trace(go.Scatter(x=[col[0]], y=[col[1]], mode="text", text=[f"<b>{name}</b>"], textposition="top right",
                                 textfont=dict(color=c, size=16), showlegend=False, hoverinfo="skip"))
    lim = max(3.0, float(np.abs(A).max()) * 1.6 + 1)
    title = f"2D Linear Transformation T(x) = Ax  (area scale = {abs(det):.3g})"
    if abs(det) < 1e-9:
        title += " (collapses: singular)"
    elif det < 0:
        title += " (flipped)"
    _base(fig, title)
    fig.update_xaxes(range=[-lim, lim])
    fig.update_yaxes(range=[-lim, lim])
    return fig


_X = [0, 0, 1, 1, 0, 0, 1, 1]
_Y = [0, 1, 1, 0, 0, 1, 1, 0]
_Z = [0, 0, 0, 0, 1, 1, 1, 1]
_I = [7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2]
_J = [3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3]
_K = [0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6]
_E = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def transform3d(A):
    det = float(np.linalg.det(A))
    V = np.array([_X, _Y, _Z], float)
    W = A @ V
    fig = go.Figure()
    fig.add_trace(go.Mesh3d(x=W[0], y=W[1], z=W[2], i=_I, j=_J, k=_K, color="#9db8f5", opacity=0.5,
                            flatshading=True, name=f"volume = {abs(det):.3g}", showlegend=True))

    def edges(P, color, name, width, dash="solid"):
        xs, ys, zs = [], [], []
        for a, b in _E:
            xs += [P[0, a], P[0, b], None]
            ys += [P[1, a], P[1, b], None]
            zs += [P[2, a], P[2, b], None]
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=width, dash=dash), name=name))

    edges(V, INK, "unit cube", 4, "dash")
    edges(W, RED, "transformed cube", 6)
    for n, (c, name) in enumerate(((RED, "î"), (BLUE, "ĵ"), (GREEN, "k̂"))):
        t = A[:, n]
        fig.add_trace(go.Scatter3d(x=[0, t[0]], y=[0, t[1]], z=[0, t[2]], mode="lines+markers+text",
                                   line=dict(color=c, width=7), marker=dict(size=[0, 6], color=c),
                                   text=["", name], textposition="top center", name=name))
    lim = max(2.0, float(np.abs(W).max()) * 1.15)
    title = f"3D Linear Transformation T(x) = Ax  (volume scale = {abs(det):.3g})"
    if abs(det) < 1e-9:
        title += " (collapses: singular)"
    elif det < 0:
        title += " (flipped)"
    _base(fig, title, three=True)
    fig.update_layout(scene=dict(xaxis_range=[-lim, lim], yaxis_range=[-lim, lim], zaxis_range=[-lim, lim]))
    return fig


# ---------------------------------------------------------------------------
# Linear systems: lines (2 unknowns) and planes (3 unknowns)
# ---------------------------------------------------------------------------
def _classify(A, b):
    rA = np.linalg.matrix_rank(A)
    rAb = np.linalg.matrix_rank(np.column_stack([A, b]))
    sol = None
    if rA == A.shape[1] and rA == rAb:
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
    if rA < rAb:
        return "No solution: these never meet at a common point", None
    if sol is not None:
        return "One solution: where they all meet", sol
    return "Infinitely many solutions: they share a whole line or plane", None


def system2d(A, b, vs):
    msg, sol = _classify(A, b)
    c = sol if sol is not None else np.zeros(2)
    span = max(5.0, float(np.abs(c).max()) * 1.8)
    xs = np.array([c[0] - span, c[0] + span])
    fig = go.Figure()
    for n, (row, rhs) in enumerate(zip(A, b)):
        a1, a2 = row
        if abs(a2) > 1e-12:
            X, Y = xs, (rhs - a1 * xs) / a2
        elif abs(a1) > 1e-12:
            X, Y = np.array([rhs / a1] * 2), np.array([c[1] - span, c[1] + span])
        else:
            continue
        fig.add_trace(go.Scatter(x=X, y=Y, mode="lines", line=dict(width=4, color=[RED, BLUE, GREEN, PURPLE][n % 4]),
                                 name=_eq(row, vs, rhs)))
    if sol is not None:
        fig.add_trace(go.Scatter(x=[sol[0]], y=[sol[1]], mode="markers+text", marker=dict(size=13, color="#ffd43b", line=dict(color=INK, width=2)),
                                 text=[f"({sol[0]:.3g}, {sol[1]:.3g})"], textposition="top right", name="solution"))
    _base(fig, msg)
    fig.update_xaxes(range=[c[0] - span, c[0] + span])
    fig.update_yaxes(range=[c[1] - span, c[1] + span])
    return fig


def system3d(A, b, vs):
    msg, sol = _classify(A, b)
    c = sol if sol is not None else np.zeros(3)
    span = max(5.0, float(np.abs(c).max()) * 1.8)
    g = np.linspace(-span, span, 12)   # planes only need a coarse grid (flat surfaces), 4x fewer points
    U, W = np.meshgrid(g, g)
    fig = go.Figure()
    for n, (row, d) in enumerate(zip(A, b)):
        a, bb, cc = row
        if abs(cc) > 1e-9:
            X, Y = U + c[0], W + c[1]
            Z = (d - a * X - bb * Y) / cc
        elif abs(bb) > 1e-9:
            X, Z = U + c[0], W + c[2]
            Y = (d - a * X - cc * Z) / bb
        elif abs(a) > 1e-9:
            Y, Z = U + c[1], W + c[2]
            X = np.full_like(Y, d / a)
        else:
            continue
        col = [RED, BLUE, GREEN, PURPLE][n % 4]
        fig.add_trace(go.Surface(x=X, y=Y, z=Z, opacity=0.5, colorscale=[[0, col], [1, col]], showscale=False,
                                 name=_eq(row, vs, d), showlegend=True))
    if sol is not None:
        fig.add_trace(go.Scatter3d(x=[sol[0]], y=[sol[1]], z=[sol[2]], mode="markers+text",
                                   marker=dict(size=7, color="#ffd43b", line=dict(color=INK, width=3)),
                                   text=[f"({sol[0]:.3g}, {sol[1]:.3g}, {sol[2]:.3g})"], textposition="top center", name="solution"))
    rng = lambda k: [c[k] - span, c[k] + span]
    _base(fig, msg, three=True)
    fig.update_layout(scene=dict(xaxis_range=rng(0), yaxis_range=rng(1), zaxis_range=rng(2)))
    return fig


# ---------------------------------------------------------------------------
# Vectors: dot product, angle, projection (and cross product in 3D)
# ---------------------------------------------------------------------------
def vectors_fig(vs, dim):
    pad = lambda a: np.append(a, [0.0] * (dim - len(a)))
    u, v = pad(vs[0]), pad(vs[1])
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    ang = float(np.degrees(np.arccos(np.clip(u @ v / (nu * nv), -1, 1)))) if nu and nv else float("nan")
    proj = (u @ v) / (v @ v) * v if nv else np.zeros(dim)
    items = [(u, "u", BLUE, "solid"), (v, "v", BLUE, "solid"), (proj, "projection of u on v", GREEN, "solid")]
    if dim == 3 and np.linalg.norm(np.cross(u, v)) > 1e-9:
        items.append((np.cross(u, v), "u × v", PURPLE, "solid"))
    fig = go.Figure()
    allp = [np.zeros(dim)] + [p for p, *_ in items]
    lim = max(2.0, float(np.abs(np.array(allp)).max()) * 1.25)
    for p, name, col, _ in items:
        if dim == 3:
            fig.add_trace(go.Scatter3d(x=[0, p[0]], y=[0, p[1]], z=[0, p[2]], mode="lines+markers",
                                       line=dict(color=col, width=7), marker=dict(size=[0, 6], color=col), name=name))
        else:
            fig.add_trace(go.Scatter(x=[0, p[0]], y=[0, p[1]], mode="lines", line=dict(color=col, width=4), name=name))
            fig.add_annotation(x=p[0], y=p[1], ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                               arrowhead=3, arrowwidth=3, arrowcolor=col, text="")
    if dim == 3:
        fig.add_trace(go.Scatter3d(x=[u[0], proj[0]], y=[u[1], proj[1]], z=[u[2], proj[2]], mode="lines",
                                   line=dict(color=INK, dash="dash", width=3), name="drop to v", showlegend=False))
        _base(fig, f"u · v = {u @ v:.3g},   angle = {ang:.1f}°" if ang == ang else "A zero vector has no angle", three=True)
        fig.update_layout(scene=dict(xaxis_range=[-lim, lim], yaxis_range=[-lim, lim], zaxis_range=[-lim, lim]))
    else:
        fig.add_trace(go.Scatter(x=[u[0], proj[0]], y=[u[1], proj[1]], mode="lines", line=dict(color=INK, dash="dash", width=2),
                                 name="drop to v", showlegend=False))
        _base(fig, f"u · v = {u @ v:.3g},   angle = {ang:.1f}°" if ang == ang else "A zero vector has no angle", three=False)
        fig.update_xaxes(range=[-lim, lim])
        fig.update_yaxes(range=[-lim, lim])
    return fig