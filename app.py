"""
Qubix - Linear Algebra Solver  (user interface)
Run with:   streamlit run app.py
Keep solver.py in the same folder.
"""

import base64
import json
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

import solver
import visuals

try:
    from streamlit_keyup import st_keyup
except ImportError:
    st_keyup = None

APP_NAME = "Qubix"
TAGLINE = "Small steps. Big understanding."
HISTORY_FILE = Path(__file__).with_name("qubix_history.json")

st.set_page_config(page_title="Qubix · Linear Algebra Solver", page_icon=":material/deployed_code:", layout="wide")
ss = st.session_state

# ---------------------------------------------------------------------------
# Pages  (Chat is the main screen; the others are the calculator tools)
# ---------------------------------------------------------------------------
CHAT = "Chat"
TOOL_PAGES = [
    ("Matrix Calculator", "Add, multiply, power, transpose and more."),
    ("Linear Systems", "Solve systems, Cramer's rule, interpolation."),
    ("Matrix Properties", "Type, rank, trace, dot product, transformations."),
    ("Row Reduction", "Echelon form, RREF, elementary matrices, LU."),
    ("Determinant & Inverse", "Determinants, inverses, cofactors, areas."),
]
DESCS = dict(TOOL_PAGES)

# Each tool: operation -> which inputs it needs + how to build the question.
TOOLS = {
    "Matrix Calculator": {
        "Addition (A + B)": ({"A", "B"}, lambda d: f"add {d['A']} and {d['B']}"),
        "Subtraction (A − B)": ({"A", "B"}, lambda d: f"subtract {d['A']} and {d['B']}"),
        "Multiplication (A × B)": ({"A", "B"}, lambda d: f"multiply {d['A']} and {d['B']}"),
        "Scalar multiple (k · A)": ({"A", "k"}, lambda d: f"{d['k']} * {d['A']}"),
        "Power (Aⁿ)": ({"A", "n"}, lambda d: f"{d['A']}^{d['n']}"),
        "Matrix × vector (A·x)": ({"A", "v"}, lambda d: f"multiply {d['A']} by vector {d['v']}"),
        "Transpose (Aᵀ)": ({"A"}, lambda d: f"transpose {d['A']}"),
        "Trace": ({"A"}, lambda d: f"trace {d['A']}"),
    },
    "Linear Systems": {
        "Solve equations (Gauss–Jordan)": ({"EQ"}, lambda d: "solve " + d["EQ"]),
        "Solve equations (Cramer's rule)": ({"EQ"}, lambda d: "cramer " + d["EQ"]),
        "Solve augmented matrix [A | b]": ({"A"}, lambda d: f"solve {d['A']}"),
        "Cramer's rule (augmented matrix)": ({"A"}, lambda d: f"cramer {d['A']}"),
        "Polynomial interpolation": ({"PTS"}, lambda d: "interpolate " + d["PTS"]),
    },
    "Matrix Properties": {
        "Type of matrix (symmetric, diagonal…)": ({"A"}, lambda d: f"type of {d['A']}"),
        "Rank, nullity and null space": ({"A"}, lambda d: f"rank {d['A']}"),
        "Properties of A and B": ({"A", "B"}, lambda d: f"properties of {d['A']} and {d['B']}"),
        "Matrix transformation (x → Ax)": ({"A", "v"}, lambda d: f"transform {d['A']} on vector {d['v']}"),
        "Dot product, length and angle": ({"u", "v"}, lambda d: f"dot product {d['u']} and {d['v']}"),
    },
    "Row Reduction": {
        "Row echelon form": ({"A"}, lambda d: f"row echelon form {d['A']}"),
        "Reduced row echelon form (RREF)": ({"A"}, lambda d: f"rref {d['A']}"),
        "Elementary matrices": ({"A"}, lambda d: f"elementary matrices {d['A']}"),
        "LU factorization": ({"A"}, lambda d: f"LU factorization {d['A']}"),
        "Row equivalence of A and B": ({"A", "B"}, lambda d: f"equivalent {d['A']} and {d['B']}"),
    },
    "Determinant & Inverse": {
        "Determinant": ({"A"}, lambda d: f"determinant {d['A']}"),
        "Inverse": ({"A"}, lambda d: f"inverse {d['A']}"),
        "Cofactor matrix": ({"A"}, lambda d: f"cofactor {d['A']}"),
        "Adjugate": ({"A"}, lambda d: f"adjugate {d['A']}"),
        "Area of a triangle (determinant)": ({"PTS"}, lambda d: "area of triangle " + d["PTS"]),
    },
}

# ---------------------------------------------------------------------------
# Logo and mascot (inline SVG)
# ---------------------------------------------------------------------------
MASCOT_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
<defs><linearGradient id="m" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#8b5cf6"/><stop offset="1" stop-color="#5b3df5"/></linearGradient></defs>
<line x1="50" y1="9" x2="50" y2="22" stroke="#5b3df5" stroke-width="3"/><circle cx="50" cy="8" r="5" fill="#ff7ab6"/>
<rect x="12" y="38" width="9" height="18" rx="4" fill="#3b82f6"/><rect x="79" y="38" width="9" height="18" rx="4" fill="#3b82f6"/>
<rect x="20" y="21" width="60" height="50" rx="18" fill="url(#m)"/>
<rect x="28" y="31" width="44" height="30" rx="12" fill="#1b1f4b"/>
<circle cx="40" cy="45" r="5" fill="#5eead4"/><circle cx="60" cy="45" r="5" fill="#5eead4"/>
<path d="M43 54q7 6 14 0" fill="none" stroke="#5eead4" stroke-width="2.5" stroke-linecap="round"/>
<circle cx="31" cy="55" r="3" fill="#ff7ab6" opacity=".7"/><circle cx="69" cy="55" r="3" fill="#ff7ab6" opacity=".7"/>
<rect x="33" y="73" width="34" height="19" rx="9" fill="#7c5cff"/><rect x="45" y="79" width="10" height="7" rx="3" fill="#fff" opacity=".85"/></svg>"""


def svg_img(svg, width):
    b64 = base64.b64encode(svg.encode()).decode()
    return f'<img src="data:image/svg+xml;base64,{b64}" width="{width}" style="display:block"/>'


# ---------------------------------------------------------------------------
# Theme: one font, one accent, flat surfaces, thin borders
# ---------------------------------------------------------------------------
LIGHT = """--bg:#faf8f3;--side:#f2efe6;--card:#ffffff;--ink:#1f2a44;--muted:#667089;--primary:#27408b;
--soft:#e6ecfb;--border:#dcd8ca;--inbox:#ffffff;--hover:#eef2fc;"""
DARK = """--bg:#0f1120;--side:#151830;--card:#1a1d38;--ink:#eceefb;--muted:#9ca1c8;--primary:#8b6cff;
--soft:#24285a;--border:#2b3060;--inbox:#1a1d38;--hover:#1f2345;"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root{__VARS__}
.stApp{background:var(--bg);color:var(--ink);font-family:'Inter',sans-serif;}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
.block-container{padding-top:1.4rem;max-width:880px;}
[data-testid="stSidebar"]{background:var(--side);border-right:1px solid var(--border);}
[data-testid="stSidebar"] .block-container,[data-testid="stSidebarUserContent"]{padding-top:1rem;}
.stMarkdown,.stMarkdown p,.stMarkdown li,.stMarkdown h1,.stMarkdown h2,.stMarkdown h3,.stMarkdown h4,
[data-testid="stWidgetLabel"] p,label,.stRadio p,.stToggle p{color:var(--ink)!important;font-family:'Inter',sans-serif;}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{color:var(--muted)!important;}
.stMarkdown h3,.stMarkdown h4{font-weight:600;}
pre,code{background:var(--hover)!important;color:var(--ink)!important;border-radius:8px;}
pre{border:1px solid var(--border);}

/* brand + sidebar text */
.brand{display:flex;align-items:center;gap:10px;margin-bottom:1rem;}
.brand-name{font-size:1.35rem;font-weight:700;line-height:1.1;color:var(--ink);}
.brand-sub{font-size:.75rem;color:var(--muted);}
.side-h{font-weight:600;font-size:.75rem;color:var(--muted);margin:1.2rem 0 .3rem;}
.mascot-box{display:flex;align-items:center;gap:10px;margin-top:1.2rem;padding-top:1rem;border-top:1px solid var(--border);
 color:var(--muted);font-size:.8rem;line-height:1.35;}
.page-title{font-size:1.5rem;font-weight:700;color:var(--ink);line-height:1.2;}
.page-sub{color:var(--muted);font-size:.9rem;margin-bottom:1rem;}
.panel-h{font-weight:600;font-size:1rem;color:var(--ink);margin-bottom:.3rem;}
.takeaway{background:var(--soft);border-left:3px solid var(--primary);border-radius:8px;padding:.65rem .9rem;margin:.6rem 0;color:var(--ink);}
.takeaway b{color:var(--primary);}
.note{color:var(--muted);font-size:.75rem;text-align:center;margin-top:.6rem;}

/* empty chat */
.welcome{text-align:center;margin:16vh 0 1rem;}
.welcome-title{font-size:1.6rem;font-weight:600;color:var(--ink);margin-top:.8rem;}

/* cards (tool pages only) */
[data-testid="stVerticalBlockBorderWrapper"]{background:var(--card);border:1px solid var(--border)!important;border-radius:12px;}
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"]{background:transparent;border:none!important;}

/* buttons */
.stButton>button,.stDownloadButton>button{border-radius:8px;border:1px solid var(--border);font-weight:500;font-family:'Inter',sans-serif;
 background:var(--card);color:var(--ink);transition:background .12s,border-color .12s;}
.stButton>button:hover,.stDownloadButton>button:hover{background:var(--hover);border-color:var(--primary);color:var(--primary);}
.stButton>button[kind="primary"],[data-testid="stBaseButton-primary"]{background:var(--primary)!important;color:#fff!important;border-color:var(--primary)!important;}
.stButton>button[kind="primary"] *,[data-testid="stBaseButton-primary"] *{color:#fff!important;}
.stButton>button[kind="primary"]:hover,[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.1);}
[data-testid="stSidebar"] .stButton>button{justify-content:flex-start;text-align:left;}
[data-testid="stSidebar"] .stButton>button p{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
/* sidebar navigation: flat rows, active row tinted */
[data-testid="stSidebar"] .stButton>button[kind="secondary"]{background:transparent;border-color:transparent;}
[data-testid="stSidebar"] .stButton>button[kind="secondary"]:hover{background:var(--hover);border-color:transparent;color:var(--ink);}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]{background:var(--soft)!important;border-color:transparent!important;}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] *{color:var(--primary)!important;font-weight:600;}
.st-key-new_chat [data-testid="stBaseButton-primary"]{background:var(--primary)!important;justify-content:center;}
.st-key-new_chat [data-testid="stBaseButton-primary"] *{color:#fff!important;}

/* inputs */
.stTextArea textarea,.stTextInput input,.stNumberInput input{background:var(--inbox)!important;color:var(--ink)!important;border-radius:8px!important;
 border:1px solid var(--border)!important;font-family:'Inter',sans-serif;}
.stTextArea textarea{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:1rem;}
.stTextArea textarea:focus,.stTextInput input:focus{border-color:var(--primary)!important;box-shadow:0 0 0 2px var(--soft)!important;}
[data-baseweb="select"]>div{background:var(--inbox)!important;color:var(--ink)!important;border-radius:8px!important;border:1px solid var(--border)!important;}
[data-baseweb="select"] *{color:var(--ink)!important;}
[data-testid="stExpander"]{background:var(--card);border:1px solid var(--border);border-radius:10px;}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{color:var(--ink)!important;font-weight:500;}
[data-testid="stChatInput"]{border-radius:14px;border:1px solid var(--border);background:var(--inbox);}
[data-testid="stChatInput"]:focus-within{border-color:var(--primary);}
[data-testid="stChatInput"] textarea{color:var(--ink)!important;}
[data-testid="stChatInput"] button{background:var(--primary)!important;border-radius:8px;}

/* chat messages: assistant is plain text, user is a tinted bubble on the right */
[data-testid="stChatMessage"]{background:transparent;border:none;padding:.5rem 0;margin-bottom:.3rem;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]){flex-direction:row-reverse;margin-left:20%;
 background:var(--soft);border-radius:14px;padding:.65rem .95rem;}
</style>
"""


LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><path d="M32 3 57 17.5v29L32 61 7 46.5v-29z" fill="#27408b"/><path d="M32 18 46 26v16L32 50 18 42V26zM18 26l14 8 14-8M32 34v16" fill="none" stroke="#fff" stroke-width="3.5" stroke-linejoin="round"/><circle cx="47" cy="47" r="6" fill="#f2b84b" stroke="#fff" stroke-width="2.5"/></svg>"""

# small replacement for the old emoji (key takeaway): outline light bulb
BULB_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#27408b" stroke-width="2" '
            'stroke-linecap="round" stroke-linejoin="round"><style>.g{animation:g 2.4s ease-in-out infinite}@keyframes g{50%{opacity:.35}}</style>'
            '<path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-4 10.5c.8.8 1 1.5 1 2.5h6c0-1 .2-1.7 1-2.5A6 6 0 0 0 12 3z"/>'
            '<path class="g" d="M12 7v3" stroke="#f2b84b"/></svg>')
BULB_IMG = svg_img(BULB_SVG, 17).replace("display:block", "display:inline-block;vertical-align:-3px;margin-right:6px")

# the bot's face, used as the chat avatar. It blinks always and moves its mouth while "talking".
def bot_avatar(talking=False, loop=False):
    count = "infinite" if loop else "8"
    mouth = ('<ellipse class="m" cx="12" cy="14" rx="1.9" ry=".6" fill="#1f2a44"/>' if talking else
             '<path d="M10.2 13.9h3.6" stroke="#1f2a44" stroke-width="1.1" stroke-linecap="round"/>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><style>'
           '.e{transform-box:fill-box;transform-origin:center;animation:b 4s infinite}'
           '@keyframes b{0%,92%,100%{transform:scaleY(1)}96%{transform:scaleY(.1)}}'
           f'.m{{transform-box:fill-box;transform-origin:center;animation:t .3s ease-in-out {count} alternate}}'
           '@keyframes t{from{transform:scaleY(.5)}to{transform:scaleY(2.2)}}</style>'
           '<circle cx="12" cy="12" r="12" fill="#e6ecfb"/>'
           '<path d="M12 4.8v2" stroke="#27408b" stroke-width="1.3" stroke-linecap="round"/><circle cx="12" cy="4.2" r="1.2" fill="#f2b84b"/>'
           '<rect x="6" y="6.8" width="12" height="9.8" rx="3.4" fill="#fff" stroke="#27408b" stroke-width="1.5"/>'
           '<rect x="3.9" y="9.8" width="1.4" height="3.6" rx=".7" fill="#27408b"/>'
           '<rect x="18.7" y="9.8" width="1.4" height="3.6" rx=".7" fill="#27408b"/>'
           '<circle class="e" cx="9.6" cy="11" r="1" fill="#1f2a44"/><circle class="e" cx="14.4" cy="11" r="1" fill="#1f2a44"/>'
           + mouth + '</svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


# animated Qubix logo for the welcome screen: the hexagon floats, the cube inside draws itself, the dot pulses
def logo_anim(size=76, center=True):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><style>'
           '.f{transform-box:fill-box;transform-origin:center;animation:fl 3.6s ease-in-out infinite}'
           '@keyframes fl{0%,100%{transform:translateY(0)}50%{transform:translateY(-2.5px)}}'
           '.d{fill:none;stroke:#fff;stroke-width:3.5;stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:1;'
           'animation:dr 4.5s ease-in-out infinite}'
           '@keyframes dr{0%{stroke-dashoffset:1}45%,80%{stroke-dashoffset:0}100%{stroke-dashoffset:-1}}'
           '.p{transform-box:fill-box;transform-origin:center;animation:pu 1.8s ease-in-out infinite}'
           '@keyframes pu{0%,100%{transform:scale(1)}50%{transform:scale(1.25)}}</style>'
           '<g class="f"><path d="M32 3 57 17.5v29L32 61 7 46.5v-29z" fill="#27408b"/>'
           '<path class="d" pathLength="1" d="M32 18 46 26v16L32 50 18 42V26z"/>'
           '<path class="d" pathLength="1" d="M18 26l14 8 14-8M32 34v16"/>'
           '<circle class="p" cx="47" cy="47" r="6" fill="#f2b84b" stroke="#fff" stroke-width="2.5"/></g></svg>')
    html = svg_img(svg, size)
    return html.replace("display:block", "display:block;margin:0 auto") if center else html


# self-drawing cube on the welcome screen
def doodle_cube(size=84):
    paths = "".join(f'<path d="{d}" pathLength="1"/>' for d in
                    ("M24 5 41 14 24 23 7 14Z", "M7 14 24 23V43L7 34Z", "M41 14 24 23V43L41 34Z"))
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><style>path{fill:none;stroke:#27408b;stroke-width:2;'
           'stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:1;animation:d 4s ease-in-out infinite}'
           '@keyframes d{0%{stroke-dashoffset:1}45%,80%{stroke-dashoffset:0}100%{stroke-dashoffset:-1}}</style>' + paths + '</svg>')
    return svg_img(svg, size).replace("display:block", "display:block;margin:0 auto")


LINES = "background-image:linear-gradient(#dfe6f3 1px,transparent 1px);background-size:100% 30px;"
NOTEBOOK_CSS = """
<style>
.stApp{__LINES__font-size:15px;}
.block-container{padding-top:1.4rem;padding-bottom:6.5rem;max-width:860px;animation:pagein .45s ease both;}
@keyframes pagein{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
[data-testid="stBottom"]>div,[data-testid="stBottomBlockContainer"]{background:transparent!important;}
[data-testid="stSidebar"]{background:var(--side);border-right:1px solid var(--border);}
.brand-name{font-size:1.3rem;font-weight:600;}
.welcome{margin:9vh 0 1.2rem;}
.welcome-title{font-size:1.6rem;font-weight:600;margin-top:.9rem;}
.welcome-sub{color:var(--muted);font-size:.95rem;margin-top:.4rem;}
.examples{margin:1.4rem auto 0;max-width:430px;text-align:left;color:var(--muted);font-size:.88rem;line-height:1.9;}
.examples code{font-size:.85rem;}
.page-title{font-size:1.25rem;font-weight:600;}
.stButton>button,.stDownloadButton>button{border:1px solid var(--border);border-radius:8px;background:var(--card);color:var(--ink);
 transition:transform .15s,box-shadow .15s,border-color .15s;}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-1px);box-shadow:0 3px 10px #1f2a4418;border-color:var(--primary);color:var(--primary);background:var(--card);}
[data-testid="stChatInput"]{border:1px solid var(--border);border-radius:12px;background:var(--card);transition:box-shadow .2s,border-color .2s;}
[data-testid="stChatInput"]:focus-within{border-color:var(--primary);box-shadow:0 0 0 3px #27408b1f;}
[data-testid="stChatMessage"]{animation:slidein .35s ease both;gap:.8rem;}
@keyframes slidein{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
[data-testid="stChatMessage"] img{border-radius:50%;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]){background:var(--soft);border-radius:14px;}
.typing{display:flex;gap:5px;padding:.55rem 0;}
.typing i{width:7px;height:7px;border-radius:50%;background:var(--primary);animation:dot 1s infinite ease-in-out;}
.typing i:nth-child(2){animation-delay:.15s}.typing i:nth-child(3){animation-delay:.3s}
@keyframes dot{0%,80%,100%{transform:translateY(0);opacity:.35}40%{transform:translateY(-5px);opacity:1}}
.vizq{color:var(--muted);font-size:.9rem;margin:.7rem 0 .35rem;}
[data-testid="stPlotlyChart"]{margin-top:.6rem;border:1px solid var(--border);border-radius:12px;background:#fff;padding:4px;animation:zoomin .45s ease both;}
@keyframes zoomin{from{opacity:0;transform:scale(.97)}to{opacity:1;transform:none}}
.takeaway{background:var(--soft);border-left:3px solid var(--primary);line-height:1.5;}
.side-note{color:var(--muted);font-size:.78rem;line-height:1.4;margin-top:1.2rem;padding-top:.8rem;border-top:1px solid var(--border);}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
"""


POLISH_CSS = """
<style>
.block-container{padding-top:1rem;padding-bottom:6.5rem;max-width:820px;}
.stMarkdown p,.stMarkdown li{font-size:.88rem;line-height:1.5;}
.stMarkdown h1{font-size:1.2rem;}.stMarkdown h2{font-size:1.05rem;}
.stMarkdown h3{font-size:.96rem;margin:.6rem 0 .25rem;}.stMarkdown h4{font-size:.9rem;}
pre,code{font-size:.78rem!important;}
[data-testid="stCaptionContainer"] *{font-size:.74rem!important;}
.brand-name{font-size:1.1rem;}.brand-sub{font-size:.7rem;}
.page-title{font-size:1.05rem;}
.welcome{margin:14vh 0 1rem;}
.welcome-title{font-size:1.25rem;}
.welcome-sub{font-size:.85rem;}
.examples{font-size:.8rem;line-height:1.8;}
.takeaway{font-size:.85rem;padding:.5rem .75rem;}
.vizq{font-size:.82rem;}
.side-h{font-size:.7rem;}
.side-note{font-size:.72rem;}
.stButton>button,.stDownloadButton>button{font-size:.82rem;min-height:2rem;padding:.2rem .7rem;}
.stButton>button p,.stDownloadButton>button p{font-size:.82rem;}
[data-testid="stSidebar"] input{font-size:.82rem;}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{font-size:.85rem;}

/* AI on/off button: blue when on, neutral when off (never red) */
[data-testid="stSidebar"] .st-key-ai_btn button,[data-testid="stSidebar"] .st-key-clear_hist button{min-height:1.6rem!important;height:1.6rem;padding:0 .55rem!important;border-radius:6px;width:auto;gap:.3rem;}
[data-testid="stSidebar"] .st-key-ai_btn button *,[data-testid="stSidebar"] .st-key-clear_hist button *{font-size:.74rem!important;font-weight:500!important;line-height:1;}
[data-testid="stSidebar"] .st-key-ai_btn [data-testid="stIconMaterial"]{font-size:1.05rem!important;}
[data-testid="stSidebar"] .st-key-ai_btn [data-testid="stBaseButton-primary"]{background:var(--soft)!important;border:1px solid #c9d5f3!important;}
[data-testid="stSidebar"] .st-key-ai_btn [data-testid="stBaseButton-secondary"]{background:transparent!important;border:1px solid var(--border)!important;}
[data-testid="stSidebar"] .st-key-ai_btn [data-testid="stBaseButton-secondary"] *{color:var(--muted)!important;}
[data-testid="stSidebar"] .st-key-clear_hist button{background:transparent;border-color:transparent;margin-top:.4rem;}
[data-testid="stSidebar"] .st-key-clear_hist button *{color:var(--muted)!important;}

/* welcome like the reference */
.welcome{margin:12vh 0 1rem;}
.welcome-title{margin-top:1.1rem;}
.welcome-sub{margin-top:1.5rem;}

/* thinking indicator */
.thinking{display:flex;align-items:center;gap:.3rem;color:var(--muted);font-size:.85rem;padding:.35rem 0;}
.thinking .dots{display:inline-flex;gap:3px;margin-left:2px;}
.thinking .dots i{width:4px;height:4px;border-radius:50%;background:var(--primary);animation:dot 1s infinite ease-in-out;}
.thinking .dots i:nth-child(2){animation-delay:.15s}.thinking .dots i:nth-child(3){animation-delay:.3s}

/* the bottom bar is solid, so text never shows through behind the input */
[data-testid="stBottom"],[data-testid="stBottom"]>div,[data-testid="stBottomBlockContainer"]{background:#fff!important;}
[data-testid="stBottomBlockContainer"]{padding-top:.55rem;padding-bottom:.85rem;max-width:820px;}

/* chat input: blue accent only */
[data-testid="stChatInput"]{border-radius:16px;min-height:2.9rem;background:#f1f2f6!important;}
[data-testid="stChatInput"] textarea,[data-testid="stChatInput"]>div{background:transparent!important;}
[data-testid="stChatInput"] textarea{font-size:.88rem!important;}
[data-testid="stChatInput"] *{outline:none!important;}
[data-testid="stChatInput"],[data-testid="stChatInput"]>div,[data-testid="stChatInput"] [data-baseweb]{border-color:var(--border)!important;box-shadow:none!important;}
[data-testid="stChatInput"]:focus-within,[data-testid="stChatInput"]:focus-within>div{border-color:var(--primary)!important;}
[data-testid="stChatInput"]:focus-within{box-shadow:0 0 0 3px #27408b1f!important;}

/* smaller chat rows and avatars */
[data-testid="stChatMessage"]{padding:.4rem .2rem;margin-bottom:.15rem;gap:.6rem;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]){padding:.45rem .75rem;}
[data-testid^="stChatMessageAvatar"],[data-testid^="chatAvatarIcon"]{width:1.6rem!important;height:1.6rem!important;min-width:1.6rem!important;}
[data-testid^="stChatMessageAvatar"] img{width:1.6rem;height:1.6rem;}
[data-testid="stChatMessageAvatarUser"],[data-testid="chatAvatarIcon-user"]{background:var(--primary)!important;color:#fff!important;}
[data-testid="stChatMessageAvatarUser"] svg,[data-testid="chatAvatarIcon-user"] svg{width:.95rem;height:.95rem;fill:#fff!important;color:#fff!important;}
</style>
"""


BUBBLE_CSS = """
<style>
/* your message bubble: only as wide as the text (not the full row) */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]):not(:has(textarea)),
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]):not(:has(textarea)){
 width:fit-content!important;max-width:80%!important;margin-left:auto!important;}
@media (max-width:640px){
 [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]):not(:has(textarea)),
 [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]):not(:has(textarea)){max-width:92%!important;}
}
</style>
"""

FIX_CSS = """
<style>
/* ---- sidebar: brand sits at the very top, collapse arrow floats at the corner ---- */
[data-testid="stSidebarHeader"]{position:absolute;top:.5rem;right:.5rem;left:auto;width:auto;height:auto;min-height:0;
 padding:0;margin:0;z-index:10;background:transparent;}
[data-testid="stSidebarUserContent"],[data-testid="stSidebar"] .block-container{padding-top:.9rem!important;}
[data-testid="stSidebarContent"]{padding-top:0!important;}
.brand{margin-bottom:.8rem;padding-right:2rem;}

/* ---- chat box: ONE clean white box, no double border, no beige strip ---- */
[data-testid="stChatInput"]{background:#ffffff!important;border:1px solid #cfd5e3!important;border-radius:14px!important;
 box-shadow:0 1px 3px rgba(31,42,68,.08)!important;overflow:hidden;}
[data-testid="stChatInput"] div,[data-testid="stChatInput"] [data-baseweb]{background:transparent!important;border:none!important;
 box-shadow:none!important;outline:none!important;}
[data-testid="stChatInput"] textarea{background:transparent!important;border:none!important;box-shadow:none!important;
 outline:none!important;color:var(--ink)!important;}
[data-testid="stChatInput"] textarea::placeholder{color:#8a93a8!important;}
[data-testid="stChatInput"]:focus-within{border-color:var(--primary)!important;box-shadow:0 0 0 3px #27408b1f!important;}
[data-testid="stChatInput"] button{background:var(--primary)!important;border-radius:8px!important;}
[data-testid="stChatInput"] button svg{color:#fff!important;fill:#fff!important;}

/* ---- AI explanation: animated star floating beside the chat box ---- */
.block-container{padding-left:1rem!important;padding-right:1rem!important;}
[data-testid="stBottomBlockContainer"]{padding-left:3.4rem!important;padding-right:1rem!important;}
.st-key-ai_star{position:fixed!important;bottom:1rem;top:auto;width:auto!important;z-index:1000;}
.st-key-ai_star button{position:relative;width:2.5rem!important;height:2.5rem!important;min-height:2.5rem!important;padding:0!important;
 border-radius:50%!important;display:flex;align-items:center;justify-content:center;transition:background .2s,border-color .2s;}
.st-key-ai_star button p{display:none;}
.st-key-ai_star [data-testid="stIconMaterial"]{font-size:1.25rem!important;margin:0!important;}
/* ON: blue disc, gold twinkling star, soft pulsing glow */
.st-key-ai_star [data-testid="stBaseButton-primary"]{background:var(--primary)!important;border:1px solid var(--primary)!important;
 animation:aiglow 2.4s ease-out infinite;}
.st-key-ai_star [data-testid="stBaseButton-primary"] [data-testid="stIconMaterial"]{color:#f2b84b!important;
 animation:aitwinkle 1.8s ease-in-out infinite;}
/* OFF: white disc, grey star with a slash */
.st-key-ai_star [data-testid="stBaseButton-secondary"]{background:#fff!important;border:1px solid #cfd5e3!important;}
.st-key-ai_star [data-testid="stBaseButton-secondary"] [data-testid="stIconMaterial"]{color:#8a93a8!important;}
.st-key-ai_star [data-testid="stBaseButton-secondary"]::after{content:"";position:absolute;width:44%;height:2px;border-radius:2px;
 background:#8a93a8;transform:rotate(-45deg);}
.st-key-ai_star [data-testid="stBaseButton-secondary"]:hover{border-color:var(--primary)!important;}
@keyframes aitwinkle{0%,100%{transform:scale(1) rotate(0)}50%{transform:scale(1.22) rotate(14deg)}}
@keyframes aiglow{0%{box-shadow:0 0 0 0 rgba(242,184,75,.5)}70%,100%{box-shadow:0 0 0 10px rgba(242,184,75,0)}}
/* ---- text boxes: ONE border only (the outer wrapper), inner field is borderless ---- */
.stTextInput [data-baseweb="input"],.stNumberInput [data-baseweb="input"],.stTextArea [data-baseweb="textarea"]{
 background:var(--inbox)!important;border:1px solid var(--border)!important;border-radius:8px!important;box-shadow:none!important;}
.stTextInput [data-baseweb="base-input"],.stNumberInput [data-baseweb="base-input"],.stTextArea [data-baseweb="base-input"]{
 background:transparent!important;border:none!important;box-shadow:none!important;}
.stTextInput input,.stNumberInput input,.stTextArea textarea{background:transparent!important;border:none!important;
 box-shadow:none!important;outline:none!important;}
.stTextInput [data-baseweb="input"]:focus-within,.stNumberInput [data-baseweb="input"]:focus-within,
.stTextArea [data-baseweb="textarea"]:focus-within{border-color:var(--primary)!important;box-shadow:0 0 0 2px var(--soft)!important;}
[data-testid="InputInstructions"]{display:none!important;}
.empty-chats{text-align:center;color:var(--muted);font-size:.8rem;line-height:1.6;padding:1.2rem 0;}
.welcome-bot{animation:botfloat 3.6s ease-in-out infinite;}
@keyframes botfloat{0%,100%{transform:translateY(0)}50%{transform:translateY(-4px)}}
/* ---- edit message: small circle centered vertically on the left outside the bubble ---- */
[data-testid="stChatMessage"]{position:relative;overflow:visible!important;}
[class*="st-key-ebtn_"]{position:absolute!important;left:-2.6rem;top:50%!important;transform:translateY(-50%)!important;width:auto!important;z-index:5;}
[class*="st-key-ebtn_"] button{
 width:2rem!important;height:2rem!important;min-height:2rem!important;padding:0!important;border-radius:50%!important;
 display:flex;align-items:center;justify-content:center;}
[class*="st-key-ebtn_"] button{background:#fff!important;border:1px solid #cfd5e3!important;box-shadow:0 1px 2px rgba(31,42,68,.08)!important;
 opacity:.75;transition:opacity .15s,border-color .15s;}
[class*="st-key-ebtn_"] button *{color:var(--muted)!important;font-size:1rem!important;margin:0!important;}
[class*="st-key-ebtn_"] button p{display:none;}
[data-testid="stChatMessage"]:hover [class*="st-key-ebtn_"] button,[class*="st-key-ebtn_"] button:hover{opacity:1;border-color:var(--primary)!important;}
[class*="st-key-ebtn_"] button:hover *{color:var(--primary)!important;}
.st-key-edit_cancel{position:fixed!important;bottom:5.2rem;top:auto;width:auto!important;z-index:1000;}
.st-key-edit_cancel button{min-height:1.9rem!important;height:1.9rem;padding:0 .8rem 0 .55rem!important;border-radius:999px!important;
 background:var(--soft)!important;border:1px solid #c9d5f3!important;box-shadow:0 1px 3px rgba(31,42,68,.1);}
.st-key-edit_cancel button *{color:var(--primary)!important;font-size:.78rem!important;font-weight:600!important;}
[data-testid="stElementContainer"]:has(iframe[height="0"]){position:absolute;height:0;overflow:hidden;margin:0;}
/* version switcher  < 1/2 > */
[class*="st-key-vprev_"] button,[class*="st-key-vnext_"] button{width:1.6rem!important;height:1.6rem!important;min-height:1.6rem!important;
 padding:0!important;background:transparent!important;border:none!important;box-shadow:none!important;}
[class*="st-key-vprev_"] button *,[class*="st-key-vnext_"] button *{color:var(--muted)!important;font-size:1.15rem!important;margin:0!important;}
[class*="st-key-vprev_"] button:hover *,[class*="st-key-vnext_"] button:hover *{color:var(--primary)!important;}
[class*="st-key-vprev_"] button:disabled,[class*="st-key-vnext_"] button:disabled{opacity:.3;}
[class*="st-key-vprev_"] button p,[class*="st-key-vnext_"] button p{display:none;}
.vcount{text-align:center;font-size:.75rem;color:var(--muted);line-height:1.6rem;white-space:nowrap;}
/* =====================  KEEP THE STAR ABOVE THE WHITE BOTTOM BAR  ===================== */
/* the page fade-in made the whole page one "layer", so the star (inside it) was painted UNDER the bottom bar */
.block-container{animation:none!important;}
[data-testid="stBottom"]{z-index:50!important;}
.st-key-ai_star,.st-key-edit_cancel{z-index:99999!important;}

/* =====================  SMOOTH SIDEBAR SLIDE  ===================== */
[data-testid="stSidebar"]{transition:transform .4s cubic-bezier(.4,0,.2,1),margin-left .4s cubic-bezier(.4,0,.2,1),
 width .4s cubic-bezier(.4,0,.2,1),min-width .4s cubic-bezier(.4,0,.2,1),max-width .4s cubic-bezier(.4,0,.2,1),
 box-shadow .4s ease!important;}
[data-testid="stSidebar"][aria-expanded="true"]{box-shadow:6px 0 24px rgba(31,42,68,.07);}
/* the sidebar content glides and fades with it (transitions only run when it opens/closes, never on normal reruns) */
[data-testid="stSidebarContent"]{transition:opacity .3s ease,transform .4s cubic-bezier(.4,0,.2,1);}
[data-testid="stSidebar"][aria-expanded="false"] [data-testid="stSidebarContent"]{opacity:0;transform:translateX(-30px);}
[data-testid="stSidebar"][aria-expanded="true"] [data-testid="stSidebarContent"]{opacity:1;transform:none;transition-delay:.08s;}
/* the page re-centres smoothly instead of jumping */
[data-testid="stMain"],[data-testid="stMainBlockContainer"]{transition:margin-left .4s cubic-bezier(.4,0,.2,1),padding .4s cubic-bezier(.4,0,.2,1);}
/* the little  <<  and  >>  arrows react when you touch them */
[data-testid="stSidebarCollapseButton"] button,[data-testid="stExpandSidebarButton"],[data-testid="stSidebarCollapsedControl"] button{
 transition:transform .25s ease,background .2s ease;border-radius:8px;}
[data-testid="stSidebarCollapseButton"] button:hover,[data-testid="stExpandSidebarButton"]:hover,[data-testid="stSidebarCollapsedControl"] button:hover{
 transform:scale(1.15);background:var(--soft);}

/* =====================  LAPTOP / DESKTOP  (min-width 641px)  ===================== */
/* page fade-in without a transform: a transform made the page the "container" of fixed buttons (star landed mid-page) */
@keyframes pagein{from{opacity:0}to{opacity:1}}
@media (min-width:641px){
 html{font-size:115%!important;}                       /* everything is sized in rem, so this scales text, buttons, icons together */
 .stApp{font-size:.9rem!important;}
 .block-container{max-width:960px!important;}
 [data-testid="stBottomBlockContainer"]{max-width:960px!important;padding-left:4.5rem!important;}
 [data-testid="stChatInput"]{min-height:3.4rem;display:flex;align-items:center;}
 [data-testid="stChatInput"] > div{width:100%;}
 .st-key-ai_star{bottom:1.1rem;}
 .st-key-ai_star button{width:2.9rem!important;height:2.9rem!important;min-height:2.9rem!important;}
}

/* =====================  PHONES / SMALL SCREENS  (max-width 640px)  ===================== */
@media (max-width:640px){
 .block-container{padding:3.2rem .8rem 6.5rem!important;}
 .welcome{margin:3vh 0 1rem;}
 .welcome-title{font-size:1.35rem;}
 .examples{max-width:100%;font-size:.82rem;}

 /* Streamlit stacks columns on phones; keep these small rows on ONE line */
 [data-testid="stSidebar"] [data-testid="stHorizontalBlock"],
[data-testid="stHorizontalBlock"]:has(.page-title){flex-wrap:nowrap!important;gap:.4rem!important;align-items:center;}
 [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
 [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > [data-testid="column"],
 [data-testid="stHorizontalBlock"]:has(.page-title) > [data-testid="stColumn"],
 [data-testid="stHorizontalBlock"]:has(.page-title) > [data-testid="column"]{min-width:0!important;width:auto!important;flex:1 1 0!important;}
 [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child,
 [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > [data-testid="column"]:last-child,
 [data-testid="stHorizontalBlock"]:has(.page-title) > [data-testid="stColumn"]:last-child,
 [data-testid="stHorizontalBlock"]:has(.page-title) > [data-testid="column"]:last-child{flex:0 0 2.6rem!important;width:2.6rem!important;}
 [data-testid="stHorizontalBlock"]:has([class*="st-key-vprev_"]){flex-wrap:nowrap!important;justify-content:flex-end;gap:.1rem!important;}
 [data-testid="stHorizontalBlock"]:has([class*="st-key-vprev_"]) > [data-testid="stColumn"],
 [data-testid="stHorizontalBlock"]:has([class*="st-key-vprev_"]) > [data-testid="column"]{min-width:0!important;width:auto!important;flex:0 0 auto!important;}
 [data-testid="stHorizontalBlock"]:has([class*="st-key-vprev_"]) > [data-testid="stColumn"]:first-child,
 [data-testid="stHorizontalBlock"]:has([class*="st-key-vprev_"]) > [data-testid="column"]:first-child{display:none!important;}

 /* your messages: wider bubble, no side avatar, pencil moves under the bubble (no room at the side) */
 [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
 [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]){margin-left:8%!important;margin-bottom:2rem!important;padding:.6rem .8rem!important;}
 [data-testid="stChatMessageAvatarUser"],[data-testid="chatAvatarIcon-user"]{display:none!important;}
 [class*="st-key-ebtn_"]{left:auto!important;right:.2rem;top:100%!important;transform:translateY(.15rem)!important;}
 [class*="st-key-ebtn_"] button{opacity:.9!important;width:2.1rem!important;height:2.1rem!important;min-height:2.1rem!important;}
 [class*="st-key-vprev_"] button,[class*="st-key-vnext_"] button{width:2rem!important;height:2rem!important;min-height:2rem!important;}

 /* bottom bar: star + message box, kept clear of the phone's home bar */
 [data-testid="stBottomBlockContainer"]{padding-left:3.3rem!important;padding-right:.8rem!important;
  padding-bottom:calc(.8rem + env(safe-area-inset-bottom,0px))!important;}
 .st-key-ai_star{bottom:calc(1rem + env(safe-area-inset-bottom,0px));}
 .st-key-ai_star button{width:2.2rem!important;height:2.2rem!important;min-height:2.2rem!important;}
 .st-key-edit_cancel{bottom:calc(4.6rem + env(safe-area-inset-bottom,0px));}

 /* 16px text in inputs stops iPhones from zooming the page when you tap a box */
 [data-testid="stChatInput"] textarea,.stTextInput input,.stNumberInput input,.stTextArea textarea{font-size:16px!important;}
 .stButton>button,.stDownloadButton>button{min-height:2.6rem;}

 /* wide content (matrices, tables, formulas, charts) scrolls sideways instead of breaking the page */
 [data-testid="stMarkdownContainer"]{overflow-wrap:anywhere;}
 [data-testid="stMarkdownContainer"] pre,[data-testid="stCode"],[data-testid="stCodeBlock"]{max-width:100%;overflow-x:auto;}
 [data-testid="stMarkdownContainer"] table{display:block;max-width:100%;overflow-x:auto;}
 .katex-display{overflow-x:auto;overflow-y:hidden;}
 [data-testid="stPlotlyChart"]{overflow-x:auto;}
}
</style>
"""

# "Topics" pill: floats just above the chat box, on the right
TOPICS_CSS = """
<style>
.st-key-topics_box{position:fixed!important;bottom:5.3rem;top:auto;right:4.2rem;width:auto!important;z-index:99999!important;}
.st-key-topics_box button{border-radius:999px!important;background:var(--soft)!important;border:1px solid #c9d5f3!important;
 box-shadow:0 1px 3px rgba(31,42,68,.1);min-height:2rem;padding:0 .8rem!important;}
.st-key-topics_box button *{color:var(--primary)!important;font-weight:600!important;font-size:.8rem!important;}
@media (max-width:640px){.st-key-topics_box{right:3.6rem;bottom:calc(4.6rem + env(safe-area-inset-bottom,0px));}}
</style>
"""

def inject_css(lined=False):
    css = (CSS.replace("__VARS__", LIGHT) + NOTEBOOK_CSS.replace("__LINES__", LINES if lined else "")
           + POLISH_CSS + FIX_CSS + BUBBLE_CSS + TOPICS_CSS)
    st.markdown(css, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# History (saved to qubix_history.json so it survives restarts)
# ---------------------------------------------------------------------------
def load_history():
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_history():
    try:
        HISTORY_FILE.write_text(json.dumps(ss.chats, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass


def get_chat():
    for c in ss.chats:
        if c["id"] == ss.current:
            return c
    return None


def ensure_chat(first_prompt):
    chat = get_chat()
    if chat is None:
        title = first_prompt.strip().replace("\n", " ")
        chat = {"id": uuid.uuid4().hex[:8], "title": (title[:38] + "…") if len(title) > 38 else title,
                "created": datetime.now().strftime("%Y-%m-%d %H:%M"), "messages": []}
        ss.chats.insert(0, chat)
        ss.current = chat["id"]
    return chat


def chat_to_markdown(chat):
    lines = [f"# {chat['title']}", f"_Qubix chat · {chat['created']}_", ""]
    for m in chat["messages"]:
        who = "**You**" if m["role"] == "user" else "**Qubix**"
        lines += [f"{who}:", "", m["content"], ""]
        if m.get("takeaway"):
            lines += [f"> Key takeaway: {m['takeaway']}", ""]
    return "\n".join(lines)


def build_chat_context(chat, current_prompt, limit=6):
    """Build recent conversation context so follow-up questions remember earlier messages in the same chat."""
    if not chat or not chat.get("messages"):
        return current_prompt
    recent = chat["messages"][-limit:]
    parts = []
    for m in recent:
        who = "User" if m["role"] == "user" else "Assistant"
        content = (m.get("content") or "").strip()
        if len(content) > 600:
            content = content[:600] + "…"
        if content:
            parts.append(f"{who}: {content}")
    if not parts:
        return current_prompt
    history_block = "\n".join(parts)
    return (
        f"Conversation so far in this chat:\n{history_block}\n\n"
        f"Current follow-up message: {current_prompt}"
    )


def _call_with_context(fn, prompt, *extra_args):
    """Call a solver streaming/helper function passing chat context if supported."""
    clean_prompt = prompt.split("Current follow-up message: ", 1)[-1] if "Current follow-up message: " in prompt else prompt
    try:
        return fn(clean_prompt, *extra_args)
    except TypeError:
        return fn(prompt, *extra_args)


# ---------------------------------------------------------------------------
# Solving
# ---------------------------------------------------------------------------
def run_solver(question, defer_ai=False, context_question=None):
    """defer_ai=True (chat page): the AI parts are NOT run here, they are streamed live by the caller."""
    solver.DEFER_AI = defer_ai
    ai_q = context_question or question
    try:
        # PASS 1: instant local answer (exact SymPy, theory cards, greeting, help). NO AI call.
        solver.ROUTER_ENABLED = False
        answer, solved = solver.solve_question(question)
        solver.ROUTER_ENABLED = True
        if not solved:
            is_direct_card_or_info = (
                bool(answer)
                and answer != solver.SUPPORTED_REMINDER
                and answer != solver.OUT_OF_TOPIC_TEXT
                and answer != solver.GREETING_TEXT
                and answer != solver.HELP_TEXT
                and not answer.startswith("**Problem with your matrix:**")
                and not answer.startswith("I could not read the numbers")
                and not answer.startswith("You wrote **")
                and not answer.startswith("A transformation ")
            )
            if not is_direct_card_or_info:
                # PASS 2: Groq reads the chat context, says in-topic / out-of-topic and gives keywords.
                answer, solved = solver.solve_question(context_question or question)
        op = solver.LAST.get("op")
    except ValueError as err:
        answer, solved, op = f"**Note:** {err}", False, None
    except Exception:
        answer, solved, op = ("I couldn't understand that input. Check your brackets, numbers and "
                              "equation format, then try again (type `help` for the full list)."), False, None
    finally:
        solver.DEFER_AI = False
        solver.ROUTER_ENABLED = True
    takeaway = solver.TAKEAWAYS.get(op) if solved else None
    stream_q = solver.LAST.get("defer_q") if (defer_ai and not solved) else None
    ai = solver.explain_with_ai(ai_q, answer) if (solved and ss.use_ai and not defer_ai) else None
    return {"answer": answer, "takeaway": takeaway, "ai": ai, "solved": solved, "stream_q": stream_q}


@st.cache_resource
def warm_up_model():
    """Loads the AI model in the background once, so the first reply is not slow."""
    threading.Thread(target=solver.warm_up, daemon=True).start()
    return True


def stream_text(chunks, box):
    """Show a reply word by word inside `box` and return the full text."""
    text = ""
    for piece in chunks:
        text += piece
        box.markdown(text + " \u258c")
    if text:
        box.markdown(text)
    else:
        box.empty()
    return text


def takeaway_html(text):
    return f'<div class="takeaway">{BULB_IMG}<b>Key takeaway</b><br>{text}</div>'


def final_section(answer):
    i = answer.find("### Final answer")
    if i < 0:
        return None
    rest = answer[i:]
    rest = rest.split("\n", 1)[1] if "\n" in rest else ""
    j = rest.find("\n### ")
    return (rest if j < 0 else rest[:j]).strip()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def new_chat():
    ss.current = None
    ss.page = CHAT


def delete_chat(chat_id):
    ss.chats = [c for c in ss.chats if c["id"] != chat_id]
    if ss.current == chat_id:
        ss.current = None
    save_history()


def clear_history():
    ss.chats = []
    ss.current = None
    save_history()


def toggle_ai():
    ss.use_ai = not ss.use_ai


def sidebar():
    with st.sidebar:
        st.markdown(
            f'<div class="brand">{logo_anim(52, center=False)}<div><div class="brand-name">{APP_NAME}</div>'
            f'<div class="brand-sub">Linear Algebra Solver</div></div></div>', unsafe_allow_html=True)
        if st.button("New chat", key="new_chat", type="primary", icon=":material/add:", use_container_width=True):
            new_chat()
            st.rerun()

        st.markdown('<div class="side-h">Recent chats</div>', unsafe_allow_html=True)
        if st_keyup:
            term = st_keyup("Search chats", key="hist_search", placeholder="🔍 Search chats...",
                            label_visibility="collapsed", debounce=300) or ""
        else:
            term = st.text_input("Search chats", key="hist_search", placeholder="🔍 Search chats...",
                                 label_visibility="collapsed")
        shown = [c for c in ss.chats if term.lower() in c["title"].lower()][:15]
        for c in shown:
            c1, c2 = st.columns([5, 1])
            if c1.button(c["title"], key=f"h_{c['id']}", use_container_width=True,
                         type="primary" if (c["id"] == ss.current and ss.page == CHAT) else "secondary"):
                ss.current = c["id"]
                ss.page = CHAT
                st.rerun()
            if c2.button("", icon=":material/delete:", key=f"d_{c['id']}", help="Delete this chat"):
                delete_chat(c["id"])
                st.rerun()
        if not shown:
            if term:
                st.caption("🔎 No chats match your search.")
            else:
                st.markdown('<div class="empty-chats">💬<br><b>No chats yet</b><br>Start a new chat to see it here.</div>',
                            unsafe_allow_html=True)

        if ss.chats:
            st.markdown('<div class="side-h">Settings</div>', unsafe_allow_html=True)
            if st.button("Clear all history", key="clear_hist", use_container_width=False):
                clear_history()
                st.rerun()
        if not is_home():
            st.markdown('<div class="side-note">Calculations use exact symbolic math. AI explanations can occasionally be imperfect.</div>',
                        unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------
def is_home():
    if ss.page != CHAT:
        return False
    chat = get_chat()
    return not (chat and chat["messages"])


def render_home():
    st.markdown(f'<div class="welcome"><img class="welcome-bot" src="{bot_avatar()}" width="84" height="84" style="display:block;margin:0 auto;border-radius:50%"/>'
                '<div class="welcome-title">How can I help with linear algebra?</div>'
                '<div class="welcome-sub">Calculations use exact symbolic math. AI explanations can occasionally be imperfect.</div></div>',
                unsafe_allow_html=True)


def visual_bar(chat, i):
    """After an answer, the bot offers a 2D / 3D drawing when one exists for that question."""
    q = chat["messages"][i - 1]["content"] if i else ""
    opts = visuals.options(q)
    if not opts:
        return
    mid = f"{chat['id']}_{i}"
    cur = ss.get("viz")
    is_open = bool(cur and cur[0] == mid)
    if not is_open:
        three = any(o["dim"] == 3 for o in opts)
        st.markdown(f'<div class="vizq">{"Want to see this in 3D?" if three else "Want to see this as a graph?"}</div>',
                    unsafe_allow_html=True)
    cols = st.columns([1] * len(opts) + [3])
    for col, o in zip(cols, opts):
        tag = f"{o['kind']}{o['dim']}"
        active = cur == (mid, tag)
        if col.button(("Hide " if active else "") + o["label"], key=f"viz_{mid}_{tag}", use_container_width=True,
                      type="primary" if active else "secondary"):
            ss.viz = None if active else (mid, tag)
            st.rerun()
    if is_open:
        o = next((o for o in opts if f"{o['kind']}{o['dim']}" == cur[1]), None)
        if o:
            try:
                res = visuals.figure(q, o["kind"], o["dim"])
                figs = list(res) if isinstance(res, (tuple, list)) else [res]
                if len(figs) == 1:
                    st.plotly_chart(figs[0], use_container_width=True, key=f"plot_{mid}")
                else:
                    pcols = st.columns(len(figs))
                    for idx, (pcol, fig) in enumerate(zip(pcols, figs)):
                        with pcol:
                            st.plotly_chart(fig, use_container_width=True, key=f"plot_{mid}_{idx}")
                st.caption("Drag to rotate, scroll to zoom." if o["dim"] == 3 else "Hover over the lines to read values.")
            except Exception:
                st.info("I couldn't draw this one. Try a 2\u00d72 or 3\u00d73 matrix, or a system with 2 or 3 unknowns.")


def start_edit(chat_id, i):
    """Pencil clicked: put that message back into the bottom message box."""
    chat = next((c for c in ss.chats if c["id"] == chat_id), None)
    if chat and 0 <= i < len(chat["messages"]):
        ss.editing = (chat_id, i)
        ss.edit_js = ("fill", chat["messages"][i]["content"])


def cancel_edit():
    ss.editing = None
    ss.edit_js = ("clear", "")


def message_box_js(mode, text):
    """Tiny script that fills (or clears) the real message box at the bottom of the page."""
    payload = json.dumps(text).replace("</", "<\\/")
    return ("<script>/*" + uuid.uuid4().hex + "*/(function(){var text=" + payload + ",mode=" + json.dumps(mode) + ",tries=0;"
            "function go(){var ta=window.parent.document.querySelector('[data-testid=\"stChatInput\"] textarea');"
            "if(!ta){if(tries++<40)setTimeout(go,100);return;}"
            "var set=Object.getOwnPropertyDescriptor(window.parent.HTMLTextAreaElement.prototype,'value').set;"
            "set.call(ta,mode==='fill'?text:'');ta.dispatchEvent(new Event('input',{bubbles:true}));"
            "if(mode==='fill'){ta.focus();ta.setSelectionRange(text.length,text.length);}}go();})();</script>")


def copy_button_html(text, uid, wrapper_class="outside-copy-assistant"):
    """Outside copy pill button aligned right for user bubbles and left for assistant messages."""
    payload = json.dumps(text).replace("</", "<\\/")
    align = "flex-end" if "user" in wrapper_class else "flex-start"
    return (
        f'<div style="display:flex;justify-content:{align};align-items:center;width:100%;box-sizing:border-box;">'
        f'<button id="cp_{uid}" type="button" title="Copy text" '
        f'style="background:#ffffff;border:1px solid #dcd8ca;border-radius:7px;padding:3px 9px;'
        f'cursor:pointer;color:#667089;display:inline-flex;align-items:center;gap:5px;font-size:12px;'
        f'font-family:Inter,sans-serif;">'
        f'<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f'<rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>'
        f'<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>'
        f'<span id="lb_{uid}">Copy</span></button></div>'
        f'<script>(function(){{var btn=document.getElementById("cp_{uid}");'
        f'if(!btn)return;btn.onclick=function(){{'
        f'if(navigator.clipboard&&navigator.clipboard.writeText){{navigator.clipboard.writeText({payload});}}'
        f'else{{var ta=document.createElement("textarea");ta.value={payload};document.body.appendChild(ta);ta.select();document.execCommand("copy");document.body.removeChild(ta);}}'
        f'var l=document.getElementById("lb_{uid}");if(l){{l.textContent="Copied";setTimeout(function(){{l.textContent="Copy";}},1500);}}'
        f'}};}})();</script>'
    )


def scroll_bottom_js():
    """Floating down-arrow button that scrolls the active chat container to the bottom."""
    return """
    <script>/*qubix_scroll_btn*/
    (function(){
      var doc, win;
      try { doc = window.parent.document; win = window.parent; }
      catch (e) { doc = document; win = window; }
      if (!doc || !doc.body) return;

      var btn = doc.getElementById('qubix-scroll-btn');
      if (!btn) {
        btn = doc.createElement('button');
        btn.id = 'qubix-scroll-btn';
        btn.type = 'button';
        btn.title = 'Scroll to bottom';
        btn.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="5" x2="12" y2="19"></line><polyline points="19 12 12 19 5 12"></polyline></svg>';
        Object.assign(btn.style, {
          position: 'fixed',
          right: '24px',
          bottom: '92px',
          width: '38px',
          height: '38px',
          borderRadius: '50%',
          border: '1px solid #cfd5e3',
          background: '#ffffff',
          color: '#27408b',
          boxShadow: '0 2px 8px rgba(31,42,68,0.16)',
          cursor: 'pointer',
          display: 'none',
          alignItems: 'center',
          justifyContent: 'center',
          zIndex: '2147483647'
        });
        doc.body.appendChild(btn);
      }

      function getScrollables() {
        var list = [];
        var candidates = [
          doc.scrollingElement,
          doc.documentElement,
          doc.body,
          doc.querySelector('[data-testid="stAppViewContainer"]'),
          doc.querySelector('[data-testid="stMain"]'),
          doc.querySelector('[data-testid="stMainBlockContainer"]'),
          doc.querySelector('section.main')
        ];
        for (var i = 0; i < candidates.length; i++) {
          var el = candidates[i];
          if (el && el.scrollHeight > el.clientHeight + 20 && list.indexOf(el) === -1) {
            list.push(el);
          }
        }
        var all = doc.querySelectorAll('div, section, main');
        for (var j = 0; j < all.length; j++) {
          var d = all[j];
          if (d.scrollHeight > d.clientHeight + 40 && d.clientHeight > 100 && list.indexOf(d) === -1) {
            var ov = win.getComputedStyle(d).overflowY;
            if (ov === 'auto' || ov === 'scroll' || ov === 'overlay') {
              list.push(d);
            }
          }
        }
        return list;
      }

      function hasSpaceBelow() {
        var scs = getScrollables();
        for (var i = 0; i < scs.length; i++) {
          var el = scs[i];
          var rem = el.scrollHeight - (el.scrollTop + el.clientHeight);
          if (rem > 40) return true;
        }
        var y = win.scrollY || doc.documentElement.scrollTop || doc.body.scrollTop || 0;
        var docH = Math.max(doc.documentElement.scrollHeight || 0, doc.body.scrollHeight || 0);
        var winH = win.innerHeight || doc.documentElement.clientHeight || 0;
        return (docH - (y + winH)) > 40;
      }

      function updateBtn() {
        btn.style.display = hasSpaceBelow() ? 'flex' : 'none';
      }

      btn.onclick = function() {
        var scs = getScrollables();
        for (var i = 0; i < scs.length; i++) {
          scs[i].scrollTop = scs[i].scrollHeight;
        }
        var docH = Math.max(doc.documentElement.scrollHeight || 0, doc.body.scrollHeight || 0);
        doc.documentElement.scrollTop = docH;
        doc.body.scrollTop = docH;
        win.scrollTo(0, docH);
        setTimeout(updateBtn, 50);
      };

      ['scroll', 'wheel', 'touchmove', 'resize'].forEach(function(ev) {
        doc.addEventListener(ev, updateBtn, { capture: true, passive: true });
        win.addEventListener(ev, updateBtn, { capture: true, passive: true });
      });
      setInterval(updateBtn, 250);
      updateBtn();
    })();
    </script>
    """

# --- versions of an edited message (like ChatGPT's  < 1/2 >) --------------------------------
def _sub_branches(chat, i):
    return {k: v for k, v in chat.get("branches", {}).items() if int(k) > i}


def branch_edit(chat, i, text):
    """Keep the old version of message i (with its replies) and start a new, empty one."""
    msgs = chat["messages"]
    br = chat.setdefault("branches", {})
    snap = {"msgs": msgs[i:], "sub": _sub_branches(chat, i)}
    info = br.get(str(i))
    if info:
        info["vers"][info["cur"]] = snap
    else:
        info = br[str(i)] = {"vers": [snap], "cur": 0}
    for k in [k for k in br if int(k) > i]:
        del br[k]
    info["vers"].append(None)
    info["cur"] = len(info["vers"]) - 1
    chat["messages"] = msgs[:i]


def switch_version(chat_id, i, delta):
    chat = next((c for c in ss.chats if c["id"] == chat_id), None)
    info = ((chat or {}).get("branches") or {}).get(str(i))
    if not info:
        return
    new = info["cur"] + delta
    if not 0 <= new < len(info["vers"]) or info["vers"][new] is None:
        return
    br, msgs = chat["branches"], chat["messages"]
    info["vers"][info["cur"]] = {"msgs": msgs[i:], "sub": _sub_branches(chat, i)}
    for k in [k for k in br if int(k) > i]:
        del br[k]
    target = info["vers"][new]
    chat["messages"] = msgs[:i] + target["msgs"]
    br.update(target.get("sub", {}))
    info["cur"] = new
    ss.viz = None
    ss.editing = None
    save_history()


def version_bar(chat, i):
    info = (chat.get("branches") or {}).get(str(i))
    if not info or len(info["vers"]) < 2:
        return
    n, k = len(info["vers"]), info["cur"]
    _, c1, c2, c3 = st.columns([14, 1, 2, 1])
    c1.button("", icon=":material/chevron_left:", key=f"vprev_{chat['id']}_{i}", help="Previous version",
              disabled=(k == 0), on_click=switch_version, args=(chat["id"], i, -1))
    c2.markdown(f'<div class="vcount">{k + 1}/{n}</div>', unsafe_allow_html=True)
    c3.button("", icon=":material/chevron_right:", key=f"vnext_{chat['id']}_{i}", help="Next version",
              disabled=(k == n - 1), on_click=switch_version, args=(chat["id"], i, 1))


def render_message(m, chat=None, i=0):
    kw = {}
    if m["role"] == "assistant":
        kw["avatar"] = bot_avatar(talking=(ss.get("talk_now") == i), loop=False)
    with st.chat_message(m["role"], **kw):
        st.markdown(m["content"])
        if m["role"] == "user" and chat is not None:
            version_bar(chat, i)
            st.button("", icon=":material/edit:", key=f"ebtn_{chat['id']}_{i}", help="Edit message",
                      on_click=start_edit, args=(chat["id"], i))
        if m.get("takeaway"):
            st.markdown(takeaway_html(m["takeaway"]), unsafe_allow_html=True)
        if m.get("ai"):
            with st.expander("AI explanation", expanded=True):
                st.markdown(m["ai"])
        if m["role"] == "assistant" and chat is not None:
            visual_bar(chat, i)

    if chat is not None:
        if m["role"] == "user":
            components.html(copy_button_html(m["content"], f"{chat['id']}_{i}_u", "outside-copy-user"), height=30)
        elif m["role"] == "assistant":
            components.html(copy_button_html(m["content"], f"{chat['id']}_{i}_a", "outside-copy-assistant"), height=30)


# --- Topics popup: shows what the bot can do; clicking an example sends it to the chat ---------
def pick_topic(text):
    """A Topics example was clicked: it is sent to the chat like a typed message."""
    ss.topic_pick = text


def topics_popover():
    with st.container(key="topics_box"):
        with st.popover("Topics", icon=":material/menu_book:"):
            st.markdown("**What I can help with**")
            for gi, (group, examples) in enumerate(solver.TOPIC_GROUPS.items()):
                st.markdown(f"**{group}**")
                for ei, ex in enumerate(examples):
                    st.button(ex, key=f"tp_{gi}_{ei}", use_container_width=True,
                              on_click=pick_topic, args=(ex,))
            st.markdown("**Or ask me things like…**")
            for ti, ex in enumerate(solver.THEORY_EXAMPLES):
                st.button(ex, key=f"tt_{ti}", use_container_width=True,
                          on_click=pick_topic, args=(ex,))


def page_chat():
    if ss.get("editing") and ss.editing[0] != ss.current:
        ss.editing = None
    resubmit = None
    pending = ss.pop("edit_submit", None)
    if pending:
        i, text = pending
        c = get_chat()
        if c and 0 <= i < len(c["messages"]):
            branch_edit(c, i, text)
            if i == 0:
                c["title"] = (text[:38] + "\u2026") if len(text) > 38 else text
            ss.viz = None
            save_history()
            resubmit = text
    resubmit = resubmit or ss.pop("topic_pick", None)
    chat = get_chat()
    if chat and chat["messages"]:
        top1, top2 = st.columns([14, 1])
        with top1:
            st.markdown(f'<div class="page-title">{chat["title"]}</div>', unsafe_allow_html=True)
        with top2:
            st.download_button("", chat_to_markdown(chat), help="Download this chat", file_name=f"qubix-{chat['id']}.md",
                               mime="text/markdown", use_container_width=True, icon=":material/download:")
        for i, m in enumerate(chat["messages"]):
            render_message(m, chat, i)
    else:
        render_home()
    components.html(scroll_bottom_js(), height=0)
    ss.pop("talk_now", None)

    st.button("", icon=":material/auto_awesome:", key="ai_star", on_click=toggle_ai,
              type="primary" if ss.use_ai else "secondary",
              help=("Showing AI explanations under answers. Click to hide." if ss.use_ai
                    else "AI explanations hidden. Click to show."))
    topics_popover()
    if ss.get("editing"):
        st.button("Editing message \u00b7 Cancel", icon=":material/close:", key="edit_cancel", on_click=cancel_edit,
                  help="Stop editing and keep the original message")
    js = ss.pop("edit_js", None)
    if js:
        components.html(message_box_js(*js), height=0)
    typed = st.chat_input("Message Qubix")
    if typed and ss.get("editing"):
        _, idx = ss.editing
        ss.editing = None
        ss.edit_submit = (idx, typed.strip())
        st.rerun()
    prompt = resubmit or typed
    if prompt:
        st.markdown("<style>.stApp{background-image:none!important}</style>", unsafe_allow_html=True)
        chat = ensure_chat(prompt)
        context_prompt = build_chat_context(chat, prompt)
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar=bot_avatar(talking=True, loop=True)):
            box = st.empty()
            box.markdown('<div class="thinking">Thinking<span class="dots"><i></i><i></i><i></i></span></div>', unsafe_allow_html=True)
            result = run_solver(prompt, defer_ai=True, context_question=context_prompt)
            if result["stream_q"]:
                text = stream_text(solver.stream_tutor(result["stream_q"]), box)
                result["answer"] = text or solver.SUPPORTED_REMINDER
            else:
                box.markdown(result["answer"])
                if result["takeaway"]:
                    st.markdown(takeaway_html(result["takeaway"]), unsafe_allow_html=True)
                if result["solved"] and ss.use_ai:
                    with st.expander("AI explanation", expanded=True):
                        ebox = st.empty()
                        ebox.caption("Thinking\u2026")
                        result["ai"] = stream_text(
                            _call_with_context(solver.stream_explain, context_prompt, result["answer"]), ebox
                        ) or None
        stamp = datetime.now().strftime("%H:%M")
        chat["messages"].append({"role": "user", "content": prompt, "time": stamp})
        chat["messages"].append({"role": "assistant", "content": result["answer"], "takeaway": result["takeaway"],
                                 "ai": result["ai"], "time": stamp})
        save_history()
        ss.talk_now = len(chat["messages"]) - 1
        st.rerun()


# ---------------------------------------------------------------------------
# Tool pages (calculator style)
# ---------------------------------------------------------------------------
def grid_to_matrix(text):
    text = (text or "").strip()
    if not text:
        raise ValueError("Please enter a matrix (one row per line, numbers separated by spaces).")
    if "[[" in text:
        return text
    rows = [r for r in re.split(r"[\n;]+", text) if r.strip()]
    data = [[x for x in re.split(r"[,\s]+", r.strip().strip("[]")) if x] for r in rows]
    if len({len(r) for r in data}) != 1:
        raise ValueError("Every row of the matrix needs the same number of entries.")
    return "[[" + "],[".join(",".join(r) for r in data) + "]]"


def grid_to_vector(text):
    items = [x for x in re.split(r"[,\s]+", (text or "").strip().strip("[]")) if x]
    if not items:
        raise ValueError("Please enter a vector, for example 1 2 3.")
    for x in items:
        solver.to_number(x)
    return "[" + ",".join(items) + "]"


def init_defaults(name):
    for key, val in (("A", ""), ("B", ""), ("k", ""), ("n", 2), ("v", ""), ("u", ""), ("EQ", ""), ("PTS", "")):
        ss.setdefault(f"{key}_{name}", val)


def render_inputs(name, needs):
    if "EQ" in needs:
        st.markdown("**Equations** (one per line)")
        st.text_area("Equations", key=f"EQ_{name}", height=140, label_visibility="collapsed",
                     placeholder="x + y = 3\nx - y = 1")
    if "PTS" in needs:
        st.markdown("**Points** (x, y)")
        st.text_input("Points", key=f"PTS_{name}", label_visibility="collapsed", placeholder="(1,2), (2,3), (3,5)")
    if "A" in needs and "B" in needs:
        ca, cb = st.columns(2)
        with ca:
            st.markdown("**Matrix A**")
            st.text_area("Matrix A", key=f"A_{name}", height=120, label_visibility="collapsed", placeholder="1 2\n3 4")
        with cb:
            st.markdown("**Matrix B**")
            st.text_area("Matrix B", key=f"B_{name}", height=120, label_visibility="collapsed", placeholder="5 6\n7 8")
    elif "A" in needs:
        st.markdown("**Matrix A**" + (" (last column = constants)" if name == "Linear Systems" else ""))
        st.text_area("Matrix A", key=f"A_{name}", height=120, label_visibility="collapsed", placeholder="1 2\n3 4")
    if "k" in needs:
        st.text_input("Scalar k", key=f"k_{name}")
    if "n" in needs:
        st.number_input("Power n", min_value=-10, max_value=10, step=1, key=f"n_{name}")
    if "u" in needs:
        st.text_input("Vector u", key=f"u_{name}")
    if "v" in needs:
        st.text_input("Vector v" if "u" in needs else "Vector x", key=f"v_{name}")
    st.caption("One row per line, numbers separated by spaces. Fractions like 1/2 are fine.")


def collect(name, needs):
    d = {}
    if "A" in needs:
        d["A"] = grid_to_matrix(ss[f"A_{name}"])
    if "B" in needs:
        d["B"] = grid_to_matrix(ss[f"B_{name}"])
    if "k" in needs:
        if not str(ss[f"k_{name}"]).strip():
            raise ValueError("Please enter the scalar k.")
        d["k"] = str(solver.to_number(str(ss[f"k_{name}"])))
    if "n" in needs:
        d["n"] = int(ss[f"n_{name}"])
    if "u" in needs:
        d["u"] = grid_to_vector(ss[f"u_{name}"])
    if "v" in needs:
        d["v"] = grid_to_vector(ss[f"v_{name}"])
    if "EQ" in needs:
        lines = [l.strip() for l in ss[f"EQ_{name}"].splitlines() if l.strip()]
        if not lines or any("=" not in l for l in lines):
            raise ValueError("Write each equation on its own line with an '=' sign.")
        d["EQ"] = "; ".join(lines)
    if "PTS" in needs:
        pts = ss[f"PTS_{name}"].strip()
        if not re.search(r"\(\s*[-\d./]+\s*,\s*[-\d./]+\s*\)", pts):
            raise ValueError("Enter points like (1,2), (2,3), (3,5).")
        d["PTS"] = pts
    return d


def clear_tool(name):
    for k in ("A", "B", "EQ", "PTS", "u", "v"):
        ss[f"{k}_{name}"] = ""
    ss[f"k_{name}"] = ""
    ss[f"n_{name}"] = 2
    ss.pop(f"res_{name}", None)


def result_panel(name):
    res = ss.get(f"res_{name}")
    with st.container(border=True):
        st.markdown('<div class="panel-h">Solution</div>', unsafe_allow_html=True)
        if not res:
            st.caption("Your result will appear here.")
            return
        final = final_section(res["answer"])
        if final:
            st.markdown("**Result**")
            st.markdown(final)
        if res.get("takeaway"):
            st.markdown(takeaway_html(res["takeaway"]), unsafe_allow_html=True)
        if final:
            with st.expander("View full working", expanded=False):
                st.markdown(res["answer"])
        else:
            st.markdown(res["answer"])
        if res.get("ai"):
            with st.expander("AI explanation"):
                st.markdown(res["ai"])


def tutor_panel(name):
    with st.container(border=True):
        st.markdown('<div class="panel-h">Ask Qubix</div>', unsafe_allow_html=True)
        q = st.text_input("Ask Qubix", key=f"tq_{name}", placeholder="Ask a question…",
                          label_visibility="collapsed")
        if st.button("Ask", key=f"tb_{name}", type="primary", use_container_width=True) and q.strip():
            with st.spinner("Thinking…"):
                ss[f"ta_{name}"] = solver.ask_ollama(q)
        if ss.get(f"ta_{name}"):
            st.markdown(ss[f"ta_{name}"])


def render_transformation_visualizer():
    """Interactive Matrix Transformation & Determinant Calculator Widget"""
    st.markdown("### Interactive Matrix Transformation & Determinant")
    st.markdown("Adjust the matrix components $a, b, c, d$ to explore how the linear transformation scales space and changes the determinant.")
    
    col1, col2 = st.columns(2)
    with col1:
        a = st.slider("Matrix Element a₁₁ (a)", -5.0, 5.0, 2.0, 0.1, key="trans_a")
        b = st.slider("Matrix Element a₁₂ (b)", -5.0, 5.0, 0.0, 0.1, key="trans_b")
    with col2:
        c = st.slider("Matrix Element a₂₁ (c)", -5.0, 5.0, 0.0, 0.1, key="trans_c")
        d = st.slider("Matrix Element a₂₂ (d)", -5.0, 5.0, 2.0, 0.1, key="trans_d")

    det = (a * d) - (b * c)
    
    st.markdown("---")
    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("Determinant (ad - bc)", f"{det:.2f}")
    m_col2.metric("Trace (a + d)", f"{a + d:.2f}")
    m_col3.metric("Transformation Type", "Scaling / Invertible" if det != 0 else "Singular (Collapse)")

    i_prime = (a * 1 + b * 0, c * 1 + d * 0)
    j_prime = (a * 0 + b * 1, c * 0 + d * 1)
    
    st.caption(f"Transformed unit vector î → ({i_prime[0]:.1f}, {i_prime[1]:.1f}) | ĵ → ({j_prime[0]:.1f}, {j_prime[1]:.1f})")


def page_tool(name):
    init_defaults(name)
    st.markdown(f'<div class="page-title">{name}</div><div class="page-sub">{DESCS[name]}</div>',
                unsafe_allow_html=True)
    
    # Render interactive visualization specifically under Matrix Properties
    if name == "Matrix Properties":
        with st.container(border=True):
            render_transformation_visualizer()
        st.markdown("<br>", unsafe_allow_html=True)

    ops = TOOLS[name]
    left, right = st.columns([1, 1], gap="large")
    with left:
        with st.container(border=True):
            op = st.selectbox("Operation", list(ops), key=f"op_{name}")
            needs, build = ops[op]
            render_inputs(name, needs)
            b1, b2 = st.columns(2)
            go = b1.button("Calculate", key=f"go_{name}", type="primary", use_container_width=True)
            b2.button("Clear", key=f"clr_{name}", use_container_width=True, on_click=clear_tool, args=(name,))
        if go:
            try:
                question = build(collect(name, needs))
                with st.spinner("Solving…"):
                    ss[f"res_{name}"] = run_solver(question)
            except ValueError as err:
                st.error(str(err))
    with right:
        result_panel(name)
        tutor_panel(name)


# ---------------------------------------------------------------------------
# App start
# ---------------------------------------------------------------------------
if "chats" not in ss:
    ss.chats = load_history()
ss.setdefault("current", None)
ss.page = CHAT
ss.setdefault("dark", False)
ss.setdefault("use_ai", True)
if ss.page not in [CHAT] + [n for n, _ in TOOL_PAGES]:
    ss.page = CHAT

warm_up_model()
sidebar()
inject_css(lined=False)

if ss.page == CHAT:
    page_chat()
else:
    page_tool(ss.page)
