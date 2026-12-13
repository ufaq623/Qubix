"""
Qubix patch: removes "Press Enter to apply" and adds a friendly "No chats yet" box.
How to use: put this file in the SAME folder as app.py, then run:   python patch_app.py
It makes a backup first (app_backup.py), so nothing can be lost.
"""
from pathlib import Path
import shutil

APP = Path(__file__).with_name("app.py")
src = APP.read_text(encoding="utf-8")

if "empty-chats" in src:
    print("Already patched. Nothing to do.")
    raise SystemExit

# ---- Edit 1: hide the hint + add style for the empty-chats box ----
old_css = '.stTextInput [data-testid="InputInstructions"]{color:var(--muted)!important;font-size:.7rem!important;}'
new_css = ('[data-testid="InputInstructions"]{display:none!important;}\n'
           '.empty-chats{text-align:center;color:var(--muted);font-size:.8rem;line-height:1.6;padding:1.2rem 0;}')

# ---- Edit 2: friendly empty message ----
old_py = '''        if not shown:
            st.caption("No chats yet." if not term else "No matching chats.")'''
new_py = '''        if not shown:
            if term:
                st.caption("🔎 No chats match your search.")
            else:
                st.markdown('<div class="empty-chats">💬<br><b>No chats yet</b><br>Start a new chat to see it here.</div>',
                            unsafe_allow_html=True)'''

problems = [name for name, old in (("CSS line", old_css), ("sidebar message", old_py)) if old not in src]
if problems:
    print("Could not find:", ", ".join(problems), "- app.py was NOT changed.")
    raise SystemExit

shutil.copy(APP, APP.with_name("app_backup.py"))
APP.write_text(src.replace(old_css, new_css).replace(old_py, new_py), encoding="utf-8")
print("Done! Backup saved as app_backup.py. Now run:  streamlit run app.py")
