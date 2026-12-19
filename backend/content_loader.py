import re
from pathlib import Path
CONTENT_DIR = Path(__file__).parent / "content"
def slug(t): return re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")
def sync_content(db, Lesson):
    """content/<slug>.md files ko lessons mein sync karta hai (startup par). Nayi file daalo, backend restart karo."""
    n = 0
    for l in db.query(Lesson):
        f = CONTENT_DIR / (slug(l.title) + ".md")
        if f.exists():
            txt = f.read_text(encoding="utf-8")
            if l.content != txt: l.content = txt; n += 1
    db.commit(); return n
