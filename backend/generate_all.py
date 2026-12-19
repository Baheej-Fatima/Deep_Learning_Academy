"""Bulk-generate every missing lesson and quiz with your configured AI.
It uses the same prompts as the "Generate lesson with AI" button, so the content is the same kind of content.

Run it from the backend folder (with your venv active):
    python generate_all.py              generate everything that is missing
    python generate_all.py --status     show what exists and what is missing
    python generate_all.py --level 3    only one level (0-11)
    python generate_all.py --limit 10   only the first 10 missing lessons in this run
    python generate_all.py --delay 30   seconds to wait between AI calls (default 20)

Safe to stop (Ctrl+C) and run again: finished lessons are skipped and nothing is generated twice.
At the end the lessons are also written to backend/content/*.md and the quizzes to backend/quiz_data.json
(files you already have are never overwritten), so you can read and edit them. Restart the backend afterwards.
"""
import argparse, json, time
from pathlib import Path
import main, llm, content_loader
from main import SessionLocal, Lesson, Level, GeneratedQuiz, QUIZ, slug

HERE = Path(__file__).parent

class Stop(Exception): pass

def call(prompt, check, label, out=print):
    """Ask the AI, waiting out short rate limits. Raises Stop when nothing more can be done right now."""
    errors = 0
    for _ in range(8):
        try: return main.ask(prompt, check)
        except llm.LLMError as e:
            m = str(e)
            if m == "not_configured": raise Stop("AI is not configured. Set AI_PROVIDER and AI_API_KEY in backend/.env.")
            if m.startswith("rate_limited:"):
                sec = int(float(m.split(":")[1]))
                if sec > 180: raise Stop(f"The AI's limit needs about {max(1, round(sec / 60))} minutes to reset (while doing: {label}). Progress is saved. Run the same command again later.")
                out(f"   rate limit reached, waiting {sec + 3} seconds ..."); time.sleep(sec + 3); continue
            errors += 1; out(f"   AI error: {m[:140]}")
            if errors >= 3: raise ValueError("repeated AI errors")
            time.sleep(10)
    raise ValueError("gave up after repeated rate limits")

def pending(db, level=None):
    out = []
    for lv in db.query(Level).order_by(Level.idx):
        if level is not None and lv.idx != level: continue
        for l in lv.lessons:
            nl, nq = not l.content, slug(l.title) not in QUIZ
            if nl or nq: out.append((l.id, lv.title, l.title, nl, nq))
    return out

def status(out=print):
    with SessionLocal() as db:
        for lv in db.query(Level).order_by(Level.idx):
            c = sum(bool(l.content) for l in lv.lessons); q = sum(slug(l.title) in QUIZ for l in lv.lessons)
            out(f"{lv.title:55s} lessons {c}/{len(lv.lessons)}   quizzes {q}/{len(lv.lessons)}")

def export(out=print):
    n = 0
    with SessionLocal() as db:
        for l in db.query(Lesson):
            f = content_loader.CONTENT_DIR / (slug(l.title) + ".md")
            if l.content and not f.exists(): f.write_text(l.content, encoding="utf-8"); n += 1
        qf = HERE / "quiz_data.json"; quiz = json.loads(qf.read_text(encoding="utf-8")); added = 0
        for g in db.query(GeneratedQuiz):
            if g.slug not in quiz: quiz[g.slug] = json.loads(g.data); added += 1
        qf.write_text(json.dumps(quiz, ensure_ascii=False, indent=1), encoding="utf-8")
    out(f"Exported {n} new lesson file(s) to backend/content/ and {added} new quiz set(s) to backend/quiz_data.json")

def run(level=None, limit=None, delay=20, do_export=True, out=print):
    with SessionLocal() as db: todo = pending(db, level)
    if limit: todo = todo[:limit]
    out(f"{len(todo)} lesson(s) to generate. Waiting {delay}s between AI calls, so this can take a while.")
    done, failures, stopped = 0, [], None
    try:
        for i, (lid, lvt, title, nl, nq) in enumerate(todo, 1):
            out(f"[{i}/{len(todo)}] {lvt}: {title}")
            try:
                with SessionLocal() as db:
                    if nl:
                        db.get(Lesson, lid).content = call(main.LESSON_PROMPT.format(level=lvt, title=title), main.check_lesson, title, out); db.commit()
                        out("   lesson saved"); time.sleep(delay)
                    if nq:
                        qs = call(main.QUIZ_PROMPT.format(title=title, level=lvt), main.parse_quiz, title, out)
                        QUIZ[slug(title)] = qs; db.merge(GeneratedQuiz(slug=slug(title), data=json.dumps(qs))); db.commit()
                        out("   quiz saved"); time.sleep(delay)
                done += 1
            except ValueError as e:
                failures.append(title); out(f"   FAILED: {e}. It will be tried again next run.")
    except Stop as e: stopped = str(e)
    except KeyboardInterrupt: stopped = "Stopped by you (Ctrl+C). Progress is saved."
    if do_export: export(out)
    with SessionLocal() as db: left = len(pending(db, level))
    out(f"\nFinished {done} lesson(s). Failed: {len(failures)}{' (' + ', '.join(failures) + ')' if failures else ''}. Still missing: {left}.")
    if stopped: out("STOPPED: " + stopped)
    out("Restart the backend so it loads the new quizzes." if done else "")
    return {"done": done, "failed": failures, "left": left, "stopped": stopped}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Bulk-generate missing lessons and quizzes with the configured AI.")
    ap.add_argument("--level", type=int); ap.add_argument("--limit", type=int); ap.add_argument("--delay", type=float, default=20)
    ap.add_argument("--status", action="store_true"); ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args()
    status() if a.status else run(a.level, a.limit, a.delay, not a.no_export)
