# DeepLearn Academy

## Run locally (Windows 11)
Open two terminals.

**Backend** (Python 3.10+):
```
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn main:app --reload
```
API docs: http://localhost:8000/docs

**Frontend** (Node 18+):
```
cd frontend
npm install
npm run dev
```
Open http://localhost:5173. Your data is saved in `backend/academy.db` (SQLite).

## What works now
Projects (12, one per level, AI-reviewed against a rubric), portfolio, dashboard, roadmap with level locking, lessons, lesson quizzes, level exams, score history, weak-topic list and a Coding Lab with 7 exercises.
Lesson text lives in `backend/content/<lesson-slug>.md`, quizzes in `backend/quiz_data.json`, exercises in `backend/exercises.json`.

## Levels 3 to 11 (AI-generated lessons)
Lessons without a file in `backend/content/` show a "Generate lesson with AI" button. It writes a full lesson (detailed explanation, real-life example, math, code, practice) and a 3-question quiz, and saves them in the database. Set `AI_PROVIDER` and `AI_API_KEY` in `backend/.env` (a free Gemini key works) and restart the backend. Levels 0 to 2 work fully offline.

## Not built yet
analytics charts, gamification.

## Protecting your AI key
Project reviews are limited by `REVIEWS_PER_DAY` (default 5) and `REVIEW_COOLDOWN_SEC` (default 30) in `backend/.env`. When the AI provider answers 429 (rate limit), the backend waits and retries automatically (up to 20 seconds); longer waits are reported to the user, and failed attempts are not counted against the daily limit.

## Generating all lessons at once
`python generate_all.py` (run inside `backend/`) writes every missing lesson and quiz with your configured AI, waits between calls to respect rate limits, and can be stopped and restarted safely. `python generate_all.py --status` shows what is missing. See the comments at the top of the file for the options.

## AI Tutor
Open **AI Tutor** in the sidebar, or press "Ask the AI tutor about this lesson" inside a lesson. Pick beginner, intermediate or advanced mode. The tutor sees your completed lessons, weak topics and next lesson, gives hints before answers, and helps debug code. Daily limits: `TUTOR_MSGS_PER_DAY` (default 40) and `TUTOR_COOLDOWN_SEC` (default 3) in `backend/.env`.

## My Progress and Achievements
**My Progress** shows your activity for the last 14 days, skill mastery (mathematics, theory, coding, practical) calculated from real quiz, exercise and project results, score history, level completion and project scores. **Achievements** shows XP, your level and badges. Time spent learning is not tracked.

## Quizzes & Exams and revision
**Quizzes & Exams** lists every lesson quiz and level exam with your best score and attempts. Topics you pass come back for revision after 1, 3, 7, 14 and 30 days (spaced repetition); failing a review sends the topic back to the start. **My Courses** shows the same level and lesson list as the Learning Roadmap.

## Deploying
See `DEPLOY.md` (Docker image, Postgres, `APP_MODE=public`, hosting choices and a smoke-test checklist).

## Accounts
On a public server (`APP_MODE=public`) visitors choose "Try it as a guest" or create an account, and every user has their own data. In local mode there is no sign-in. Details in `DEPLOY.md`.

## Coding Lab in the browser
On a public server the Coding Lab runs Python in the visitor's browser (Pyodide). Locally it uses your own Python, unless you add `BROWSER_LAB=on` to `backend/.env`.

## Launching
See `LAUNCH.md` for the step-by-step guide (Render, rehearsal, go-live, LinkedIn post, troubleshooting).
