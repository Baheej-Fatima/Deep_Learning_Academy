# DeepLearn Academy

**An interactive platform that teaches deep learning from zero to advanced.** It combines structured lessons, quizzes and exams, a Python lab that runs in your browser, graded projects, spaced-repetition revision, progress analytics and an AI tutor that knows what you have already learned.

**Live demo:** https://YOUR-FRONTEND-URL.vercel.app (replace with your deployed frontend address)

> Lessons and quizzes are written with the help of AI and can contain mistakes. Please report anything that looks wrong.

---

## Contents
- [Features](#features)
- [The learning path](#the-learning-path)
- [Tech stack](#tech-stack)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Run it locally](#run-it-locally)
- [Configuration](#configuration)
- [Deployment](#deployment)
- [Accounts, modes and security](#accounts-modes-and-security)
- [AI features and limits](#ai-features-and-limits)
- [API overview](#api-overview)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [License](#license)

---

## Features

**Learning**
- 12 levels and 80 lessons, from Python and math basics to Transformers, generative models, LLMs and production engineering.
- Every lesson has learning objectives, an explanation, a real-life example, math (rendered as formulas), runnable code with a line-by-line explanation, common mistakes, key takeaways and practice questions.
- A **Learning Roadmap** (the big picture, with exam and project milestones for each level) and **My Courses** (the lessons you study, with a *Continue* button).
- Levels unlock in order: finish every lesson and pass the level exam to open the next level.

**Testing and revision**
- A quiz for every lesson and a **level exam** (10 random questions from the level's question bank). The pass mark is 70%.
- **Spaced repetition:** a passed topic comes back for revision after 1, 3, 7, 14 and 30 days. Failing a review sends it back to the start.
- A **Quizzes & Exams** hub with best scores, attempts and a revision queue.

**Practice and projects**
- **Coding Lab** with 7 exercises (ReLU, sigmoid, softmax, MSE, gradient descent and more). Your code is checked by test cases, hints come first, and the reference solution opens after your first attempt. On the public site the Python runs **inside your own browser** (Pyodide), never on the server.
- **12 projects**, one per level, each with a problem statement, requirements, dataset, milestones and a 100-point rubric. Submit your code, description and results, and an AI reviewer scores every rubric item and gives strengths, weaknesses and improvements. 70 or more passes.
- A **Portfolio** with every passed project and a ready-to-post GitHub / LinkedIn summary.

**AI tutor**
- Chat in **beginner, intermediate or advanced** mode. The tutor knows your completed lessons, weak topics and next lesson, gives a hint before the answer, explains mistakes and helps debug code.
- Open it from any lesson to ask about that lesson, or from the floating robot button.

**Progress**
- **My Progress:** activity for the last 14 days, a skill radar (mathematics, theory, coding, practical) built from real test results, score history, level completion, project scores, strongest topics, topics that need revision and a "do next" list.
- **Achievements:** XP, levels and 13 badges.

**Accounts**
- Try it as a **guest** with no sign-up, or create an account. A guest who signs up keeps all their progress. Every user has their own data, and you can delete your account and data in Settings.

---

## The learning path

| Level | Topic | Lessons |
|---|---|---|
| 0 | Programming Prerequisites | 8 |
| 1 | Mathematical Foundations | 8 |
| 2 | Machine Learning Foundations | 8 |
| 3 | Neural Network Fundamentals | 7 |
| 4 | Core Deep Learning | 8 |
| 5 | Deep Learning Frameworks | 7 |
| 6 | Computer Vision | 7 |
| 7 | Sequence Models | 5 |
| 8 | Advanced Deep Learning | 7 |
| 9 | Generative Deep Learning | 5 |
| 10 | Modern AI and LLMs | 5 |
| 11 | Research and Professional Engineering | 5 |

**Where the lesson text comes from.** Lessons are Markdown files in `backend/content/<lesson-title>.md`, and quizzes are in `backend/quiz_data.json`. A lesson without a file can be written by the AI (see [AI features and limits](#ai-features-and-limits)). `generate_all.py` writes every missing lesson and quiz in one go and saves them back as files, so you can read and edit them.

**Scoring.** XP: 20 per lesson, 50 per level exam, 15 per coding exercise, 100 per passed project (a new level every 200 XP). Skill mastery uses real evidence only: Mathematics from the Level 1 quizzes, Theory from the quizzes of Levels 2 to 11, Coding from the Level 0 quizzes and the Coding Lab, Practical from project scores.

---

## Tech stack

| Part | Technology |
|---|---|
| Frontend | React 18, Vite, Tailwind CSS, Recharts, lucide-react, react-markdown with KaTeX (formulas) and GitHub-style tables |
| Backend | Python 3.12, FastAPI, SQLAlchemy 2, Uvicorn |
| Database | SQLite for local use, PostgreSQL for servers (`DATABASE_URL`) |
| AI | A configurable provider: Groq, Google Gemini or Anthropic. The key stays on the server |
| In-browser Python | Pyodide (Python and NumPy compiled to WebAssembly) in a Web Worker |
| Hosting | Vercel (frontend and backend as two projects), or a Docker image |

---

## Architecture

```mermaid
flowchart LR
    B["Browser: React app and Python worker"] -->|"/api requests"| F["Frontend project (static files)"]
    F -->|"rewrite"| A["Backend project (FastAPI)"]
    A --> D[("PostgreSQL")]
    A --> L["AI provider: Groq, Gemini or Anthropic"]
```

- The browser only talks to the frontend address. A `vercel.json` rewrite forwards `/api/...` to the backend, so everything is **same-origin** and the session cookie works without any CORS setup.
- Sessions are stored in the database (not in server memory), so sign-in survives restarts and works with many server instances.
- Every table that holds learner data has a `user_id`, and every query is scoped to the signed-in user.

---

## Project structure

```
deeplearn-academy/
├── backend/
│   ├── main.py             # FastAPI app: models, accounts, lessons, quizzes, lab, projects, tutor, progress
│   ├── llm.py              # AI provider interface (Groq, Gemini, Anthropic)
│   ├── generate_all.py     # bulk-writes missing lessons and quizzes with the AI
│   ├── content_loader.py   # syncs content/*.md into the database at startup
│   ├── seed_data.py        # the 12 levels and 80 lesson titles
│   ├── content/            # lesson text (Markdown)
│   ├── quiz_data.json      # quiz questions
│   ├── exercises.json      # Coding Lab exercises and tests
│   ├── projects.json       # the 12 projects and their rubrics
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/                # App.jsx, pyrunner.js (browser Python), md.js (formulas)
│   ├── public/             # tutor robot image, pyodide-worker.js
│   └── package.json
├── Dockerfile              # one image: backend plus the built frontend
├── docker-compose.yml      # production-like test with PostgreSQL
├── DEPLOY.md               # Docker / Postgres deployment notes
├── LAUNCH.md               # step-by-step launch guide (Render)
└── push.cmd                # Windows helper: add, commit and push in one command
```

---

## Run it locally

You need **Python 3.12** and **Node.js 20 or newer**.

**1. Backend**
```
cd backend
python -m venv venv
venv\Scripts\activate          # macOS / Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env         # macOS / Linux: cp .env.example .env
uvicorn main:app --reload
```
The API runs on http://localhost:8000 (interactive API docs at `/docs`). The first start creates the SQLite database `backend/academy.db` and loads the lessons.

**2. Frontend** (in a second terminal)
```
cd frontend
npm install
npm run dev
```
Open http://localhost:5173. Locally there is no sign-in: you are the owner of the app, and your progress is saved in `academy.db`.

**3. AI features (optional).** Lessons, quizzes, the Coding Lab, the roadmap and your progress work without any key. For the AI tutor, project reviews and writing new lessons, put a key in `backend/.env`:
```
AI_PROVIDER=groq
AI_API_KEY=your-key-here
```
Put each comment on its own line starting with `#`. A comment at the end of a setting line makes the file unreadable.

**4. Write the missing lessons (optional).** The repository ships Levels 0 to 2 as hand-checked files. To write the remaining lessons and quizzes with your AI key:
```
python generate_all.py --status      # what exists, what is missing
python generate_all.py --limit 3     # try three lessons first
python generate_all.py               # everything else; safe to stop and run again
```
Other options: `--level 4` for one level, `--delay 30` for seconds between AI calls. Free AI plans have daily limits, so a full run can take more than one day. Restart the backend afterwards.

**Handy switches for testing on your own computer** (put them in `backend/.env`, and remove them afterwards): `AUTH=on` tries guest mode and sign-in (use a copy of the database via `DATABASE_URL=sqlite:///./test.db`), `BROWSER_LAB=on` runs the Coding Lab in the browser, and `UNLOCK_ALL_LEVELS=true` opens every level. The last one is ignored on a public server.

---

## Configuration

All settings are environment variables. Locally they go in `backend/.env`; on a server they go in the hosting dashboard.

| Variable | Default | Purpose |
|---|---|---|
| `APP_MODE` | `local` | `public` for a server: sign-in required, no server-side code running, testing switches off |
| `DATABASE_URL` | `sqlite:///./academy.db` | PostgreSQL connection string on a server (`postgres://` and `postgresql://` both work) |
| `AI_PROVIDER` | `gemini` | `groq`, `gemini` or `anthropic` |
| `AI_API_KEY` | none | the provider key (never put it in the code) |
| `AI_MODEL` | provider default | Groq tries `openai/gpt-oss-120b`, then `openai/gpt-oss-20b`; Gemini `gemini-2.0-flash`; Anthropic `claude-sonnet-5-5` |
| `ADMIN_EMAILS` | none | comma-separated emails allowed to write lessons with the AI on a public server |
| `GLOBAL_AI_CALLS_PER_DAY` | `60` (public) | shared daily AI budget for all visitors (a tutor message counts 1, a project review 2) |
| `TUTOR_MSGS_PER_DAY` | `6` public, `40` local | tutor messages per user per day |
| `TUTOR_COOLDOWN_SEC` | `3` | seconds between two tutor messages |
| `REVIEWS_PER_DAY` | `1` public, `5` local | project reviews per user per day |
| `REVIEW_COOLDOWN_SEC` | `30` | seconds between two project reviews |
| `GUESTS_PER_IP_PER_HOUR` | `20` | new guests one network address can create per hour |
| `COOKIE_SECURE` | `true` in public mode | set to `false` only when testing a public build over plain http |
| `AUTH` | off | `on` turns sign-in on in local mode (for testing) |
| `BROWSER_LAB` | off | run the Coding Lab in the browser even locally |
| `UNLOCK_ALL_LEVELS` | off | testing only: opens every level (ignored in public mode) |
| `CORS_ORIGINS` | `http://localhost:5173` | only needed if the frontend and backend run on different addresses without a rewrite |
| `STATIC_DIR` | `frontend/dist` | when the folder exists, the backend also serves the built frontend (Docker setup) |

---

## Deployment

### Vercel: two projects joined by a rewrite

This is how the live site is deployed: a **backend project** and a **frontend project**, both on Vercel.

**1. Database.** Create a hosted PostgreSQL database (for example from the Vercel Marketplace) and copy its connection string. SQLite cannot be used on Vercel, because the file system is read-only and every function instance is separate. If your provider offers a pooled connection string, use it.

**2. Backend project.** Import the repository, set the **Root Directory** to `backend`, and let Vercel detect FastAPI (it finds the `app` object in `main.py`). Add these environment variables:

| Name | Value |
|---|---|
| `APP_MODE` | `public` (**required**, see the check below) |
| `DATABASE_URL` | your PostgreSQL connection string |
| `AI_PROVIDER` | `groq` (or `gemini`, `anthropic`) |
| `AI_API_KEY` | your key |
| `ADMIN_EMAILS` | the email you will register with |

**3. Frontend project.** Import the same repository again, set the **Root Directory** to `frontend` (Vite is detected, build command `npm run build`, output `dist`), and add a `vercel.json` that sends API calls to the backend:
```json
{
  "rewrites": [
    {
      "source": "/api/(.*)",
      "destination": "https://deep-learning-academy-eight.vercel.app/api/$1"
    }
  ]
}
```
If you fork this project, replace the destination with the address of your own backend project.

**4. Check it.** Open `https://YOUR-FRONTEND-URL/api/health`. You should see `{"ok":true,"mode":"public"}`. If it says `"mode":"local"`, `APP_MODE=public` is missing in the backend project: the site would run without sign-in and let visitors run code on the server, so fix this first. Then open the site, press **Try it as a guest**, open a lesson and take a quiz.

**Things to know about serverless hosting**
- Function instances are short-lived and separate. The per-user and shared daily AI limits are stored in the database and are exact. The limits on sign-in attempts and new guests are kept in memory, so they are only best-effort.
- The first request after a quiet period is slower: the app checks its tables when a new instance starts.
- If you see "too many connections" errors, use the database provider's pooled connection string.
- According to Vercel's documentation the Hobby plan allows a function to run for up to 300 seconds, which is enough for the AI calls. Limits and plan terms change, so check Vercel's current free-plan rules.
- Debugging: the backend project's **Logs** show Python errors. A sign-in that does not stay usually means the site is opened over `http` or the rewrite points to the wrong backend.

### Docker or Render (alternative)
The `Dockerfile` builds one image in which the backend also serves the built frontend. See [`DEPLOY.md`](DEPLOY.md) for the environment variables and hosting notes, and [`LAUNCH.md`](LAUNCH.md) for a step-by-step guide to Render with a PostgreSQL database. To test the image on your computer: `docker compose up --build`, then open http://localhost:8000.

---

## Accounts, modes and security

- **Local mode** (default): one owner, no sign-in, the Coding Lab runs on your own Python.
- **Public mode** (`APP_MODE=public`): sign-in required (guest or account), the Coding Lab runs in the visitor's browser, "Run my code" in projects is off, and only `ADMIN_EMAILS` can write lessons with the AI.
- Passwords are hashed with scrypt. Sessions are random tokens stored hashed in the database, sent in an `HttpOnly`, `SameSite=Lax` and (in public mode) `Secure` cookie that lasts 30 days.
- Sign-in attempts, sign-ups and new guests are rate-limited. Project submissions are treated as data, never as instructions for the AI reviewer.
- The AI key is only ever used by the server.
- Users can delete their account and all their data in Settings.

---

## AI features and limits

The AI writes missing lessons and quizzes (course owner only on a public server), reviews projects against the rubric, and powers the tutor. All of them share **one provider key**, and free plans have daily limits. The app protects the key with small per-user limits, a shared daily budget, and automatic waiting and retrying when the provider answers "too many requests". When the budget is used up, visitors see a clear message, and lessons, quizzes, exams, the Coding Lab and progress keep working because they never need the AI.

**Coding Lab in the browser.** Python and NumPy are downloaded once from the jsDelivr CDN (about 15 MB, pinned to Pyodide `v314.0.8` in `frontend/public/pyodide-worker.js`) and cached. Each run has a 10 second limit, and an infinite loop simply stops. The browser reports the result to the server, so a visitor could fake a "solved" exercise, but that only changes their own progress.

---

## API overview

Interactive docs are available at `/docs` when you run the backend locally.

| Area | Endpoints |
|---|---|
| Health and config | `GET /api/health`, `GET /api/config` |
| Accounts | `GET /api/auth/me`, `POST /api/auth/guest`, `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/logout`, `DELETE /api/auth/account`, `PUT /api/profile` |
| Course | `GET /api/roadmap`, `GET /api/lessons/{id}`, `POST /api/lessons/{id}/complete`, `POST /api/lessons/{id}/generate` |
| Quizzes | `GET /api/quiz`, `POST /api/quiz/submit`, `GET /api/assessments` |
| Coding Lab | `GET /api/exercises`, `GET /api/exercises/{id}`, `POST /api/exercises/{id}/run`, `POST /api/exercises/{id}/report`, `GET /api/exercises/{id}/solution` |
| Projects | `GET /api/projects`, `GET /api/projects/{id}`, `POST /api/projects/{id}/submit`, `GET /api/portfolio` |
| Tutor | `POST /api/tutor/chat`, `GET /api/tutor/history`, `DELETE /api/tutor/history` |
| Progress | `GET /api/dashboard`, `GET /api/progress` |

---

## Known limitations

- **No password reset.** The app sends no emails, so a visitor who forgets a password starts again as a guest or with a new email.
- A guest's progress is tied to the cookie in that browser.
- There is no automated test suite yet. Features were checked with scripted scenarios and manual smoke tests (see the checklist in [`DEPLOY.md`](DEPLOY.md)).
- Database tables are created automatically at startup. There is no migration tool, so a later schema change needs a small manual migration.
- The browser Coding Lab loads NumPy only, so exercises that need PyTorch or other libraries need a different approach.
- Lessons and quizzes beyond Level 2 are written by the AI and have not all been reviewed by a person.

## Roadmap

- Password reset by email
- Automated tests and a CI check
- Database migrations (Alembic) and a shared, database-backed rate limiter for serverless hosting
- ZIP or file upload for project submissions
- PyTorch exercises and self-hosted Pyodide files
- Learning-time tracking

---

## License

No license has been chosen yet, so all rights are reserved by default. Add a `LICENSE` file if you want others to reuse the code.

## Acknowledgements

[FastAPI](https://fastapi.tiangolo.com/), [React](https://react.dev/), [Vite](https://vitejs.dev/), [Tailwind CSS](https://tailwindcss.com/), [Recharts](https://recharts.org/), [KaTeX](https://katex.org/), [Pyodide](https://pyodide.org/) and [Groq](https://groq.com/).