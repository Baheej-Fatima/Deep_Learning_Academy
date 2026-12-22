# Deploying DeepLearn Academy

## What is ready
- **Accounts:** visitors can press "Try it as a guest" (no sign-up) or create an account. Every user has their own progress, scores, projects, coding runs and tutor chat. A guest can upgrade to an account and keep everything. Users can sign out and delete their account and data.
- One Docker image: the backend also serves the built frontend, so you deploy a single service.
- `APP_MODE=public` turns on sign-in and switches off what is unsafe on a server: "Run my code" in projects (it would run visitors' code on your server) and the `UNLOCK_ALL_LEVELS` testing switch. Only the course owner (`ADMIN_EMAILS`) can write lessons with the AI.
- **The Coding Lab runs Python inside the visitor's own browser** (Pyodide, Python compiled to WebAssembly), so no visitor code ever runs on your server. Each run has a 10 second limit, and an infinite loop just stops.
- AI limits: each visitor has small daily limits, and the whole app has a shared daily AI budget, because every visitor uses your one AI key.
- PostgreSQL support (tested), a health check at `/api/health`, security headers.

## Before you deploy
1. Let `python generate_all.py` finish, so every lesson and quiz exists as a file in `backend/content/` and `backend/quiz_data.json`. They ship inside the image, so visitors never need your AI key to read lessons.
2. Remove testing lines from `backend/.env` (`UNLOCK_ALL_LEVELS`, `REVIEWS_PER_DAY=50`, `REVIEW_COOLDOWN_SEC=0`). `.env` is never copied into the image.
3. Back up `backend/academy.db` before you start the new version for the first time (see "Your existing local data").

## Try it on your computer first (needs Docker Desktop)
```
docker compose up --build
```
Open http://localhost:8000. This runs the same image with a real Postgres database.
To try guest mode and sign-in without Docker, use a **copy** of the database so your real progress is not touched: put `AUTH=on` and `DATABASE_URL=sqlite:///./test.db` in `backend/.env`, restart the backend, and remove both lines when you are done.

## Environment variables on the server
| Variable | Value |
|---|---|
| `APP_MODE` | `public` (already set in the Dockerfile) |
| `DATABASE_URL` | your Postgres connection string (`postgres://` or `postgresql://` both work) |
| `AI_PROVIDER` / `AI_API_KEY` | `groq` and your key. Set it as a secret in the host's dashboard, never in the code |
| `ADMIN_EMAILS` | your email. Create your account with it, and you can write lessons with the AI |
| `GLOBAL_AI_CALLS_PER_DAY` | shared daily AI budget for everybody (default 60, about 180,000 tokens, which fits Groq's free daily limit) |
| `REVIEWS_PER_DAY`, `TUTOR_MSGS_PER_DAY` | per visitor (public defaults: 1 and 6) |
| `GUESTS_PER_IP_PER_HOUR` | how many new guests one network can create per hour (default 20) |
| `PORT` | set by most hosts automatically |

## Hosting choices
- **A paid web service plus a Postgres database** on a platform such as Render, Railway or Fly.io. Create the Postgres database, create a Docker web service from your repository, add the variables above, and set the health check path to `/api/health`.
- **A small VPS** (any Linux server with Docker): copy the project, create `backend/.env`, run `docker compose up -d --build`, and put a reverse proxy with HTTPS (for example Caddy) in front.
- Free tiers are only good for a demo. On Render's free plan the service sleeps after 15 minutes (about 1 minute to wake up), local files are erased on restart (so SQLite data is lost), and the free Postgres database expires after 30 days and has no backups. Check each provider's current pricing and limits before you choose.
- Run **one** server process. The limits for sign-in attempts and new guests are kept in memory, and the database is prepared when the app starts.

## Your existing local data
Starting the new version on your old `academy.db` upgrades it automatically. Nothing is deleted: all your old progress, scores, projects and tutor chats become the data of the local owner account, and the old `progress` table stays in the file, unused. In local mode there is still no sign-in.

## After deploying: smoke test
1. `https://your-site/api/health` returns `{"ok": true, "mode": "public"}`.
2. The home page shows the sign-in screen. "Try it as a guest" opens the app, and reloading on `/courses` or `/tutor` still works.
3. Open a lesson, take a quiz, check My Progress, then open the site in a private window as a second guest and confirm it starts from zero.
3b. Open the Coding Lab, solve one exercise (the first run downloads Python), and check that it shows as solved.
4. Create an account with your `ADMIN_EMAILS` address, sign out and sign in again.
5. Ask the AI Tutor one question (this confirms the AI key works).
6. Look at the host's logs for errors.

## Good to know
- There is **no password reset** (the app does not send emails). A visitor who forgets a password can start again as a guest or with a new email.
- A guest's progress is tied to the cookie in that browser. If the cookie is cleared, the guest loses access (the data stays on the server).
- The app stores email addresses and hashed passwords. Add a short privacy note before you share the link widely.

## The browser Coding Lab
- Python and NumPy are downloaded once from the jsDelivr CDN (about 15 MB) and then cached by the browser, so the **first run needs an internet connection and can take a while**. The version is pinned (`v314.0.8`) at the top of `frontend/public/pyodide-worker.js`.
- The browser runs the tests and reports the result to the server. A visitor could fake a "solved" report, but it only changes their own progress and XP.
- Try it on your own computer by adding `BROWSER_LAB=on` to `backend/.env` and restarting the backend.
- Only NumPy is loaded. Exercises that need other libraries (for example PyTorch) need a different approach later.

## What is still missing before a big launch
1. Backups of the database (use the host's backup feature).
2. A short privacy note, and a test with a few friends before you post the link.
