# Launch guide: DeepLearn Academy on Render

Follow the steps in order. The screens of Render change from time to time, so a button may have a slightly different name, but the steps stay the same.

## What it costs and how long it takes
- **Rehearsal (free):** a practice deployment to find problems before anyone sees the site. It sleeps after 15 minutes without visitors, and its free database expires after 30 days, so use it only for practice.
- **Go live (paid):** a Starter web service (about 7 US dollars a month) plus a small paid Postgres database (about 6 dollars a month plus storage). Expect roughly **13 to 15 dollars a month** in total. Render changes its prices from time to time, so check Render's pricing page before you pay.
- Render needs a bank card. If a Pakistani card is declined, ask your bank or card app whether it supports international online payments.
- Plan about **2 to 3 hours** for the first deployment.
- Your AI (Groq) usage stays free. The app has a daily AI budget so the free limit is not used up.

## Step 1. Get the project ready (on your computer)
1. Apply `browser-lab-update.zip` (or the newest zip) to your project and restart the backend and frontend.
2. Let `python generate_all.py` finish, so `backend/content/` and `backend/quiz_data.json` contain every lesson and quiz.
3. Test locally one last time: a lesson, a quiz, My Progress, the AI Tutor, a project review, and the Coding Lab (add `BROWSER_LAB=on` to `backend/.env` to try the browser version).
4. Remove the testing lines from `backend/.env`: `UNLOCK_ALL_LEVELS`, `REVIEWS_PER_DAY=50`, `REVIEW_COOLDOWN_SEC=0`, `BROWSER_LAB`, `AUTH`, and any `DATABASE_URL`.
5. Copy `backend/academy.db` to a safe place.
6. Save the project to GitHub:
```
cd D:\deeplearn-academy
git add -A
git status
git ls-files | findstr /i "\.env"
git commit -m "Prepare for launch"
git push
```
   `git ls-files | findstr /i "\.env"` must print only `backend/.env.example`. If it prints `.env`, stop and tell me.

## Step 2. Rehearsal on the free plan
1. Create an account at render.com and sign in with GitHub. Allow Render to read your `deeplearn-academy` repository.
2. **Database first:** click **New +**, then **PostgreSQL**. Name it `academy-db`, pick the free plan and a region (Singapore or Frankfurt are the usual choices for Pakistan; I have not measured the speed). Create it, wait until it says Available, and copy the **Internal Database URL**.
3. **Web service:** click **New +**, then **Web Service**, and choose your repository.
   - Language / runtime: **Docker** (Render finds the `Dockerfile` by itself; leave the root directory empty).
   - Region: **the same as the database**. This matters, because the internal URL only works inside one region.
   - Instance type: **Free** for the rehearsal.
4. Open **Advanced** and fill in:
   - Health Check Path: `/api/health`
   - Environment variables:

| Name | Value |
|---|---|
| `DATABASE_URL` | the Internal Database URL you copied |
| `AI_PROVIDER` | `groq` |
| `AI_API_KEY` | your Groq key |
| `ADMIN_EMAILS` | the email address you will register with |

   `APP_MODE=public` is already set inside the Dockerfile.
5. Click **Create Web Service**. The first build takes several minutes. Watch the **Logs**. When you see "Application startup complete" and the service is **Live**, open the address that ends in `.onrender.com`.

## Step 3. Test the rehearsal
Go through this list on your phone and on your computer:
1. `https://YOUR-SITE.onrender.com/api/health` shows `{"ok":true,"mode":"public"}`.
2. The sign-in screen appears. **Try it as a guest** opens the course. Reload on `/courses`: it still works.
3. Open a lesson, take a quiz, and look at My Progress.
4. Open the site in a private/incognito window as a second guest. It must start from zero, and it must not see the first guest's progress.
5. In Settings, create an account with the email from `ADMIN_EMAILS`. Sign out and sign in again.
6. Open the **Coding Lab** and solve one exercise. The first run downloads Python and takes a while.
7. Ask the **AI Tutor** one question, and submit one **project** for review (this confirms the Groq key works).
8. Check Render's **Logs** for errors.

If something fails, see "Troubleshooting" below.

## Step 4. Go live
1. In Render, create a **new paid PostgreSQL database** (the smallest paid plan) in the same region. Copy its Internal Database URL. (If Render offers an **Upgrade** button on the free database, you can use that instead.)
2. Open your web service, then **Settings**: change the instance type to **Starter**, and replace `DATABASE_URL` with the new URL.
3. Render redeploys. Repeat the checks from Step 3. Your rehearsal accounts are gone with the old database, which is fine. Register your owner account again.
4. Optional: add your own domain under **Settings, Custom Domains**. Render gives HTTPS for free.

## Step 5. A small test with friends (before LinkedIn)
Send the link to 3 to 5 friends and ask them to try the guest mode on their phones. Ask them: what was confusing, what was slow, and did anything break? Watch the Render logs while they use it. Fix problems first, post later.

## Step 6. The LinkedIn post
Before you post:
- Open the site on your phone and take 4 to 5 clean screenshots (the roadmap, a lesson with a formula, the progress page, the project score chart, and the AI tutor).
- On GitHub, add the live link under **About, Website**, and put the screenshots in the README.
- Decide whether the repository should be public. Before you make it public, search the code for anything private and check `git ls-files` once more.

A post you can adapt:
> I built DeepLearn Academy: a free platform that teaches deep learning from zero to advanced. It has 12 levels, quizzes and exams with spaced repetition, a Python lab that runs in your browser, 12 graded projects, and an AI tutor with beginner, intermediate and advanced modes.
> Try it as a guest, no sign-up: YOUR-LINK
> Built with React, FastAPI and PostgreSQL. Feedback is very welcome.

Keep in mind: the AI tutor and project reviews share a **daily AI limit** (60 units by default). If many people try them on the first day, the limit runs out and visitors see a friendly message. Everything else keeps working.

## After launch
- **Watch:** Render **Logs** and **Metrics**, and Groq's usage page (console.groq.com).
- **Update the site:** change the code, then `git add -A`, `git commit`, `git push`. Render rebuilds and deploys by itself. If a deployment breaks the site, open the service's **Events/Deploys** and roll back to the previous deploy.
- **Backups:** look at the database's Backups tab in Render and see what your plan includes. From time to time also keep your own copy: `pg_dump "EXTERNAL_DATABASE_URL" > backup.sql` (needs PostgreSQL tools installed).
- **Pause the site:** Settings, then Suspend. This stops the charges for the web service. The database is billed separately.
- **If your Groq key leaks** (for example it appears on GitHub): delete it in the Groq console, create a new one, and update `AI_API_KEY` in Render.

## Troubleshooting
| Problem | What to check |
|---|---|
| Build fails | Open the build log. A typo in `Dockerfile` or a missing file is the usual cause. Send me the last 30 lines. |
| "No open ports detected" or the site never starts | The start log shows the reason. Most often `DATABASE_URL` is wrong. |
| `could not translate host name` | You used the External URL, or the database is in another region. Use the Internal URL and the same region. |
| Sign-in does not stay (you are asked to sign in again at once) | Open the site through `https://`, not `http://`. |
| The AI says it is not configured | `AI_API_KEY` or `AI_PROVIDER` is missing in Render's environment variables. |
| "Today's shared AI limit is used up" | This is the daily budget working. It resets at 00:00 UTC. Raise `GLOBAL_AI_CALLS_PER_DAY` only if you have a higher Groq limit. |
| Coding Lab never finishes starting | The visitor is offline, or the network blocks the jsDelivr CDN where Python is downloaded. |
| The first visit is slow | On the free plan the service sleeps. A paid Starter service stays awake. |

## Good to know
- Limits for sign-in attempts and new guests are best-effort, because they depend on the visitor's network address as the host reports it.
- There is no password reset (the app sends no emails).
- A guest's progress is tied to the cookie in that browser.
