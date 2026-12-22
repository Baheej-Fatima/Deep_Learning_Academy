import { cloneElement, useEffect, useRef, useState } from "react";
import { runPython, warmUp } from "./pyrunner.js";
import ReactMarkdown from "react-markdown";
import { ResponsiveContainer, BarChart, Bar as RBar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, LineChart, Line, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar, ReferenceLine, Cell, LabelList } from "recharts";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import { fixMath } from "./md.js";
import { LayoutDashboard, Map, BookOpen, Bot, Code2, ClipboardCheck, FolderKanban, BarChart3, Trophy, Briefcase, Settings, Lock, Check, Flame } from "lucide-react";

const Md = ({ children }) => <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]} components={{ table: ({ node, ...p }) => <div className="overflow-x-auto"><table {...p} /></div> }}>{fixMath(children)}</ReactMarkdown>;
const api = async (path, opts) => { const r = await fetch("/api" + path, opts); if (!r.ok) { if (r.status === 401 && !path.startsWith("/auth/")) window.dispatchEvent(new Event("auth-required")); throw new Error((await r.json().catch(() => ({}))).detail || "Server error"); } return r.json(); };
const NAV = [["dashboard","Dashboard",LayoutDashboard],["roadmap","Learning Roadmap",Map],["courses","My Courses",BookOpen,2],["tutor","AI Tutor",Bot,4],["lab","Coding Lab",Code2,3],["exams","Quizzes & Exams",ClipboardCheck,3],["projects","Projects",FolderKanban,5],["progress","My Progress",BarChart3,6],["achievements","Achievements",Trophy,6],["portfolio","Portfolio",Briefcase,5],["settings","Settings",Settings]];

function useLoad(fn, deps) {
  const [s, set] = useState({ loading: true }); const [n, setN] = useState(0);
  useEffect(() => { set({ loading: true }); fn().then(data => set({ data })).catch(e => set({ error: e.message })); }, [...deps, n]);
  return [s, () => setN(x => x + 1)];
}
const Card = ({ children, className = "" }) => <div className={"rounded-2xl border border-slate-800 bg-gradient-to-b from-slate-900 to-slate-950 p-5 " + className}>{children}</div>;
const Bar = ({ v }) => <div className="h-2 rounded bg-slate-800 overflow-hidden"><div className="h-full bg-blue-500 transition-all" style={{ width: v + "%" }} /></div>;
const State = ({ s, children }) => s.loading ? <p className="text-slate-400">Loading…</p> : s.error ? <p className="text-red-400">Error: {s.error} (is the backend running?)</p> : children(s.data);

function Dashboard({ open }) {
  const [s] = useLoad(() => api("/dashboard"), []);
  return <State s={s}>{d => <div className="space-y-4">
    <h1 className="text-2xl font-bold">Welcome back, {d.name} 👋</h1>
    <div className="grid md:grid-cols-3 gap-4">
      <Card><p className="text-slate-400 text-sm">Overall progress</p><p className="text-3xl font-bold my-1">{d.percent}%</p><Bar v={d.percent} /><p className="text-xs text-slate-500 mt-2">{d.done}/{d.total} lessons</p></Card>
      <Card><p className="text-slate-400 text-sm">Current level</p><p className="font-semibold mt-1">{d.current_level}</p></Card>
      <Card><p className="text-slate-400 text-sm">Streak</p><p className="text-3xl font-bold flex items-center gap-2"><Flame className="text-orange-400" />{d.streak} day(s)</p></Card>
    </div>
    <Card><h2 className="font-semibold mb-2">Continue learning</h2>
      {d.next_lesson ? <button onClick={() => open(d.next_lesson.id)} className="rounded-xl bg-blue-600 hover:bg-blue-500 px-4 py-2">▶ {d.next_lesson.title}</button> : <p className="text-slate-400">All lessons complete!</p>}</Card>
    <Card><h2 className="font-semibold mb-2">Quiz performance</h2><p>Projects passed: <b>{d.projects_passed}/12</b></p>{d.avg_score == null ? <p className="text-slate-500 text-sm">No quizzes taken yet.</p> : <p>Average score: <b>{d.avg_score}%</b></p>}{d.weak.length > 0 && <div className="mt-2"><p className="text-sm text-amber-400">Needs revision:</p>{d.weak.map(w => <button key={w.id} onClick={() => open(w.id)} className="block text-sm text-blue-300 underline">{w.title} (best {w.best}%)</button>)}</div>}</Card>
    <Card><h2 className="font-semibold mb-2">Recent activity</h2>{d.recent.length ? d.recent.map((r, i) => <p key={i} className="text-sm text-slate-300">✓ {r.title} <span className="text-slate-500">· {new Date(r.at + "Z").toLocaleString()}</span></p>) : <p className="text-slate-500 text-sm">No activity yet. Start your first lesson.</p>}</Card>
  </div>}</State>;
}

function Courses({ open, exam, focus }) {
  const [s] = useLoad(() => api("/roadmap"), []); const [ex, setEx] = useState(focus ?? 0);
  return <State s={s}>{rm => <div className="space-y-3"><h1 className="text-2xl font-bold">My Courses</h1><p className="text-sm text-slate-400 mb-2">Each level is a course. Open one to see its lessons, or press Continue to pick up where you stopped.</p>
    {rm.map(l => <Card key={l.id}>
      <button className="w-full text-left flex items-center justify-between" disabled={l.locked} onClick={() => setEx(ex === l.idx ? -1 : l.idx)}>
        <span className="font-semibold flex items-center gap-2">{l.locked && <Lock size={16} className="text-slate-500" />}{l.title}</span><span className="text-sm text-slate-400">{l.done}/{l.total}</span></button>
      <div className="mt-2"><Bar v={100 * l.done / l.total} /></div>
      {!l.locked && l.done < l.total && l.lessons.some(x => !x.done && x.has_content) && <button onClick={() => open(l.lessons.find(x => !x.done && x.has_content).id)} className="mt-2 rounded-lg bg-blue-600 hover:bg-blue-500 px-3 py-1 text-sm">▶ Continue: {l.lessons.find(x => !x.done && x.has_content).title}</button>}
      {l.locked && <p className="text-xs text-slate-500 mt-2">Locked: complete the previous level's lessons and exam.</p>}
      {!l.locked && l.exam.available && <div className="mt-3">{l.exam.passed ? <span className="text-green-400 text-sm">✓ Level exam passed</span> : <button disabled={!l.exam.ready} onClick={() => exam("level_id=" + l.id)} className="rounded-xl bg-blue-600 disabled:bg-slate-800 disabled:text-slate-500 px-3 py-1.5 text-sm">🎓 Level exam{!l.exam.ready && " (complete all lessons first)"}</button>}</div>}
      {ex === l.idx && !l.locked && <ul className="mt-3 space-y-1">{l.lessons.map(x => <li key={x.id}><button onClick={() => open(x.id)} className="w-full text-left rounded-lg px-3 py-2 hover:bg-slate-800 flex justify-between"><span>{x.done && <Check size={14} className="inline text-green-400 mr-1" />}{x.title}</span>{!x.has_content && <span className="text-xs text-slate-500">AI-generated</span>}</button></li>)}</ul>}
    </Card>)}</div>}</State>;
}

function Lesson({ id, back, quiz, ask, report }) {
  const [s, reload] = useLoad(() => api("/lessons/" + id), [id]); const [err, setErr] = useState(""); const [gen, setGen] = useState(false);
  useEffect(() => { if (s.data && report) report(s.data.title); }, [s.data]);
  const done = async () => { try { await api(`/lessons/${id}/complete`, { method: "POST" }); reload(); } catch (e) { setErr(e.message); } };
  const generate = async () => { setGen(true); setErr(""); try { await api(`/lessons/${id}/generate`, { method: "POST" }); reload(); } catch (e) { setErr(e.message); } setGen(false); };
  return <State s={s}>{l => <div className="max-w-3xl"><button onClick={back} className="text-blue-400 mb-3">← Back</button><p className="text-xs text-slate-500">{l.level}</p><h1 className="text-2xl font-bold mb-2">{l.title}</h1><button onClick={() => ask({ id, title: l.title })} className="mb-3 rounded-xl border border-blue-500/50 text-blue-300 hover:bg-blue-500/10 px-3 py-1.5 text-sm">💬 Ask the AI tutor about this lesson</button>
    <Card>{l.content ? <div className="md"><Md>{l.content}</Md></div> : <div><p className="text-slate-400 mb-3">This lesson has no written content yet. Generate a full lesson with a real-life example and a quiz using AI.</p><button disabled={gen} onClick={generate} className="rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 px-4 py-2">{gen ? "Generating… (can take a minute)" : "✨ Generate lesson with AI"}</button></div>}</Card>
    <div className="mt-4">{l.done && <span className="text-green-400">✓ Completed</span>}{!l.done && l.content && (l.has_quiz ? <button onClick={() => quiz("lesson_id=" + id)} className="rounded-xl bg-blue-600 hover:bg-blue-500 px-4 py-2">📝 Take quiz (70% to pass)</button> : <button onClick={done} className="rounded-xl bg-blue-600 hover:bg-blue-500 px-4 py-2">Mark as complete</button>)}{err && <p className="text-red-400">{err}</p>}</div></div>}</State>;
}

function Quiz({ q, retry, back }) {
  const [s] = useLoad(() => api("/quiz?" + q), [q]); const [ans, setAns] = useState({}); const [res, setRes] = useState(null); const [err, setErr] = useState("");
  const submit = async () => { try { setRes(await api("/quiz/submit", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...Object.fromEntries(new URLSearchParams(q)), answers: ans }) })); } catch (e) { setErr(e.message); } };
  const R = res ? Object.fromEntries(res.results.map(r => [r.id, r])) : {};
  return <State s={s}>{d => <div className="max-w-3xl space-y-3"><button onClick={back} className="text-blue-400">← Back</button><h1 className="text-xl font-bold">{d.title}</h1>
    {d.questions.map((x, k) => <Card key={x.id}><p className="font-medium mb-2">{k + 1}. {x.q}</p>
      {x.options.map((o, i) => { const r = R[x.id]; const cls = r ? (i === r.right ? "border-green-500 bg-green-500/10" : i === ans[x.id] ? "border-red-500 bg-red-500/10" : "border-slate-700") : ans[x.id] === i ? "border-blue-500 bg-blue-500/10" : "border-slate-700 hover:bg-slate-800";
        return <button key={i} disabled={!!res} onClick={() => setAns({ ...ans, [x.id]: i })} className={"block w-full text-left rounded-lg border px-3 py-2 mb-1 " + cls}>{o}</button>; })}
      {R[x.id] && <p className="text-sm text-slate-400 mt-1">💡 {R[x.id].why}</p>}</Card>)}
    {!res ? <button disabled={Object.keys(ans).length < d.questions.length} onClick={submit} className="rounded-xl bg-blue-600 disabled:bg-slate-800 disabled:text-slate-500 px-4 py-2">Submit</button>
      : <Card><p className={"text-lg font-bold " + (res.passed ? "text-green-400" : "text-red-400")}>{res.score}/{res.total} ({res.percent}%) – {res.passed ? "Pass ✓" : "Not passed (70% needed)"}</p>
        {!res.passed && <p className="text-sm text-slate-400">Review the lesson and try again.</p>}<div className="mt-2 flex gap-2"><button onClick={back} className="rounded-xl bg-blue-600 px-4 py-2">Done</button>{!res.passed && <button onClick={retry} className="rounded-xl border border-slate-600 px-4 py-2">Try again</button>}</div></Card>}
    {err && <p className="text-red-400">{err}</p>}</div>}</State>;
}

function Lab({ cfg }) {
  const [sel, setSel] = useState(null); const [s] = useLoad(() => api("/exercises"), [sel]);
  useEffect(() => { if (cfg && cfg.browser_lab) warmUp().catch(() => {}); }, [cfg]);   // start downloading Python while the visitor reads the list
  if (sel) return <Editor id={sel} back={() => setSel(null)} cfg={cfg} />;
  return <State s={s}>{ex => <div className="space-y-3 max-w-3xl"><h1 className="text-2xl font-bold">Coding Lab</h1>{cfg && cfg.browser_lab && <p className="text-xs text-slate-500">🌐 Your code runs inside your own browser. Python and NumPy are downloaded once (about 15 MB) and then kept for next time.</p>}<p className="text-slate-400 text-sm">{ex.filter(e => e.solved).length}/{ex.length} solved</p>
    {ex.map(e => <Card key={e.id}><button className="w-full text-left flex justify-between gap-2" onClick={() => setSel(e.id)}><span>{e.solved ? "✅ " : ""}{e.title}</span><span className="text-sm text-slate-400">{e.level} · {e.attempts} attempt(s)</span></button></Card>)}</div>}</State>;
}
function Editor({ id, back, cfg }) {
  const [s] = useLoad(() => api("/exercises/" + id), [id]);
  const [code, setCode] = useState(null), [r, setR] = useState(null), [busy, setBusy] = useState(false), [sol, setSol] = useState(null), [hint, setHint] = useState(false), [err, setErr] = useState(""), [tried, setTried] = useState(false), [note, setNote] = useState("");
  const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return <State s={s}>{d => { const val = code ?? d.last_code ?? d.starter;
    const run = async () => { setBusy(true); setErr("");
      try {
        if (cfg && cfg.browser_lab) {   // Python runs in the visitor's browser; the server only stores the result
          setNote("Starting Python… the first time can take up to a minute.");
          const res = await runPython(val, d.tests); setNote("");
          const names = res.tests.map(([name, ok]) => ({ name, ok })), passed = names.filter(t => t.ok).length;
          setR({ passed, total: d.tests.length, all_passed: !res.timeout && passed === d.tests.length, tests: names, stdout: res.stdout, timeout: !!res.timeout,
            stderr: res.timeout ? "Time limit (10 seconds) exceeded. Is there an infinite loop?" : res.stderr });
          setTried(true); await post(`/exercises/${id}/report`, { code: val, passed, total: d.tests.length });
        } else { setR(await post(`/exercises/${id}/run`, { code: val })); setTried(true); }
      } catch (e) { setErr(e.message); setNote(""); } setBusy(false); };
    const showSol = async () => { try { setSol((await api(`/exercises/${id}/solution`)).solution); } catch (e) { setErr(e.message); } };
    return <div className="max-w-3xl space-y-3"><button onClick={back} className="text-blue-400">← Back</button><h1 className="text-xl font-bold">{d.title}</h1>
      <Card><div className="md"><Md>{d.prompt}</Md></div></Card>
      <textarea value={val} onChange={e => setCode(e.target.value)} spellCheck={false} onKeyDown={e => { if (e.key === "Tab") { e.preventDefault(); const t = e.target, a = t.selectionStart; setCode(val.slice(0, a) + "    " + val.slice(t.selectionEnd)); requestAnimationFrame(() => t.setSelectionRange(a + 4, a + 4)); } }} className="w-full h-64 rounded-xl bg-slate-950 border border-slate-700 p-3 font-mono text-sm" />
      <div className="flex gap-2 flex-wrap"><button disabled={busy} onClick={run} className="rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 px-4 py-2">{busy ? "Running…" : "▶ Run tests"}</button>{note && <span className="text-sm text-slate-400 self-center">{note}</span>}
        <button onClick={() => setHint(true)} className="rounded-xl border border-slate-600 px-4 py-2">💡 Hint</button>
        <button disabled={!(d.attempts > 0 || tried)} onClick={showSol} className="rounded-xl border border-slate-600 disabled:opacity-40 px-4 py-2">Solution{!(d.attempts > 0 || tried) && " (try first)"}</button></div>
      {hint && <p className="text-amber-400 text-sm">💡 {d.hint}</p>}{err && <p className="text-red-400">{err}</p>}
      {r && <Card><p className={"font-bold " + (r.all_passed ? "text-green-400" : "text-red-400")}>{r.passed}/{r.total} tests pass{r.all_passed && " 🎉"}</p>
        {r.tests.map((t, i) => <p key={i} className="font-mono text-xs mt-1">{t.ok ? "✅" : "❌"} {t.name}</p>)}
        {r.stdout && <pre className="text-xs mt-2 whitespace-pre-wrap text-slate-300">{r.stdout}</pre>}{r.stderr && <pre className="text-xs mt-2 whitespace-pre-wrap text-red-300">{r.stderr}</pre>}</Card>}
      {sol && <Card><p className="text-sm text-slate-400 mb-1">Reference solution:</p><pre className="text-sm whitespace-pre-wrap font-mono">{sol}</pre></Card>}</div>; }}</State>;
}

const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
function Projects({ cfg }) {
  const [sel, setSel] = useState(null); const [s] = useLoad(() => api("/projects"), [sel]);
  if (sel) return <ProjectDetail id={sel} back={() => setSel(null)} cfg={cfg} />;
  return <State s={s}>{ps => <div className="space-y-3 max-w-3xl"><h1 className="text-2xl font-bold">Projects</h1><p className="text-slate-400 text-sm">Finish a level (all lessons and its exam) to unlock its project. Score 70 or more to pass.</p>
    {ps.map(p => <Card key={p.id}><button className="w-full text-left flex justify-between gap-2" onClick={() => setSel(p.id)}><span>{p.passed ? "✅ " : p.unlocked ? "" : "🔒 "}{p.title}</span><span className="text-sm text-slate-400">{p.difficulty} · {p.level}{p.best != null && " · best " + p.best}</span></button></Card>)}</div>}</State>;
}
function ProjectDetail({ id, back, cfg }) {
  const [s] = useLoad(() => api("/projects/" + id), [id]);
  const [f, setF] = useState({ github_url: "", description: "", code: "", results: "", run_code: false }), [busy, setBusy] = useState(false), [res, setRes] = useState(null), [err, setErr] = useState("");
  const set = k => e => setF({ ...f, [k]: e.target.type === "checkbox" ? e.target.checked : e.target.value });
  const submit = async () => { setBusy(true); setErr(""); try { setRes(await post(`/projects/${id}/submit`, f)); setUsed(u => u + 1); } catch (e) { setErr(e.message); } setBusy(false); };
  const [used, setUsed] = useState(0);
  const box = "w-full rounded-lg bg-slate-950 border border-slate-700 p-2 text-sm";
  const List = ({ t, items, tag: T = "ul" }) => items.length ? <div className="mt-2"><b>{t}</b><T className={"pl-5 " + (T === "ol" ? "list-decimal" : "list-disc")}>{items.map((x, i) => <li key={i}>{x}</li>)}</T></div> : null;
  return <State s={s}>{d => <div className="max-w-3xl space-y-3"><button onClick={back} className="text-blue-400">← Back</button>
    <h1 className="text-xl font-bold">{d.title}</h1><p className="text-xs text-slate-500">{d.level} · {d.difficulty}{d.best != null && " · best score " + d.best}</p>
    <Card><p><b>Problem:</b> {d.problem}</p><p className="mt-2"><b>Real-world use case:</b> {d.use_case}</p><p className="mt-2"><b>Dataset:</b> {d.dataset}</p>
      <List t="Requirements" items={d.requirements} /><List t="Suggested milestones" items={d.milestones} tag="ol" />
      <div className="mt-3"><b>Rubric (100 points)</b>{d.rubric.map(([n, p]) => <p key={n} className="flex justify-between text-sm"><span>{n}</span><span>{p}</span></p>)}</div></Card>
    {!d.unlocked ? <Card><p className="text-amber-400">🔒 Complete all lessons and the level exam of this level to unlock submissions.</p></Card> :
    <Card><h2 className="font-semibold mb-2">Submit your work</h2><p className="text-sm text-slate-400 mb-2">Paste your code, explain what you did, and report your real results (metrics, observations). The review scores only what it can see.</p>
      <input className={box + " mb-2"} placeholder="GitHub repository URL (optional)" value={f.github_url} onChange={set("github_url")} />
      <textarea className={box + " mb-2 h-28"} placeholder="Description / README: what you built, how, and what you learned" value={f.description} onChange={set("description")} />
      <textarea className={box + " mb-2 h-48 font-mono"} placeholder="Your main code (paste it here)" value={f.code} onChange={set("code")} spellCheck={false} />
      <textarea className={box + " mb-2 h-24"} placeholder="Results: accuracy, loss values, observations…" value={f.results} onChange={set("results")} />
      {(!cfg || cfg.code_execution) && <label className="text-sm flex gap-2 mb-3"><input type="checkbox" checked={f.run_code} onChange={set("run_code")} /> Also run my code on this computer (2 minute limit) and include its output in the review</label>}
      <p className="text-sm text-slate-400 mb-2">Reviews left today: {Math.max(0, d.reviews_left - used)}/{d.daily_limit}</p><button disabled={busy || d.reviews_left - used <= 0} onClick={submit} className="rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 px-4 py-2">{busy ? "Reviewing… (can take a minute)" : "Submit for review"}</button>{err && <p className="text-red-400 mt-2">{err}</p>}</Card>}
    {res && <Card><p className={"text-lg font-bold " + (res.passed ? "text-green-400" : "text-red-400")}>{res.score}/100 – {res.passed ? "Passed ✓" : "Not passed yet (70 needed)"}</p><p className="text-sm text-slate-300 mt-1">{res.summary}</p>
      <div className="mt-3">{res.scores.map(x => <div key={x.name} className="text-sm mb-1"><div className="flex justify-between"><b>{x.name}</b><span>{x.points}/{x.max}</span></div><div className="text-slate-400">{x.comment}</div></div>)}</div>
      <List t="👍 Strengths" items={res.strengths} /><List t="⚠️ Weaknesses" items={res.weaknesses} /><List t="➡️ How to improve" items={res.improvements} />
      {res.run_output && <pre className="text-xs mt-3 whitespace-pre-wrap text-slate-300">{res.run_output}</pre>}</Card>}
    {d.attempts.length > 0 && <Card><b>Previous attempts</b>{d.attempts.map(a => <p key={a.id} className="text-sm text-slate-400">{new Date(a.at + "Z").toLocaleString()} · score {a.score}</p>)}</Card>}</div>}</State>;
}
function Portfolio() {
  const [s] = useLoad(() => api("/portfolio"), []); const [copied, setCopied] = useState("");
  return <State s={s}>{ps => <div className="space-y-3 max-w-3xl"><h1 className="text-2xl font-bold">Portfolio</h1>
    {ps.length === 0 && <p className="text-slate-400">No passed projects yet. Pass a project (70+) and it appears here with a ready-to-post summary.</p>}
    {ps.map(p => <Card key={p.id}><div className="flex justify-between"><b>{p.title}</b><span className="text-green-400">{p.score}/100</span></div><p className="text-sm text-slate-400">{p.skills.join(" · ")}</p>{p.github_url && <p className="text-sm text-blue-300 break-all">{p.github_url}</p>}<p className="text-sm mt-2">{p.summary}</p>
      <pre className="text-xs mt-2 whitespace-pre-wrap bg-slate-950 border border-slate-800 rounded-lg p-2">{p.text}</pre>
      <button className="mt-2 rounded-xl border border-slate-600 px-3 py-1 text-sm" onClick={() => navigator.clipboard.writeText(p.text).then(() => setCopied(p.id))}>{copied === p.id ? "Copied ✓" : "Copy GitHub / LinkedIn summary"}</button></Card>)}</div>}</State>;
}

function Tutor({ ctx, setCtx }) {
  const [msgs, setMsgs] = useState(null), [left, setLeft] = useState(null), [limit, setLimit] = useState(null), [mode, setMode] = useState("beginner");
  const [text, setText] = useState(""), [busy, setBusy] = useState(false), [err, setErr] = useState(""); const endRef = useRef(null);
  useEffect(() => { api("/tutor/history").then(d => { setMsgs(d.messages); setLeft(d.left); setLimit(d.limit); }).catch(e => setErr(e.message)); }, []);
  useEffect(() => { if (endRef.current) endRef.current.scrollIntoView({ behavior: "smooth" }); }, [msgs, busy]);
  const send = async t => { t = (t ?? text).trim(); if (!t || busy) return; setBusy(true); setErr(""); setMsgs(m => [...m, { role: "user", content: t }]); setText("");
    try { const r = await post("/tutor/chat", { message: t, mode, lesson_id: ctx ? ctx.id : null }); setMsgs(m => [...m, { role: "assistant", content: r.reply }]); setLeft(r.left); }
    catch (e) { setErr(e.message); setMsgs(m => m.slice(0, -1)); setText(t); } setBusy(false); };
  const clear = async () => { try { await api("/tutor/history", { method: "DELETE" }); setMsgs([]); } catch (e) { setErr(e.message); } };
  const chips = ["Explain this in simple words", "Give me a hint, not the answer", "Quiz me with 3 questions", "What should I study next?"];
  return <div className="max-w-3xl space-y-3"><div className="flex justify-between items-center flex-wrap gap-2"><h1 className="text-2xl font-bold flex items-center gap-2"><img src="/tutor-bot.png" alt="" className="w-11 h-11" />AI Tutor</h1>
      <div className="flex gap-1">{["beginner", "intermediate", "advanced"].map(m => <button key={m} onClick={() => setMode(m)} className={"rounded-lg px-3 py-1 text-sm capitalize border " + (mode === m ? "bg-blue-600 border-blue-600" : "border-slate-700 hover:bg-slate-800")}>{m}</button>)}</div></div>
    {ctx && <div className="text-sm rounded-lg bg-blue-500/10 border border-blue-500/30 px-3 py-1.5 flex justify-between"><span>📖 Talking about: <b>{ctx.title}</b></span><button onClick={() => setCtx(null)} className="text-slate-400">✕</button></div>}
    <Card className="min-h-[300px] space-y-3">{msgs === null && !err && <p className="text-slate-400">Loading…</p>}
      {msgs && msgs.length === 0 && <p className="text-slate-400">Ask me anything about deep learning, paste code or an error, or ask what to study next. I remember your progress and your weak topics.</p>}
      {msgs && msgs.map((m, i) => m.role === "user" ? <div key={i} className="flex justify-end"><div className="max-w-[85%] rounded-2xl bg-blue-600/80 px-3 py-2 whitespace-pre-wrap text-sm">{m.content}</div></div>
        : <div key={i} className="max-w-[95%] rounded-2xl bg-slate-800/70 px-3 py-2 text-sm"><div className="md"><Md>{m.content}</Md></div></div>)}
      {busy && <p className="text-slate-400 text-sm">Tutor is thinking…</p>}<div ref={endRef} /></Card>
    <div className="flex gap-2 flex-wrap">{chips.map(c => <button key={c} disabled={busy} onClick={() => send(c)} className="rounded-full border border-slate-700 hover:bg-slate-800 px-3 py-1 text-xs">{c}</button>)}</div>
    <textarea value={text} onChange={e => setText(e.target.value)} onKeyDown={e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) send(); }} placeholder="Ask a question, or paste code / an error… (Ctrl+Enter to send)" className="w-full h-24 rounded-xl bg-slate-950 border border-slate-700 p-3 text-sm" />
    <div className="flex items-center gap-3"><button disabled={busy || !text.trim()} onClick={() => send()} className="rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 px-4 py-2">Send</button>
      <button onClick={clear} className="text-sm text-slate-400 underline">Clear chat</button>{left != null && <span className="text-xs text-slate-500 ml-auto">Messages left today: {left}/{limit}</span>}</div>
    {err && <p className="text-red-400 text-sm">{err}</p>}</div>;
}

const AX = { stroke: "#64748b", tick: { fill: "#94a3b8", fontSize: 11 } };
const TIP = { contentStyle: { background: "#0f1b38", border: "1px solid #1e2d52", borderRadius: 8, color: "#e2e8f0" }, cursor: { fill: "rgba(99,102,241,.08)" } };
const ChartCard = ({ title, empty, h = 240, children }) => <Card><h2 className="font-semibold mb-2">{title}</h2>{empty ? <p className="text-sm text-slate-500">{empty}</p> : <div style={{ height: h }}><ResponsiveContainer width="100%" height="100%">{children}</ResponsiveContainer></div>}</Card>;
const Num = ({ v, t }) => <div className="rounded-xl bg-blue-500/10 border border-blue-500/20 p-3"><div className="text-2xl font-bold">{v}</div><div className="text-xs text-slate-400">{t}</div></div>;
const useProgress = () => useLoad(() => api("/progress?tz=" + -new Date().getTimezoneOffset()), [])[0];
const SHORT = ["Prerequisites", "Math", "ML basics", "Neural nets", "Core DL", "Frameworks", "Vision", "Sequences", "Transformers", "Generative", "LLMs", "Production"];
const Grad = ({ id, a, b, horizontal }) => <linearGradient id={id} x1="0" y1="0" x2={horizontal ? 1 : 0} y2={horizontal ? 0 : 1}><stop offset="0%" stopColor={a} /><stop offset="100%" stopColor={b} /></linearGradient>;
const wrapChart = (chart, w, h) => w ? cloneElement(chart, { width: w, height: h }) : <ResponsiveContainer width="100%" height="100%">{chart}</ResponsiveContainer>;
export function LevelsChart({ levels, w, h }) {
  const fill = l => l.percent >= 100 ? "url(#lvDone)" : l.percent > 0 ? "url(#lvProg)" : "url(#lvNone)";
  const Tick = ({ x, y, payload }) => { const i = payload.index; return <g transform={`translate(${x},${y})`}><text textAnchor="middle" y={16} fill="#e2e8f0" fontSize={12} fontWeight={600}>L{i}</text><text textAnchor="middle" y={30} fill="#94a3b8" fontSize={9}>{SHORT[i]}</text></g>; };
  const Tip = ({ active, payload }) => { if (!active || !payload || !payload.length) return null; const l = payload[0].payload; return <div className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs"><b className="text-sm">{l.title || l.name}</b><div>{l.done != null ? `${l.done}/${l.total} lessons · ` : ""}{l.percent}% complete</div>{l.exam != null && <div>{l.exam ? "🎓 Exam passed" : "🎓 Exam not passed yet"}</div>}</div>; };
  return wrapChart(<BarChart data={levels} margin={{ top: 26, right: 14, left: 0, bottom: 0 }} barCategoryGap="20%">
    <defs><Grad id="lvDone" a="#4ade80" b="#15803d" /><Grad id="lvProg" a="#a5b4fc" b="#4f46e5" /><Grad id="lvNone" a="#334155" b="#1e293b" /></defs>
    <CartesianGrid stroke="#1e2d52" strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" interval={0} height={44} tickLine={false} axisLine={{ stroke: "#1e2d52" }} tick={<Tick />} />
    <YAxis domain={[0, 100]} ticks={[0, 25, 50, 75, 100]} tickFormatter={v => v + "%"} tickLine={false} axisLine={false} {...AX} width={44} /><Tooltip content={<Tip />} cursor={{ fill: "rgba(99,102,241,.08)" }} />
    <RBar dataKey="percent" radius={[8, 8, 0, 0]} maxBarSize={46} isAnimationActive={!w} background={{ fill: "rgba(99,102,241,.07)", radius: 8 }}>
      {levels.map((l, i) => <Cell key={i} fill={fill(l)} />)}<LabelList dataKey="percent" position="top" formatter={v => v + "%"} fill="#e2e8f0" fontSize={11} fontWeight={600} /></RBar></BarChart>, w, h);
}
export function ProjectsChart({ projects, w, h }) {
  const fill = r => r.best == null ? "url(#prNone)" : r.best >= 70 ? "url(#prPass)" : "url(#prLow)";
  const Tick = ({ x, y, payload }) => { const r = projects[payload.index]; if (!r) return null; const t = r.name.length > 41 ? r.name.slice(0, 40) + "…" : r.name;
    return <g transform={`translate(${x},${y})`}><text textAnchor="end" x={-8} y={-2} fill="#e2e8f0" fontSize={12} fontWeight={600}>{t}</text><text textAnchor="end" x={-8} y={12} fill="#94a3b8" fontSize={10}>{r.level} · {r.difficulty}</text></g>; };
  const Tip = ({ active, payload }) => { if (!active || !payload || !payload.length) return null; const r = payload[0].payload; return <div className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs"><b className="text-sm">{r.name}</b><div>{r.level} · {r.difficulty}</div><div>{r.best == null ? "Not started yet" : `Best score ${r.best}/100 · ${r.attempts} attempt(s)`}</div></div>; };
  const data = projects.map(r => ({ ...r, score: r.best ?? 0 }));
  return wrapChart(<BarChart data={data} layout="vertical" margin={{ top: 22, right: 78, left: 4, bottom: 0 }} barCategoryGap="26%">
    <defs><Grad id="prPass" a="#15803d" b="#4ade80" horizontal /><Grad id="prLow" a="#b45309" b="#fbbf24" horizontal /><Grad id="prNone" a="#1e293b" b="#334155" horizontal /></defs>
    <CartesianGrid stroke="#1e2d52" strokeDasharray="3 3" horizontal={false} /><XAxis type="number" domain={[0, 100]} ticks={[0, 25, 50, 70, 100]} tickLine={false} axisLine={false} {...AX} />
    <YAxis type="category" dataKey="name" width={278} interval={0} tickLine={false} axisLine={false} tick={<Tick />} /><Tooltip content={<Tip />} cursor={{ fill: "rgba(236,72,153,.06)" }} />
    <ReferenceLine x={70} stroke="#f59e0b" strokeDasharray="4 4" label={{ value: "pass 70", position: "top", fill: "#f59e0b", fontSize: 11 }} />
    <RBar dataKey="score" radius={[0, 8, 8, 0]} maxBarSize={20} isAnimationActive={!w} background={{ fill: "rgba(236,72,153,.06)", radius: 8 }}>
      {data.map((r, i) => <Cell key={i} fill={fill(r)} />)}
      <LabelList dataKey="score" content={p => { const r = data[p.index]; return <text x={p.x + p.width + 8} y={p.y + p.height / 2 + 4} fontSize={12} fontWeight={600} fill={r.best == null ? "#64748b" : r.best >= 70 ? "#4ade80" : "#fbbf24"}>{r.best == null ? "not started" : r.best + "/100"}</text>; }} /></RBar></BarChart>, w, h);
}
const MEDALS = ["🥇", "🥈", "🥉"];
const Mini = ({ v, tone }) => <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden mt-1.5"><div className={"h-full rounded-full " + tone} style={{ width: v + "%" }} /></div>;
const Empty = ({ icon, text }) => <div className="text-center py-5 text-sm text-slate-500"><div className="text-3xl mb-1">{icon}</div>{text}</div>;
const Panel = ({ icon, title, sub, tone, children }) => <div className={"rounded-2xl border border-slate-800 border-t-2 bg-gradient-to-b from-slate-900 to-slate-950 p-4 " + tone}><div className="flex items-center gap-2"><span className="text-xl">{icon}</span><h2 className="font-semibold">{title}</h2></div><p className="text-xs text-slate-500 mb-3">{sub}</p>{children}</div>;
export function InsightPanels({ d, go = () => {}, openLesson = () => {}, openQuiz = () => {} }) {
  const ICON = { revise: "🔁", due: "🔁", lesson: "📘", exam: "🎓", project: "📦" };
  return <div className="grid md:grid-cols-3 gap-4">
    <Panel icon="💪" title="Strongest topics" sub="Your best quiz results" tone="border-t-green-500/70">
      {d.strong.length === 0 ? <Empty icon="🌱" text="Pass some quizzes and your best topics will show up here." /> : d.strong.map((x, i) =>
        <div key={x.id ?? i} className="flex items-start gap-2 mb-3 last:mb-0"><span className="text-lg leading-none mt-0.5">{MEDALS[i]}</span><div className="flex-1 min-w-0"><div className="text-sm font-medium leading-snug">{x.title}</div><Mini v={x.best} tone="bg-gradient-to-r from-green-600 to-green-400" /></div><span className="text-sm font-bold text-green-400">{x.best}%</span></div>)}</Panel>
    <Panel icon="⚠️" title="Needs revision" sub="Quiz topics below 70%" tone="border-t-amber-500/70">
      {d.weak.length === 0 ? <div className="rounded-xl bg-green-500/10 border border-green-500/20 p-3 text-sm text-green-300">✅ Nothing below 70%. Great job!</div> : d.weak.map((x, i) =>
        <div key={x.id ?? i} className="mb-3 last:mb-0 rounded-xl border border-amber-500/20 bg-amber-500/5 p-2.5"><div className="text-sm font-medium leading-snug">{x.title}</div><Mini v={x.best} tone="bg-gradient-to-r from-amber-600 to-amber-400" />
          <div className="flex justify-between items-center mt-2"><span className="text-xs text-amber-400">best score {x.best}%</span><button onClick={() => openQuiz("lesson_id=" + x.id)} className="rounded-lg bg-amber-500/90 hover:bg-amber-400 text-slate-900 px-2.5 py-0.5 text-xs font-semibold">Retake quiz</button></div></div>)}</Panel>
    <Panel icon="➡️" title="Do next" sub="Your best next steps" tone="border-t-blue-500/70">
      {d.todo.length === 0 ? <Empty icon="🎉" text="You are all caught up." /> : d.todo.map((t, i) => { const it = typeof t === "string" ? { kind: "info", text: t } : t;
        const act = it.kind === "lesson" && it.lesson_id ? () => openLesson(it.lesson_id) : it.lesson_id ? () => openQuiz("lesson_id=" + it.lesson_id) : it.page ? () => go(it.page) : null;
        return <button key={i} disabled={!act} onClick={act || undefined} className="w-full text-left flex gap-3 items-start rounded-xl border border-slate-800 hover:border-blue-500/50 hover:bg-blue-500/5 p-2.5 mb-2 last:mb-0 disabled:hover:border-slate-800 disabled:hover:bg-transparent">
          <span className="w-6 h-6 shrink-0 rounded-full bg-gradient-to-br from-blue-500 to-indigo-600 text-xs font-bold flex items-center justify-center">{i + 1}</span><span className="flex-1 min-w-0 text-sm leading-snug">{ICON[it.kind] || "•"} {it.text}</span>{act && <span className="text-blue-400 text-sm">→</span>}</button>; })}</Panel></div>;
}
export function ProgressView({ d, go, openLesson, openQuiz }) {
  const busy = d.activity.some(a => a.lessons + a.quizzes + a.code_runs + a.projects + a.tutor > 0);
  return <div className="space-y-4 max-w-4xl"><h1 className="text-2xl font-bold">My Progress</h1>
    <div className="grid grid-cols-2 md:grid-cols-5 gap-3"><Num v={d.percent + "%"} t={`${d.lessons_done}/${d.lessons_total} lessons`} /><Num v={d.avg_score == null ? "–" : d.avg_score + "%"} t={`average score (${d.quizzes_taken} tests)`} /><Num v={d.projects_passed} t="projects passed" /><Num v={d.streak + " 🔥"} t="day streak" /><Num v={"Lv " + d.xp_level} t={d.xp + " XP"} /></div>
    <ChartCard title="Activity in the last 14 days" empty={!busy && "No activity yet. Finish a lesson, take a quiz or solve an exercise and it shows up here."}>
      <BarChart data={d.activity}><CartesianGrid stroke="#1e2d52" vertical={false} /><XAxis dataKey="label" interval={1} {...AX} /><YAxis allowDecimals={false} {...AX} /><Tooltip {...TIP} /><Legend wrapperStyle={{ fontSize: 12 }} />
        <RBar dataKey="lessons" stackId="a" fill="#3b82f6" name="Lessons" /><RBar dataKey="quizzes" stackId="a" fill="#22c55e" name="Quizzes and exams" /><RBar dataKey="code_runs" stackId="a" fill="#f59e0b" name="Coding runs" /><RBar dataKey="projects" stackId="a" fill="#ec4899" name="Projects" /><RBar dataKey="tutor" stackId="a" fill="#8b5cf6" name="Tutor questions" /></BarChart></ChartCard>
    <div className="grid md:grid-cols-2 gap-4">
      <ChartCard title="Skill mastery (from real test results)" empty={d.skills.every(x => x.score == null) && "Take quizzes, solve exercises and submit projects to build your skill profile."} h={260}>
        <RadarChart data={d.skills.map(x => ({ skill: x.skill, score: x.score ?? 0 }))}><PolarGrid stroke="#1e2d52" /><PolarAngleAxis dataKey="skill" tick={{ fill: "#94a3b8", fontSize: 12 }} /><PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} /><Radar dataKey="score" stroke="#8b5cf6" fill="#8b5cf6" fillOpacity={0.4} /><Tooltip {...TIP} formatter={v => [v + "%", "Mastery"]} /></RadarChart></ChartCard>
      <Card><h2 className="font-semibold mb-2">What the skills are based on</h2>{d.skills.map(x => <p key={x.skill} className="text-sm mb-1"><b>{x.skill}: {x.score == null ? "no data yet" : x.score + "%"}</b><br /><span className="text-slate-400">{x.evidence}</span></p>)}</Card></div>
    <ChartCard title="Test score history (quizzes and exams)" empty={d.history.length === 0 && "No tests taken yet."}>
      <LineChart data={d.history}><CartesianGrid stroke="#1e2d52" vertical={false} /><XAxis dataKey="n" {...AX} /><YAxis domain={[0, 100]} {...AX} /><Tooltip {...TIP} labelFormatter={n => { const h = d.history[n - 1]; return h ? `${h.title} · ${h.date}` : n; }} formatter={v => [v + "%", "Score"]} /><ReferenceLine y={70} stroke="#f59e0b" strokeDasharray="4 4" label={{ value: "pass 70", fill: "#f59e0b", fontSize: 11, position: "insideTopRight" }} /><Line dataKey="score" stroke="#22c55e" strokeWidth={2} dot={{ r: 3 }} /></LineChart></ChartCard>
    <Card><div className="flex justify-between flex-wrap gap-2 mb-1"><h2 className="font-semibold">Level completion</h2><div className="flex gap-3 text-xs text-slate-400"><span><i className="inline-block w-2.5 h-2.5 rounded-sm bg-green-500 mr-1" />Complete</span><span><i className="inline-block w-2.5 h-2.5 rounded-sm bg-indigo-500 mr-1" />In progress</span><span><i className="inline-block w-2.5 h-2.5 rounded-sm bg-slate-600 mr-1" />Not started</span></div></div>
      <div className="overflow-x-auto"><div style={{ height: 300, minWidth: 640 }}><LevelsChart levels={d.levels} /></div></div></Card>
    <Card><div className="flex justify-between flex-wrap gap-2 mb-1"><h2 className="font-semibold">Project scores</h2><div className="flex gap-3 text-xs text-slate-400"><span><i className="inline-block w-2.5 h-2.5 rounded-sm bg-green-500 mr-1" />Passed (70+)</span><span><i className="inline-block w-2.5 h-2.5 rounded-sm bg-amber-500 mr-1" />Below 70</span><span><i className="inline-block w-2.5 h-2.5 rounded-sm bg-slate-600 mr-1" />Not started</span></div></div>
      <div className="overflow-x-auto"><div style={{ height: 470, minWidth: 700 }}><ProjectsChart projects={d.projects} /></div></div></Card>
    <InsightPanels d={d} go={go} openLesson={openLesson} openQuiz={openQuiz} /></div>;
}
export function AchievementsView({ d }) {
  const n = d.badges.filter(b => b.earned).length;
  return <div className="space-y-4 max-w-4xl"><h1 className="text-2xl font-bold">Achievements</h1>
    <Card><div className="flex justify-between flex-wrap gap-2"><div><div className="text-xl font-bold">Level {d.xp_level}</div><div className="text-sm text-slate-400">{d.xp} XP total · {200 - d.xp_into_level} XP to the next level</div></div><div className="text-sm text-slate-400 self-end">{n}/{d.badges.length} badges earned</div></div>
      <div className="h-2 rounded bg-slate-800 overflow-hidden mt-3"><div className="h-full bg-purple-500" style={{ width: d.xp_into_level / 2 + "%" }} /></div>
      <p className="text-xs text-slate-500 mt-2">XP comes from real work: 20 per lesson, 50 per level exam, 15 per coding exercise, 100 per passed project.</p></Card>
    <div className="grid sm:grid-cols-2 md:grid-cols-3 gap-3">{d.badges.map(b => <Card key={b.id} className={b.earned ? "" : "opacity-45"}><div className="text-2xl">{b.earned ? "🏅" : "🔒"}</div><div className="font-semibold">{b.title}</div><div className="text-sm text-slate-400">{b.desc}</div></Card>)}</div></div>;
}
function MyProgress({ go, openLesson, openQuiz }) { const s = useProgress(); return <State s={s}>{d => <ProgressView d={d} go={go} openLesson={openLesson} openQuiz={openQuiz} />}</State>; }
function Achievements() { const s = useProgress(); return <State s={s}>{d => <AchievementsView d={d} />}</State>; }

export function AssessmentsView({ d, open }) {
  const chip = { passed: ["✓ Passed", "text-green-400"], failed: ["Not passed", "text-red-400"], not_taken: ["Not taken", "text-slate-400"], no_quiz: ["No quiz yet", "text-slate-500"] };
  const when = r => r.next_review_days == null ? "" : r.due ? " · revision due" : ` · next review in ${r.next_review_days} day(s)`;
  return <div className="space-y-4 max-w-4xl"><h1 className="text-2xl font-bold">Quizzes & Exams</h1>
    <Card><h2 className="font-semibold">🔁 Revision due ({d.due.length})</h2><p className="text-xs text-slate-500 mb-2">Topics you passed come back after {d.intervals.join(", ")} days, so you do not forget them. Pass again to move to the next interval; fail and the topic starts over.</p>
      {d.due.length === 0 && <p className="text-sm text-slate-400">Nothing is due right now.</p>}
      {d.due.map(r => <div key={r.id} className="flex justify-between items-center gap-2 py-1.5 border-t border-slate-800 first:border-0"><span className="text-sm">{r.title} <span className="text-slate-500">· {r.level}{r.overdue_days > 0 && ` · ${r.overdue_days} day(s) overdue`}</span></span><button onClick={() => open("lesson_id=" + r.id)} className="rounded-lg bg-amber-500/90 hover:bg-amber-400 text-slate-900 px-3 py-1 text-sm">Review</button></div>)}</Card>
    {d.levels.map(l => <Card key={l.id} className={l.locked ? "opacity-50" : ""}><div className="flex justify-between flex-wrap gap-2"><h2 className="font-semibold">{l.locked && "🔒 "}{l.title}</h2><span className="text-xs text-slate-500">{l.done}/{l.total} lessons done</span></div>
      {l.exam.available && <div className="flex justify-between items-center gap-2 my-2 rounded-lg bg-indigo-500/10 border border-indigo-500/20 px-3 py-2"><span className="text-sm">🎓 Level exam: {l.exam.passed ? <span className="text-green-400">✓ Passed (best {l.exam.best}%)</span> : l.exam.attempts ? <span className="text-red-400">Not passed (best {l.exam.best}%)</span> : "not taken"}</span>
        {l.locked ? null : l.exam.ready ? <button onClick={() => open("level_id=" + l.id)} className="rounded-lg bg-blue-600 hover:bg-blue-500 px-3 py-1 text-sm">{l.exam.attempts ? "Retake exam" : "Take exam"}</button> : <span className="text-xs text-slate-500">finish all lessons first</span>}</div>}
      {l.lessons.map(r => <div key={r.id} className="flex justify-between items-center gap-2 py-1.5 border-t border-slate-800"><div className="text-sm"><div>{r.title}</div><div className={"text-xs " + chip[r.status][1]}>{chip[r.status][0]}{r.best != null && ` · best ${r.best}%`}{r.attempts > 0 && ` · ${r.attempts} attempt(s)`}<span className="text-slate-500">{when(r)}</span></div></div>
        {r.has_quiz && !l.locked ? <button onClick={() => open("lesson_id=" + r.id)} className={"rounded-lg px-3 py-1 text-sm " + (r.due ? "bg-amber-500/90 text-slate-900" : r.attempts ? "border border-slate-600" : "bg-blue-600")}>{r.due ? "Review" : r.attempts ? "Retake" : "Take quiz"}</button> : null}</div>)}</Card>)}</div>;
}
function Assessments({ open }) { const [s] = useLoad(() => api("/assessments"), []); return <State s={s}>{d => <AssessmentsView d={d} open={open} />}</State>; }

const OUTCOMES = ["Write Python, NumPy and Pandas code for data work", "Use the math behind neural networks: vectors, derivatives, probability", "Build and evaluate classic machine learning models", "Understand how a neural network computes its output", "Train networks properly: backpropagation, optimizers, regularization", "Build models in PyTorch and Keras", "Classify images with CNNs and transfer learning", "Model text and time series with RNNs, LSTMs and GRUs", "Understand attention and Transformers", "Generate images with autoencoders, GANs and diffusion", "Work with LLMs: fine-tuning, LoRA and quantization", "Ship, monitor and research real deep learning systems"];
export function RoadmapView({ rm, ps, go }) {
  const proj = Object.fromEntries(ps.map(p => [p.level, p]));
  const complete = l => l.done === l.total && (!l.exam.available || l.exam.passed);
  const cur = rm.find(l => !l.locked && !complete(l)); const total = rm.reduce((a, l) => a + l.total, 0), done = rm.reduce((a, l) => a + l.done, 0);
  const Chip = ({ ok, children }) => <span className={"text-xs rounded-full px-2 py-0.5 border " + (ok ? "border-green-500/40 text-green-400" : "border-slate-700 text-slate-400")}>{children}</span>;
  return <div className="max-w-3xl"><h1 className="text-2xl font-bold">Learning Roadmap</h1><p className="text-sm text-slate-400 mb-3">Your path from zero to deep learning engineer: 12 levels, each ending with an exam and a project.</p>
    <Card className="mb-5"><div className="flex justify-between text-sm"><span>{cur ? <>You are here: <b>{cur.title}</b></> : "🎉 You finished every level!"}</span><span className="text-slate-400">{done}/{total} lessons</span></div><div className="mt-2"><Bar v={100 * done / total} /></div></Card>
    <div className="relative pl-12"><div className="absolute left-4 top-2 bottom-2 w-px bg-slate-800" />
      {rm.map(l => { const c = complete(l), isCur = cur && cur.id === l.id, p = proj[l.title];
        return <div key={l.id} className="relative mb-4"><div className={"absolute -left-12 top-3 w-9 h-9 rounded-full flex items-center justify-center text-sm font-bold " + (c ? "bg-green-600" : isCur ? "bg-blue-600 ring-4 ring-blue-500/30" : l.locked ? "bg-slate-800" : "bg-slate-800 border border-slate-600")}>{c ? "✓" : isCur ? "▶" : l.locked ? "🔒" : l.idx}</div>
          <Card className={l.locked ? "opacity-60" : isCur ? "border-blue-500/50" : ""}><div className="flex justify-between gap-2 flex-wrap"><h2 className="font-semibold">{l.title}</h2>{!l.locked && <button onClick={() => go(l.idx)} className="text-sm text-blue-400 hover:underline">Open course →</button>}</div>
            <p className="text-sm text-slate-400">{OUTCOMES[l.idx]}</p><div className="my-2"><Bar v={100 * l.done / l.total} /></div>
            <div className="flex gap-2 flex-wrap"><Chip ok={l.done === l.total}>📘 {l.done}/{l.total} lessons</Chip>
              {l.exam.available && <Chip ok={l.exam.passed}>🎓 Exam: {l.exam.passed ? "passed" : l.exam.ready ? "ready" : "after lessons"}</Chip>}
              {p && <Chip ok={p.passed}>📦 Project: {p.passed ? p.best + "/100 ✓" : p.unlocked ? "ready to start" : "locked"}</Chip>}</div></Card></div>; })}</div></div>;
}
function RoadmapPath({ go }) { const [s] = useLoad(() => Promise.all([api("/roadmap"), api("/projects")]), []); return <State s={s}>{([rm, ps]) => <RoadmapView rm={rm} ps={ps} go={go} />}</State>; }

export function AccountCard({ me, setMe }) {
  const [f, setF] = useState({ email: "", password: "", name: "" }), [msg, setMsg] = useState(""), [busy, setBusy] = useState(false), [sure, setSure] = useState(false);
  const set = k => e => setF({ ...f, [k]: e.target.value });
  const run = async fn => { setBusy(true); setMsg(""); try { await fn(); } catch (e) { setMsg(e.message); } setBusy(false); };
  const inp = "w-full mt-1 mb-2 rounded-lg bg-slate-900 border border-slate-700 px-3 py-2 text-sm";
  if (!me) return null;
  if (me.kind === "owner") return <Card><h2 className="font-semibold">Account</h2><p className="text-sm text-slate-400">You are using the local version. Your progress is saved on this computer, and no sign-in is needed.</p></Card>;
  if (me.kind === "guest") return <Card><h2 className="font-semibold">Keep your progress</h2><p className="text-sm text-slate-400 mb-2">You are a guest. Create a free account to keep your progress and open it on any device. Everything you did so far is kept.</p>
    <form onSubmit={e => { e.preventDefault(); run(async () => setMe((await post("/auth/register", f)).user)); }}>
      <input className={inp} placeholder="Your name (optional)" value={f.name} onChange={set("name")} /><input className={inp} type="email" placeholder="Email" value={f.email} onChange={set("email")} required />
      <input className={inp} type="password" placeholder="Password (8 characters or more)" value={f.password} onChange={set("password")} required />
      <button disabled={busy} className="rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 px-4 py-2">Create account</button></form>
    {msg && <p className="text-sm text-red-400 mt-2">{msg}</p>}
    <div className="border-t border-slate-800 mt-4 pt-3"><button onClick={() => setSure(true)} className="text-sm text-slate-400 underline">Delete my guest data</button>
      {sure && <p className="text-sm mt-2">This removes all your progress for good. <button onClick={() => run(async () => { await api("/auth/account", { method: "DELETE" }); setMe(null); })} className="text-red-400 underline">Yes, delete everything</button> · <button onClick={() => setSure(false)} className="underline">Cancel</button></p>}</div></Card>;
  return <Card><h2 className="font-semibold">Account</h2><p className="text-sm text-slate-400">Signed in as <b className="text-slate-200">{me.email}</b></p>
    <div className="flex gap-3 mt-3 flex-wrap"><button disabled={busy} onClick={() => run(async () => { await post("/auth/logout", {}); setMe(null); })} className="rounded-xl border border-slate-600 px-4 py-2 text-sm">Sign out</button>
      <button onClick={() => setSure(true)} className="text-sm text-slate-400 underline">Delete my account and data</button></div>
    {sure && <p className="text-sm mt-3">This removes your account and all your progress for good. <button onClick={() => run(async () => { await api("/auth/account", { method: "DELETE" }); setMe(null); })} className="text-red-400 underline">Yes, delete everything</button> · <button onClick={() => setSure(false)} className="underline">Cancel</button></p>}
    {msg && <p className="text-sm text-red-400 mt-2">{msg}</p>}</Card>;
}
export function AuthScreen({ onAuth }) {
  const [tab, setTab] = useState("signin"), [f, setF] = useState({ email: "", password: "", name: "" }), [busy, setBusy] = useState(false), [err, setErr] = useState("");
  const set = k => e => setF({ ...f, [k]: e.target.value });
  const go = async (path, body) => { setBusy(true); setErr(""); try { onAuth((await post(path, body)).user); } catch (e) { setErr(e.message); setBusy(false); } };
  const inp = "w-full mt-1 mb-3 rounded-lg bg-slate-900 border border-slate-700 px-3 py-2";
  return <div className="min-h-screen flex items-center justify-center p-4"><div className="w-full max-w-md space-y-4">
    <div className="text-center"><img src="/tutor-bot.png" alt="" className="w-24 h-24 mx-auto" /><h1 className="text-3xl font-bold">DeepLearn Academy</h1>
      <p className="text-slate-400 mt-1">Learn deep learning from zero to advanced, with lessons, quizzes, coding practice, projects and an AI tutor.</p></div>
    <Card><button disabled={busy} onClick={() => go("/auth/guest", {})} className="w-full rounded-xl bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 disabled:opacity-50 py-3 font-semibold">▶ Try it as a guest</button>
      <p className="text-xs text-slate-500 mt-2 text-center">No sign-up needed. You can create an account later and keep everything you did.</p></Card>
    <Card><div className="flex gap-2 mb-3">{[["signin", "Sign in"], ["signup", "Create account"]].map(([k, t]) => <button key={k} onClick={() => { setTab(k); setErr(""); }} className={"flex-1 rounded-lg py-1.5 text-sm border " + (tab === k ? "bg-blue-600 border-blue-600" : "border-slate-700 hover:bg-slate-800")}>{t}</button>)}</div>
      <form onSubmit={e => { e.preventDefault(); go(tab === "signin" ? "/auth/login" : "/auth/register", f); }}>
        {tab === "signup" && <><label className="text-sm text-slate-400">Your name (optional)</label><input className={inp} value={f.name} onChange={set("name")} /></>}
        <label className="text-sm text-slate-400">Email</label><input className={inp} type="email" value={f.email} onChange={set("email")} required />
        <label className="text-sm text-slate-400">Password</label><input className={inp} type="password" value={f.password} onChange={set("password")} required placeholder={tab === "signup" ? "8 characters or more" : ""} />
        <button disabled={busy} className="w-full rounded-xl border border-blue-500/60 text-blue-300 hover:bg-blue-500/10 disabled:opacity-50 py-2">{tab === "signin" ? "Sign in" : "Create account"}</button></form>
      {err && <p className="text-sm text-red-400 mt-3">{err}</p>}</Card>
    <p className="text-xs text-slate-500 text-center px-2">Privacy: we store your learning progress, and your email and a scrambled (hashed) password if you create an account. You can delete everything any time in Settings. Lessons and quizzes are written with the help of AI and can contain mistakes.</p></div></div>;
}
function SettingsPage({ me, setMe }) {
  const [name, setName] = useState(me ? me.name : ""); const [msg, setMsg] = useState("");
  return <div className="max-w-md space-y-3"><h1 className="text-2xl font-bold">Settings</h1><Card><label className="text-sm text-slate-400">Your name</label>
    <input value={name} onChange={e => setName(e.target.value)} className="w-full mt-1 rounded-lg bg-slate-900 border border-slate-700 px-3 py-2" />
    <button onClick={async () => { try { await api("/profile", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }) }); setMsg("Saved ✓"); if (setMe && me) setMe({ ...me, name }); } catch (e) { setMsg(e.message); } }} className="mt-3 rounded-xl bg-blue-600 px-4 py-2">Save</button><p className="text-sm mt-2 text-slate-400">{msg}</p></Card><AccountCard me={me} setMe={setMe} /></div>;
}

function Shell({ me, setMe }) {
  const [page, setPage] = useState("dashboard"); const [lesson, setLesson] = useState(null);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const openLesson = id => { setLesson(id); setPage("lesson"); };
  const [cfg, setCfg] = useState({ code_execution: true });
  useEffect(() => { api("/config").then(setCfg).catch(() => {}); }, []);
  const [courseFocus, setCourseFocus] = useState(0);
  const [lessonTitle, setLessonTitle] = useState("");
  const [tutorCtx, setTutorCtx] = useState(null); const openTutor = c => { setTutorCtx(c); setPage("tutor"); };
  const [quiz, setQuiz] = useState(null); const openQuiz = (q, from) => { setQuiz({ q, k: Date.now(), from: from || "courses" }); setPage("quiz"); };
const nav = p => { setLesson(null); setPage(p); setMobileNavOpen(false); };  return <div className="min-h-screen md:flex">
    <aside className="shrink-0 border-r border-slate-800 bg-slate-950 p-3 md:w-60 md:min-h-screen">
      <div className="flex items-center justify-between">
        <div className="font-bold text-lg px-2 py-3">🧠 DeepLearn Academy</div>

        <button
          className="md:hidden rounded-lg border border-slate-700 px-3 py-2 text-slate-200"
          onClick={() => setMobileNavOpen(v => !v)}
          aria-label="Toggle navigation"
        >
          {mobileNavOpen ? "✕" : "☰"}
        </button>
      </div>

      <nav className={`${mobileNavOpen ? "flex" : "hidden"} md:flex md:flex-col flex-col gap-1 mt-2`}>
        {NAV.map(([k, label, Icon, phase]) => {
          const live = ["dashboard", "roadmap", "courses", "exams", "lab", "tutor", "projects", "portfolio", "progress", "achievements", "settings"].includes(k);

          return (
            <button
              key={k}
              disabled={!live}
              onClick={() => nav(k)}
              className={"flex items-center gap-2 w-full whitespace-nowrap rounded-lg px-3 py-2 text-sm " +
                (page === k || (k === "courses" && page === "lesson")
                  ? "bg-blue-600/20 text-blue-300"
                  : live ? "hover:bg-slate-800" : "text-slate-600")}
            >
              <Icon size={16} />
              {label}
              {!live && phase && <span className="ml-auto text-[10px]">P{phase}</span>}
            </button>
          );
        })}
      </nav>

      <div className="hidden md:block mt-6 px-2 text-xs text-slate-400">
        <div className="font-semibold text-slate-200 text-sm">{me.name}</div>
        <div>{me.kind === "guest" ? "Guest · progress is tied to this browser" : me.kind === "owner" ? "Local mode" : me.email}</div>
        {me.kind === "guest" && (
          <button onClick={() => nav("settings")} className="mt-1 text-blue-400 underline text-left">
            Create an account to keep your progress
          </button>
        )}
      </div>
    </aside>
    <main className="min-w-0 w-full flex-1 p-3 sm:p-4 md:p-8 pb-28 overflow-x-hidden">{page === "dashboard" && <Dashboard open={openLesson} />}{page === "roadmap" && <RoadmapPath go={i => { setCourseFocus(i); setPage("courses"); }} />}{page === "courses" && <Courses open={openLesson} exam={openQuiz} focus={courseFocus} />}{page === "exams" && <Assessments open={q => openQuiz(q, "exams")} />}{page === "lesson" && <Lesson id={lesson} quiz={openQuiz} ask={openTutor} report={setLessonTitle} back={() => nav("courses")} />}{page === "quiz" && <Quiz key={quiz.k} q={quiz.q} retry={() => openQuiz(quiz.q, quiz.from)} back={() => nav(quiz.from)} />}{page === "lab" && <Lab cfg={cfg} />}{page === "progress" && <MyProgress go={nav} openLesson={openLesson} openQuiz={q => openQuiz(q, "progress")} />}{page === "achievements" && <Achievements />}{page === "tutor" && <Tutor ctx={tutorCtx} setCtx={setTutorCtx} />}{page === "projects" && <Projects cfg={cfg} />}{page === "portfolio" && <Portfolio />}{page === "settings" && <SettingsPage me={me} setMe={setMe} />}</main>
    {page !== "tutor" && <div className="tutor-fab-wrap"><span className="tutor-tip">Ask AI Tutor</span><div className="tutor-shadow" />
      <button aria-label="Open AI Tutor" className="tutor-fab" onClick={() => { setTutorCtx(page === "lesson" && lesson ? { id: lesson, title: lessonTitle || "this lesson" } : null); setPage("tutor"); }}><img src="/tutor-bot.png" alt="" draggable="false" /></button></div>}</div>;
}

export default function App() {
  const [me, setMe] = useState(undefined);   // undefined = still checking, null = signed out
  useEffect(() => {
    api("/auth/me").then(d => setMe(d.authenticated ? d.user : null)).catch(() => setMe(null));
    const out = () => setMe(null); window.addEventListener("auth-required", out); return () => window.removeEventListener("auth-required", out);
  }, []);
  if (me === undefined) return <div className="p-8 text-slate-400">Loading…</div>;
  if (me === null) return <AuthScreen onAuth={setMe} />;
  return <Shell key={me.id} me={me} setMe={setMe} />;
}
