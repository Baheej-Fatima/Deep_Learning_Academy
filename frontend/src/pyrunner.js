// Starts the Python worker once, runs code in it, and restarts it if the code takes too long (for example an infinite loop).
let worker = null, ready = null;

function start() {
  const w = worker = new Worker("/pyodide-worker.js", {
    type: "module"
  });
  ready = new Promise((resolve, reject) => {
    w.addEventListener("message", function on(e) {
      if (e.data && e.data.type === "ready") { w.removeEventListener("message", on); resolve(); }
      else if (e.data && e.data.type === "error") reject(new Error("Python could not start: " + e.data.message));
    });
    w.addEventListener("error", () => reject(new Error("Python could not start. Please check your internet connection and try again.")));
  });
  ready.catch(() => { if (worker === w) worker = null; });   // a failed start can be retried
}

export function warmUp() { if (!worker) start(); return ready; }

export async function runPython(code, tests, timeoutMs = 10000) {
  await warmUp();
  const w = worker;
  return new Promise(resolve => {
    const id = Math.random().toString(36).slice(2);
    const timer = setTimeout(() => { w.terminate(); if (worker === w) worker = null; resolve({ timeout: true, tests: [], stdout: "", stderr: "" }); }, timeoutMs);
    w.addEventListener("message", function on(e) {
      if (e.data && e.data.id === id) { clearTimeout(timer); w.removeEventListener("message", on); resolve(e.data.result); }
    });
    w.postMessage({ id, code, tests });
  });
}
