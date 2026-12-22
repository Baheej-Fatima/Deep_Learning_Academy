// Runs the visitor's Python (Pyodide = Python compiled to WebAssembly) inside a Web Worker.
// The code runs in the visitor's own browser: never on your server, and it cannot freeze the page.
// The version is pinned on purpose. Pyodide and NumPy are downloaded once from the jsDelivr CDN and then cached by the browser.
const BASE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";
// Same rules as the server-side runner: run the student's code, then evaluate every test expression.
// (No backslashes in here, because this Python sits inside a JavaScript template string.)
const HARNESS = `
import sys, io, json, traceback
def _dla_run(code, tests_json):
    tests = json.loads(tests_json)
    out = io.StringIO(); old = sys.stdout; sys.stdout = out
    ns = {"__name__": "__main__"}; err = ""; res = []
    try:
        exec("import numpy as np", ns)
        exec(compile(code, "main.py", "exec"), ns)
    except BaseException as e:
        frames = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == "main.py"]
        err = chr(10).join(["Traceback (most recent call last):"] + [x.rstrip() for x in traceback.format_list(frames)] + [x.rstrip() for x in traceback.format_exception_only(type(e), e)])
    finally:
        sys.stdout = old
    if not err:
        for t in tests:
            try:
                ok = bool(eval(t, ns))
            except BaseException as e:
                ok = False
                t = t + "  -> " + type(e).__name__ + ": " + str(e)[:80]
            res.append([t, ok])
    return json.dumps({"tests": res, "stdout": out.getvalue()[-2000:], "stderr": err[-1500:]})
`;

const ready = (async () => {
  const py = await loadPyodide({ indexURL: BASE });
  await py.loadPackage("numpy");
  py.runPython(HARNESS);
  return py.globals.get("_dla_run");
})();
ready.then(() => self.postMessage({ type: "ready" }), e => self.postMessage({ type: "error", message: String(e) }));

self.onmessage = async e => {
  const { id, code, tests } = e.data;
  try { const run = await ready; self.postMessage({ id, result: JSON.parse(run(code, JSON.stringify(tests))) }); }
  catch (err) { self.postMessage({ id, result: { tests: [], stdout: "", stderr: "Could not run the code: " + err } }); }
};
