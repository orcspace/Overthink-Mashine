/** React DOM integration against the actual FastAPI server.
 * Requires build + npm install. No mock API or private model weights.
 */
import { spawn } from "node:child_process";
import { mkdtemp, readFile, rm, readdir } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { setTimeout as sleep } from "node:timers/promises";
import assert from "node:assert/strict";
import { JSDOM, VirtualConsole } from "jsdom";
import {
  getByRole,
  getAllByRole,
  getByText,
  getAllByText,
  fireEvent,
  waitFor,
} from "@testing-library/dom";
const frontend = path.dirname(fileURLToPath(import.meta.url));
const root = path.dirname(frontend);
const temp = await mkdtemp(path.join(os.tmpdir(), "overthink-dom-"));
const BASE = "http://127.0.0.1:8767";
let serverLog = "";
const server = spawn(
  "python",
  [
    "-m",
    "overthink.cli",
    "serve",
    "--port",
    "8767",
    "--data-dir",
    path.join(temp, "data"),
  ],
  { cwd: root },
);
server.stdout.on("data", (x) => (serverLog += x));
server.stderr.on("data", (x) => (serverLog += x));
let dom;
try {
  let ok = false;
  for (let i = 0; i < 80; i++) {
    try {
      if ((await fetch(BASE + "/api/health")).ok) {
        ok = true;
        break;
      }
    } catch {}
    await sleep(125);
  }
  assert.ok(ok, "backend did not start");
  const html = await (await fetch(BASE)).text();
  const scripts = await readdir(path.join(frontend, "dist", "assets"));
  const script = scripts.find((f) => f.endsWith(".js"));
  assert.ok(script);
  const errors = [];
  const vc = new VirtualConsole();
  vc.on("jsdomError", (err) => errors.push(err.message));
  dom = new JSDOM(html, {
    url: BASE,
    runScripts: "outside-only",
    pretendToBeVisual: true,
    virtualConsole: vc,
  });
  const w = dom.window;
  w.fetch = (input, init) => fetch(new URL(input, BASE).toString(), init);
  w.Headers = Headers;
  w.Request = Request;
  w.Response = Response;
  w.HTMLElement.prototype.scrollIntoView = function () {};
  w.eval(await readFile(path.join(frontend, "dist", "assets", script), "utf8"));
  const b = w.document.body;
  const button = (name) => getByRole(b, "button", { name, exact: true });
  const click = (name) => fireEvent.click(button(name));
  const change = (element, value) =>
    fireEvent.change(element, { target: { value } });
  const wait = async (fn) =>
    waitFor(fn, { container: b, timeout: 15000, interval: 50 });
  const heading = (name) => getByRole(b, "heading", { name, exact: true });
  const text = (s) => getByText(b, s, { exact: true });
  await wait(() => text("Local API"));
  click("Create demo");
  await wait(() => heading("Lumi • Tiny model fixture"));
  let select = getByRole(b, "combobox", { name: "Active model" });
  const original = select.value;
  assert.ok(original);
  fireEvent.click(
    getAllByRole(b, "button", { name: "Architecture", exact: true })[0],
  );
  await wait(() => heading("Computational structure"));
  assert.ok(getAllByText(b, /inferred/i).length);
  click("Edit decoder layers");
  await wait(()=>heading("Visual decoder surgery"));
  change(getByRole(b,"combobox",{name:"Layer action"}),"layer_clone");
  change(getByRole(b,"combobox",{name:"Insert at position"}),"1");
  click("Preview layer change");
  await wait(()=>getByText(b,"PROPOSED STACK · 2 LAYERS",{exact:true}));
  click("Queue layer change");
  await wait(()=>button("Dry run"));
  click("Dry run");
  await wait(()=>text("SERVER-VALIDATED GRAPH PLAN"));
  await wait(()=>text("Runtime adapter required"));
  click("Clear all");
  click("Tensor explorer");
  await wait(() => heading("Tensor inspector"));
  await wait(() => heading("Weight distribution"));
  const name = "model.layers.0.mlp.gate_proj.weight";
  change(getByRole(b, "textbox", { name: "Search tensors" }), "gate_proj");
  await wait(() => button(name));
  click(name);
  await wait(() => heading(name));
  await wait(() => heading("Weight distribution"));
  click("Modify");
  await wait(() => heading("Construct an operation"));
  const factor = getByRole(b, "spinbutton", { name: "Scale factor" });
  fireEvent.input(factor, { target: { value: "2" } });
  click("Add to transaction");
  await wait(() => button("Dry run"));
  click("Dry run");
  await wait(() => text("Plan received"));
  const derivativeInput = getByRole(b, "textbox", {
    name: "Derivative checkpoint name",
  });
  fireEvent.input(derivativeInput, {
    target: { value: "UI smoke derivative" },
  });
  click("Apply to new checkpoint");
  await wait(() => heading("Version history"));
  const candidate = getByRole(b, "combobox", { name: "Active model" }).value;
  assert.ok(candidate && candidate !== original);
  click("Compare");
  await wait(() => heading("Compare checkpoints"));
  change(getByRole(b, "combobox", { name: "Baseline checkpoint" }), original);
  change(getByRole(b, "combobox", { name: "Candidate checkpoint" }), candidate);
  await wait(() => {
    assert.ok(!button("Compare checkpoints").disabled);
  });
  click("Compare checkpoints");
  await wait(() => heading("Architecture differences"));
  await wait(() => heading("Sampled numerical differences"));
  await wait(()=>heading("Tensor delta inspector"));
  change(getByRole(b,"combobox",{name:"Common tensor"}),name);
  click("Read tensor delta");
  await wait(()=>getByRole(b,"columnheader",{name:"Candidate − baseline"}));
  click("Validation");
  await wait(() => heading("Checkpoint comparison completed"));
  click("Agent API");
  await wait(() => heading("Live API capabilities"));
  // Confirm backend mutation really occurred and changed the requested tensor.
  const models = await (await fetch(BASE + "/api/models")).json();
  assert.equal(models.models.length, 2);
  const before = await (
    await fetch(
      BASE +
        "/api/models/" +
        original +
        "/tensor?name=" +
        encodeURIComponent(name),
    )
  ).json();
  const after = await (
    await fetch(
      BASE +
        "/api/models/" +
        candidate +
        "/tensor?name=" +
        encodeURIComponent(name),
    )
  ).json();
  for (let i = 0; i < before.values.length; i++)
    assert.ok(
      Math.abs(after.values[i] - before.values[i] * 2) < 1e-6,
      "scale operation failed",
    );
  const diff = await (
    await fetch(BASE + "/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ base_id: original, other_id: candidate }),
    })
  ).json();
  assert.ok(diff.changed.length || diff.numeric.some((x) => x.max_abs > 0));
  assert.deepEqual(errors, []);
  console.log(
    "PASS: production React DOM + real FastAPI: demo → architecture → visual clone plan → tensor sample → scale plan → apply → history → compare + tensor delta → validation → API, exactly two model files and every sampled weight scaled by 2.",
  );
} catch (e) {
  console.error(e);
  if (dom) console.error(dom.window.document.body.textContent.slice(0, 3000));
  console.error(serverLog);
  process.exitCode = 1;
} finally {
  if (dom) dom.window.close();
  server.kill("SIGTERM");
  await sleep(200);
  await rm(temp, { recursive: true, force: true });
}
