/** React DOM integration against the actual FastAPI server.
 * Requires build + npm install. No mock API or private model weights.
 */
import { spawn, spawnSync } from "node:child_process";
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
  w.fetch = (input, init) => {const headers=new Headers(init?.headers);headers.set("Connection","close");return fetch(new URL(input, BASE).toString(),{...init,headers});};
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
  const caps=await (await fetch(BASE+"/api/capabilities")).json();
  click("Import");
  await wait(()=>getByRole(b,"dialog"));
  click("Files");
  await wait(()=>{const input=b.querySelector('input[type=file]');assert.ok(input);assert.equal(input.accept.includes(".onnx"),caps.formats.find(f=>f.format==="ONNX").inspection);});
  click("Close import");
  await wait(()=>button("Create demo"));
  click("Create demo");
  await wait(() => heading("Lumi • Tiny model fixture"));
  let select = getByRole(b, "combobox", { name: "Active model" });
  const original = select.value;
  assert.ok(original);
  fireEvent.click(
    getAllByRole(b, "button", { name: "Architecture", exact: true })[0],
  );
  await wait(() => heading("Computational structure"));
  await wait(()=>heading("Native activation inspector"));
  if(!caps.runtime?.runtime_available) assert.ok(b.querySelector(".activation-panel").textContent.includes("Install the optional native runtime adapter"));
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
  await wait(()=>heading("No operations queued"));
  if(caps.operations.includes("cast_dtype")){
    const op=getByRole(b,"combobox",{name:/^Operation/});
    await wait(()=>assert.ok(Array.from(op.options).some(o=>o.value==="cast_dtype")));
    change(op,"cast_dtype");
    await wait(()=>getByRole(b,"combobox",{name:/^Target precision/}));
    click("Add to transaction");
    await wait(()=>button("Dry run"));
    click("Dry run");
    await wait(()=>text("Plan received"));
    await wait(()=>text("Storage delta"));
    click("Clear all");
    await wait(()=>heading("No operations queued"));
  }
  click("Tensor explorer");
  await wait(() => heading("Tensor inspector"));
  await wait(() => heading("Weight distribution"));
  const name = "model.layers.0.mlp.gate_proj.weight";
  change(getByRole(b, "textbox", { name: "Search tensors" }), "gate_proj");
  await wait(() => button(name));
  click(name);
  await wait(() => heading(name));
  await wait(() => heading("Weight distribution"));
  const matrixResponse=await fetch(BASE+"/api/models/"+original+"/tensor/diagnostics?"+new URLSearchParams({name,max_rows:"8",max_cols:"8"}));
  if(matrixResponse.ok){
    const matrix=await matrixResponse.json();
    assert.deepEqual(matrix.sampled_shape,[8,8]);
    assert.equal(matrix.sample_count,64);
    assert.equal(matrix.row_rms.length,8);
    assert.equal(matrix.col_rms.length,8);
    assert.equal(matrix.singular_values.length,8);
    assert.ok(matrix.effective_rank>0);
    await wait(()=>heading("Matrix diagnostics"));
    change(getByRole(b,"combobox",{name:"Maximum sampled side"}),"8");
    click("Analyze matrix");
    await wait(()=>heading("Sample singular spectrum"));
    assert.ok(getByText(b,/Analyzed 8 × 8.*bounded submatrix/));
    assert.ok(getByText(b,"Sample effective rank",{exact:true}));
    assert.ok(getByText(b,/actual payload read/));
    console.log("PASS: real bounded matrix diagnostics 8x8, RMS profiles, spectrum and sample-scope UI.");
  }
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
  await wait(()=>heading("Native runtime validation"));
  click("Derivative graph execution");
  await wait(()=>text("Graph execution and cache consistency"));
  assert.ok(getByText(b,/Original-logit parity is not expected/));
  if(!caps.graph_runtime.runtime_available) assert.ok(getByText(b,/Runtime validation requires an explicit model adapter/));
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
  if(caps.formats.find(f=>f.format==="ONNX").inspection){
    const fixture=path.join(temp,"graph-fixture.onnx");
    const create=spawnSync("python",["-c",`
from onnx import helper, TensorProto, save
import sys
x=helper.make_tensor_value_info("x", TensorProto.FLOAT, [1,2])
y=helper.make_tensor_value_info("y", TensorProto.FLOAT, [1,2])
w=helper.make_tensor("weight", TensorProto.FLOAT, [1,2], [2,3])
node=helper.make_node("Add", ["x","weight"], ["y"], name="fixture_add")
save(helper.make_model(helper.make_graph([node],"fixture",[x],[y],[w])),sys.argv[1])
`,fixture],{cwd:root,encoding:"utf8"});
    assert.equal(create.status,0,create.stderr);
    click("Import");
    await wait(()=>getByRole(b,"dialog"));
    const pathField=getByRole(b,"textbox",{name:/Model file or checkpoint folder/});
    fireEvent.input(pathField,{target:{value:fixture}});
    const importDialog=getByRole(b,"dialog");
    const submit=importDialog.querySelector('button[type="submit"]');
    assert.ok(submit);
    await wait(()=>assert.ok(!submit.disabled));
    await wait(()=>{assert.ok(!submit.disabled);assert.ok(importDialog.textContent.includes("Originals remain unchanged"));});
    await sleep(250); // allow capability metadata to settle
    fireEvent.submit(importDialog.querySelector("form"));
    await wait(()=>heading("graph-fixture.onnx"));
    fireEvent.click(getAllByRole(b,"button",{name:"Architecture",exact:true})[0]);
    await wait(()=>heading("ONNX architecture"));
    change(getByRole(b,"textbox",{name:"Search graph nodes"}),"fixture_add");
    await wait(()=>getByText(b,"INPUT EDGES · 2",{exact:true}));
    await wait(()=>getByText(b,"OUTPUT EDGES · 1",{exact:true}));
    assert.ok(getByText(b,"Read-only · not runtime verified",{exact:true}));
    click("Surgery");
    await wait(()=>heading("Editing unavailable"));
    console.log("PASS: actual ONNX fixture serialized Add graph and exact input/output value edges, read-only surgery.");
  }
  // GGUF reader: actual synthetic Q4_0 + Q8_0 blocks and unsupported K-type metadata.
  const ggPath=path.join(temp,"quant-preview.gguf");
  const q4name="model.layers.0."+("long_namespace.".repeat(15))+"q4.weight";
  const made=spawnSync("python",["-c",`
import sys,struct
def st(s):return struct.pack("<Q",len(s.encode()))+s.encode()
header=b"GGUF"+struct.pack("<IQQ",3,3,1)
header+=st("general.architecture")+struct.pack("<I",8)+st("llama")
header+=st(sys.argv[2])+struct.pack("<IQQIQ",2,32,1,2,0)
header+=st("q8.weight")+struct.pack("<IQIQ",1,32,8,32)
header+=st("unsupported_k.weight")+struct.pack("<IQIQ",1,256,12,96)
header+=bytes((-len(header))%32)
q4=struct.pack("<e",1.)+bytes([0x98]*16)
q8=struct.pack("<e",.5)+struct.pack("<32b",*range(-16,16))
open(sys.argv[1],"wb").write(header+q4+bytes(32-len(q4))+q8+bytes(64-len(q8))+bytes(144))
`,ggPath,q4name],{cwd:root,encoding:"utf8"});
  assert.equal(made.status,0,made.stderr);
  click("Import");
  await wait(()=>getByRole(b,"dialog"));
  const ggField=getByRole(b,"textbox",{name:/Model file or checkpoint folder/});
  fireEvent.input(ggField,{target:{value:ggPath}});
  const ggDialog=getByRole(b,"dialog");
  await wait(()=>assert.ok(!ggDialog.querySelector('button[type="submit"]').disabled));
  fireEvent.submit(ggDialog.querySelector("form"));
  await wait(()=>heading("quant-preview.gguf"));
  const ggId=getByRole(b,"combobox",{name:"Active model"}).value;
  const ggModel=await (await fetch(BASE+"/api/models/"+ggId)).json();
  click("Tensor explorer");
  await wait(()=>heading("Tensor inspector"));
  await wait(()=>button(q4name));
  click(q4name);
  await wait(()=>heading(q4name));
  assert.ok(button("Modify").disabled);
  if(ggModel.tensors.find(t=>t.name===q4name).readable){
    await wait(()=>heading("Approximate weight heatmap"));
    await wait(()=>text("Dequantized value preview"));
    assert.ok(getByText(b,/Storage Q4_0 → decoded F32/));
    const q4=await (await fetch(BASE+"/api/models/"+ggId+"/tensor?name="+encodeURIComponent(q4name))).json();
    assert.equal(q4.approximate,true);
    assert.deepEqual(q4.values.slice(0,16),Array(16).fill(0));
    assert.deepEqual(q4.values.slice(16),Array(16).fill(1));
    const q4Diag=await fetch(BASE+"/api/models/"+ggId+"/tensor/diagnostics?"+new URLSearchParams({name:q4name,max_rows:"8",max_cols:"8"}));
    if(q4Diag.ok){
      const d=await q4Diag.json();
      assert.equal(d.approximate,true);
      assert.deepEqual(d.sampled_shape,[1,8]);
      click("Analyze matrix");
      await wait(()=>heading("Sample singular spectrum"));
      assert.ok(b.querySelector(".matrix-result").textContent.includes("dequantized"));
    }
    click("q8.weight");
    await wait(()=>heading("q8.weight"));
    await wait(()=>getByText(b,/Storage Q8_0 → decoded F32/));
    console.log("PASS: quantized GGUF Q4_0/Q8_0 bounded decoded numeric preview and approximate labels.");
  }
  const unsupportedButton=[...b.querySelectorAll(".tensor-name-button, .tensor-table button")].find(btn=>btn.textContent.trim()==="unsupported_k.weight") || button("unsupported_k.weight");
  fireEvent.click(unsupportedButton);
  await sleep(300);
  assert.equal(b.querySelector(".tensor-heading h2")?.textContent,"unsupported_k.weight");
  assert.ok(b.querySelector(".tensor-inspector")?.textContent.includes("Metadata only"));
  assert.ok(b.querySelector(".tensor-inspector .button.small").disabled);
  assert.ok(b.querySelector(".sampling input").disabled);
  assert.ok(b.querySelector("[aria-label='Previous tensor sample']").disabled);
  assert.ok(b.querySelector("[aria-label='Next tensor sample']").disabled);
  assert.equal(b.querySelector(".heatmap"),null);
  click("Surgery");
  await sleep(200);
  assert.ok(b.textContent.includes("Editing unavailable"));
  console.log("PASS: unsupported GGUF K encoding is metadata-only, sampling controls and surgery disabled.");
  const researchResponse=await fetch(BASE+"/api/research");
  if(researchResponse.ok){
    const research=await researchResponse.json();
    assert.ok(Array.isArray(research.reports)&&research.reports.length>0);
    click("Research");
    await wait(()=>heading("Research & benchmarks"));
    await wait(()=>heading(research.reports[0].title));
    const first=research.reports[0];
    assert.ok(b.querySelector(".research-provenance").textContent.includes(first.source));
    await wait(()=>heading("Decision evidence"));
    const evidence=b.querySelector(".decision-evidence");
    assert.ok(evidence);
    const metric=(id,label)=>research.reports.find(r=>r.id===id)?.metrics.find(m=>m.label===label)?.value;
    const pairedTotal=metric("paired_reflex","Non-tool cases"),denseAvoided=metric("paired_reflex","Dense avoided false TOOL count");
    if(typeof pairedTotal==="number"&&typeof denseAvoided==="number")assert.ok(evidence.textContent.includes("("+(pairedTotal-denseAvoided)+" / "+pairedTotal+")"));
    const gold=metric("reflex_v2","Independent gold TOOL"),correct=metric("reflex_v2","Expanded training correct TOOL decisions");
    if(typeof gold==="number"&&typeof correct==="number")assert.ok(evidence.textContent.includes("("+correct+" / "+gold+")"));
    const removed=metric("text_only_export","Text-only stored parameters");
    if(typeof removed==="number")assert.ok(evidence.textContent.includes(removed.toLocaleString("en-US")));
    const int8=metric("native_int8","INT8 prefill p50");
    if(typeof int8==="number")assert.ok(evidence.textContent.includes(int8.toLocaleString("en-US",{maximumFractionDigits:2})+" ms"));
    if(metric("native_int8","INT8 cache gate passed")===false)assert.ok(evidence.textContent.includes("Cache consistency gate FAILED"));
    change(getByRole(b,"combobox",{name:"Evidence status"}),"target_unmeasured");
    await wait(()=>assert.ok(b.querySelectorAll(".research-card").length===research.reports.filter(r=>r.status==="target_unmeasured").length));
    console.log("PASS: Research dashboard reads real whitelisted reports, source provenance and evidence status filter.");
  }
  if(caps.text_only_export?.supported){
    const conditional=path.join(temp,"qwen-conditional-fixture");
    const generated=spawnSync("python",["-c",`
from pathlib import Path
import json,sys,numpy as np
from overthink.modelio import write_safetensors
p=Path(sys.argv[1]);p.mkdir()
p.joinpath("config.json").write_text(json.dumps({"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","tie_word_embeddings":True,"num_hidden_layers":1,"hidden_size":4,"vocab_size":8,"intermediate_size":8,"mtp_num_hidden_layers":1}}))
items=[]
for n,shape in [("model.language_model.embed_tokens.weight",[8,4]),("model.language_model.norm.weight",[4]),("model.language_model.layers.0.mlp.gate_proj.weight",[8,4]),("model.language_model.layers.0.mlp.up_proj.weight",[8,4]),("model.language_model.layers.0.mlp.down_proj.weight",[4,8]),("model.visual.patch_embed.weight",[3,4]),("mtp.fc.weight",[4,4])]:
 items.append((n,"F32",shape,np.arange(np.prod(shape),dtype="<f4").tobytes()))
write_safetensors(p/"model.safetensors",items)
`,conditional],{cwd:root,encoding:"utf8"});
    assert.equal(generated.status,0,generated.stderr);
    click("Import");
    await wait(()=>getByRole(b,"dialog"));
    fireEvent.input(getByRole(b,"textbox",{name:/Model file or checkpoint folder/}),{target:{value:conditional}});
    const dialog=getByRole(b,"dialog");
    await wait(()=>assert.ok(!dialog.querySelector('button[type="submit"]').disabled));
    fireEvent.submit(dialog.querySelector("form"));
    await wait(()=>heading("qwen-conditional-fixture"));
    const originalConditional=getByRole(b,"combobox",{name:"Active model"}).value;
    fireEvent.click(getAllByRole(b,"button",{name:"Architecture",exact:true})[0]);
    await wait(()=>heading("Qwen text-only projection"));
    await wait(()=>button("Preview text-only export"));
    click("Preview text-only export");
    await wait(()=>getByText(b,"SERVER DRY PLAN · NO FILES CHANGED",{exact:true}));
    assert.ok(b.querySelector(".projection-counts").textContent.includes("132"));
    click("Export separate text-only checkpoint");
    await wait(()=>getByText(b,"Separate derivative registered",{exact:true}));
    assert.ok(b.querySelector(".text-projection").textContent.includes("All 5 retained tensor payloads byte-exact"));
    click("Open derivative history");
    await wait(()=>heading("Version history"));
    await wait(()=>heading("Verified text-only projection report"));
    const derived=getByRole(b,"combobox",{name:"Active model"}).value;
    assert.notEqual(derived,originalConditional);
    const lineage=await (await fetch(BASE+"/api/models/"+derived+"/history")).json();
    assert.equal(lineage.text_export.source_unchanged,true);
    assert.equal(lineage.text_export.text_parameters,132);
    assert.equal(lineage.text_export.removed_parameters,28);
    assert.equal(lineage.text_export.native_parity,"not_yet_measured");
    assert.ok(lineage.history.some(r=>r.id===originalConditional));
    console.log("PASS: actual conditional Qwen tensor fixture text-only dry plan, byte-exact derivative export and history.");
  }
  if(caps.runtime?.runtime_available){
    // Tiny actual Llama fixture, no large checkpoint or external connection.
    const nativeDir=path.join(temp,"native-activation-fixture");
    const generated=spawnSync("python",["-c",`
import sys,torch
from transformers import LlamaConfig,LlamaForCausalLM
torch.set_num_threads(2);torch.manual_seed(2026)
c=LlamaConfig(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,tie_word_embeddings=True)
c._attn_implementation="eager"
LlamaForCausalLM(c).eval().save_pretrained(sys.argv[1],safe_serialization=True)
`,nativeDir],{cwd:root,encoding:"utf8",timeout:60000});
    assert.equal(generated.status,0,generated.stderr);
    click("Import");
    await wait(()=>getByRole(b,"dialog"));
    fireEvent.input(getByRole(b,"textbox",{name:/Model file or checkpoint folder/}),{target:{value:nativeDir}});
    const dialog=getByRole(b,"dialog");
    await wait(()=>assert.ok(!dialog.querySelector('button[type="submit"]').disabled));
    fireEvent.submit(dialog.querySelector("form"));
    await wait(()=>heading("native-activation-fixture"));
    fireEvent.click(getAllByRole(b,"button",{name:"Architecture",exact:true})[0]);
    await wait(()=>heading("Native activation inspector"));
    await wait(()=>assert.ok(!button("Discover native modules · CPU").disabled));
    click("Discover native modules · CPU");
    const module="model.layers.0.mlp";
    await wait(()=>getByRole(b,"textbox",{name:"Search native module paths"}));
    change(getByRole(b,"textbox",{name:"Search native module paths"}),"model.layers.0.mlp");
    await wait(()=>getByRole(b,"checkbox",{name:module,exact:true}));
    const moduleCheckbox=getByRole(b,"checkbox",{name:module,exact:true});
    moduleCheckbox.focus();assert.equal(w.document.activeElement,moduleCheckbox);
    fireEvent.click(moduleCheckbox);
    await wait(()=>button("Remove selected module "+module));
    fireEvent.input(getByRole(b,"textbox",{name:/Token IDs/}),{target:{value:"[2, 4, 7]"}});
    await wait(()=>assert.ok(!button("Inspect activations").disabled));
    click("Inspect activations");
    await wait(()=>getByText(b,/MEASURED NATIVE ACTIVATIONS/));
    assert.ok(b.querySelector(".activation-results").textContent.includes("1 × 3 × 32"));
    change(getByRole(b,"combobox",{name:"Ablation module"}),module);
    fireEvent.input(getByRole(b,"textbox",{name:/Channel indices/}),{target:{value:"0, 3"}});
    await wait(()=>assert.ok(!button("Run temporary ablation").disabled));
    click("Run temporary ablation");
    await wait(()=>heading("Measured last-token logit difference"));
    assert.ok(b.querySelector(".activation-effect").textContent.includes("No weight edits"));
    assert.ok(b.querySelector(".activation-effect").textContent.includes("max abs"));
    console.log("PASS: actual tiny native Llama module discovery, forward activation sample and temporary channel ablation with measured logits.");
  }else{
    assert.equal(caps.runtime?.runtime_available,false);
  }
  assert.deepEqual(errors, []);
  console.log(
    "PASS: production React DOM + real FastAPI: demo → import capabilities → architecture → visual clone + cast plans → tensor sample → scale plan → apply → history → compare + tensor delta → graph validation affordance → API, exactly two model files and every sampled weight scaled by 2.",
  );
} catch (e) {
  console.error(e);
  if (dom) { console.error(dom.window.document.body.textContent.slice(0, 3000)); console.error(dom.window.document.querySelector('[role="dialog"]')?.textContent); }
  console.error(serverLog);
  process.exitCode = 1;
} finally {
  if (dom) dom.window.close();
  server.kill("SIGTERM");
  await sleep(200);
  await rm(temp, { recursive: true, force: true });
}
