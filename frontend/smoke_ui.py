"""Browser smoke test for the project's own local web service, using only tiny synthetic tensors.
Requires Python playwright and Chromium. Run from repository root: python frontend/smoke_ui.py.
"""
import os, pathlib, subprocess, tempfile, time, urllib.request, shutil
from playwright.sync_api import sync_playwright, expect
ROOT=pathlib.Path(__file__).resolve().parents[1]
BASE="http://127.0.0.1:8766"
SCREENSHOTS=ROOT/"docs"/"screenshots"
SCREENSHOTS.mkdir(parents=True,exist_ok=True)
tmp=tempfile.TemporaryDirectory(prefix="overthink-ui-")
log=pathlib.Path(tmp.name)/"server.log"
with log.open("w+") as stream:
    server=subprocess.Popen(["python","-m","overthink.cli","serve","--port","8766","--data-dir",tmp.name+"/data"],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    try:
        for i in range(80):
            try:
                with urllib.request.urlopen(BASE+"/api/health",timeout=.5) as r:
                    if r.status==200:break
            except OSError: time.sleep(.2)
        else: raise RuntimeError("Local API service did not start")
        with sync_playwright() as p:
            chromium=os.getenv("PLAYWRIGHT_CHROMIUM_EXECUTABLE")
            if not chromium and not pathlib.Path(p.chromium.executable_path).is_file():
                chromium=shutil.which("chromium") or shutil.which("google-chrome")
            browser=p.chromium.launch(headless=True,executable_path=chromium,args=["--no-sandbox","--disable-dev-shm-usage"])
            page=browser.new_page(viewport={"width":1440,"height":1024},device_scale_factor=1)
            errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.goto(BASE,wait_until="networkidle")
            expect(page.get_by_text("Local API",exact=True)).to_be_visible()
            page.get_by_role("button",name="Create demo",exact=True).click()
            expect(page.get_by_text("Lumi • Tiny model fixture",exact=True).first).to_be_visible(timeout=15000)
            expect(page.get_by_role("button",name="Inspect tensors")).to_be_visible(timeout=15000)
            page.screenshot(path=str(SCREENSHOTS/"workspace.png"),full_page=True)
            original=page.get_by_label("Active model").input_value()
            assert original
            page.get_by_role("button",name="Architecture",exact=True).first.click()
            expect(page.get_by_role("heading",name="Computational structure")).to_be_visible()
            page.screenshot(path=str(SCREENSHOTS/"architecture.png"),full_page=True)
            page.get_by_role("button",name="Tensor explorer",exact=True).click()
            page.get_by_label("Search tensors").fill("gate_proj")
            page.get_by_role("button",name="model.layers.0.mlp.gate_proj.weight",exact=True).click()
            expect(page.get_by_role("heading",name="Weight distribution")).to_be_visible(timeout=10000)
            expect(page.get_by_role("heading",name="Weight heatmap")).to_be_visible()
            page.screenshot(path=str(SCREENSHOTS/"tensor-explorer.png"),full_page=True)
            page.get_by_role("button",name="Modify",exact=True).click()
            expect(page.get_by_role("heading",name="Construct an operation")).to_be_visible()
            page.get_by_label("Scale factor").fill("2")
            page.get_by_role("button",name="Add to transaction").click()
            page.get_by_role("button",name="Dry run",exact=True).click()
            expect(page.get_by_text("Plan received",exact=True)).to_be_visible(timeout=10000)
            page.get_by_label("Derivative checkpoint name").fill("UI smoke derivative")
            page.screenshot(path=str(SCREENSHOTS/"surgery.png"),full_page=True)
            page.get_by_role("button",name="Apply to new checkpoint").click()
            expect(page.get_by_role("heading",name="Version history")).to_be_visible(timeout=20000)
            derivative=page.get_by_label("Active model").input_value()
            assert derivative and derivative!=original
            page.get_by_role("button",name="Compare",exact=True).click()
            page.get_by_label("Baseline checkpoint").select_option(original)
            page.get_by_label("Candidate checkpoint").select_option(derivative)
            page.get_by_role("button",name="Compare checkpoints",exact=True).click()
            expect(page.get_by_role("heading",name="Architecture differences")).to_be_visible(timeout=10000)
            expect(page.get_by_role("heading",name="Sampled numerical differences")).to_be_visible(timeout=10000)
            page.screenshot(path=str(SCREENSHOTS/"comparison.png"),full_page=True)
            page.get_by_role("button",name="Validation",exact=True).click()
            expect(page.get_by_role("heading",name="Checkpoint comparison completed")).to_be_visible()
            page.get_by_role("button",name="Agent API",exact=True).click()
            expect(page.get_by_role("heading",name="Live API capabilities")).to_be_visible()
            expect(page.get_by_text("Live API capabilities",exact=True)).to_be_visible()
            page.set_viewport_size({"width":390,"height":844})
            page.get_by_role("button",name="Models",exact=True).click()
            expect(page.get_by_role("heading",name="Model workspace")).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth+2"),"Horizontal overflow on phone viewport"
            page.screenshot(path=str(SCREENSHOTS/"mobile.png"),full_page=True)
            assert not errors,errors
            print("PASS: live API + Chromium: demo → architecture → tensor sample → dry run → apply → history → compare → validation → API → mobile",flush=True)
            browser.close()
    finally:
        server.terminate()
        try:server.wait(5)
        except subprocess.TimeoutExpired:server.kill()
        stream.seek(0);print(stream.read())
        tmp.cleanup()
