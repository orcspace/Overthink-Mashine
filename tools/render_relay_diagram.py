"""Create a deterministic, self-contained SVG architecture diagram (no external assets)."""
from pathlib import Path
from html import escape

W,H=1200,1580
palette={"reference":("#153B34","#46BE9D"),"control":("#282448","#A192F6"),
         "audio":("#14314A","#54AFDE"),"experiment":("#3C3025","#DCAD6B"),
         "neutral":("#16263B","#476889")}
out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="Lumi Relay Reflex Full architecture">',"""
<defs>
 <linearGradient id="bg" x1="0" x2="1" y1="0" y2="1"><stop stop-color="#0D1524"/><stop offset="1" stop-color="#080F1C"/></linearGradient>
 <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10Z" fill="#8CA7C6"/></marker>
 <marker id="fence" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10Z" fill="#D8829B"/></marker>
</defs>
<rect width="1200" height="1580" fill="url(#bg)"/>
<g font-family="DejaVu Sans, Arial, sans-serif" text-anchor="middle">
"""]
def text(x,y,value,size=17,color="#E9F2FF",bold=False):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">{escape(value)}</text>')
def box(x,y,w,h,title,details,kind="neutral"):
    fill,stroke=palette[kind]
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
    text(x+w/2,y+29,title,19,bold=True)
    for i,line in enumerate(details):text(x+w/2,y+56+21*i,line,16,"#C5D4E9")
def arrow(path,dashed=False,fence=False):
    out.append(f'<path d="{path}" fill="none" stroke="{"#D8829B" if fence else "#8CA7C6"}" stroke-width="2.1" {"stroke-dasharray=\"7 6\"" if dashed else ""} marker-end="url(#{"fence" if fence else "arrow"})"/>')
text(600,58,"LUMI RELAY",42,bold=True)
text(600,90,"REFLEX · FULL HYBRID · LOCAL VOICE",18,"#9BAFC9")
# Connectors first, then opaque cards.
for y1,y2 in [(190,216),(316,346),(446,476)]:arrow(f"M600 {y1}V{y2}")
arrow("M600 580V599H306V622")
arrow("M600 580V599H894V622")
arrow("M306 736V764")
arrow("M894 736V764")
arrow("M306 876V900H600V922")
arrow("M894 876V900H600V922")
arrow("M568 820H600V680H632",True)
arrow("M600 1028V1050")
arrow("M600 1150V1176")
arrow("M894 876H1115V1227H970")
arrow("M925 396H1178V976H930",True,True)
arrow("M1178 976V1236H970",True,True)
box(275,120,650,70,"MIC / PCM",["AEC · VAD · endpoint detection"],"audio")
box(275,216,650,100,"BILINGUAL ASR",["GigaAM-v4 RNN-T 238M · streaming tested","Raw ASR for grounded slots · tiny fallback weak"],"audio")
box(275,346,650,100,"TRANSACTIONAL TURN",["Stable prefix · generation + revision ID","No external action based on partial speech"],"control")
box(275,476,650,104,"NATIVE QWEN3.5 TEXT CORE · 752.39M",["First 6 of 24 layers · 1024 hidden","Mode-keyed state · compatible reuse / replay"],"reference")
box(44,622,524,114,"REFLEX6 · ADVISORY",["6,150 trained decision-head weights","Confidence + abstention · tool-name candidate","No autonomous execution"],"control")
box(632,622,524,114,"FULL NATIVE BACKBONE",["Remaining 18 layers · full width 3584","18 GDN + 6 gated GQA across all 24","Default Full · native packed Q8 candidate"],"reference")
box(44,764,524,112,"SCOPE / TYPED ARGUMENTS",["Known capability · exact slot grounding","Clarify or fall through to Full if uncertain","Candidate, never a permission"],"control")
box(632,764,524,112,"TIED 248K VOCABULARY HEAD",["Autoregressive response / tool proposal","Constrained generation and verification","No extra hidden cache commits"],"reference")
box(270,922,660,106,"TRUSTED ACTION BROKER",["Final intent + independent authorization","Durable journal prototype · no retry of unknown effects"],"reference")
box(270,1050,660,100,"LOCAL TOOL EXECUTION (PLANNED)",["Separate authorized executor","Verified result or explicit unknown effect"],"neutral")
box(230,1176,740,104,"TTS / MEANINGFUL AUDIO",["RU + EN Piper · measured whole sentences","Interrupt & cancel via generation fence"],"audio")
text(600,751,"fallback",11,"#A4B6CD")
text(1060,387,"cancel / stale fence",12,"#D8829B")
box(110,1314,980,100,"EXPERIMENTAL PATHS · OFF BY DEFAULT",["Switchback / C3072 · residual adapter · learned slot challenger","Promote only after frozen blind quality gates and real hardware p50/p95"],"experiment")
for x,kind,label in [(84,"reference","Native / tested"),(352,"control","Advisory control"),(630,"audio","Audio target"),(900,"experiment","Research only")]:
    fill,stroke=palette[kind]
    out.append(f'<rect x="{x}" y="1443" width="18" height="18" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
    out.append(f'<text x="{x+26}" y="1457" text-anchor="start" font-size="14" fill="#BCCCE0">{label}</text>')
text(600,1506,"Exact text export / native packed Q8 and ASR component tests; end-to-end device latency remains unmeasured.",14,"#8FA4BE")
text(600,1531,"The diagram is a release design / component research map, not a trained end-to-end speech model.",14,"#8FA4BE")
out.append("</g></svg>")
Path("docs/relay-architecture.svg").write_text("\n".join(out)+"\n",encoding="utf-8")
