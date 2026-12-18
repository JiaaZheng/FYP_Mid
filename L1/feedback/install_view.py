"""Install the read-only layer onto the pinned L1 PICO viewer."""
from pathlib import Path
from shutil import copyfile

here = Path(__file__).resolve().parent
viewer = here.parent / "viewer"
panel = """
<h2>实机与仿真</h2>
<p id="hardware-status" aria-live="polite">等待读取实机反馈</p>
<label><input id="hardware-visible" type="checkbox" checked> 叠加实机骨架</label>
<p id="sim-source"></p>
<table class="feedback-table"><caption>关节角（°）与单指开度</caption><thead>
<tr><th rowspan="2">关节</th><th colspan="2">左臂</th><th colspan="2">右臂</th></tr>
<tr><th>实测</th><th>仿真</th><th>实测</th><th>仿真</th></tr></thead>
<tbody id="hardware-joints"></tbody></table>
<p>夹爪开度按厂商模型换算。橙色读数超出模型范围。</p>
"""
def patch(path, marker, replacements):
    text = path.read_text()
    if marker in text:
        return
    for old, new in replacements:
        if text.count(old) != 1:
            raise ValueError(f"unexpected viewer version: {path.name} / {old[:50]}")
        text = text.replace(old, new)
    tmp = path.with_suffix(".new")
    tmp.write_text(text)
    tmp.replace(path)

copyfile(here/"feedback-view.js", viewer/"feedback-view.js")
patch(viewer/"pico-view.js", "drawMeasuredLayer", [
    ("gl.disable(gl.DEPTH_TEST);f.sides", "gl.disable(gl.DEPTH_TEST);\n const drawMeasuredLayer=window.L1Feedback; if(drawMeasuredLayer)drawMeasuredLayer.draw(gl,lineMesh,draw,id);\n f.sides"),
    ("lastLive=f;", "lastLive=f;\n   window.L1Feedback?.update(f,()=>{if(requested===null&&lastLive)render(lastLive);});"),
    ("function offline(){", "function offline(){\n   window.L1Feedback?.offline();")
])
patch(viewer/"pico.html", 'id="hardware-feedback"', [
    ("</style>", """.feedback-table{border-collapse:collapse;width:100%;font-size:12px;text-align:right;font-variant-numeric:tabular-nums}
.feedback-table caption{text-align:left;margin:12px 0 6px}.feedback-table td,.feedback-table th{padding:3px;border-bottom:1px solid #dae2dd}
.feedback-table .outside-model{color:#a64d12;font-weight:700}.real-key{color:#284ec3}#hardware-feedback label{font-size:13px}
</style>"""),
    ("○ 仿真末端</div>", '○ 仿真末端　<span class="real-key">━ 实机骨架</span></div>'),
    ("<h2>L1 示教录制", '<div id="hardware-feedback">'+panel+"</div><h2>L1 示教录制"),
    ('<script src="pico-view.js?v=pause1">','<script src="feedback-view.js?v=1"></script><script src="pico-view.js?v=feedback1">')
])
