from paths import ENDPOINT
from paired_console import PAGE, main

page = PAGE.replace('L1 双臂 · MODE','L1 PICO 数采 · MODE').replace(
    '<button data-act="acquire">','<button data-act="connect">读取双臂反馈</button><button data-act="acquire">').replace(
    '<fieldset><legend>双臂准备','<p id="pico"></p><p id="capture"></p><fieldset><legend>双臂准备').replace(
    'for(let b of document.querySelectorAll', '''el('pico').textContent='PICO '+(s.pico?'接收中':'等待输入')+' · '+(s.follow?'跟随中':s.calibrated?'已校准，保持':'未校准');
 el('capture').textContent=s.collection+' · '+s.frames+' 个控制周期';
 el('capture').style.background=s.recording?'#bce6c2':s.collection==='已删除末轮'?'#f5c3bb':'';
 for(let b of document.querySelectorAll''',1).replace(
    "b.disabled=(a==='acquire'", "b.disabled=(a==='connect'&&s.phase!=='idle')||(a==='acquire'")
page = page.replace("[s.note,...Object.values", "[s.note,...(s.takeover_blocked||[]),...Object.values").replace(
    "s.phase!=='connected'||!el('clear').checked", "s.phase!=='connected'||s.takeover_blocked?.length||!el('clear').checked")
import sys
if '--headset' in sys.argv:
    sys.argv.remove('--headset')
    page = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>L1 头显数采状态</title>
    <h1>L1 头显数采状态</h1><pre id="status">读取中</pre><script>
    async function read(){try{const r=await fetch('/state');if(!r.ok)throw Error(r.status);
    const s=await r.json();document.getElementById('status').textContent=
    [s.phase,s.note,s.pico?'PICO 接收中':'PICO 等待输入',s.follow?'跟随中':'跟随关闭',s.collection].join(' · ')}
    catch(e){document.getElementById('status').textContent='状态不可用'}}read();setInterval(read,500)
    </script></html>"""
main(page,ENDPOINT,18774)
