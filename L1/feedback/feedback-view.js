/* Display-only overlay. All joint angles arrive from the miniPC's feedback reader. */
"use strict";
window.L1Feedback = (() => {
  const panel = document.getElementById("hardware-feedback");
  if (!panel || new URLSearchParams(location.search).has("embed")) return null;
  const status = document.getElementById("hardware-status");
  const tbody = document.getElementById("hardware-joints");
  const caption = document.getElementById("sim-source");
  const visible = document.getElementById("hardware-visible");
  const names = ["left", "right"];
  let latest = null, sim = null, receivedAt = 0, hostAge = Infinity, seqTime = 0;
  let buffer = null, geometryFor = null, redraw = null;
  const degrees = value => (value * 180 / Math.PI).toFixed(1);
  const fields = Array.from({length: 8}, (_, i) => {
    const row = tbody.insertRow();
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = i === 7 ? "单指 mm" : "J" + (i + 1);
    row.append(heading);
    return Array.from({length: 4}, () => row.insertCell());
  });
  const fresh = () => latest?.status === "live" &&
    hostAge + (performance.now() - receivedAt)/1000 < 2 &&
    performance.now() - seqTime < 2000;

  function refreshPanel() {
    const online = fresh();
    const state = latest?.status;
    status.textContent = online ? "实机反馈在线 · 两臂各 8 路" :
      state === "error" ? "反馈中断 · " + latest.message :
      state === "stopped" ? "只读会话已结束" :
      state === "live" ? "反馈已过期" : "等待读取实机反馈";
    caption.textContent = sim?.status === "接收中" && sim.active?.[0] ? "仿真列为 PICO 跟随目标" : "仿真列为当前模型姿态，PICO 跟随未启用";
    fields.forEach((cells, j) => names.forEach((name, k) => {
      const real = online ? latest.sides[name] : null;
      const physical = cells[2*k], virtual = cells[2*k+1];
      physical.textContent = !real ? "—" : j===7 ? real.finger_mm.toFixed(1) : degrees(real.q[j]);
      const outside = real && (j===7 ? !real.fingers_within_model : !real.within_model[j]);
      physical.classList.toggle("outside-model", Boolean(outside));
      physical.title = outside ? "实测值超出模型范围" : "";
      virtual.textContent = !sim ? "—" : j===7 ? (1000*sim.sides[k].finger_m).toFixed(1) : degrees(sim.joints[k][j]);
    }));
  }

  async function poll() {
    try {
      const res = await fetch("feedback.json", {cache:"no-store",signal:AbortSignal.timeout(1500)});
      if (res.ok) {
        const state = await res.json();
        if (!latest || state.wall !== latest.wall || state.seq !== latest.seq) seqTime=performance.now();
        latest=state;
        receivedAt=performance.now();
        const serverDate=Date.parse(res.headers.get("Date"));
        hostAge=Number.isFinite(serverDate) ? Math.max(0,serverDate/1000-state.wall) : Infinity;
      } else latest=null;
    } catch { latest=null; }
    refreshPanel();
    if (redraw) redraw();
    setTimeout(poll, 250);
  }

  function drawMeasured(gl, lineMesh, draw, identity) {
    if (!visible.checked || !fresh()) return;
    if (geometryFor !== latest || !buffer) {
      const points=[];
      for (const side of names) {
        const chain=latest.sides[side].points;
        for (let i=1;i<chain.length;i++) points.push(chain[i-1],chain[i]);
        for (const xyz of chain) {
          for (let axis=0;axis<3;axis++) {
            const a=xyz.slice(), b=xyz.slice();
            a[axis]-=.006; b[axis]+=.006;
            points.push(a,b);
          }
        }
      }
      if (!buffer) buffer=lineMesh(points);
      else {
        gl.bindBuffer(gl.ARRAY_BUFFER,buffer.v);
        gl.bufferSubData(gl.ARRAY_BUFFER,0,new Float32Array(points.flatMap(p=>[...p,0,0,1])));
      }
      geometryFor=latest;
    }
    draw(buffer,identity,[.13,.32,.85]);
  }
  visible.onchange=()=>{ if(redraw) redraw(); };
  poll();
  return {
    draw:drawMeasured,
    update(snapshot,renderScene){sim=snapshot; redraw=renderScene; refreshPanel();},
    offline(){sim=null; refreshPanel();}
  };
})();
