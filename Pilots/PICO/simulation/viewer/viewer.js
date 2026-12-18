"use strict";
const el=id=>document.getElementById(id), canvas=el("scene"), gl=canvas.getContext("webgl",{antialias:true});
const minus=(a,b)=>a.map((v,i)=>v-b[i]), dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const unit=a=>a.map(x=>x/Math.hypot(...a)), id=[0,0,0,1,0,0,0];
let yaw=.22,pitch=.20,dist=1.48, drag=null, mode="replay", playing=true, elapsed=0, last=0, frames=[], original=[], guarded=[], model=[],liveFrame=null, liveFresh=false,liveStatus="waiting",frame=null;
let shader, locations, grid, marker, count=0;
function initialize(){
 if(!gl)throw Error("浏览器未启用 WebGL，请在支持 WebGL 的浏览器打开。");
 const program=gl.createProgram();
 function compile(type,src){const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));gl.attachShader(program,s);}
 compile(gl.VERTEX_SHADER,`attribute vec3 p,n;uniform vec4 q;uniform vec3 shift,eye,across,up,back;uniform vec2 zoom;varying vec3 normal;vec3 rot(vec3 v){return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v);}void main(){vec3 d=rot(p)+shift-eye;float z=-dot(d,back);gl_Position=vec4(dot(d,across)*zoom.x,dot(d,up)*zoom.y,1.002*z-.02002,z);normal=rot(n);}`);
 compile(gl.FRAGMENT_SHADER,`precision mediump float;uniform vec3 color; uniform float unlit;varying vec3 normal;void main(){float l=.52+.47*max(dot(normalize(normal),normalize(vec3(.5,-.5,1.))),0.);gl_FragColor=vec4(color*mix(l,1.,unlit),1.);}`);
 gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));gl.useProgram(program);
 shader=program;locations=Object.fromEntries("q shift eye across up back zoom color unlit".split(" ").map(k=>[k,gl.getUniformLocation(program,k)]));
 gl.enable(gl.DEPTH_TEST);gl.clearColor(.91,.935,.915,1);
}
function geometry(vertices,indices){const v=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,v);gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.STATIC_DRAW);let e=null;
 if(indices){e=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,e);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indices,gl.STATIC_DRAW);}
 return {v,e,len:indices?indices.length:vertices.length/6};}
function draw(mesh,pose,color){gl.bindBuffer(gl.ARRAY_BUFFER,mesh.v);for(const [k,offset] of [["p",0],["n",12]]){const a=gl.getAttribLocation(shader,k);gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,3,gl.FLOAT,false,24,offset);}
 gl.uniform4fv(locations.q,[pose[4],pose[5],pose[6],pose[3]]);gl.uniform3fv(locations.shift,pose.slice(0,3));gl.uniform3fv(locations.color,color);gl.uniform1f(locations.unlit,mesh.e?0:1);
 if(mesh.e){gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,mesh.e);gl.drawElements(gl.TRIANGLES,mesh.len,gl.UNSIGNED_SHORT,0);}else gl.drawArrays(gl.LINES,0,mesh.len);}
function lineMesh(points){return geometry(new Float32Array(points.flatMap(p=>[...p,0,0,1])));}
function render(f){const scale=Math.min(2,devicePixelRatio),w=Math.round(canvas.clientWidth*scale),h=Math.round(canvas.clientHeight*scale);if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
 gl.viewport(0,0,w,h);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);const back=[Math.cos(pitch)*Math.cos(yaw),Math.cos(pitch)*Math.sin(yaw),Math.sin(pitch)],across=unit(cross([0,0,1],back)),up=cross(back,across),focus=[.10,0,.43];
 for(const [k,v] of Object.entries({back,across,up,eye:focus.map((v,i)=>v+dist*back[i])}))gl.uniform3fv(locations[k],v);
 gl.uniform2fv(locations.zoom,[2.25*h/w,2.25]);draw(grid,id,[.77,.81,.77]);for(const m of model)draw(m,f.bodies[m.body],m.material===2?[.29,.35,.36]:[.62,.70,.69]);
 gl.disable(gl.DEPTH_TEST);f.sides.forEach((s,i)=>{const c=i?[.85,.38,.12]:[0,.52,.45];draw(marker.cross,[...s.target,1,0,0,0],c);draw(marker.ring,[...s.pos,1,0,0,0],c);});gl.enable(gl.DEPTH_TEST);
}
function setMode(value){mode=value;el("recorded").classList.toggle("selected",value==="replay");el("live").classList.toggle("selected",value==="live");el("guarded").disabled=el("seek").disabled=el("play").disabled=value==="live";frame=null;}
el("recorded").onclick=()=>setMode("replay");el("live").onclick=async()=>{setMode("live");try{await fetch("start",{method:"POST"});}catch{liveStatus="error";}};el("reset").onclick=()=>{yaw=.22;pitch=.20;dist=1.48;};el("guarded").onchange=()=>{frames=el("guarded").checked?guarded:original;frame=null;};el("play").onclick=()=>{playing=!playing;};el("seek").oninput=e=>{elapsed=+e.target.value;};
canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);};canvas.onpointerup=canvas.onpointercancel=()=>drag=null;canvas.onpointermove=e=>{if(!drag)return;yaw-=(e.clientX-drag[0])*.009;pitch=Math.max(-.65,Math.min(1.35,pitch+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];};canvas.onwheel=e=>{e.preventDefault();dist=Math.max(.58,Math.min(3.4,dist*Math.exp(e.deltaY*.0015)));};canvas.addEventListener("wheel",()=>{},{passive:false});
function tick(now){
 if(mode==="replay"&&playing){elapsed+=Math.min((now-last)/1000,.15);if(elapsed>+el("seek").max)elapsed=0;}last=now;
 let lo=0,hi=frames.length;const t=frames[0].t+elapsed;while(lo+1<hi){let m=(lo+hi)>>1;if(frames[m].t<=t)lo=m;else hi=m;}
 const f=mode==="live"?liveFrame:frames[lo];el("clock").textContent=mode==="live"?"LIVE":elapsed.toFixed(1)+" s";el("seek").value=elapsed;el("play").textContent=playing?"暂停":"播放";
 if(mode==="live")el("status").textContent=liveFresh?"正在接收 PICO 输入":liveStatus==="error"?"实时连接失败，点击实时手柄重试":liveStatus==="ended"?"本轮结束，点击实时手柄重开":"等待新的 PICO 输入";
 else el("status").textContent="11 月 20 日 · PICO 动作回放";
 if(f){render(f);if(f!==frame){for(const [i,k] of ["left","right"].entries()){const s=f.sides[i];el(k).textContent=(i?"右臂":"左臂")+(f.active[i]?" · 握持跟随":" · 握把松开")+(f.active[i]?" · 偏差 "+s.err_mm.toFixed(1)+" mm":"");}el("limits").textContent=Object.keys(f.holds||{}).length?"限位保护 · 保持上一姿态":f.valid?"模型关节在限位内":"当前帧超出模型限位";el("limits").className=f.valid&&!Object.keys(f.holds||{}).length?"":"issue";frame=f;}}
 else {gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);for(const k of ["left","right","limits"])el(k).textContent="";}
 requestAnimationFrame(tick);
}
async function poll(){try{const r=await fetch("current",{cache:"no-store"});if(!r.ok)throw Error();const packet=await r.json();liveFresh=packet.age<1.2&&!!packet.frame;liveStatus=packet.status;liveFrame=packet.frame;}catch{liveFresh=false;}setTimeout(poll,130);}
async function init(){initialize();const unpack=(s,cls)=>new cls(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
 const [meshes,raw,protectedRaw]=await Promise.all([fetch("model.json").then(r=>r.json()),fetch("replay.jsonl").then(r=>r.text()),fetch("guarded.jsonl").then(r=>r.text())]);
 model=meshes.map(m=>({...geometry(unpack(m.vertices,Float32Array),unpack(m.indices,Uint16Array)),body:m.body,material:m.material}));frames=original=raw.trim().split("\n").map(JSON.parse);guarded=protectedRaw.trim().split("\n").map(JSON.parse);
 const lines=[];for(let i=-10;i<=10;i++){let v=i/10;lines.push([v,-1,0],[v,1,0],[-1,v,0],[1,v,0]);}grid=lineMesh(lines);
 const ring=[];for(let i=0;i<28;i++){for(let j of [i,i+1])ring.push([0,.012*Math.cos(j*Math.PI/14),.012*Math.sin(j*Math.PI/14)]);}
 marker={ring:lineMesh(ring),cross:lineMesh([[0,-.02,0],[0,.02,0],[0,0,-.02],[0,0,.02],[-.02,0,0],[.02,0,0]])};
 el("seek").max=frames.at(-1).t-frames[0].t;for(const [name,l,r] of [["左臂",true,false],["右臂",false,true],["双臂",true,true],["越限帧",null,null]]){
 const f=frames.find(f=>l===null?!f.valid:(f.active[0]===l&&f.active[1]===r));if(!f)continue;
 const b=document.createElement("button");b.textContent=name;b.onclick=()=>{setMode("replay");if(l===null){el("guarded").checked=false;frames=original;}elapsed=f.t-frames[0].t;playing=l!==null;};el("jumps").append(b);}
 const start=frames.find(f=>f.active.some(Boolean));elapsed=start?Math.max(0,start.t-frames[0].t-1):0;poll();requestAnimationFrame(tick);
}
init().catch(e=>{el("status").textContent=e.message;});
