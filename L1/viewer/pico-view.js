"use strict";
const el=id=>document.getElementById(id), canvas=el("scene"), gl=canvas.getContext("webgl",{antialias:true});
const minus=(a,b)=>a.map((v,i)=>v-b[i]), dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const unit=a=>a.map(x=>x/Math.hypot(...a)), id=[0,0,0,1,0,0,0];
const g1=document.body.dataset.robot==="g1", embed=new URLSearchParams(location.search).has("embed");
const defaultDistance=g1?1.70:1.48;
let yaw=.22,pitch=.20,dist=defaultDistance, drag=null, mode="replay", playing=true, elapsed=0, last=0, frames=[], original=[], guarded=[], model=[],liveFrame=null, liveFresh=false,liveStatus="waiting",frame=null;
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
 gl.viewport(0,0,w,h);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);const back=[Math.cos(pitch)*Math.cos(yaw),Math.cos(pitch)*Math.sin(yaw),Math.sin(pitch)],across=unit(cross([0,0,1],back)),up=cross(back,across),focus=g1?[.08,0,.88]:[.10,0,.43];
 for(const [k,v] of Object.entries({back,across,up,eye:focus.map((v,i)=>v+dist*back[i])}))gl.uniform3fv(locations[k],v);
 gl.uniform2fv(locations.zoom,[2.25*h/w,2.25]);draw(grid,id,[.77,.81,.77]);for(const m of model)draw(m,f.bodies[m.body],m.material===2?[.29,.35,.36]:[.62,.70,.69]);
 gl.disable(gl.DEPTH_TEST);f.sides.forEach((s,i)=>{const c=i?[.85,.38,.12]:[0,.52,.45];draw(marker.cross,[...s.target,1,0,0,0],c);draw(marker.ring,[...s.pos,1,0,0,0],c);});gl.enable(gl.DEPTH_TEST);
}
canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);};canvas.onpointerup=canvas.onpointercancel=()=>drag=null;canvas.onpointermove=e=>{if(!drag)return;yaw-=(e.clientX-drag[0])*.009;pitch=Math.max(-.65,Math.min(1.35,pitch+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];};canvas.onwheel=e=>{e.preventDefault();dist=Math.max(.58,Math.min(3.4,dist*Math.exp(e.deltaY*.0015)));};canvas.addEventListener("wheel",()=>{},{passive:false});

async function init(){initialize();const unpack=(s,cls)=>new cls(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
 const meshes=await fetch('model.json').then(r=>r.json());model=meshes.map(m=>({...geometry(unpack(m.vertices,Float32Array),unpack(m.indices,Uint16Array)),body:m.body,material:m.material}));
 const lines=[];for(let i=-10;i<=10;i++){let v=i/10;lines.push([v,-1,0],[v,1,0],[-1,v,0],[1,v,0]);}grid=lineMesh(lines);
 const ring=[];for(let i=0;i<28;i++){for(let j of [i,i+1])ring.push([0,.012*Math.cos(j*Math.PI/14),.012*Math.sin(j*Math.PI/14)]);}
 marker={ring:lineMesh(ring),cross:lineMesh([[0,-.02,0],[0,.02,0],[0,0,-.02],[0,0,.02],[-.02,0,0],[.02,0,0]])};

 el("reset").onclick=()=>{yaw=.22;pitch=.20;dist=defaultDistance};
 let replay=null, requested=null, lastLive=null;
 let previousEpisode=null, deleteTimer;
 function updateCaptureNotices(collection){
   if(g1)return;
   const badge=el("recording-badge"),toast=el("deleted-toast");
   badge.hidden=!collection?.recording && !collection?.paused;
   badge.classList.toggle("paused",Boolean(collection?.paused));
   if(!badge.hidden){
     const text=collection.paused ? collection.message : "正在录制第 "+collection.episode+" 轮";
     if(badge.textContent!==text)badge.textContent=text;
   }
   if(!collection){
     clearTimeout(deleteTimer);
     toast.hidden=true;
     previousEpisode=null;
     return;
   }
   if(previousEpisode!==null && collection.episode<previousEpisode && collection.message.startsWith("已删除末轮")){
     toast.hidden=false;
     clearTimeout(deleteTimer);
     deleteTimer=setTimeout(()=>{toast.hidden=true;},2500);
   }
   previousEpisode=collection.episode;
 }
 function show(f){
   render(f);
   const roll=f.shoulder_roll_delta;
   el("roll").textContent=Number.isFinite(roll)?"右肩侧摆相对起点 "+roll.toFixed(1)+"°":"";
   if(embed)el("compact").textContent=(requested===null?el("status").textContent+" · "+el("event").textContent:"轨迹回放")+"　"+el("roll").textContent;
 }
 if(embed){
   document.body.classList.add("embed");
   window.addEventListener("message", async e=>{
     if(e.origin!==location.origin || e.source!==parent || e.data?.view!=="arm-compare")return;
     requested=e.data.index;
     if(requested!==null)updateCaptureNotices(null);
     if(requested===null){if(lastLive)show(lastLive);return;}
     try{
       replay??=fetch("return-replay.json").then(r=>r.json());
       const rows=await replay;
       if(requested!==null)show(rows[Math.min(requested,rows.length-1)]);
     }catch{el("compact").textContent="回放载入失败";}
   });
   parent.postMessage({view:"arm-ready"},location.origin);
 }
 if(!embed&&!g1)window.addEventListener("keydown",async e=>{
   const key=e.key.toLowerCase();
   if(e.repeat||e.altKey||e.ctrlKey||e.metaKey||!["c","x","d"].includes(key))return;
   const res=await fetch("/record-key",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({key})});
   if(!res.ok)el("collection").textContent="录制服务离线";
 });
 function displayState(serverTime,f){
   lastLive=f;
 const recent=serverTime-f.wall<3;el("status").textContent=recent?f.status:"输入桥已离线";el("event").textContent=recent?(f.status==="接收中" && f.event==="等待新鲜 PICO 输入" && !f.active[0]?"等待启用":f.event):"显示最后一帧";const k=f.inputs;el("keys").textContent="左菜单 "+(k.menu?"按下":"松开")+" ｜ 握把 左 "+Number(k.left_grip||0).toFixed(2)+" / 右 "+Number(k.right_grip||0).toFixed(2)+" ｜ 扳机 左 "+Number(k.left_trigger||0).toFixed(2)+" / 右 "+Number(k.right_trigger||0).toFixed(2);if(f.excursion_mm)el("moves").textContent="本轮启用以来累计最大位移：左 "+f.excursion_mm[0]+" mm / 右 "+f.excursion_mm[1]+" mm";el("counts").textContent="校准 "+f.counts.calibrate+" 次 · 启用 "+f.counts.enabled+" 次 · 关闭 "+f.counts.disabled+" 次";if(requested===null)show(f);
 updateCaptureNotices(recent && requested===null ? f.collection : null);
 if(f.collection){const c=f.collection;const summary=recent?c.message+" · 下一轮编号 "+c.episode:"录制服务离线";if(el("collection")){el("collection").textContent=summary;el("clip").hidden=c.episode===0;}
 if(embed&&requested===null)el("compact").textContent+=" ｜ "+c.message;}
 }
 let pendingFrame=0, latest=null,watchdog;
 function offline(){
   cancelAnimationFrame(pendingFrame);pendingFrame=0;
   updateCaptureNotices(null);
   el("status").textContent="等待输入桥";
   el("event").textContent="显示最后一帧";
   if(el("collection"))el("collection").textContent="录制服务离线";
   if(embed && requested===null)el("compact").textContent="等待输入桥";
 }
 const stream=new EventSource("states.events");
 stream.onmessage=e=>{
   latest=JSON.parse(e.data);
   clearTimeout(watchdog);
   watchdog=setTimeout(offline,3000);
   if(!pendingFrame)pendingFrame=requestAnimationFrame(()=>{
     pendingFrame=0;
     displayState(...latest);
   });
 };
 stream.addEventListener("waiting",offline);
 stream.onerror=offline;
}
init().catch(e=>el("status").textContent=e.message);
