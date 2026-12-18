/* Local pose/recording workspace. Angles remain radians in storage and APIs. */
(() => {
  'use strict';
  const style=document.createElement('style');
  style.textContent=`.studio-input{font:inherit;background:#0d1721;border:1px solid var(--line);color:var(--text);border-radius:8px;min-height:42px;padding:8px 10px;min-width:0}.grow{flex:1;min-width:130px}#studio-panel .row{margin:8px 0 12px}.pose-editor{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:15px 0}.pose-editor label{color:var(--muted);font-size:12px}.pose-editor input{width:100%;margin-top:4px}.studio-separator{border:0;border-top:1px solid var(--line);margin:22px 0}#studio-panel select{max-width:100%}#studio-panel button{font-size:13px}#replay-time{accent-color:#bb9bff;margin:10px 0;min-height:28px}#record-state.active{color:var(--warn)}@media(max-width:850px){.pose-editor{grid-template-columns:repeat(2,minmax(0,1fr))}}`;
  document.head.appendChild(style);
  const svgNS='http://www.w3.org/2000/svg';
  const ghost=document.createElementNS(svgNS,'polyline');
  ghost.setAttribute('fill','none');ghost.setAttribute('stroke','#bb9bff');ghost.setAttribute('stroke-width','3');ghost.setAttribute('stroke-dasharray','7 4');
  $('view').insertBefore(ghost,$('markers'));
  let model=null,revision=-1,libraryBusy=false,items=[],unit='rad',editorRad=[0,.03,0,.03,0,0,0],editorSide=null,editorDirty=false;
  let loaded=null,replayTime=0,playing=false,replayStart=0,frameId=null,previewPose=null;
  const factor=()=>unit==='deg'?180/Math.PI:1;
  for(let i=0;i<7;i++){
    const label=document.createElement('label');const title=document.createElement('span');title.id='edit-label-'+i;
    const input=document.createElement('input');input.type='number';input.className='studio-input';input.id='edit-'+i;input.setAttribute('aria-label','预览角度 J'+(i+1));
    input.oninput=()=>{editorRad[i]=Number.isFinite(input.valueAsNumber)?input.valueAsNumber/factor():null;editorDirty=true};
    label.append(title,input);$('pose-editor').appendChild(label);
  }
  function showEditor(){
    for(let i=0;i<7;i++){
      $('edit-label-'+i).textContent=`J${i+1} (${unit==='deg'?'°':'rad'})`;
      const input=$('edit-'+i);input.value=editorRad[i]===null?'':(editorRad[i]*factor()).toFixed(unit==='deg'?2:4);
      input.step=unit==='deg'?'0.1':'0.01';
      if(state){input.min=state.limits[i][0]*factor();input.max=state.limits[i][1]*factor()}
    }
  }
  function setEditor(q){editorRad=q.slice();editorDirty=true;showEditor()}
  function readEditor(){if(!editorRad.every(Number.isFinite))throw Error('请填入七个有效角度');return editorRad.slice()}
  function name(id,fallback){return $(id).value.trim()||fallback}
  async function getJSON(url){const r=await fetch(url,{cache:'no-store'});const data=await r.json();if(!r.ok)throw Error(data.error||'资料读取失败');return data}
  async function local(action,extra={}){
    try{error('');const result=await command(action,extra);await poll();await refreshLibrary();return result}
    catch(e){error(e.message);return null}
  }
  function download(bundle,filename){
    const url=URL.createObjectURL(new Blob([JSON.stringify(bundle,null,2)],{type:'application/json'}));
    const a=document.createElement('a');a.href=url;a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  async function refreshLibrary(){
    if(libraryBusy||!state?.studio_enabled)return;libraryBusy=true;
    try{
      const data=await getJSON('/api/library');revision=data.revision;items=data.items;
      for(const [id,kind] of [['saved-pose','pose'],['saved-recording','recording']]){
        const select=$(id),current=select.value;select.replaceChildren();
        const placeholder=document.createElement('option');placeholder.value='';placeholder.textContent=kind==='pose'?'选择已保存姿态':'选择已保存录制';select.appendChild(placeholder);
        for(const item of items.filter(i=>i.kind===kind).reverse()){
          const option=document.createElement('option');option.value=item.id;
          option.textContent=`${item.side==='right'?'右臂':'左臂'} · ${item.name}`+(kind==='recording'?` · ${item.duration_s.toFixed(1)}s / ${item.frame_count}帧`:'');select.appendChild(option);
        }
        if(items.some(i=>i.id===current))select.value=current;
      }
      studioRender();
    }catch(e){error(e.message)}finally{libraryBusy=false}
  }
  function mm(a,b){return a.map((row,i)=>row.map((_,j)=>row.reduce((v,x,k)=>v+x*b[k][j],0)))}
  function rot(a,theta){
    const n=Math.hypot(...a),[x,y,z]=a.map(v=>v/n),c=Math.cos(theta),s=Math.sin(theta),d=1-c;
    return [[c+x*x*d,x*y*d-z*s,x*z*d+y*s,0],[y*x*d+z*s,c+y*y*d,y*z*d-x*s,0],[z*x*d-y*s,z*y*d+x*s,c+z*z*d,0],[0,0,0,1]];
  }
  function fk(side,q){
    if(!model)return null;
    let t=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],points=[];
    for(const [origin,axis,index] of model.chains[side]){
      t=mm(t,origin);if(index!==null){t=mm(t,rot(axis,q[index]));points.push(t.slice(0,3).map(row=>row[3]))}
    }
    const tcp=t.slice(0,3).map(row=>row[3]);return {points:[...points,tcp],tcp};
  }
  function drawPreview(pose){ghost.setAttribute('points',svgPoints(pose));$('preview-legend').hidden=!pose}
  function sample(record,t){
    const frames=record.frames;
    let lo=0,hi=frames.length-1;
    while(lo<hi){const mid=Math.ceil((lo+hi)/2);if(frames[mid].t<=t)lo=mid;else hi=mid-1}
    const a=frames[lo],b=frames[Math.min(lo+1,frames.length-1)];
    const u=b.t>a.t?Math.max(0,Math.min(1,(t-a.t)/(b.t-a.t))):0;
    return a.q.map((v,i)=>v+u*(b.q[i]-v));
  }
  function renderReplay(){
    if(!loaded)return;
    previewPose=fk(loaded.side,sample(loaded,replayTime));drawPreview(previewPose);
    $('replay-time').value=replayTime;
    $('replay-info').textContent=`${loaded.name} · ${replayTime.toFixed(2)} / ${loaded.duration_s.toFixed(2)} s · 仅预览，不改变控制目标`;
  }
  function pauseReplay(){playing=false;if(frameId!==null)cancelAnimationFrame(frameId);frameId=null;$('replay-toggle').textContent='播放预览'}
  function animate(now){
    if(!playing||!loaded)return;
    replayTime=Math.min(loaded.duration_s,(now-replayStart)/1000);renderReplay();
    if(replayTime>=loaded.duration_s){pauseReplay();return}
    frameId=requestAnimationFrame(animate);
  }
  function clearReplay(){pauseReplay();loaded=null;previewPose=null;replayTime=0;$('replay-time').value=0;$('replay-info').textContent='回放只移动紫色预览线，不改变当前模拟控制目标。'}
  $('fill-current').onclick=()=>{if(state?.positions)setEditor(state.positions);else error('先连接模拟模型')};
  $('preview-edited').onclick=()=>{try{clearReplay();local('studio_preview_edited',{q:readEditor(),name:name('pose-name','编辑姿态')})}catch(e){error(e.message)}};
  $('save-edited').onclick=()=>{try{local('studio_save_edited',{q:readEditor(),name:name('pose-name','编辑姿态')})}catch(e){error(e.message)}};
  $('save-current').onclick=()=>local('studio_save_pose',{name:name('pose-name','当前姿态')});
  $('preview-pose').onclick=async()=>{
    clearReplay();const result=await local('studio_preview_pose',{id:$('saved-pose').value});
    if(result){const item=items.find(i=>i.id===$('saved-pose').value);if(item)setEditor(item.q)}
  };
  $('play-pose').onclick=()=>{clearInputs();local('studio_play_pose',{id:$('saved-pose').value})};
  $('delete-pose').onclick=()=>local('studio_delete',{id:$('saved-pose').value});
  $('record-start').onclick=()=>local('studio_record_start',{name:name('record-name','动作录制')});
  $('record-stop').onclick=()=>local('studio_record_stop');
  $('draft-export').onclick=async()=>{const result=await local('studio_export_draft');if(result)download(result.bundle,'l1-recording-draft.json')};
  $('load-recording').onclick=async()=>{
    try{
      error('');const item=await getJSON('/api/library/item/'+$('saved-recording').value);
      if(item.side!==state.side)throw Error('请先连接与录制一致的手臂');
      clearReplay();loaded=item;replayTime=0;$('replay-time').max=String(item.duration_s||.001);renderReplay();studioRender();
    }catch(e){error(e.message)}
  };
  $('replay-time').oninput=()=>{pauseReplay();replayTime=Number($('replay-time').value);renderReplay()};
  $('replay-toggle').onclick=()=>{
    if(!loaded)return;if(playing){pauseReplay();return}
    if(replayTime>=loaded.duration_s)replayTime=0;
    playing=true;replayStart=performance.now()-replayTime*1000;$('replay-toggle').textContent='暂停预览';frameId=requestAnimationFrame(animate);
  };
  $('saved-pose').onchange=studioRender;
  $('saved-recording').onchange=()=>{clearReplay();studioRender()};
  $('delete-recording').onclick=async()=>{clearReplay();await local('studio_delete',{id:$('saved-recording').value})};
  $('library-export').onclick=async()=>{try{download(await getJSON('/api/library/export'),'l1-studio.json')}catch(e){error(e.message)}};
  $('library-import').onclick=()=>$('library-file').click();
  $('demo-import').onclick=async()=>{try{await local('studio_import',{bundle:await getJSON('/examples/offline-demo.json')})}catch(e){error(e.message)}};
  $('library-file').onchange=async()=>{
    try{
      const file=$('library-file').files[0];if(!file)return;
      if(file.size>4*1024*1024)throw Error('JSON 文件不能超过 4 MiB');
      await local('studio_import',{bundle:JSON.parse(await file.text())});
    }catch(e){error(e.message)}finally{$('library-file').value=''}
  };
  $('angle-unit').onchange=()=>{unit=$('angle-unit').value;showEditor();render()};
  window.addEventListener('keydown',e=>{if(e.code==='Space'&&!['INPUT','TEXTAREA'].includes(e.target.tagName))pauseReplay()});
  window.addEventListener('blur',pauseReplay);
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pauseReplay()});
  function studioRender(){
    if(!state)return;
    const sim=state.studio_enabled;$('studio-panel').hidden=!sim;
    if(editorSide!==state.side){editorSide=state.side;editorDirty=false;editorRad=state.positions?.slice()||[0,state.side==='left'?-.03:.03,0,.03,0,0,0];showEditor();clearReplay()}
    if(!editorDirty&&state.positions){editorRad=state.positions.slice();showEditor()}
    $('studio-note').textContent=state.studio_note||'';
    const rec=state.recording;$('record-state').classList.toggle('active',!!rec);
    $('record-state').textContent=rec?`录制中 · ${rec.name} · ${rec.elapsed_s.toFixed(1)} s / ${rec.count} 帧`:'未在录制 · 每段最长两分钟';
    $('record-start').disabled=!sim||!own()||!!state.fault||!!rec;
    $('record-stop').disabled=!rec;$('draft-export').hidden=!rec;
    $('save-current').disabled=!sim||!state.feedback_fresh;
    const selectedPose=items.find(i=>i.id===$('saved-pose').value),selectedRecord=items.find(i=>i.id===$('saved-recording').value);
    $('preview-pose').disabled=!selectedPose;$('play-pose').disabled=!selectedPose||!own()||!!state.fault||state.phase!=='holding';$('delete-pose').disabled=!selectedPose;
    $('load-recording').disabled=!selectedRecord;$('delete-recording').disabled=!selectedRecord;$('replay-toggle').disabled=!loaded;$('replay-time').disabled=!loaded;
    const q=state.positions?.[axis],v=state.velocities?.[axis],tau=state.torques?.[axis],cmd=state.command?.[axis];
    $('joint-diagnostics').textContent=Number.isFinite(q)?`J${axis+1} 速度 ${(v*factor()).toFixed(3)} ${unit==='deg'?'°':'rad'}/s · 力矩 ${tau.toFixed(3)} Nm`+(Number.isFinite(cmd)?` · 偏差 ${((q-cmd)*factor()).toFixed(3)} ${unit==='deg'?'°':'rad'}`:''):'选中轴　—';
    for(let i=0;i<7;i++){
      const row=$('joint-'+i),value=state.positions?.[i];row.querySelector('.number').textContent=Number.isFinite(value)?(value*factor()).toFixed(unit==='deg'?2:4):'—';row.querySelector('.unit').textContent=unit==='deg'?'°':'rad';
    }
    if(!loaded)drawPreview(state.preview?.pose||null);
  }
  const originalRender=render;
  render=function(){originalRender();studioRender();if(state?.library_revision!==revision)refreshLibrary()};
  getJSON('/api/model').then(data=>{model=data;if(loaded)renderReplay()}).catch(e=>error(e.message));
  showEditor();if(state)render();
})();
