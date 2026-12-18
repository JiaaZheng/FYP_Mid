"""Local field console. Only a visible browser tab renews the motion lease."""
import json
import os
from pathlib import Path
import secrets
import socket
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from paired_can import SOCK

PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>L1 双臂控制</title><style>body{font:18px system-ui;color:#233834;max-width:760px;margin:5vh auto;padding:1rem}button{font:inherit;margin:.35rem;padding:.6rem}#stop{background:#952c2c;color:white}pre{white-space:pre-wrap}fieldset{margin:1rem 0}</style>
<h1>L1 双臂 · MODE</h1><p id="read">读取中</p><pre id="note"></pre>
<fieldset><legend>双臂准备</legend>
<label><input id="clear" type="checkbox">双侧路径已清空，现场急停可及</label><p>
<button data-act="acquire">按实测姿态接管</button><button data-act="raise">同步抬臂并保持</button>
<button id="stop" data-act="pause">停止运动并保持支撑</button><button data-act="recover">现场检查后恢复保持</button></p></fieldset>
<fieldset><legend>结束操作</legend><button data-act="park">同步返回撤力位</button>
<label><input id="support" type="checkbox">双臂已可靠承托</label>
<button data-act="release-supported">撤力并释放</button></fieldset><p id="err"></p>
<script>
const client=crypto.randomUUID(), key='TOKEN', el=id=>document.getElementById(id);
const names={idle:'未连接',connected:'已连接，未接管',acquired:'原位保持',rising:'同步抬臂中',holding:'预备位保持',parking:'返回撤力位',parked:'撤力位保持',paused:'目标冻结'};
let busy=false;
async function call(action){
 let r=await fetch('/action',{method:'POST',headers:{'Content-Type':'application/json','X-Session':key},body:JSON.stringify({client,action})});
 let s=await r.json();
 if(s.phase){
 el('read').textContent=(names[s.phase]||s.phase)+'　'+['left','right'].map((k,i)=>{let a=s.arms[k];return ['左','右'][i]+' J4 '+(a.q?(a.q[3]*180/Math.PI).toFixed(2)+'°':'—')}).join('　');
 el('note').textContent=[s.note,...Object.values(s.arms).map(a=>a.fault)].filter(Boolean).join(' ');
 for(let b of document.querySelectorAll('[data-act]')){
 let a=b.dataset.act;
 b.disabled=(a==='acquire'&&(s.phase!=='connected'||!el('clear').checked))||
 (a==='raise'&&(!['acquired','paused','parked'].includes(s.phase)||!el('clear').checked))||
 (a==='recover'&&(s.phase!=='paused'||!el('clear').checked))||
 (a==='park'&&!['acquired','paused','holding'].includes(s.phase))||
 (a==='release-supported'&&(!el('support').checked||!['acquired','paused','parked'].includes(s.phase)));
 }}
 if(s.error)throw Error(s.error);
}
for(let b of document.querySelectorAll('[data-act]')) b.onclick=async()=>{el('err').textContent='';try{await call(b.dataset.act)}catch(e){el('err').textContent=e.message}};
async function beat(){if(busy||document.hidden)return;busy=true;try{await call('ping')}catch(e){el('err').textContent=e.message}finally{busy=false}}
setInterval(beat,150);beat();
document.addEventListener('visibilitychange',()=>{if(document.hidden)call('pause').catch(()=>{})});
</script></html>"""


def main(page_template=PAGE, endpoint=SOCK, listen_port=None):
    simulate=sys.argv[1:] == ['--simulate']
    if not simulate and sys.argv[1:]!=['--real']: raise SystemExit('指定模式')
    port=listen_port or (18773 if simulate else 18771)
    token=secrets.token_hex(24)
    with tempfile.TemporaryDirectory() as folder:
        clients={}
        rpc_lock = Lock()
        def rpc(client, action):
            # Each client reuses one datagram socket. Match replies to requests.
            with rpc_lock:
                return exchange(client, action)

        def exchange(client, action):
            if client not in clients:
                if len(clients)>=32: raise ValueError('页面数量过多')
                sock=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
                sock.bind(str(Path(folder)/secrets.token_hex(6)))
                sock.connect(str(endpoint)+('.sim' if simulate else ''))
                sock.settimeout(2)
                clients[client]=sock
            sock=clients[client]
            try:
                sock.send(action.encode('ascii'))
                return json.loads(sock.recv(16384))
            except OSError:
                sock.close()
                clients.pop(client,None)
                raise

        class Handler(BaseHTTPRequestHandler):
            timeout = 5
            def log_message(self,*args): pass
            def reply(self,data,mime):
                self.send_response(200); self.send_header('Content-Type',mime)
                self.send_header('Cache-Control','no-store')
                self.send_header('X-Frame-Options','DENY')
                self.end_headers(); self.wfile.write(data)
            def local(self):
                return self.headers.get('Host','').split(':')[0] in ('localhost','127.0.0.1')
            def do_GET(self):
                if not self.local(): return self.send_error(403)
                if self.path=='/state':
                    try:
                        state = rpc('status','status')
                    except (OSError, ValueError):
                        return self.send_error(503, 'Control status unavailable')
                    return self.reply(json.dumps(state).encode(),'application/json')
                if self.path!='/': return self.send_error(404)
                page=page_template.replace('TOKEN',token).replace('MODE','模拟' if simulate else '实机')
                self.reply(page.encode(),'text/html; charset=utf-8')
            def do_POST(self):
                if (self.path!='/action' or not self.local() or self.headers.get('X-Session')!=token
                    or self.headers.get('Origin')!='http://'+self.headers['Host']):
                    return self.send_error(403)
                try:
                    size=int(self.headers.get('Content-Length',0))
                    if not 1<=size<=256: raise ValueError('请求长度无效')
                    d=json.loads(self.rfile.read(size))
                    if len(d['client'])!=36: raise ValueError('页面标识无效')
                    result=rpc(d['client'],d['action'])
                except (KeyError,TypeError,ValueError,OSError) as exc: result={'error':str(exc)}
                self.reply(json.dumps(result).encode(),'application/json')
        ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()

if __name__=='__main__': main()
