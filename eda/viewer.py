"""Local 3-plane viewer for all exams. Run: eda/.venv/bin/python eda/viewer.py  ->  http://127.0.0.1:8765
Serves only to this computer; nothing is uploaded."""
import json, re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import nibabel as nib, numpy as np
R = Path(__file__).resolve().parents[1] / "dataset/training_ds"
CASES = [dict(id=Path(s["image"]["path"]).name.removesuffix(".nii.gz"), cls=s["class"]) for s in json.load(open(R / "dataset.json"))["samples"]]
IDS = {c["id"] for c in CASES}
load = lambda k, c: np.asanyarray(nib.load(R / k / f"{c}.nii.gz").dataobj)
PAGE = """<!doctype html><meta charset=utf-8><title>PANKCC viewer</title><style>
body{margin:0;background:#111;color:#ddd;font:14px system-ui;display:flex;height:100vh}#l{width:190px;display:flex;flex-direction:column;padding:8px;gap:6px}
#s{flex:1}select{background:#1c1c1c;color:#ddd;border:1px solid #333}main{flex:1;padding:8px;overflow:auto}canvas{background:#000;image-rendering:auto;cursor:crosshair}
.r{display:flex;gap:10px;flex-wrap:wrap}.b{margin:6px 0;display:flex;gap:18px;flex-wrap:wrap;align-items:center}</style>
<div id=l><select id=f><option value=1>Positive (211)<option value=0>Negative (275)<option value=a>All (486)</select><select id=s size=20></select></div>
<main><div class=b><b id=t></b><label>Brightness <input id=w type=range min=5 max=100 value=50></label><label><input id=o type=checkbox checked> Show label (L)</label>
<button id=j>Jump to tumour</button><span id=p></span></div><div class=r><div>Axial<br><canvas id=c0></canvas></div><div>Coronal<br><canvas id=c1></canvas><br>Sagittal (anterior on left)<br><canvas id=c2></canvas></div></div>
<p>Scroll = change slice. Click = move all planes there. Up/Down = previous/next exam. Patient's right is on the left of the image.</p></main><script>
const X=256,Y=208,Z=72,$=i=>document.getElementById(i);let C=[],V,M,c=[128,120,30],q=0;
const at=(x,y,z)=>x*Y*Z+y*Z+z;
// each view: width,height,css size, (col,row)->voxel, scroll axis
const W=[[X,Y,800,650,(i,j)=>[X-1-i,Y-1-j,c[2]],2],[X,Z,480,324,(i,j)=>[X-1-i,c[1],Z-1-j],1],[Y,Z,390,324,(i,j)=>[c[0],Y-1-i,Z-1-j],0]];
function draw(){if(!V)return;const g=255/(+$('w').value/50*160),on=$('o').checked&&M;W.forEach(([w,h,cw,ch,f],k)=>{const e=$('c'+k);e.width=w;e.height=h;e.style.width=cw+'px';e.style.height=ch+'px';
const x=e.getContext('2d'),d=x.createImageData(w,h),m=(i,j)=>i>=0&&j>=0&&i<w&&j<h&&M[at(...f(i,j))];
for(let j=0,n=0;j<h;j++)for(let i=0;i<w;i++,n+=4){const v=Math.min(255,V[at(...f(i,j))]*g);let r=[v,v,v];
if(on&&m(i,j)&&!(m(i-1,j)&&m(i+1,j)&&m(i,j-1)&&m(i,j+1)))r=[255,120,30];d.data[n]=r[0];d.data[n+1]=r[1];d.data[n+2]=r[2];d.data[n+3]=255}x.putImageData(d,0,0)});$('p').textContent=`x ${c[0]}  y ${c[1]}  z ${c[2]}`}
function jump(){if(!M)return;let n=0,s=[0,0,0];for(let x=0;x<X;x++)for(let y=0;y<Y;y++)for(let z=0;z<Z;z++)if(M[at(x,y,z)]){n++;s[0]+=x;s[1]+=y;s[2]+=z}if(n)c=s.map(v=>Math.round(v/n));draw()}
async function open_(){const id=$('s').value,my=++q;if(!id)return;const b=new Uint8Array(await(await fetch('/v/'+id)).arrayBuffer());if(my!==q)return;const N=X*Y*Z;V=b.subarray(0,N);M=b.length>N?b.subarray(N):null;
$('t').textContent=id+(M?'  positive':'  negative');$('j').disabled=!M;M?jump():draw()}
function list(){const f=$('f').value;$('s').innerHTML=C.filter(k=>f=='a'||k.cls==f).map(k=>`<option>${k.id}`).join('');$('s').selectedIndex=0;open_()}
$('f').onchange=list;$('s').onchange=open_;$('w').oninput=draw;$('o').onchange=draw;$('j').onclick=jump;
onkeydown=e=>{if(e.key=='l'){$('o').checked^=1;draw()}else if(e.target!=$('s')&&e.target!=$('w')&&/Arrow(Up|Down)/.test(e.key)){e.preventDefault();const s=$('s');s.selectedIndex=Math.max(0,Math.min(s.length-1,s.selectedIndex+(e.key=='ArrowDown'?1:-1)));open_()}};
W.forEach((v,k)=>{const e=$('c'+k);e.onwheel=ev=>{ev.preventDefault();const a=v[5];c[a]=Math.max(0,Math.min([X,Y,Z][a]-1,c[a]-Math.sign(ev.deltaY)));draw()};
e.onclick=ev=>{c=v[4](Math.min(v[0]-1,Math.floor(ev.offsetX/v[2]*v[0])),Math.min(v[1]-1,Math.floor(ev.offsetY/v[3]*v[1])));draw()}});
fetch('/cases').then(r=>r.json()).then(j=>{C=j;list()})</script>"""
class H(BaseHTTPRequestHandler):
    def do_GET(s):
        m = re.fullmatch(r"/v/(\w+)", s.path)
        if s.path == "/": b, t = PAGE.encode(), "text/html"
        elif s.path == "/cases": b, t = json.dumps(CASES).encode(), "application/json"
        elif m and m[1] in IDS:
            a = load("imagesTr", m[1]).astype(np.float32); hi = np.percentile(a[a > 0], 99.5)
            b = (np.clip(a / hi, 0, 1) * 255).astype(np.uint8).tobytes(); t = "application/octet-stream"
            if (R / "labelsTr" / f"{m[1]}.nii.gz").exists(): b += (load("labelsTr", m[1]) > 0).astype(np.uint8).tobytes()
        else: return s.send_error(404)
        s.send_response(200); s.send_header("Content-Type", t); s.send_header("Content-Length", str(len(b))); s.end_headers(); s.wfile.write(b)
    def log_message(s, *a): pass
if __name__ == "__main__":
    print("Open http://127.0.0.1:8765  (Ctrl+C to stop)", flush=True); ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
