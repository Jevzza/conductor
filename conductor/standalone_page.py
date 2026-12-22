"""The standalone page (one self-contained HTML document, served by standalone.py).

Rules it keeps: every press shows something at once, before the server answers; names only ever go in through
textContent; a server that stops answering is said so on screen; it works with one thumb on a 360 px phone.
"""

PAGE = r"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name=theme-color content="#101114"><link rel=icon href="data:,">
<title>Conductor</title><style>
:root{--bg:#101114;--fg:#e8e6e1;--mute:#9a9aa2;--card:#1b1c21;--line:#2c2d34;--bad:#f08080;--good:#7fce9a}
*{box-sizing:border-box}
[hidden]{display:none!important}
html{-webkit-text-size-adjust:100%;text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:16px system-ui,sans-serif;display:flex;justify-content:center;touch-action:manipulation}
main{width:100%;max-width:560px;min-width:0;padding:14px max(14px,env(safe-area-inset-right)) calc(84px + env(safe-area-inset-bottom)) max(14px,env(safe-area-inset-left))}
h1{font-size:18px;margin:0 0 4px}
#song{min-height:1.3em;overflow-wrap:anywhere}
#msg{color:var(--mute);font-size:14px;margin:2px 0 12px;min-height:1.3em;overflow-wrap:anywhere}
button,select,input{font:inherit;color:var(--fg);touch-action:manipulation}
button{font-weight:600;border-radius:12px;border:2px solid var(--line);background:var(--card);cursor:pointer;
 -webkit-tap-highlight-color:transparent;-webkit-user-select:none;user-select:none;min-width:0}
button:active{transform:scale(.97);filter:brightness(1.35)}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #5aa9e6;outline-offset:2px}
button:disabled{opacity:.6;cursor:default}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.grid button{font-size:20px;min-height:72px;padding:8px}
button.on{border-color:var(--c);box-shadow:0 0 0 2px var(--c) inset;background:var(--t)}
button.wait{animation:pulse .7s ease-in-out infinite alternate}
@keyframes pulse{from{opacity:1}to{opacity:.55}}
#calm{--c:#5aa9e6;--t:#22333f}#build{--c:#c9a227;--t:#37311f}#fight{--c:#e07b39;--t:#3b2b24}#horde{--c:#d64545;--t:#3a2227}
#boss{--c:#9b59d0;--t:#2f253d;grid-column:span 2}
.row{display:flex;gap:10px;margin-top:10px}.row button{flex:1;font-size:17px;min-height:60px}
.lab{display:block;margin-top:14px;color:var(--mute);font-size:14px}
#vol{width:100%;height:44px;margin:0;accent-color:#5aa9e6;touch-action:pan-y}
select,input[type=text]{width:100%;min-width:0;min-height:48px;font-size:16px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px}
#pl{margin-top:4px}
.add{display:flex;gap:8px;margin-top:4px}.add input{flex:1}.add button{flex:none;min-height:48px;min-width:84px;padding:0 14px}
.note{font-size:14px;margin-top:8px;color:var(--mute);overflow-wrap:anywhere}
.bad{color:var(--bad)}.good{color:var(--good)}
.card{margin-top:14px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px;overflow-wrap:anywhere}
.bar{height:8px;background:var(--line);border-radius:4px;margin-top:8px;overflow:hidden}
.bar i{display:block;height:100%;width:0;background:#5aa9e6;transition:width .4s}
#res{display:flex;gap:8px;align-items:center;justify-content:space-between;font-size:15px}
#resx{flex:none;width:44px;height:44px;font-size:20px;line-height:1;border-width:1px}
.ch-h{display:flex;justify-content:space-between;gap:8px;font-weight:600}#chw{color:var(--mute);font-weight:500;white-space:nowrap}
#cht{color:var(--mute);font-size:14px;margin:4px 0 8px}canvas{width:100%;display:block}
#say h2{font-size:14px;margin:0 0 6px;color:var(--mute);font-weight:600}
#say p{display:flex;margin:4px 0;font-size:15px}#say p b{flex:none;width:54px;color:var(--mute);font-weight:500}
#drv{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
#drv span{font-size:13px;border:1px solid var(--line);border-radius:999px;padding:3px 9px;color:var(--mute)}
#lost,#toast{position:fixed;left:0;right:0;z-index:5;margin:auto;max-width:560px;text-align:center;overflow-wrap:anywhere}
#lost{top:0;padding:calc(12px + env(safe-area-inset-top)) 14px 12px;background:#7a1f24;color:#fff;font-weight:600}
#lost.soft{background:#2b3a4a}
#toast{bottom:calc(14px + env(safe-area-inset-bottom));width:calc(100% - 28px);padding:14px;border-radius:12px;background:#33353e;
 border:1px solid #4a4c57;box-shadow:0 6px 24px #000a}
#toast.err{background:#5a2226;border-color:#9a4046}
body.off main{opacity:.55}
@media (orientation:landscape) and (max-height:500px){
 main{max-width:none;padding-top:8px}h1{display:none}#lost,#toast{max-width:none}
 .grid{grid-template-columns:repeat(5,1fr)}#boss{grid-column:auto}.grid button{font-size:17px;min-height:84px}}
@media (prefers-reduced-motion:reduce){button.wait{animation:none;opacity:.7}.bar i{transition:none}}
</style></head><body>
<div id=lost role=alert hidden></div>
<main>
<h1>Conductor</h1><div id=song>Connecting...</div><div id=msg></div>
<div class=grid>
<button type=button id=calm>Calm</button><button type=button id=build>Tension</button>
<button type=button id=fight>Fight</button><button type=button id=horde>Horde</button>
<button type=button id=boss>Boss</button></div>
<div class=row><button type=button id=pause>Play</button><button type=button id=next>Next song</button></div>
<label class=lab for=vol>Volume</label><input id=vol type=range min=0 max=1 step=0.01 value=0.25>
<section id=say class=card hidden><h2>What it's thinking</h2>
<p id=see><b>Sees</b> <span></span></p><p id=react><b>Does</b> <span></span></p><p id=why><b>Why</b> <span></span></p><div id=drv></div></section>
<section id=chg class=card hidden><div class=ch-h><span id=chk></span><span id=chw></span></div>
<div id=cht></div><canvas id=lanes height=10></canvas></section>
<label class=lab for=pl>Playlist</label><select id=pl><option value="">Loading...</option></select>
<form id=addf><label class=lab for=url>Add a playlist</label>
<div class=add><input id=url type=text inputmode=url enterkeyhint=go autocomplete=off autocapitalize=off spellcheck=false
 placeholder="Spotify or YouTube Music link"><button id=addb>Add</button></div></form>
<div id=addmsg class=note role=status hidden></div>
<div id=job class=card hidden><div id=jobt></div><div class=bar><i id=jobb></i></div><div id=jobq class=note hidden></div></div>
<div id=res class=card hidden><span id=rest></span><button type=button id=resx aria-label="Hide this message">&times;</button></div>
</main><div id=toast role=status hidden></div><script>
'use strict';
const $=id=>document.getElementById(id),STATES=['calm','build','fight','horde','boss'];
const NAMES={calm:'Calm',build:'Tension',fight:'Fight',horde:'Horde',boss:'Boss'};
const NOLIST='No songs ready yet - add or pick a playlist below';
const set=(el,t)=>{t=t==null?'':String(t);if(el.textContent!==t)el.textContent=t};

// -- messages --
let toastT=0;
function toast(t,err){set($('toast'),t);$('toast').className=err?'err':'';$('toast').hidden=false;
 clearTimeout(toastT);toastT=setTimeout(()=>{$('toast').hidden=true},err?6000:2500)}
function addNote(t,kind){set($('addmsg'),t);$('addmsg').className='note '+(kind||'');$('addmsg').hidden=!t}

// -- talking to the server --
let gen=0,busy=0,fails=0,last=null,starting=false;   // gen: a status asked for before a press must not undo that press
async function call(path,body,ms){
 const c=new AbortController(),t=setTimeout(()=>c.abort(),ms);
 try{
  const r=await fetch(path,body===undefined?{signal:c.signal,cache:'no-store'}:
   {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:c.signal});
  let d=null;try{d=await r.json()}catch(e){}
  if(d&&d.starting){starting=true;throw new Error('Conductor is still starting - one moment')}
  starting=false;
  if(!r.ok||!d)throw new Error(d&&d.error||'Conductor answered with an error ('+r.status+')');
  return d;
 }catch(e){
  if(e.name==='AbortError')throw Object.assign(new Error('Conductor is taking too long to answer'),{net:true});
  if(e instanceof TypeError)throw Object.assign(new Error("Can't reach Conductor"),{net:true});
  throw e;
 }finally{clearTimeout(t)}}
function link(ok,e){
 fails=ok?0:fails+1;
 const soft=!ok&&starting,off=!ok&&(soft||fails>1);
 $('lost').hidden=!off;$('lost').className=soft?'soft':'';document.body.classList.toggle('off',off);
 if(off)set($('lost'),soft?'Starting - loading your songs...':
  e.net?e.message+'. Is its window on the PC still open? Trying again...':e.message)}
async function post(path,body,btn,ms){
 gen++;busy++;if(btn)btn.classList.add('wait');
 try{const d=await call(path,body||{},ms||15000);link(true);last=d;return d}
 catch(e){if(e.net){fails=Math.max(fails,1);link(false,e)}
  toast(e.net?e.message+" - that press didn't go through":e.message,true);throw e}
 finally{gen++;busy--;if(btn)btn.classList.remove('wait');if(!busy&&last)show(last)}}
async function poll(){
 if(!busy){const g=gen;
  try{const d=await call('/status',undefined,6000);if(g===gen){last=d;show(d)}link(true)}
  catch(e){link(false,e)}}
 setTimeout(poll,document.hidden?3000:(fails?1500:700))}

// -- buttons --
const quiet=()=>{};
const light=st=>{for(const k of STATES){$(k).classList.toggle('on',k===st);$(k).setAttribute('aria-pressed',k===st)}};
for(const s of STATES)$(s).onclick=()=>{
 light(s);set($('msg'),NAMES[s]+'...');
 post('/state',{state:s},$(s)).then(d=>{if(!d.playlist)toast(NOLIST,true)},quiet)};
$('pause').onclick=()=>{
 const play=!last||last.paused;set($('msg'),play?'Starting the music...':'Fading out...');
 post(play?'/play':'/pause',{},$('pause')).then(d=>{if(!d.playlist)toast(NOLIST,true)},quiet)};
$('next').onclick=()=>{
 set($('msg'),'Next song...');
 post('/next',{},$('next')).then(d=>toast(d.playlist?(d.paused?'Next song - press Play to hear it':'Next song - coming up'):NOLIST,!d.playlist),quiet)};

// volume: follows the finger (one request at a time, always ending on the last value)
const vol=$('vol');let volT=0,volBusy=false,volNext=null;
function sendVol(){if(volBusy||volNext===null)return;const v=volNext;volNext=null;volBusy=true;
 call('/volume',{volume:v},8000).catch(e=>toast(e.message,true)).then(()=>{volBusy=false;volT=Date.now();setTimeout(sendVol,60)})}
vol.oninput=()=>{volT=Date.now();volNext=+vol.value;sendVol()};
vol.onchange=()=>{vol.oninput();vol.blur()};

// playlist
const pl=$('pl');let filled='',plWait='';
pl.onchange=()=>{const n=pl.value;pl.blur();if(!n)return;
 plWait=n;pl.disabled=true;set($('msg'),'Loading '+n+'...');toast('Loading '+n+'...');
 post('/playlist',{name:n},null,90000).then(d=>toast(d.msg||n,d.playlist!==n&&!d.job&&!/^Processing/.test(d.msg)),quiet)
  .then(()=>{plWait='';pl.disabled=false;filled='';if(last)show(last)})};

// add a playlist: the form gives Enter, the phone keyboard's Go and the button the same path
let adding=false,addedAt=0;
$('addf').onsubmit=ev=>{ev.preventDefault();if(adding)return;
 const u=$('url').value.trim();
 if(!u){addNote('Paste a playlist link into the box first','bad');$('url').focus();return}
 adding=true;$('addb').disabled=true;set($('addb'),'Adding...');addNote('Sending the link...');hideRes();
 post('/add',{url:u},null,20000).then(d=>{$('url').value='';$('url').blur();addedAt=Date.now();
   addNote('Got it - starting the download. Progress shows here.','good')},
  e=>addNote(e.message,'bad')).then(()=>{adding=false;$('addb').disabled=false;set($('addb'),'Add');if(last)show(last)})};

let resSeen=0;
function hideRes(){if(last&&last.result)resSeen=last.result.id;$('res').hidden=true}
$('resx').onclick=hideRes;
function showJob(s){
 const j=s.job,r=s.result;
 $('job').hidden=!j;
 if(j){if(addedAt){addedAt=0;addNote('')}
  set($('jobt'),j.text);$('jobb').style.width=(Math.max(0,Math.min(1,+j.frac||0))*100).toFixed(1)+'%';
  const q=Math.floor((j.quiet_s||0)/60);$('jobq').hidden=q<5;
  set($('jobq'),'No news for '+q+' minutes. It waits while a Darktide mission is running; otherwise it may have stopped (see cache/addlist.log).')}
 if(r&&r.id!==resSeen&&!j){const bad=r.state==='error';
  if($('res').hidden||$('res').dataset.id!==String(r.id)){$('res').dataset.id=r.id;toast((bad?'Failed: ':'Finished: ')+r.text,bad)}
  if(addedAt){addedAt=0;addNote('')}
  set($('rest'),(bad?'Failed: ':'Finished: ')+r.text);$('rest').className=bad?'bad':'good';$('res').hidden=false}
 else $('res').hidden=true;
 if(addedAt&&Date.now()-addedAt>20000){addedAt=0;addNote('No progress yet - if nothing appears, see cache/addlist.log','bad')}}

// what it's thinking
function showSay(y){
 const ok=y&&typeof y==='object'&&(y.see||y.react||y.why);$('say').hidden=!ok;if(!ok)return;
 for(const k of ['see','react','why']){$(k).hidden=!y[k];set($(k).querySelector('span'),y[k])}
 const D=Array.isArray(y.drivers)?y.drivers.filter(d=>Array.isArray(d)&&d.length>1).slice(0,6):[];
 $('drv').hidden=!D.length;
 $('drv').replaceChildren(...D.map(d=>{const e=document.createElement('span'),n=Number(d[1]);
  e.textContent=d[0]+' '+(Number.isFinite(n)?String(+n.toFixed(2)):d[1]);return e}))}

function show(s){
 if(busy)return;                                     // a press is on its way: keep what it shows
 light(s.paused?null:s.state);showChange(s.change);showSay(s.say);showJob(s);
 set($('pause'),s.paused?'Play':'Pause');
 set($('song'),s.song?(s.paused?'Paused: ':'')+s.song:(s.playlist?'Press a state to start':'No music yet'));
 set($('msg'),s.msg);
 if(!volBusy&&volNext===null&&Date.now()-volT>1200)vol.value=s.volume;
 const L=s.playlists||[],sig=JSON.stringify([L,!s.playlist]);
 if(!plWait&&document.activeElement!==pl){
  if(filled!==sig){pl.textContent='';
   const opt=(v,t)=>{const o=document.createElement('option');o.value=v;o.textContent=t;pl.appendChild(o)};
   if(!L.length)opt('','(no playlists yet - add one below)');else if(!s.playlist)opt('','Pick a playlist...');
   for(const p of L)opt(p.name,p.name+(p.total?(p.ready>=p.total?' ('+p.total+' songs)':p.ready?' ('+p.ready+'/'+p.total+' ready)':' ('+p.total+' songs, not processed - pick to process)'):' (empty)'));
   filled=sig}
  pl.value=s.playlist||''}}

// the change card: lead-in (from your press: the current music alone) | the blend | lead-out (the new part alone)
const COL={drums:'#e07b39',bass:'#c9a227',melody:'#5aa9e6',hook:'#d64545',sound:'#9b59d0',vocal:'#888'};
let ch=null,chAt=0,raf=0;
function kick(){if(!raf&&ch)raf=requestAnimationFrame(drawChange)}
window.addEventListener('resize',kick);
function drawChange(){raf=0;if(!ch)return;
 $('chg').hidden=false;
 const si=ch.starts_in-(performance.now()-chAt)/1000,L=Math.max(.3,ch.length);
 const pre=Math.max(2,ch.lead||0),post=Math.max(2,.35*L),T=pre+L+post;
 set($('chw'),si>0.05?'blend in '+si.toFixed(1)+'s':(si>-L?'blending '+Math.min(100,(-si/L*100)).toFixed(0)+'%':(si>-L-post?'landed':'done')));
 const cv=$('lanes'),dpr=devicePixelRatio||1,lanes=(ch.lanes||[]).filter(l=>l.pts&&l.pts.length),rh=18,lw=84,top=14;
 const W=cv.clientWidth,H=top+lanes.length*rh+4;cv.style.height=H+'px';cv.width=W*dpr;cv.height=H*dpr;
 const g=cv.getContext('2d');g.scale(dpr,dpr);g.clearRect(0,0,W,H);g.font='11px system-ui';
 const mute='#9a9aa2',line='#2c2d34',fg='#e8e6e1';
 const X=t=>lw+t/T*(W-lw),xs=X(pre),xe=X(pre+L);
 g.fillStyle=fg;g.globalAlpha=.06;g.fillRect(xs,top,xe-xs,H-top);g.globalAlpha=1;           // the blend window
 g.fillStyle=mute;if(xs-lw>40)g.fillText('lead-in',lw+2,10);g.fillText('blend '+L.toFixed(1)+'s',xs+2,10);if(W-xe>44&&xe-xs>60)g.fillText('lead-out',xe+2,10);
 lanes.forEach((ln,i)=>{const y=top+i*rh,k=(ln.lane.split(' ')[1]||''),c=COL[k]||(ln.lane.startsWith('Old')?'#5aa9e6':'#e07b39');
  const P=ln.pts,b=y+rh-4,h=rh-4,v0=P[0][1],v1=P[P.length-1][1];
  g.fillStyle=mute;g.fillText(ln.lane,0,y+12);g.strokeStyle=line;g.strokeRect(lw,y,W-lw,h);
  g.beginPath();g.moveTo(lw,b);g.lineTo(lw,b-v0*h);for(const [x,v] of P)g.lineTo(X(pre+x*L),b-v*h);g.lineTo(W,b-v1*h);g.lineTo(W,b);g.closePath();
  g.globalAlpha=(ln.lane.startsWith('A')||ln.lane.startsWith('Old'))?.55:.9;g.fillStyle=c;g.fill();g.globalAlpha=1});
 g.strokeStyle=mute;g.setLineDash([3,3]);for(const x of [xs,xe]){g.beginPath();g.moveTo(x,top);g.lineTo(x,H);g.stroke()}g.setLineDash([]);
 const t=pre-si;if(t>=0&&t<=T){const x=X(t);g.fillStyle=fg;g.fillRect(x-1,top-2,2,H-top+2)}
 if(si>-L-post)kick()}                               // stops once the change is over (a phone's battery)
function showChange(c){if(!c)return;
 const drift=ch?Math.abs(c.starts_in-(ch.starts_in-(performance.now()-chAt)/1000)):9;
 if(!ch||c.id!==ch.id||c.actual!==ch.actual||drift>0.3){ch=c;chAt=performance.now();kick()}
 set($('chk'),(NAMES[c.from_state]||'Start')+' → '+(NAMES[c.to_state]||'')+' · '+c.kind);
 set($('cht'),(c.same_song?'Same song, new part: ':(c.from?c.from+' → ':''))+c.to+(c.layered?(c.actual?'  (as built)':'  (planned)'):''))}
poll();
</script></body></html>"""
