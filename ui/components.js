/* Shared telemetry components (GW-UI-003). Plain functions that return markup in
   the page's own style; every page builds its tiles, badges, rows, charts and
   tables from these so nothing is drawn twice in two ways.
   Loaded before app.js; depends only on the helpers defined at the top of this file. */

const $c=id=>document.getElementById(id);
const escC=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

/* ---------- numbers: value and unit are separate spans (units read dimmer) ---------- */
const nf=n=>Number(n||0).toLocaleString();
const kfmt=n=>{n=Number(n||0);return n>=1e9?(n/1e9).toFixed(2)+'B':n>=1e6?(n/1e6).toFixed(2)+'M':n>=1e3?(n/1e3).toFixed(1)+'k':String(Math.round(n));};
const msf=ms=>ms==null?'—':ms>=60000?(ms/60000).toFixed(1)+' min':ms>=1000?(ms/1000).toFixed(ms>=10000?0:1)+' s':Math.round(ms)+' ms';
const gib=mib=>mib==null?'—':(mib/1024).toFixed(1);
const pctf=(a,b)=>b?Math.round(100*a/b)+'%':'—';
const unitv=(v,u)=>`${v}<span class="u">${u||''}</span>`;

/* ---------- states (GW-UI-005): one vocabulary, one colour system (GW-UI-007) ---------- */
const STATE_CLASS={healthy:'ok',active:'ok',ready:'ok',loaded:'ok',
  degraded:'warn',queued:'warn',allocated:'warn',throttled:'warn',saturated:'warn',loading:'warn',waiting:'warn',
  critical:'bad',offline:'bad',failed:'bad',error:'bad',
  idle:'dim',unavailable:'dim',unloaded:'dim',unknown:'dim',running:'info',streaming:'info',starting:'info'};
const STATE_LABEL={allocated:'allocated / idle'};
function badge(state,label,title){
  const cls=STATE_CLASS[state]||'dim';
  return `<span class="badge st-${cls}" title="${escC(title||state)}"><i></i>${escC(label||STATE_LABEL[state]||state)}</span>`;}
function sevBadge(sev){return badge(sev==='critical'?'critical':sev==='warning'?'degraded':sev==='error'?'failed':'healthy',sev);}

/* ---------- KPI tile: VALUE unit / label / supporting context (GW-VIS-002) ---------- */
function kpi(o){
  const cls=o.state?(STATE_CLASS[o.state]||''):'';
  const v=o.value==null?'<span class="dim">—</span>':o.value;
  return `<div class="tile kpi${o.hl?' hl':''}${o.wide?' wide':''}"${o.onclick?` onclick="${o.onclick}" style="cursor:pointer"`:''}${o.title?` title="${escC(o.title)}"`:''}>
    <div class="l">${escC(o.label)}${o.badge?' '+o.badge:''}</div>
    <div class="v${cls?' s-'+cls:''}">${v}${o.unit?`<span class="u">${escC(o.unit)}</span>`:''}</div>
    ${o.sub!=null?`<div class="s">${o.sub}</div>`:''}</div>`;}

/* ---------- metric rows: a label/value list for a section ---------- */
function metricRows(items){
  return `<div class="mrows">`+items.map(m=>`<div class="mr${m.cls?' '+m.cls:''}"${m.title?` title="${escC(m.title)}"`:''}><span class="mk">${escC(m.k)}</span><span class="mv">${m.v==null?'<span class="dim">—</span>':m.v}${m.u?`<span class="u">${escC(m.u)}</span>`:''}</span></div>`).join('')+`</div>`;}

/* ---------- attention banner (GW-OV-007): only actionable findings, with a link ---------- */
function attention(h){
  const rs=(h&&h.reasons)||[];
  if(!rs.length)return '';
  return `<div class="attn st-${STATE_CLASS[h.state]||'warn'}"><div class="attn-h">${badge(h.state)} <b>${rs.length} condition${rs.length>1?'s':''} need${rs.length>1?'':'s'} attention</b> <span class="faint">deterministic rules over the last 15 min · numbers beside each</span></div>`+
    rs.map(r=>`<div class="attn-r"><span>${sevBadge(r.severity)}</span><span class="attn-m">${escC(r.message)}</span><span class="mono faint">${escC(Object.entries(r.numbers||{}).map(([k,v])=>k+'='+(Array.isArray(v)?v.join('+'):v)).join(' '))}</span><a class="attn-go" href="#/${escC(r.page)}">open ${escC(r.page)} →</a></div>`).join('')+`</div>`;}

/* ---------- empty state (GW-VIS-006) ---------- */
const emptyState=t=>`<div class="idle">${escC(t)}</div>`;

/* ---------- bar chart with a tooltip that carries every figure (dataviz rules:
   one hue, ≤24px bars, 2px gaps, current bucket in the accent, no dual axis) ---------- */
const _charts={};
let _chartSeq=0;
function bars(cols,o){
  o=o||{};const id=o.id||('c'+(++_chartSeq));_charts[id]=cols;
  const H=o.height||56;const vals=cols.map(c=>c.v||0);const max=Math.max(...vals,1e-9);
  const imax=vals.reduce((b,v,i)=>v>vals[b]?i:b,0);
  const bar=cols.map((c,i)=>`<div class="ub${c.cur?' cur':''}${c.none?' none':''}" style="height:${c.v>0?Math.max(2,Math.round((H-2)*c.v/max)):0}px" data-c="${id}" data-i="${i}" onpointerenter="chartTip(event)" onpointermove="chartTipMove(event)" onpointerleave="chartTipHide()"></div>`).join('');
  const peak=(vals[imax]>0&&!o.noPeak)?`<span>peak ${o.fmt?o.fmt(vals[imax]):kfmt(vals[imax])} · ${escC(cols[imax].lab)}</span>`:'';
  const first=cols[0]?cols[0].lab:'',last=cols.length?cols[cols.length-1].lab:'';
  return `<div class="cbox">${o.title?`<div class="ctitle">${o.title}</div>`:''}<div class="uchart${o.wide?' months':''}" style="height:${H}px">${bar}</div>
    <div class="uaxis"><span>${escC(o.axisL!=null?o.axisL:first)}</span>${peak}<span>${escC(o.axisR!=null?o.axisR:last)}</span></div></div>`;}
/* stacked variant (two series at most): segs = [a, b] per column, a at the baseline,
   a 2px surface gap between segments, a legend always (identity never colour alone) */
function stackBars(cols,o){
  o=o||{};const id=o.id||('c'+(++_chartSeq));_charts[id]=cols;
  const H=o.height||64;const tot=cols.map(c=>(c.segs||[]).reduce((a,b)=>a+(b||0),0));const max=Math.max(...tot,1e-9);
  const cls=['sa','sb'];
  const bar=cols.map((c,i)=>`<div class="ubs" data-c="${id}" data-i="${i}" onpointerenter="chartTip(event)" onpointermove="chartTipMove(event)" onpointerleave="chartTipHide()">`+
    (c.segs||[]).map((v,j)=>v>0?`<i class="${cls[j]}" style="height:${Math.max(2,Math.round((H-6)*v/max))}px"></i>`:'').join('')+`</div>`).join('');
  const legend=(o.legend||[]).map(([l,k])=>`<span class="lg"><i class="${k}"></i>${escC(l)}</span>`).join('');
  const first=cols[0]?cols[0].lab:'',last=cols.length?cols[cols.length-1].lab:'';
  return `<div class="cbox">${o.title?`<div class="ctitle">${o.title}${legend?` <span class="legend">${legend}</span>`:''}</div>`:''}<div class="uchart stack" style="height:${H}px">${bar}</div>
    <div class="uaxis"><span>${escC(o.axisL!=null?o.axisL:first)}</span><span>${escC(o.axisR!=null?o.axisR:last)}</span></div></div>`;}
function chartTip(ev){
  const el=ev.currentTarget,cols=_charts[el.dataset.c];const c=cols&&cols[+el.dataset.i];if(!c||c.none)return;
  let t=$c('_utip');if(!t){t=document.createElement('div');t.id='_utip';t.className='gputip';document.body.appendChild(t);}
  t.textContent='';
  const h=document.createElement('div');h.className='tt-t';h.textContent=c.title||c.lab;t.appendChild(h);
  (c.rows||[[c.v,'']]).forEach(([v,l])=>{const r=document.createElement('div');const b=document.createElement('b');b.textContent=v;r.appendChild(b);r.appendChild(document.createTextNode(' '+l));t.appendChild(r);});
  t.style.display='block';chartTipMove(ev);}
function chartTipMove(ev){const t=$c('_utip');if(!t||t.style.display==='none')return;
  const w=t.offsetWidth,h=t.offsetHeight;let x=ev.clientX+14,y=ev.clientY+14;
  if(x+w>innerWidth-8)x=ev.clientX-w-14;if(y+h>innerHeight-8)y=ev.clientY-h-14;t.style.left=x+'px';t.style.top=y+'px';}
function chartTipHide(){const t=$c('_utip');if(t)t.style.display='none';}

/* ---------- time buckets from /_dash/stats series ---------- */
const hhmm=t=>new Date(t*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});
const dayhh=t=>{const d=new Date(t*1000);return d.toLocaleDateString([],{month:'short',day:'numeric'})+' '+d.toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});};
function seriesCols(series,key,step,fmt){
  const wide=step>=3600;const now=Date.now()/1000;
  return (series||[]).map(b=>({lab:wide?dayhh(b.t):hhmm(b.t),v:b[key]||0,cur:now>=b.t&&now<b.t+step,
    title:(wide?dayhh(b.t):hhmm(b.t))+' · '+(step>=3600?(step/3600)+' h':(step/60)+' min')+' bucket',
    rows:[[nf(b.req),'requests'],[kfmt(b.in),'tokens in'],[kfmt(b.out),'tokens out'],[b.failed?nf(b.failed):'0','failed'],[b.fallback?nf(b.fallback):'0','fallback'],[b.p95_ms!=null?msf(b.p95_ms):'—','p95 latency'],[nf(b.passthrough||0),'passthrough']]}));}

/* ---------- global time range (GW-UI-004): one row, persists, scopes every page ---------- */
const RANGES=['live','15m','1h','6h','24h','7d'];
let RANGE=(()=>{try{const r=localStorage.getItem('gwRange');return RANGES.includes(r)?r:'live';}catch(e){return 'live';}})();
const rangeName=()=>RANGE==='live'?'15m':RANGE;
const rangeLabel=()=>RANGE==='live'?'live · last 15 min':'last '+RANGE.replace('m',' min').replace('h',' h').replace('d',' d');
function rangeSelector(){
  return `<div class="rsel" title="time range for every chart, stat and table below">`+RANGES.map(r=>`<button class="rbtn${RANGE===r?' on':''}" onclick="setRange('${r}')">${r==='live'?'● live':r}</button>`).join('')+`</div>`;}
function setRange(r){if(!RANGES.includes(r))return;RANGE=r;try{localStorage.setItem('gwRange',r)}catch(e){}
  document.querySelectorAll('.rbtn').forEach(b=>b.classList.toggle('on',b.textContent.replace('● ','')===r));
  if(typeof onRangeChange==='function')onRangeChange();}

/* ---------- object links (GW-UI-008): the same entity opens the same place from any page ---------- */
const linkModel=(m,label)=>m?`<a class="obj mono" href="#/models?m=${encodeURIComponent(m)}" title="open ${escC(m)} on the Models page">${escC(label||m)}</a>`:'<span class="dim">—</span>';
const linkGpu=(i,label,raw)=>`<a class="obj" href="#/gpus?g=${i}" title="open GPU ${i}">${raw?label:escC(label||('GPU '+i))}</a>`;
const linkRequest=(id,label)=>id!=null?`<a class="obj mono" onclick="openRequest(${Number(id)});return false" href="#" title="request detail">${escC(label||('#'+id))}</a>`:'';
const linkTask=(t,label)=>t?`<a class="obj mono" href="#/agentci?task=${encodeURIComponent(t)}" title="open ${escC(t)} on the agent-ci page">${escC(label||t)}</a>`:'';
const linkEvents=(q,label)=>`<a class="obj" href="#/logs?${q||''}">${escC(label||'events')}</a>`;

/* ---------- data table: header spec + rows, numeric alignment, optional sort ---------- */
function table(cols,rows,o){
  o=o||{};
  const head=`<tr>`+cols.map(c=>`<th${c.num?' class="num"':''}${c.title?` title="${escC(c.title)}"`:''}>${c.h}</th>`).join('')+`</tr>`;
  if(!rows.length)return `<table${o.cls?` class="${o.cls}"`:''}>${head}<tr><td colspan="${cols.length}" class="idle">${escC(o.empty||'nothing in this range')}</td></tr></table>`;
  return `<table${o.cls?` class="${o.cls}"`:''}>${head}`+rows.map(r=>`<tr${r._cls?` class="${r._cls}"`:''}${r._onclick?` onclick="${r._onclick}" tabindex="0" onkeydown="if(event.key==='Enter'){${r._onclick}}" style="cursor:pointer"`:''}>`+cols.map(c=>`<td${c.num?' class="num'+(c.dim?' dim':'')+'"':(c.dim?' class="dim"':'')}>${c.f?c.f(r):escC(r[c.k])}</td>`).join('')+`</tr>`).join('')+`</table>`;}

/* ---------- request detail drawer (GW-ACT-012); also the target of linkRequest ---------- */
async function openRequest(id){
  let d;try{d=await(await fetch(withTok('/_dash/request?id='+id),{cache:'no-store'})).json();}catch(e){return;}
  const box=$c('_drawer')||(()=>{const b=document.createElement('div');b.id='_drawer';b.className='drawer';document.body.appendChild(b);return b;})();
  if(d.error){box.innerHTML=`<div class="drawer-h"><b>request</b><button class="btn sm" onclick="closeDrawer()">close</button></div><div class="idle">${escC(d.error)}</div>`;box.style.display='block';return;}
  const rows=[['request',`#${escC(d.id)} · row ${escC(d._id)}`],['when',d.ts?new Date(d.ts*1000).toLocaleString():escC(d.t)],['source / client',`${escC(d.source||'—')} · ${escC(d.client||'')} <span class="faint">${escC(d.ua||'')}</span>`],
    ['requested → served',`${escC(d.requested||'—')} → ${linkModel(d.model)}`],['route reason',`${escC(d.route||'—')}${d.why?' · needs '+escC(d.why):''}${d.fallback?' · fallback':''}`],
    ['status',badge(d.status==='ok'?'healthy':d.status==='FAILED'?'failed':'degraded',d.status)+(d.error?' <span class="s-bad">'+escC(d.error)+'</span>':'')],
    ['timings',`queue ${msf(d.queue_ms)} · TTFT ${msf(d.ttft_ms)} · generation ${msf(d.gen_ms)} · total <b>${msf(d.ms)}</b>`],
    ['tokens',`${nf(d.in)} in · ${nf(d.out)} out · ctx ${nf(d.ctx)}${d.cap?' · cap '+nf(d.cap):''}${d.gen_ms&&d.out?' · '+(d.out/(d.gen_ms/1000)).toFixed(1)+' tok/s':''}`],
    ['stop',`${escC(d.done_reason||'—')}${d.cap_kind?' · capped: '+escC(d.cap_kind):''}${(d.flags||[]).length?' · '+escC(d.flags.join(', ')):''}`],
    ['reply shape',d.shape?`${nf(d.shape.content)} chars · thinking ${nf(d.shape.thinking)} · tool calls ${nf(d.shape.tool_calls)}`:'—'],
    ['policy',d.vetoes?`${d.vetoes} vetoed: ${escC((d.veto_reasons||[]).join(' | '))}`:'no vetoes'],
    ['agent-ci',d.task_id?`${linkTask(d.task_id)} · ${escC(d.stage||'')} · run ${escC(d.run_id||'')} · ${escC(d.project||'')}`:'<span class="dim">not an agent-ci call</span>']];
  box.innerHTML=`<div class="drawer-h"><b>Request #${escC(d.id)}</b><span class="faint">${escC(d.path||'')}</span><button class="btn sm" onclick="closeDrawer()">close</button></div>`+
    `<div class="cfglist">`+rows.map(([k,v])=>`<div><b>${escC(k)}</b><span>${v}</span></div>`).join('')+`</div>`+
    `<div class="row" style="margin-top:10px;gap:12px">${linkEvents('correlation='+encodeURIComponent(d.id),'events for this request')}<a class="obj" href="#/logs?q=${encodeURIComponent('#'+d.id)}">log lines</a></div>`;
  box.style.display='block';}
function closeDrawer(){const b=$c('_drawer');if(b)b.style.display='none';}

/* ---------- line tracks with one time axis (GW-GPU-014..017): several metrics of one
   entity, each on its OWN scale, stacked and sharing x; a single hover reads all of
   them at that time (never a dual axis). Inline SVG; 2px lines; hairline grid. ---------- */
const _tracks={};
function tracks(id,points,specs,o){
  o=o||{};const W=o.width||720,H=o.height||64,PL=44,PR=8;
  _tracks[id]={points,specs};
  const n=points.length;if(!n)return emptyState(o.empty||'no samples in this range');
  const t0=points[0].t,t1=points[n-1].t,span=Math.max(1,t1-t0);
  const xs=points.map(p=>PL+(p.t-t0)/span*(W-PL-PR));
  const html=specs.map((sp,si)=>{
    const vals=points.map(p=>p[sp.k]);const known=vals.filter(v=>v!=null);
    const max=sp.max!=null?sp.max:Math.max(...known,sp.min||0,1e-9)*1.05;const min=sp.min||0;
    const y=v=>H-4-((Math.min(max,Math.max(min,v))-min)/(max-min||1))*(H-10);
    let d='',pen=false;
    vals.forEach((v,i)=>{if(v==null){pen=false;return;}d+=(pen?'L':'M')+xs[i].toFixed(1)+' '+y(v).toFixed(1);pen=true;});
    const th=(sp.thresholds||[]).map(t=>`<line x1="${PL}" x2="${W-PR}" y1="${y(t.v).toFixed(1)}" y2="${y(t.v).toFixed(1)}" class="thr ${t.cls||''}"/><text x="${W-PR-2}" y="${(t.cls==='bad'?y(t.v)-3:y(t.v)+9).toFixed(1)}" class="thrl" text-anchor="end">${escC(t.label||t.v)}</text>`).join('');
    const last=known.length?known[known.length-1]:null;
    return `<div class="trk" data-id="${id}" data-si="${si}"><div class="trkl" title="latest bucket of the range"><span>${escC(sp.label)}</span><b>${last==null?'—':(sp.fmt?sp.fmt(last):last)}<span class="u">${escC(sp.unit||'')}</span></b></div>
      <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" class="trksvg" onpointermove="trackHover(event)" onpointerleave="trackLeave(event)">
        <line x1="${PL}" x2="${W-PR}" y1="${H-4}" y2="${H-4}" class="grid"/><line x1="${PL}" x2="${W-PR}" y1="${(H/2).toFixed(1)}" y2="${(H/2).toFixed(1)}" class="grid"/>
        <text x="${PL-4}" y="9" class="tick" text-anchor="end">${sp.fmt?sp.fmt(max):Math.round(max)}</text><text x="${PL-4}" y="${H-4}" class="tick" text-anchor="end">${min}</text>
        ${th}<path d="${d}" class="ln" style="stroke:${sp.color||'var(--blue)'}"/>
        <line class="xh" x1="-10" x2="-10" y1="0" y2="${H}"/><circle class="xd" r="3.5" cx="-10" cy="-10" style="fill:${sp.color||'var(--blue)'}"/></svg></div>`;
  }).join('');
  const axis=`<div class="trkaxis" style="padding-left:${PL/W*100}%"><span>${escC(o.fmtTime?o.fmtTime(t0):hhmm(t0))}</span><span>${escC(o.fmtTime?o.fmtTime(t1):hhmm(t1))}</span></div>`;
  return `<div class="trkbox" id="trk-${id}">${html}${axis}</div>`;}
function trackHover(ev){
  const svg=ev.currentTarget,trk=svg.parentElement,id=trk.dataset.id,T=_tracks[id];if(!T)return;
  const box=svg.getBoundingClientRect();const W=svg.viewBox.baseVal.width,PL=44,PR=8;
  const fx=(ev.clientX-box.left)/box.width*W;const n=T.points.length;const t0=T.points[0].t,t1=T.points[n-1].t;
  const frac=Math.min(1,Math.max(0,(fx-PL)/(W-PL-PR)));const tt=t0+frac*(t1-t0);
  let j=0,best=1e18;T.points.forEach((p,i)=>{const dd=Math.abs(p.t-tt);if(dd<best){best=dd;j=i;}});
  const p=T.points[j];const x=PL+(p.t-t0)/Math.max(1,t1-t0)*(W-PL-PR);
  document.querySelectorAll(`#trk-${id} .trk`).forEach(el=>{
    const si=+el.dataset.si,sp=T.specs[si],s=el.querySelector('svg'),H=s.viewBox.baseVal.height;
    const v=p[sp.k];const max=sp.max!=null?sp.max:Math.max(...T.points.map(q=>q[sp.k]).filter(q=>q!=null),sp.min||0,1e-9)*1.05;const min=sp.min||0;
    const y=v==null?-10:H-4-((Math.min(max,Math.max(min,v))-min)/(max-min||1))*(H-10);
    const xh=s.querySelector('.xh');xh.setAttribute('x1',x);xh.setAttribute('x2',x);
    const xd=s.querySelector('.xd');xd.setAttribute('cx',x);xd.setAttribute('cy',y);});
  let t=$c('_utip');if(!t){t=document.createElement('div');t.id='_utip';t.className='gputip';document.body.appendChild(t);}
  t.textContent='';const h=document.createElement('div');h.className='tt-t';h.textContent=(T.specs[0]&&T.specs[0].fmtTime?T.specs[0].fmtTime(p.t):dayhh(p.t))+(p.n?' · '+p.n+' samples':'');t.appendChild(h);
  T.specs.forEach(sp=>{const r=document.createElement('div');const b=document.createElement('b');b.textContent=p[sp.k]==null?'—':(sp.fmt?sp.fmt(p[sp.k]):p[sp.k])+(sp.unit||'');r.appendChild(b);r.appendChild(document.createTextNode(' '+sp.label));t.appendChild(r);});
  (T.extraRows||[]).forEach(f=>{const row=f(p);if(!row)return;const r=document.createElement('div');const b=document.createElement('b');b.textContent=row[0];r.appendChild(b);r.appendChild(document.createTextNode(' '+row[1]));t.appendChild(r);});
  t.style.display='block';chartTipMove(ev);}
function trackLeave(ev){const id=ev.currentTarget.parentElement.dataset.id;document.querySelectorAll(`#trk-${id} .xh`).forEach(l=>{l.setAttribute('x1',-10);l.setAttribute('x2',-10);});document.querySelectorAll(`#trk-${id} .xd`).forEach(c=>c.setAttribute('cx',-10));chartTipHide();}
