const $=id=>document.getElementById(id);
let _lastGpus=null;   // the last non-empty nvidia-smi sample: a slow poll must not blank the GPU tiles for one tick
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const gb=n=>n?(n/1073741824).toFixed(1)+' GB':'—';
const fmt=n=>Number(n||0).toLocaleString();
const usd=n=>'$'+Number(n||0).toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2});
// --- Usage card: the cost and the tokens of ONE period, side by side; arrows walk the
// months and end on all time. The period chosen here also scopes the by-model tables below.
let savePg=0,_saveU=null;
function savePages(u){
  const ms=(u&&u.months)||[];const pages=ms.map(m=>Object.assign({kind:'month'},m));
  pages.push({kind:'all',label:'All time',saved:(u&&u.saved_usd)||0,avoided:(u&&u.total_avoided_usd)||((u&&u.saved_usd)||0),gpu_saved:(u&&u.gpu_saved_usd)||0,req:(u&&u.requests)||0,in:(u&&u.input_tokens)||0,
    out:(u&&u.output_tokens)||0,note:'since '+((u&&u.since)||''),by_model:(u&&u.by_model)||[]});
  return pages;}
function saveSel(u){const p=savePages(u);if(savePg>=p.length)savePg=0;return p[savePg];}
function saveFlip(dir,ev){if(ev)ev.stopPropagation();const n=savePages(_saveU).length;savePg=(savePg+dir+n)%n;renderSave();}
const usd0=n=>Math.abs(Number(n||0))<10?usd(n):'$'+Math.round(Number(n||0)).toLocaleString();
const pct=(a,b)=>(b>0&&a!=null)?((a-b)/b*100):null;
const signed=(v,f)=>v==null?'—':(v>=0?'+':'−')+f(Math.abs(v));
const pctTxt=v=>v==null?'':(v>=0?'+':'−')+Math.abs(v).toFixed(0)+'%';
const dcls=v=>v==null?'':v>=0?'up':'dn';
const dayN=(a,b)=>Math.round((Date.parse(b)-Date.parse(a))/864e5);
const mday=d=>String(Number(d.slice(8,10)));
const MON=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
const mon=ym=>MON[Number(ym.slice(5,7))-1]||ym;
const ymShort=ym=>mon(ym)+' '+ym.slice(0,4);
// derived tokenomics for any {saved,in,out,req,days?}
function ueco(p){const tok=(p.in||0)+(p.out||0);return{
  tok, rate:tok?p.saved/(tok/1e6):null, outsh:tok?100*(p.out||0)/tok:null,
  perReq:p.req?p.saved/p.req:null, tokReq:p.req?tok/p.req:null,
  perDay:p.days?p.saved/p.days:null, tokDay:p.days?tok/p.days:null};}
// previous period of a month page: the next older month in the list
function uprev(u,p){if(p.kind!=='month')return null;const ms=u.months||[];const i=ms.findIndex(m=>m.ym===p.ym);return i>=0?ms[i+1]||null:null;}
function ucardChart(u,p){
  // one column per day of the month (or per month on the all-time page); hover carries cost AND tokens
  let cols=[],axisL='',axisR='',note='';
  if(p.kind==='month'){
    if(!p.start||!p.end)return '';
    const byd={};(u.days||[]).forEach(d=>byd[d.d]=d);
    const n=dayN(p.start,p.end)+1;const t0=Date.parse(p.start);
    let seen=0,pre=0;
    for(let i=0;i<n;i++){const d=new Date(t0+i*864e5).toISOString().slice(0,10);const v=byd[d];
      const known=u.daily_since&&d>=u.daily_since;
      if(v)seen+=v.saved;
      cols.push({k:d,lab:mday(d),saved:v?v.saved:0,in:v?v.in:0,out:v?v.out:0,req:v?v.req:0,none:!known&&!v,cur:d===u.today});}
    pre=Math.max(0,p.saved-seen);
    axisL=mon(p.ym)+' '+mday(p.start);axisR=(p.current?'today · ':'')+mon(p.end.slice(0,7))+' '+mday(p.end);
    if(!u.daily_since)note='daily detail starts after the next gateway restart';
    else if(u.daily_since>p.start&&pre>0.005)note=`daily detail since ${mon(u.daily_since.slice(0,7))} ${mday(u.daily_since)} · ${usd(pre)} of this month came before it`;
  }else{
    const ms=(u.months||[]).slice().reverse();if(ms.length<2)return '';
    ms.forEach(m=>cols.push({k:m.ym,lab:ymShort(m.ym),saved:m.saved,in:m.in,out:m.out,req:m.req,days:m.days,cur:m.current}));
  }
  if(!cols.some(c=>c.saved>0)&&!note)return '';
  const max=Math.max(...cols.map(c=>c.saved),1e-9);
  const imax=cols.reduce((b,c,i)=>c.saved>cols[b].saved?i:b,0);
  _ucols=cols;
  const bars=cols.map((c,i)=>`<div class="ub${c.cur?' cur':''}${c.none?' none':''}" style="height:${c.saved>0?Math.max(2,Math.round(62*c.saved/max)):0}px" data-i="${i}" onpointerenter="utipShow(event)" onpointermove="utipMove(event)" onpointerleave="utipHide()"></div>`).join('');
  const peak=(p.kind==='month'&&cols[imax].saved>0)?`<span>peak ${usd0(cols[imax].saved)} · day ${esc(cols[imax].lab)}</span>`:'';
  const axis=p.kind==='month'?`<div class="uaxis"><span>${esc(axisL)}</span>${peak}<span>${esc(axisR)}</span></div>`
    :`<div class="uaxis months">${cols.map(c=>`<span>${esc(c.lab)}</span>`).join('')}</div>`;
  return `<div class="uchart${p.kind==='all'?' months':''}" title="">${bars}</div>${axis}${note?`<div class="s dim" style="margin-top:4px">${esc(note)}</div>`:''}`;}
let _ucols=[];
function utipShow(ev){const c=_ucols[+ev.currentTarget.dataset.i];if(!c||c.none)return;
  let t=$('_utip');if(!t){t=document.createElement('div');t.id='_utip';t.className='gputip';document.body.appendChild(t);}
  t.textContent='';const e=ueco(c);
  const add=(v,l,cls)=>{const r=document.createElement('div');const b=document.createElement('b');b.textContent=v;r.appendChild(b);r.appendChild(document.createTextNode(' '+l));if(cls)r.className=cls;t.appendChild(r);};
  const h=document.createElement('div');h.className='tt-t';h.textContent=c.days?c.lab+' · '+c.days+' days':c.k;t.appendChild(h);
  add(usd(c.saved),'saved vs cloud');add(ktok(e.tok),'tokens · '+ktok(c.in)+' in · '+ktok(c.out)+' out');
  add(fmt(c.req),'requests');if(e.rate!=null)add('$'+e.rate.toFixed(2),'per 1M tokens');
  if(c.days&&e.perDay!=null)add(usd(e.perDay),'per day');
  t.style.display='block';utipMove(ev);}
function utipMove(ev){const t=$('_utip');if(!t||t.style.display==='none')return;
  const w=t.offsetWidth,h=t.offsetHeight;let x=ev.clientX+14,y=ev.clientY+14;
  if(x+w>innerWidth-8)x=ev.clientX-w-14;if(y+h>innerHeight-8)y=ev.clientY-h-14;t.style.left=x+'px';t.style.top=y+'px';}
function utipHide(){const t=$('_utip');if(t)t.style.display='none';}
function saveTile(u){
  _saveU=u;const pages=savePages(u),p=saveSel(u),e=ueco(p),prev=uprev(u,p),pe=prev?ueco(prev):null;
  const nav=pages.length>1?`<span class="savenav"><a onclick="saveFlip(-1,event)" title="earlier">&#8249;</a>${savePg+1}/${pages.length}<a onclick="saveFlip(1,event)" title="later / all time">&#8250;</a></span>`:'';
  const tag=p.kind==='all'?`<span class="chip">${esc(p.note)}</span>`
           :p.current?`<span class="chip acc">month to date · ${p.days||'?'} of ${p.days_in_month||'?'} days</span>`
           :p.days?`<span class="chip">${p.days} days${p.note?' · '+esc(p.note):''}</span>`:'';
  // comparison with the previous month: per-day rate first (spans differ), then the totals
  let delta='';
  if(prev&&pe){
    const rd=pct(e.perDay,pe.perDay),td=pct(p.saved,prev.saved),kd=pct(e.tok,pe.tok);
    delta=`<div class="udelta">vs ${esc(prev.label.split(' ')[0])}${prev.days?' ('+prev.days+' days)':''}: `+
      (rd!=null?`<span class="${dcls(rd)}">${pctTxt(rd)}</span> per day · `:'')+
      `<span class="${dcls(td)}">${signed(p.saved-prev.saved,usd0)} (${pctTxt(td)})</span> total · `+
      `tokens <span class="${dcls(kd)}">${signed(e.tok-pe.tok,ktok)} (${pctTxt(kd)})</span></div>`;
  }else if(p.kind==='all'&&(u.months||[]).length>1){
    const best=(u.months||[]).reduce((b,m)=>m.saved>b.saved?m:b);
    delta=`<div class="udelta">${(u.months||[]).length} months · best <b>${esc(best.label)}</b> ${usd0(best.saved)} · ${ktok(best.in+best.out)} tokens</div>`;
  }
  const proj=(p.current&&e.perDay!=null&&p.remaining_days!=null)?`<span title="month to date plus the current per-day rate for the ${p.remaining_days} days left"><b>${usd0(p.saved+e.perDay*p.remaining_days)}</b> projected by ${mon(p.ym)} ${p.days_in_month}</span>`:'';
  const met=[e.rate!=null?`<span title="blended cloud rate: saved ÷ million tokens; rises with heavier output"><b>$${e.rate.toFixed(2)}</b>/Mtok</span>`:'',
    e.outsh!=null?`<span title="share of tokens that were output (priced ${(u.pricing||{}).output_per_mtok||'?'}× vs ${(u.pricing||{}).input_per_mtok||'?'} in)"><b>${e.outsh.toFixed(1)}%</b> output</span>`:'',
    e.perReq!=null?`<span><b>$${e.perReq.toFixed(3)}</b>/req</span>`:'',
    e.tokReq!=null?`<span><b>${ktok(e.tokReq)}</b> tok/req</span>`:'',
    `<span><b>${fmt(p.req)}</b> req</span>`,proj].filter(Boolean).join('');
  return `<div class="tile ucard" id="savetile">
    <div class="l"><span onclick="saveFlip(1)" style="cursor:pointer" title="click to flip period">Saved vs cloud · ${esc(p.label)}</span>${tag}${nav}</div>
    <div class="uhero">
      <div><div class="v s-ok">${usd(p.avoided!=null?p.avoided:p.saved)}</div><div class="s">${e.perDay!=null?'<b>'+usd(e.perDay)+'</b> per day · ':''}${esc((u.pricing||{}).label||'cloud rate')}${p.gpu_saved>0?' · incl. '+usd(p.gpu_saved)+' GPU/voice':''}</div></div>
      <div><div class="v">${ktok(e.tok)}</div><div class="s">tokens · <b>${ktok(p.in)}</b> in · <b>${ktok(p.out)}</b> out</div></div>
    </div>${delta}${ucardChart(u,p)}<div class="umetrics">${met}</div></div>`;}
function saveTable(u){
  const p=saveSel(u);
  return `<tr><th>Model <span class="savesub">· ${esc(p.label)}</span></th><th class="num">Req</th><th class="num">Tokens</th><th class="num">Saved</th></tr>`+
    ((p.by_model||[]).map(m=>`<tr><td class="mono wrap">${esc(m.model)}</td><td class="num">${fmt(m.req)}</td>
       <td class="num dim">${ktok(m.in+m.out)}</td><td class="num s-ok">${usd(m.saved)}</td></tr>`).join('')
      ||`<tr><td colspan="4" class="idle">no usage yet</td></tr>`);}
function saveMonthsTable(u){
  // one row per month: the cost, the tokens behind it and the rates that make months comparable
  const ms=u.months||[];if(!ms.length)return `<div class="dim" style="margin-bottom:10px">Per-month totals appear after the gateway is restarted with monthly tracking.</div>`;
  const max=Math.max(...ms.map(m=>m.saved),1e-9);const sel=saveSel(u);
  const row=(m,i)=>{const e=ueco(m),prev=ms[i+1],pe=prev?ueco(prev):null;const rd=pe?pct(e.perDay,pe.perDay):null;
    return `<tr class="${sel.kind==='month'&&sel.ym===m.ym?'ucur':''}" style="cursor:pointer" onclick="savePg=${i};renderSave()" title="show this month in the card">
      <td>${esc(m.label)}${m.current?' <span class="chip acc" style="padding:0 6px;font-size:10px">to date</span>':''}${m.note?' <span class="dim">('+esc(m.note)+')</span>':''}</td>
      <td class="num dim">${m.days||'—'}</td>
      <td class="num"><span class="ubar" style="width:${Math.max(2,Math.round(70*m.saved/max))}px"></span><span class="s-ok"><b>${usd(m.saved)}</b></span></td>
      <td class="num ${rd==null?'dim':rd>=0?'s-ok':'dim'}">${rd==null?'—':pctTxt(rd)}</td>
      <td class="num">${e.perDay==null?'—':usd(e.perDay)}</td>
      <td class="num"><b>${ktok(e.tok)}</b></td><td class="num dim">${ktok(m.in)}</td><td class="num dim">${ktok(m.out)}</td>
      <td class="num dim">${e.outsh==null?'—':e.outsh.toFixed(1)+'%'}</td>
      <td class="num">${fmt(m.req)}</td><td class="num dim">${e.rate==null?'—':'$'+e.rate.toFixed(2)}</td></tr>`;};
  const a={saved:u.saved_usd,in:u.input_tokens,out:u.output_tokens,req:u.requests},ea=ueco(a);
  return `<table style="margin-bottom:12px"><tr><th>Month</th><th class="num" title="days the gateway was counting in that month">Days</th><th class="num">Saved</th><th class="num" title="per-day rate vs the previous month">Δ /day</th><th class="num">$ / day</th><th class="num">Tokens</th><th class="num">In</th><th class="num">Out</th><th class="num">Out %</th><th class="num">Req</th><th class="num" title="saved ÷ million tokens">$ / Mtok</th></tr>`+
    ms.map(row).join('')+
    `<tr><td><b>All time</b> <span class="dim">since ${esc(u.since||'')}</span></td><td class="num dim">${u.since&&u.today?dayN(u.since,u.today)+1:'—'}</td>
       <td class="num s-ok"><b>${usd(u.saved_usd)}</b></td><td class="num dim">—</td><td class="num">${u.since&&u.today?usd(u.saved_usd/(dayN(u.since,u.today)+1)):'—'}</td>
       <td class="num"><b>${ktok(ea.tok)}</b></td><td class="num dim">${ktok(u.input_tokens)}</td><td class="num dim">${ktok(u.output_tokens)}</td>
       <td class="num dim">${ea.outsh==null?'—':ea.outsh.toFixed(1)+'%'}</td><td class="num"><b>${fmt(u.requests)}</b></td><td class="num dim">${ea.rate==null?'—':'$'+ea.rate.toFixed(2)}</td></tr></table>`;}
function policyTile(p){
  p=p||{};const a=p.active;
  if(!a)return `<div class="tile"><div class="l">Action policy</div><div class="v dim" style="font-size:15px">off</div><div class="s">no task has pushed one</div></div>`;
  const last=(p.events||[]).filter(e=>e.task===a.task).slice(-1)[0];
  return `<div class="tile ${p.vetoes?'hl':''}" title="tool calls are vetoed before the client executes them"><div class="l">Action policy</div><div class="v" style="font-size:15px">${esc(a.task)}</div><div class="s">${p.vetoes?'<span class="s-warn">'+fmt(p.vetoes)+' vetoed</span>':'<span class="s-ok">0 vetoed</span>'} · ${(a.protected_paths||[]).length} protected · install ${a.allow_install?'allowed':'declared only'}${last?'<br><span class="dim" title="'+esc(last.refused.map(r=>r.reason).join(' | '))+'">last: '+esc(last.refused[0].tool)+' — '+esc(last.refused[0].reason.slice(0,60))+'</span>':''}</div></div>`;}
function recsPanel(intel){
  const rs=(intel&&intel.recommendations)||[];
  if(!rs.length)return '';
  return `<div class="sec"><h3>Recommendations <span class="cnt" title="Each one is derived from a rule over measured telemetry and quotes the numbers that produced it. Nothing here is generated from prose.">?</span></h3>`+
    rs.map(r=>`<div class="rec"><span>${sevBadge(r.severity||'warning')}</span><div><div>${esc(r.message||'')}</div><div class="s"><b>→</b> ${esc(r.recommendation)}</div></div><span class="mono faint">${esc(Object.entries(r.numbers||{}).map(([k,v])=>k+'='+(typeof v==='number'?(Math.round(v*100)/100):v)).join(' '))}</span></div>`).join('')+`</div>`;}
function policyLine(p){
  p=p||{};const a=p.active;
  if(!a)return `<span class="dim">action policy: off — no task has pushed one</span>`;
  return `action policy: <b>${esc(a.task)}</b> · ${p.vetoes?'<span class="s-warn">'+fmt(p.vetoes)+' vetoed</span>':'<span class="s-ok">0 vetoed</span>'} · ${(a.protected_paths||[]).length} protected paths · install ${a.allow_install?'allowed':'declared only'}`;}
function evRow(e){
  const sev=e.severity==='critical'||e.severity==='error'?'bad':e.severity==='warning'?'warn':'dim';
  const ent=e.entity_type==='model'?linkModel(e.entity_id):e.entity_type==='task'?linkTask(e.entity_id):e.entity_type==='request'?linkRequest(e.correlation_id||e.entity_id):'';
  const lq=e.correlation_id&&/^\d+$/.test(String(e.correlation_id))?'#'+e.correlation_id:e.entity_type==='model'?'model='+e.entity_id:e.entity_type==='task'?'task='+e.entity_id:e.entity_type==='gpu'&&e.entity_id!=null?'GPU '+e.entity_id:'';
  const when=new Date(e.ts*1000);const tlab=(Date.now()-e.ts*1000>86400000?when.toLocaleDateString([],{month:'short',day:'numeric'})+' ':'')+when.toLocaleTimeString([],{hour:'2-digit',minute:'2-digit',second:'2-digit'});
  return `<div class="evrow" title="${esc(e.source||'')}"><span class="t">${esc(tlab)}</span><span class="badge st-${sev}"><i></i>${esc(e.severity)}</span><span class="m"><span class="ty mono">${esc(e.type)}</span>${esc(e.message)}${ent?' · '+ent:''}${lq?` <a class="obj faint" href="#/logs?q=${encodeURIComponent(lq)}" title="log lines">log</a>`:''}${e.meta&&Object.keys(e.meta).length?` <span class="faint mono" title="${esc(JSON.stringify(e.meta))}">meta</span>`:''}</span></div>`;}
function relTable(u){
  const p=saveSel(u);const rows=(p.by_model||[]).filter(m=>(m.rel_req||0)>0);
  if(!rows.length)return `<tr><td colspan="7" class="idle">no generations counted yet (tracking starts with this gateway version)</td></tr>`;
  const pc=(n,d)=>d?`${fmt(n)} <span class="dim">(${(100*n/d).toFixed(1)}%)</span>`:'—';
  return `<tr><th>Model <span class="savesub">· ${esc(p.label)}</span></th><th class="num">Counted</th><th class="num" title="reply carried no content and no tool call">Empty</th><th class="num" title="empty because the reasoning stream hit the output cap first">Reasoning ate budget</th><th class="num" title="stopped at num_predict or the context window">Capped</th><th class="num" title="client asked for JSON/schema output and the reply did not parse">Bad JSON</th><th class="num">Usable</th></tr>`+
    rows.map(m=>{const bad=(m.empty||0)+(m.bad_json||0);const ok=m.rel_req-bad;const cls=ok/m.rel_req>=0.97?'s-ok':ok/m.rel_req>=0.9?'s-warn':'s-bad';
      return `<tr><td class="mono wrap">${esc(m.model)}</td><td class="num">${fmt(m.rel_req)}</td><td class="num">${pc(m.empty||0,m.rel_req)}</td><td class="num">${pc(m.empty_reasoning||0,m.rel_req)}</td><td class="num">${pc(m.capped||0,m.rel_req)}</td><td class="num">${pc(m.bad_json||0,m.rel_req)}</td><td class="num ${cls}"><b>${(100*ok/m.rel_req).toFixed(1)}%</b></td></tr>`;}).join('');}
function renderSave(){if(!_saveU)return;utipHide();const t=$('savetile');if(t)t.outerHTML=saveTile(_saveU);
  const s=$('ovsave');if(s)s.innerHTML=saveTable(_saveU);const m=$('ovmonths');if(m)m.innerHTML=saveMonthsTable(_saveU);const r=$('ovrel');if(r)r.innerHTML=relTable(_saveU);}
const ktok=n=>{n=Number(n||0);return n>=1e6?(n/1e6).toFixed(2)+'M':n>=1e3?(n/1e3).toFixed(1)+'k':String(n);};
const secs=ms=>{ms=Math.max(0,ms);const s=Math.floor(ms/1000);return Math.floor(s/60)+':'+String(s%60).padStart(2,'0');};
const upt=s=>{const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return (h?h+'h ':'')+m+'m';};
const post=(action,extra)=>fetch(withTok('/_dash/action'),{method:'POST',
  headers:{'Content-Type':'application/json'},body:JSON.stringify(Object.assign({action},extra||{}))});

let D=null, ST=null, PQ={}, page='overview', _if=[], _ifAt=0, _mctlSig='', _loglines=[];
let _msort={k:'name',d:1}, _lib=null, _libLoading=false;

/* ---------- shared renderers ---------- */
function gpusOfModel(model){
  const pl=Object.values((D&&D.placements)||{}).find(p=>p.model===model);
  if(!pl)return null;
  return Object.entries(pl.gpus).filter(([,v])=>v.model_mib>0).map(([i])=>+i);}
function renderInflight(){
  const el=$('inflight'); if(!el)return;
  const dt=Date.now()-_ifAt;
  el.innerHTML=_if.map(r=>{
    const e=r.elapsed_ms+dt, stall=(r.phase==='streaming')?(r.stall_ms+dt):0;
    // a prefill inside its allowance is the model reading a long prompt, not a fault:
    // amber only in the last fifth of the allowance, red when it is over
    const pre=!r.aborted&&(r.phase_ui==='prefill'||r.phase_ui==='connecting')&&r.prefill_limit_s;
    const sev=r.aborted?'bad':pre?(e>r.prefill_limit_s*1000?'bad':e>r.prefill_limit_s*800?'warn':''):e>180000?'bad':(e>60000?'warn':'');
    const stallb=stall>15000?`<span class="stall">no output ${Math.floor(stall/1000)}s</span>`:'';
    const ph=r.phase_ui||(r.phase==='streaming'?'decoding':r.phase);
    const phb=badge(ph==='decoding'?'running':ph==='queued'?'queued':ph==='cancelled'||ph==='aborted'?'failed':'starting',ph,
      ph==='prefill'?'the model is reading the prompt (a non-streaming reply stays here until it is complete)':ph==='queued'?'waiting for the generation slot':ph);
    const gl=gpusOfModel(r.model);
    const prog=ph==='decoding'?`${fmt(r.out)} tok · <b>${r.tps}</b> tok/s`:ph==='queued'?`waited ${msf(r.queue_ms+dt)}`:ph==='prefill'?`~${ktok(r.tokens_cal||r.tokens)} prompt tokens${r.prefill_limit_s?` · <span title="the wait for the first token is sized from the prompt: load time + prompt tokens at the floor reading speed">first token within ${secs(r.prefill_limit_s*1000)}</span>`:''}`:'';
    const ctxocc=r.ctx?`${ktok((r.tokens||0)+(r.out||0))} / ${ktok(r.ctx)} ctx · ${Math.min(100,Math.round(((r.tokens||0)+(r.out||0))/r.ctx*100))}%`:'';
    let tbar='';
    if(r.cap>0){
      const pct=Math.min(100,Math.round(r.out/r.cap*100));
      const bc=pct>=95?'hot':(pct>=80?'warn':'acc');
      tbar=`<div class="tokbar"><div class="tokbar-l"><span>output tokens</span>
          <span class="mono ${pct>=95?'s-bad':pct>=80?'s-warn':'dim'}">${fmt(r.out)} / ${fmt(r.cap)} · ${pct}%</span></div>
        <div class="bar ${bc}"><span style="width:${pct}%"></span></div></div>`;
    }
    return `<div class="ifrow ${sev}"><div class="ifmain"><span class="iftime mono">${secs(e)}</span>
      <span class="ifmodel mono">${linkModel(r.model)}<span class="dim"> · ${esc(r.path)}</span>${gl?` <span class="faint">on ${gl.map(i=>linkGpu(i)).join(' + ')}</span>`:''}</span>
      ${phb}${r.source?`<span class="ifsrc" title="${esc(r.ua||'no user-agent')}${r.client?' — from '+esc(r.client):''}">${esc(r.source)}</span>`:''}
      <span class="ifmeta">${prog}</span>${r.early_headers?`<span class="chip" title="the response headers were sent and keep-alive bytes flow, so the client keeps waiting while the model reads">keep-alive</span>`:''}${stallb}
      <button class="ifx" title="cancel this generation: the client gets a clean end" onclick="cancelRequest(${r.id},'${esc(r.model)}')">✕ cancel</button></div>
      <div class="ifsub dim">queue ${msf(r.queue_ms)}${r.ttfb_ms!=null?' · first byte '+msf(r.ttfb_ms):''} · ${ctxocc||'ctx unknown'}${r.aborted?' · <span class="s-bad">'+esc(r.aborted)+'</span>':''}</div>${tbar}</div>`;
  }).join('')||'<div class="idle">idle — no requests in flight</div>';
  const n=$('ifn'); if(n)n.textContent=_if.length||'';
}
function cancelRequest(id,model){
  if(!confirm('Cancel request #'+id+' ('+model+')?\n\nThe generation stops and the client receives an ended response. This is logged as an event.'))return;
  post('cancel',{id}).then(tick);
}
function gpuBars(gpus){
  return (gpus||[]).map(x=>{
    const pct=x.total?Math.round(x.used/x.total*100):0;
    // bar LENGTH = VRAM fullness (informational); COLOR = temperature (the real health
    // signal). Full VRAM on an idle, cool card is normal — it should read calm, not alarming.
    const t=x.temp;
    const cls=(t!=null&&t>=84)?'hot':(t!=null&&t>=75)?'warn':'';
    return `<div style="margin-bottom:13px">
      <div style="display:flex;justify-content:space-between;gap:8px;font-size:12.5px">
        <span>GPU ${x.index} <span class="dim">${esc((x.name||'').replace('NVIDIA GeForce ',''))}</span></span>
        <span class="mono dim">${fmt(x.used)}/${fmt(x.total)} MiB · ${x.util}% · ${x.temp==null?'—':x.temp+'°C'}${x.power==null?'':' · '+Math.round(x.power)+' W'}</span></div>
      <div class="bar ${cls}"><span style="width:${pct}%"></span></div></div>`;
  }).join('')||'<div class="idle">no nvidia-smi</div>';
}
function statusCell(s){
  const cls=s==='ok'?'s-ok':(s==='FAILED'?'s-bad':'s-warn');
  return `<span class="${cls}">●</span> ${esc(s)}`;
}
function recentRows(list,limit){
  return (list||[]).slice(0,limit||1e9).map(r=>{
    const served=(r.fallback||r.why)?`${esc(r.requested||r.model)} <span class="faint">→</span> <b>${esc(r.model)}</b>`:esc(r.model);
    const capbadge=r.capped?` <span class="chip bad" title="${r.cap_kind==='context'?'prompt filled the context window — no room left to reply':r.cap_kind==='output'?'hit the output cap ('+fmt(r.cap)+' tokens)':'stopped at length'}">capped: ${esc(r.cap_kind||'length')}</span>`:'';
    const vetobadge=r.vetoes?` <span class="chip warn" title="${esc((r.veto_reasons||[]).join(' | '))}">vetoed ×${r.vetoes}</span>`:'';
    const fl=r.flags||[];const relbadge=(fl.includes('empty_reasoning')?` <span class="chip bad" title="the model reasoned for ${fmt((r.shape||{}).thinking||0)} characters and hit the output cap before writing an answer">reasoning ate budget</span>`:fl.includes('empty')?` <span class="chip bad" title="the reply carried no content and no tool call">empty reply</span>`:'')+(fl.includes('bad_json')?` <span class="chip warn" title="structured output was requested and the reply does not parse as JSON">bad JSON</span>`:'')+(fl.includes('prefill_timeout')?` <span class="chip bad" title="ran out of time while the model was still reading the prompt">prefill timeout</span>`:'')+(fl.includes('client_gone')?` <span class="chip warn" title="the client hung up before the first token">client left</span>`:'')+(fl.includes('context_exceeded')?` <span class="chip warn" title="the prompt exceeds the context window; refused, not cut">prompt refused</span>`:'')+(fl.includes('prompt_truncated')?` <span class="chip bad" title="the prompt exceeded the context window and Ollama kept about half of it">prompt truncated</span>`:'');
    const whybadge=r.why?` <span class="chip warn" title="the selected model lacks a capability this request needs (${esc(r.why)}) — the gateway rerouted it to a capable model">needs ${esc(r.why)}</span>`:'';
    const tok=(r.in!=null&&r.out!=null&&(r.in||r.out))?`${ktok(r.in)} <span class="faint">→</span> ${ktok(r.out)}`:`~${ktok(r.tokens)}`;
    const src=r.source?`<span class="srcchip" title="${esc(r.ua||'no user-agent')}${r.client?' — from '+esc(r.client):''}">${esc(r.source)}</span>`:'<span class="faint">—</span>';
    return `<tr><td class="mono dim">${esc(r.t)}</td><td>${src}</td><td class="mono wrap">${served}${whybadge}${capbadge}${relbadge}${vetobadge}</td>
      <td class="num mono">${tok}</td><td class="num mono dim">${ktok(r.ctx)}</td>
      <td>${statusCell(r.status)}</td><td class="num dim">${fmt(r.ms)}</td></tr>`;
  }).join('')||`<tr><td colspan="7" class="idle">no requests yet</td></tr>`;
}
const RECENT_HEAD=`<tr><th>Time</th><th>Source</th><th>Model (requested → served)</th><th class="num">Tokens in → out</th><th class="num">ctx</th><th>Status</th><th class="num">ms</th></tr>`;

let _atRows=[],_atSig='',_atOffset=0,_atBusy=false;
function atParams(){
  const v=id=>(($(id)||{}).value||'').trim();
  const kind=v('fkind')||'smart';
  return {kind,q:v('fq'),model:v('fmodel'),source:v('fsource'),status:v('fstatus'),route:v('froute'),min:v('fmin')};}
let _atQ=null;
function atQueueFetch(){clearTimeout(_atQ);_atQ=setTimeout(atFetch,250);}
async function atFetch(more){
  if(_atBusy)return;_atBusy=true;
  const p=atParams();if(!p.model&&PQ.model){p.model=PQ.model;const fm=$('fmodel');if(fm&&![...fm.options].some(o=>o.value===PQ.model)){fm.innerHTML+=`<option selected>${esc(PQ.model)}</option>`;}}
  if(!more)_atOffset=0;
  const q=`range=${rangeName()}&limit=200&offset=${_atOffset}&kind=${p.kind}`+(p.q?'&q='+encodeURIComponent(p.q):'')+(p.model?'&model='+encodeURIComponent(p.model):'')+(p.source?'&source='+encodeURIComponent(p.source):'')+(p.status?'&status='+encodeURIComponent(p.status):'')+(p.route?'&route='+encodeURIComponent(p.route):'')+(p.min&&p.min!=='0'?'&min_ms='+p.min:'');
  try{const r=await(await fetch(withTok('/_dash/requests?'+q),{cache:'no-store'})).json();_atRows=more?_atRows.concat(r.rows||[]):(r.rows||[]);_atOffset=_atRows.length;}
  catch(e){}
  _atBusy=false;_atSig=JSON.stringify(p)+rangeName();
  atRender();
}
function atMore(){atFetch(true);}
function anomalies(r,p95){
  const a=[];
  if(r.status&&r.status!=='ok')a.push([r.status,'bad',r.error||r.status]);
  if(r.fallback)a.push(['fallback','warn','served by a fallback model']);
  if(r.why)a.push(['needs '+r.why,'warn','capability reroute']);
  if(r.cap_kind)a.push(['capped: '+r.cap_kind,'bad',r.cap_kind==='context'?'prompt filled the context window':'hit the output cap']);
  if((r.queue_ms||0)>5000)a.push(['waited '+msf(r.queue_ms),'warn','queued behind the generation slot']);
  if(p95&&r.ms>p95*2&&r.status==='ok')a.push(['slow','warn','more than twice the p95 of this range']);
  const fl=r.flags||[];
  if(fl.includes('prefill_timeout'))a.push(['prefill timeout','bad','ran out of time while the model was still reading the prompt'+(r.error?': '+r.error:'')]);
  if(fl.includes('client_gone'))a.push(['client left','warn','the client hung up before the first token'+(r.error?': '+r.error:'')]);
  if(fl.includes('context_exceeded'))a.push(['prompt refused','warn','the prompt exceeds the context window; the client was told to compact it (HTTP 400, context_length_exceeded)']);
  if(fl.includes('prompt_truncated'))a.push(['prompt truncated','bad','the prompt exceeded the context window and Ollama kept about half of it']);else if(fl.includes('prompt_exceeds_context'))a.push(['prompt > window','warn','the estimated prompt exceeds the context window']);
  if(fl.includes('empty_reasoning'))a.push(['reasoning ate budget','bad','']);else if(fl.includes('empty'))a.push(['empty reply','bad','']);
  if(fl.includes('bad_json'))a.push(['bad JSON','warn','']);
  if(r.vetoes)a.push(['vetoed ×'+r.vetoes,'warn',(r.veto_reasons||[]).join(' | ')]);
  return a;}
function atRender(){
  const el=$('athist');if(!el)return;
  const p=atParams();const st=ST||{};const p95=(st.latency_ms||{}).p95;
  // selects keep every value the range has seen
  const fill=(id,vals,label)=>{const s=$(id);if(!s)return;const cur=s.value||(id==='fmodel'?(PQ.model||''):'');const opts=[...new Set(vals.filter(Boolean))].sort();
    if(s.dataset.n!==String(opts.length)){s.innerHTML=`<option value="">${label}</option>`+opts.map(v=>`<option${v===cur?' selected':''}>${esc(v)}</option>`).join('');s.dataset.n=String(opts.length);s.value=cur;}};
  fill('fmodel',((st.by_model)||[]).map(m=>m.model),'any model');
  fill('fsource',((st.by_source)||[]).map(m=>m.source),'any source');
  fill('fgpu',Object.values((D&&D.placements)||{}).flatMap(pl=>Object.keys(pl.gpus)).map(i=>'GPU '+i),'any GPU');
  const g=(($('fgpu')||{}).value||'').replace('GPU ','');const anom=($('fanom')||{}).checked;
  let rows=_atRows;
  if(g!=='')rows=rows.filter(r=>(gpusOfModel(r.model)||[]).includes(+g));
  if(anom)rows=rows.filter(r=>anomalies(r,p95).length);
  $('rcn').textContent=rows.length?rows.length+(rows.length>=200?'+':'')+' shown':'';
  const m=$('atmore');if(m)m.style.display=_atRows.length&&_atRows.length%200===0?'':'none';
  if(p.kind==='passthrough'){
    el.innerHTML=table([{h:'Time',f:r=>`<span class="mono dim">${esc(r.t)}</span>`},{h:'Request',f:r=>`<span class="mono">${esc(r.method)} ${esc(r.path)}</span>`},{h:'Model',f:r=>r.model?linkModel(r.model):'<span class="faint">—</span>'},
      {h:'Bytes',num:1,f:r=>nf(r.bytes)},{h:'Status',f:r=>statusCell(r.status)},{h:'ms',num:1,f:r=>nf(r.ms)}],rows,{empty:'no passthrough traffic in this range'});
    return;}
  el.innerHTML=table([
    {h:'Time',f:r=>`<span class="mono dim">${esc(r.t)}</span>`},
    {h:'Source',f:r=>r.source?`<span class="srcchip" title="${esc(r.ua||'')}${r.client?' — '+esc(r.client):''}">${esc(r.source)}</span>`:'<span class="faint">—</span>'},
    {h:'Requested',f:r=>`<span class="mono dim">${esc(r.requested||'—')}</span>`},
    {h:'Served',f:r=>linkModel(r.model)},
    {h:'Route',f:r=>`<span class="${r.route==='fallback'||r.route==='capability'?'s-warn':'dim'}">${esc(r.route||'—')}</span>`,title:'why this model: explicit tag, alias default, dashboard override, capability reroute, complexity rule, or fallback after a failure'},
    {h:'GPU',f:r=>{const gl=gpusOfModel(r.model);return gl?gl.map(i=>linkGpu(i,String(i))).join('+'):'<span class="faint">—</span>';},title:'from the model placement recorded at load; unknown when the model was loaded before the journal follower'},
    {h:'Queue',num:1,dim:1,f:r=>msf(r.queue_ms)},{h:'TTFT',num:1,dim:1,f:r=>msf(r.ttft_ms)},{h:'Gen',num:1,dim:1,f:r=>msf(r.gen_ms)},
    {h:'Total',num:1,f:r=>`<b>${msf(r.ms)}</b>`},
    {h:'tok/s',num:1,dim:1,f:r=>r.gen_ms&&r.out?(r.out/(r.gen_ms/1000)).toFixed(1):'—'},
    {h:'In → out',num:1,f:r=>`<span class="mono">${ktok(r.in)} <span class="faint">→</span> ${ktok(r.out)}</span>`},
    {h:'ctx',num:1,dim:1,f:r=>ktok(r.ctx)},
    {h:'Status',f:r=>statusCell(r.status)+anomalies(r,p95).map(([l,c,t])=>` <span class="chip ${c}" title="${esc(t)}">${esc(l)}</span>`).join('')},
    {h:'agent-ci',f:r=>r.task_id?`${linkTask(r.task_id)} <span class="faint">${esc(r.stage||'')}</span>`:''}],
    rows.map(r=>Object.assign({},r,{_onclick:`openRequest(${r._id})`,_cls:anomalies(r,p95).some(a=>a[1]==='bad')?'anom-bad':anomalies(r,p95).length?'anom-warn':''})),
    {empty:'no requests match in this range'});
}

/* passthrough traffic: embeddings, /api/tags, pulls, non-chat /v1/*. It skips
   context sizing and failover, so there is no ctx or requested->served story. */
const PROXY_HEAD=`<tr><th>Time</th><th>Request</th><th>Model</th><th class="num">Bytes</th><th>Status</th><th class="num">ms</th></tr>`;
function proxyRows(list,limit){
  return (list||[]).slice(0,limit||1e9).map(r=>
    `<tr><td class="mono dim">${esc(r.t)}</td>
      <td class="mono wrap"><span class="faint">${esc(r.method)}</span> ${esc(r.path)}</td>
      <td class="mono wrap dim">${r.model?esc(r.model):'—'}</td>
      <td class="num mono dim">${fmt(r.bytes)}</td>
      <td>${statusCell(r.status)}</td><td class="num dim">${fmt(r.ms)}</td></tr>`
  ).join('')||`<tr><td colspan="6" class="idle">no passthrough traffic yet</td></tr>`;
}

/* the effective failover path: primary -> fallbacks, with each model's capabilities */
function routeStrip(rt){
  rt=rt||{}; const chain=rt.chain||[];
  if(!chain.length)return '<div class="idle">no routing info</div>';
  const strip=chain.map((x,i)=>{
    const caps=x.caps?`<span class="faint"> · ${esc(x.caps.filter(c=>c!=='completion').join(', ')||'text-only')}</span>`:'';
    const lbl=i?'':(rt.override?'override · ':'default · ');
    return `${i?'<span class="faint" style="margin:0 8px">→</span>':''}<span class="chip ${i?'':'acc'} mono" title="${i?'fallback #'+i:'primary (serves Cline)'}">${lbl}${esc(x.model)}${caps}</span>`;
  }).join('');
  return `<div style="line-height:2.2">${strip}</div>
    <div class="note" style="margin-top:6px">Attempt order for Cline traffic. <b>Capability failover:</b> a request is routed
    past any model missing something it needs — e.g. screenshots in the task need <b>vision</b> — straight to the next capable
    model (shown as a <span class="chip warn">needs vision</span> row + the caps-rerouted counter). A client-sent <b>think</b>
    flag is simply stripped for non-thinking models (think:stripped in the log) — the chosen model keeps serving. <b>Error
    failover:</b> a failed attempt (timeout / upstream error) falls through to the next model in the chain (counted as fb).</div>`;
}

let _gpuSig='',_gpuData=null;
async function gpuFetch(){
  try{_gpuData=await(await fetch(withTok('/_dash/gpu?range='+rangeName()),{cache:'no-store'})).json();}catch(e){return;}
  gpuRender();
}
function gpuRender(){
  const d=D,G=_gpuData;if(!d||!G||!$('gcards'))return;
  const gpus=d.gpu||[];const summ={};(G.summary||[]).forEach(s=>summ[s.gpu]=s);const per=G.per_gpu||{};
  const ser={};(G.series||[]).forEach(x=>ser[x.gpu]=x.points);
  const ins=G.insights||[];
  $('ginsights').innerHTML=ins.length?`<div class="attn st-${ins.some(i=>i.severity==='critical')?'bad':'warn'}"><div class="attn-h">${badge(ins.some(i=>i.severity==='critical')?'critical':'degraded')} <b>${ins.length} insight${ins.length>1?'s':''} over ${escC(rangeLabel())}</b> <span class="faint">explicit rules over the samples · ratios beside each</span></div>`+
    ins.map(i=>`<div class="insight"><span>${sevBadge(i.severity)}</span><span>${linkGpu(i.gpu)} · ${esc(i.message)}</span><span class="mono faint">${esc(Object.entries(i.numbers||{}).map(([k,v])=>k+'='+v).join(' '))}</span></div>`).join('')+`</div>`
    :`<div class="s dim" style="margin-bottom:14px">${badge('healthy')} no efficiency, saturation, thermal, throttle or power rule fired over ${esc(rangeLabel())}</div>`;
  const wide=(G.step||60)>=3600;const ft=t=>wide?dayhh(t):hhmm(t);
  $('gcards').innerHTML=gpus.map(x=>{
    const i=x.index,s=summ[i]||{},p=per[String(i)]||{models:[],active:0,queued:0,ctx_used:0,ctx_max:0,tout:0,gen_ms:0,req:0};
    const pct=x.total?Math.round(x.used/x.total*100):0;
    const thr=(x.throttle_reasons||[]).filter(r=>r!=='idle');
    const facts=metricRows([
      {k:'VRAM',v:`${gib(x.used)} / ${gib(x.total)}`,u:`GiB · ${pct}%`,cls:pct>=95?'warn':''},
      {k:'compute',v:x.util==null?'—':x.util,u:'%'},
      {k:'temperature',v:x.temp==null?'—':x.temp,u:'°C',cls:x.temp>=88?'bad':x.temp>=80?'warn':''},
      {k:'power',v:x.power==null?'—':Math.round(x.power),u:`/ ${x.plimit==null?'—':Math.round(x.plimit)} W`},
      {k:'core / memory clock',v:x.sm==null?'—':`${nf(x.sm)} / ${nf(x.mem)}`,u:'MHz'},
      {k:'fan',v:x.fan==null?'unavailable':x.fan,u:x.fan==null?'':'%'},
      {k:'throttle',v:thr.length?thr.join(', '):'none',cls:thr.some(r=>['hw_thermal','sw_thermal','hw_slowdown','power_brake'].includes(r))?'warn':'',title:'power_cap is the normal boost limiter under load'},
      {k:'PCIe',v:x.pcie_gen==null?'—':`gen ${x.pcie_gen} ×${x.pcie_w}`,u:x.rx!=null?` · ${nf(x.rx)} / ${nf(x.tx)} MB/s rx/tx`:''},
      {k:'requests on it',v:`${p.active} active · ${p.queued} queued`},
      {k:'context in use',v:p.ctx_max?`${ktok(p.ctx_used)} / ${ktok(p.ctx_max)}`:'—',u:p.ctx_max?` · ${Math.round(100*p.ctx_used/p.ctx_max)}%`:'',title:'prompt + generated tokens of the requests running on this card vs their windows'},
      {k:'output over range',v:p.gen_ms?((p.tout||0)/(p.gen_ms/1000)).toFixed(1):'—',u:' tok/s',title:'output tokens of the models placed here ÷ their generation seconds in the range'},
      {k:'GPU-s per request',v:p.req&&p.gen_ms?(p.gen_ms/1000/p.req).toFixed(2):'—',u:' s'}]);
    const models=(p.models||[]).length?table([
      {h:'Model',f:m=>linkModel(m.model)},{h:'State',f:m=>badge(m.loaded?'loaded':'unloaded')},
      {h:'Weights',num:1,f:m=>gib(m.model_mib)+' GiB'},{h:'KV cache',num:1,f:m=>m.kv_mib?gib(m.kv_mib)+' GiB':'—',title:'allocated at load (not usage)'},
      {h:'Req',num:1,f:m=>nf(m.req||0)},{h:'Share',num:1,dim:1,f:m=>m.share!=null?m.share+'%':'—'},{h:'tok/s',num:1,dim:1,f:m=>m.tok_s!=null?m.tok_s:'—'}],p.models):emptyState('no model placed here (per the Ollama journal)');
    const pts=ser[i]||[];
    const tr=pts.length?tracks('g'+i,pts,[
      {k:'util',label:'compute',unit:'%',max:100,color:'var(--ok)',thresholds:[{v:95,label:'saturated'}],fmt:v=>Math.round(v),fmtTime:ft},
      {k:'used',label:'VRAM',unit:' GiB',max:x.total||24576,color:'var(--blue)',thresholds:[{v:(x.total||24576)*0.9,label:'90%'}],fmt:v=>(v/1024).toFixed(1)},
      {k:'temp',label:'temperature',unit:'°C',max:100,color:'var(--acc)',thresholds:[{v:80,label:'80'},{v:88,label:'88',cls:'bad'}],fmt:v=>Math.round(v)},
      {k:'power',label:'power',unit:' W',max:Math.max(x.plimit||250,10),color:'var(--purple)',thresholds:[{v:x.plimit||250,label:'limit'}],fmt:v=>Math.round(v)}],{fmtTime:ft}):emptyState('no samples in this range');
    return `<div class="gpucard${PQ.g===String(i)?' hilite':''}" id="gpu-${i}"><div class="gpuh"><b>GPU ${i}</b> ${badge(x.state)} <span class="dim">${esc((x.name||'').replace('NVIDIA GeForce ',''))}</span>
        <span class="faint">${s.samples?`${nf(s.samples)} samples · active ${Math.round((s.active_ratio||0)*100)}% · idle-allocated ${Math.round((s.idle_alloc_ratio||0)*100)}% of ${esc(rangeLabel())}`:''}</span></div>
      <div class="gpugrid"><div>${facts}<div style="margin-top:10px">${models}</div></div><div>${tr}</div></div></div>`;}).join('');
  pvRender(d.gpu_pv,G);
  $('geff').innerHTML=table([
    {h:'GPU',f:s=>linkGpu(s.gpu)},{h:'Samples',num:1,dim:1,f:s=>nf(s.samples)},
    {h:'Active time',num:1,f:s=>s.active_ratio!=null?Math.round(s.active_ratio*100)+'%':'—'},
    {h:'Idle-allocated',num:1,f:s=>s.idle_alloc_ratio!=null?`<span class="${s.idle_alloc_ratio>=0.5?'s-warn':''}">${Math.round(s.idle_alloc_ratio*100)}%</span>`:'—'},
    {h:'Saturated',num:1,dim:1,f:s=>s.saturated_ratio!=null?Math.round(s.saturated_ratio*100)+'%':'—'},
    {h:'VRAM avg / max',num:1,f:s=>`${gib(s.used_avg)} / ${gib(s.used_max)} GiB`},{h:'VRAM-hours',num:1,f:s=>s.vram_hours_gib+' GiB·h'},
    {h:'Compute avg',num:1,f:s=>s.avg_util!=null?s.avg_util+'%':'—'},{h:'Power avg / max',num:1,f:s=>`${s.avg_power!=null?s.avg_power:'—'} / ${s.power_max!=null?Math.round(s.power_max):'—'} W`},
    {h:'Temp avg / max',num:1,f:s=>`${s.temp_avg!=null?s.temp_avg:'—'} / ${s.temp_max!=null?s.temp_max:'—'} °C`},
    {h:'GPU-s / req',num:1,f:s=>{const p=per[String(s.gpu)];return p&&p.req&&p.gen_ms?(p.gen_ms/1000/p.req).toFixed(2)+' s':'—';}},
    {h:'Energy',num:1,f:s=>s.energy_wh+' Wh'},{h:'tokens/Wh',num:1,f:s=>s.tokens_per_wh!=null?nf(s.tokens_per_wh):'—',title:'output tokens of the models placed on this card ÷ energy over the range (a split model charges both cards)'}],G.summary||[],{empty:'no samples in this range'});
  const un=G.unavailable||{};
  $('gunav').innerHTML=`Unavailable on this host: `+Object.entries(un).map(([k,v])=>`<b>${esc(k.replace('_',' '))}</b> — ${esc(v)}`).join(' · ');
}
const GPU_TEMP_WARN=80;      // temp line turns red at/above this °C (thermal watch)
const HSERIES=[{k:'mem',c:'#4dabf7',f:g=>g.tot?g.u/g.tot*100:0},
               {k:'util',c:'#51cf66',f:g=>g.util},
               {k:'temp',c:'#ffa94d',f:g=>g.temp,warn:GPU_TEMP_WARN}];
let _hist={data:[],H:150};   // latest samples, shared with the hover handlers

function drawChart(cv,i,hoverJ){
  const hist=_hist.data, H=_hist.H; if(!hist.length)return;
  const W=cv.clientWidth||700, dpr=window.devicePixelRatio||1;
  cv.width=W*dpr; cv.height=H*dpr;
  const ctx=cv.getContext('2d'); ctx.setTransform(dpr,0,0,dpr,0,0); ctx.clearRect(0,0,W,H);
  ctx.strokeStyle='rgba(255,255,255,.05)'; ctx.lineWidth=1;
  [0.25,0.5,0.75].forEach(f=>{ctx.beginPath();ctx.moveTo(0,H*f+.5);ctx.lineTo(W,H*f+.5);ctx.stroke();});
  HSERIES.forEach(sr=>{
    if(sr.warn){
      // segment-by-segment so the line goes RED wherever it crosses the threshold
      let prev=null;
      hist.forEach((smp,j)=>{
        const g=smp.g.find(x=>x.i===i); if(!g)return;
        const raw=Number(sr.f(g))||0, v=Math.max(0,Math.min(100,raw));
        const x=hist.length>1?j/(hist.length-1)*W:0, y=H-3-(v/100)*(H-6);
        if(prev){
          ctx.beginPath();
          ctx.strokeStyle=(raw>=sr.warn||prev.raw>=sr.warn)?'#ff6b6b':sr.c;
          ctx.lineWidth=1.6; ctx.moveTo(prev.x,prev.y); ctx.lineTo(x,y); ctx.stroke();
        }
        prev={x,y,raw};
      });
    } else {
      ctx.beginPath(); ctx.strokeStyle=sr.c; ctx.lineWidth=1.6; let st=false;
      hist.forEach((smp,j)=>{
        const g=smp.g.find(x=>x.i===i); if(!g)return;
        const v=Math.max(0,Math.min(100,Number(sr.f(g))||0));
        const x=hist.length>1?j/(hist.length-1)*W:0, y=H-3-(v/100)*(H-6);
        st?ctx.lineTo(x,y):(ctx.moveTo(x,y),st=true);
      });
      ctx.stroke();
    }
  });
  if(hoverJ!=null && hist[hoverJ]){         // crosshair + dots at hovered sample
    const x=hist.length>1?hoverJ/(hist.length-1)*W:0;
    ctx.strokeStyle='rgba(255,255,255,.35)'; ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(x+.5,0); ctx.lineTo(x+.5,H); ctx.stroke();
    const g=hist[hoverJ].g.find(z=>z.i===i);
    if(g)HSERIES.forEach(sr=>{
      const v=Math.max(0,Math.min(100,Number(sr.f(g))||0)), y=H-3-(v/100)*(H-6);
      ctx.beginPath(); ctx.fillStyle=sr.c; ctx.arc(x,y,2.7,0,7); ctx.fill();
    });
  }
}
function hookHover(cv,i){
  if(cv.dataset.hooked)return; cv.dataset.hooked='1';
  cv.style.cursor='crosshair';
  cv.addEventListener('mousemove',ev=>{
    const hist=_hist.data; if(!hist.length)return;
    const rect=cv.getBoundingClientRect();
    const j=Math.max(0,Math.min(hist.length-1,Math.round((ev.clientX-rect.left)/rect.width*(hist.length-1))));
    drawChart(cv,i,j); showTip(ev,hist[j],i);
  });
  cv.addEventListener('mouseleave',()=>{ drawChart(cv,i,null); hideTip(); });
}
function showTip(ev,smp,i){
  let t=$('_gputip');
  if(!t){t=document.createElement('div');t.id='_gputip';t.className='gputip';document.body.appendChild(t);}
  const g=(smp.g||[]).find(z=>z.i===i)||{};
  const mem=g.tot?Math.round(g.u/g.tot*100):0;
  const tm=new Date(smp.t*1000).toLocaleTimeString();
  t.innerHTML=`<div class="tt-t">GPU ${i} <span class="dim">· ${tm}</span></div>
    <div><i style="background:#4dabf7"></i>mem <b>${mem}%</b> <span class="dim">${fmt(g.u)} MiB</span></div>
    <div><i style="background:#51cf66"></i>util <b>${g.util==null?'—':g.util+'%'}</b></div>
    <div><i style="background:#ffa94d"></i>temp <b>${g.temp==null?'—':g.temp+'°C'}</b></div>
    ${g.p==null?'':`<div><i style="background:transparent"></i><span class="dim">${Math.round(g.p)} W</span></div>`}`;
  t.style.display='block';
  const pad=14,w=t.offsetWidth,h=t.offsetHeight;
  let x=ev.clientX+pad,y=ev.clientY+pad;
  if(x+w>innerWidth)x=ev.clientX-w-pad;
  if(y+h>innerHeight)y=ev.clientY-h-pad;
  t.style.left=x+'px'; t.style.top=y+'px';
}
function hideTip(){const t=$('_gputip'); if(t)t.style.display='none';}

function drawHist(hist,prefix,H){
  _hist={data:hist,H:H};
  const last=hist[hist.length-1]; if(!last)return;
  const span=hist.length>1?last.t-hist[0].t:0;
  last.g.forEach(gg=>{
    const i=gg.i, cv=$(prefix+i); if(!cv)return;
    drawChart(cv,i,null);
    hookHover(cv,i);
    const hd=$(prefix+'h'+i);
    if(hd){const mem=gg.tot?Math.round(gg.u/gg.tot*100):0;
      hd.innerHTML=`<span><b>GPU ${i}</b> <span class="dim">· last ${span>=3600?(span/3600).toFixed(1)+' h':Math.max(1,Math.round(span/60))+' min'} · hover for values</span></span>
      <span class="legend mono"><i style="background:#4dabf7"></i>mem ${mem}%
      <i style="background:#51cf66"></i>util ${gg.util==null?'—':gg.util+'%'}
      <i style="background:${gg.temp>=GPU_TEMP_WARN?'#ff6b6b':'#ffa94d'}"></i><span style="${gg.temp>=GPU_TEMP_WARN?'color:#ff6b6b;font-weight:600':''}">${gg.temp==null?'—':gg.temp+'°C'}</span>
      ${gg.p==null?'':'<span class="faint" style="margin-left:12px">'+Math.round(gg.p)+' W</span>'}</span>`;}
  });
}

/* ---------- pages ---------- */
/* ---------- agent-ci: pipeline control + transcript ---------- */
const AC_STAGES=['PREPARING','BUILDING','VALIDATING','REVIEWING','REPAIRING'];
const AC_STAGE_LABEL={PREPARING:'prepare worktree',BUILDING:'builder (LLM) working',
 VALIDATING:'running acceptance checks',REVIEWING:'reviewer (LLM) judging',
 REPAIRING:'writing repair prompt'};

function acDur(sec){sec=Math.max(0,Math.round(sec));
 if(sec<90)return sec+'s';
 const m=Math.floor(sec/60);return m<90?m+'m '+(sec%60)+'s':Math.floor(m/60)+'h '+(m%60)+'m'}

// ---- multi-project: which agent-ci dashboard this page is looking at
let _acProject=(()=>{try{return localStorage.getItem('acProject')||''}catch(e){return ''}})();
let _acProjects=[];
// the LAN token: taken from the ?t= the link carried, then remembered
const TOK=(()=>{const u=new URL(location.href);const t=u.searchParams.get('t');
  if(t){try{localStorage.setItem('gwToken',t)}catch(e){}
    u.searchParams.delete('t');history.replaceState({},'',u.toString());return t}
  try{return localStorage.getItem('gwToken')||''}catch(e){return ''}})();
function withTok(path){
  if(!TOK)return path;
  return path+(path.includes('?')?'&':'?')+'t='+encodeURIComponent(TOK);
}
function acUrl(path){
  const p=_acProject?path+(path.includes('?')?'&':'?')+'project='+encodeURIComponent(_acProject):path;
  return withTok(p);
}
function acSetProject(name){
  _acProject=name||'';
  try{localStorage.setItem('acProject',_acProject)}catch(e){}
  _acBriefing=null; _acRoles=null;
  if(page==='agentci')PAGES.agentci.update();
}
async function acLoadProjects(){
  try{ _acProjects=(await(await fetch(withTok('/_dash/agentci/projects'),{cache:'no-store'})).json()).projects||[]; }
  catch(e){ _acProjects=[]; }
  if(_acProject && !_acProjects.some(p=>p.name===_acProject)) _acProject='';
  // With two projects the page opened on the first one by name, which was the
  // finished one: every filter offered "passed" and nothing else, and the
  // reader's own project was one click away and easy to miss (2026-09-11).
  if(!_acProject && _acProjects.length>1){
    const busy=_acProjects.find(p=>p.online&&p.task)
            || _acProjects.find(p=>p.online&&p.human_required);
    if(busy) _acProject=busy.name;
  }
  acRenderProjects();
}
function acRenderProjects(){
  const el=$('acproj'); if(!el)return;
  if(_acProjects.length<2){ el.innerHTML=_acProjects.length?`<span class="dim">project <b>${esc(_acProjects[0].name)}</b></span>`:''; return; }
  const cur=_acProject||_acProjects[0].name;
  el.innerHTML=`<label class="dim">project</label> <select id="acprojsel" class="btn" onchange="acSetProject(this.value)">`+
    _acProjects.map(p=>{
      const tag=!p.online?' · offline':p.task?` · ${esc(p.task)} ${esc((p.status||'').toLowerCase())}`:p.human_required?' · human required':' · idle';
      return `<option value="${esc(p.name)}"${p.name===cur?' selected':''}>${esc(p.name)}${tag}</option>`;
    }).join('')+`</select>`;
}

// ---- task page: one task's spec, runs, attempts and findings, in place
let _acTaskOpen='';
function acCloseTask(){ _acTaskOpen=''; const el=$('actask'); if(el)el.innerHTML=''; }
async function acOpenTask(id){
  const el=$('actask'); if(!el)return;
  if(_acTaskOpen===id){acCloseTask();return}
  _acTaskOpen=id;
  el.innerHTML='<div class="actaskp"><div class="dim">loading '+acEsc(id)+'…</div></div>';
  let d;
  try{ d=await(await fetch(acUrl('/_dash/agentci/task?id='+encodeURIComponent(id)),{cache:'no-store'})).json(); }
  catch(e){ el.innerHTML='<div class="actaskp s-bad">could not load '+acEsc(id)+'</div>'; return; }
  if(!d||d.detail){ el.innerHTML='<div class="actaskp s-bad">'+acEsc((d&&d.detail)||'unknown task')+'</div>'; return; }
  el.innerHTML=acTaskPanel(d);
  // the panel lives above the stage matrix, so opening a row from further down
  // the table used to render it off-screen and read as "nothing happened"
  try{ el.scrollIntoView({behavior:'smooth',block:'nearest'}); }catch(e){}
}
function acTaskPanel(d){
  const sp=d.spec||{};
  const stcls={PASSED:'ok',RUNNING:'acc',ELIGIBLE:'',BLOCKED:'warn',UNKNOWN:'warn'}[d.state]||'';
  const esc=d.escalation_cap?` · escalation ${d.escalations_used}/${d.escalation_cap}`:'';
  let h=`<div class="actaskp"><div class="actaskh"><b>${acEsc(d.id)}</b> `+
    `<span class="chip ${stcls}">${acEsc(d.state)}</span> ${acEsc(sp.title||'')}`+
    `<span class="faint">${esc}</span>`+
    `<button class="btn" style="float:right" onclick="acCloseTask()">close</button></div>`;
  const ra=d.required_action;
  if(ra&&ra.headline){
    h+=`<div class="acnext warn"><b>Required action</b> ${acEsc(ra.headline)}`+
       (ra.why?`<div class="faint">${acEsc(ra.why)}</div>`:'')+
       ((ra.steps||[]).length?`<ol class="acsteps">${ra.steps.map(x=>`<li>${acEsc(x)}</li>`).join('')}</ol>`:'')+
       `</div>`;
  }
  if(sp.objective) h+=`<div class="sec"><h3>Objective</h3><div class="wrap">${acEsc(sp.objective)}</div></div>`;
  if((sp.requirements||[]).length) h+=`<div class="sec"><h3>Requirements</h3><ul class="acreq">`+
    sp.requirements.map(r=>`<li>${acEsc(r)}</li>`).join('')+`</ul></div>`;
  if((sp.acceptance||[]).length) h+=`<div class="sec"><h3>Acceptance (run by the supervisor)</h3>`+
    sp.acceptance.map(c=>`<div class="acblk"><b>${acEsc(c.id)}</b>${c.required===false?' <span class="faint">optional</span>':''}`+
      `<div class="faint mono wrap">${acEsc(c.command)}</div></div>`).join('')+`</div>`;
  if((sp.depends_on||[]).length||(sp.owned_paths||[]).length)
    h+=`<div class="faint">depends on ${(sp.depends_on||[]).map(acEsc).join(', ')||'nothing'}`+
       ((sp.owned_paths||[]).length?` · owns ${sp.owned_paths.map(acEsc).join(', ')}`:'')+`</div>`;
  const lr=d.latest_run;
  if(lr&&(lr.attempts||[]).length){
    h+=`<div class="sec"><h3>Latest run <span class="faint mono">${acEsc(lr.run_id||'')}</span> · ${acEsc(lr.status||'')}</h3>`+
      `<table><tr><th>attempt</th><th>failing checks</th><th>verdict</th><th>class</th><th>findings</th><th>files</th></tr>`+
      lr.attempts.map(a=>`<tr><td>${a.attempt}</td><td class="mono">${(a.failing||[]).map(acEsc).join(', ')||'<span class="s-ok">none</span>'}</td>`+
        `<td>${acEsc(a.verdict||'')}</td><td class="mono" title="${acEsc(a.reason||'')}">${acEsc(a.class||'')}</td>`+
        `<td class="mono">${(a.open_findings||[]).length?'open '+a.open_findings.map(acEsc).join(','):''}`+
        `${(a.resolved_findings||[]).length?' resolved '+a.resolved_findings.map(acEsc).join(','):''}</td>`+
        `<td class="faint mono">${(a.changed_files||[]).slice(0,6).map(acEsc).join(', ')}${(a.changed_files||[]).length>6?' …':''}</td></tr>`).join('')+
      `</table></div>`;
    if((lr.findings||[]).length) h+=`<div class="sec"><h3>Findings</h3>`+
      lr.findings.map(f=>`<div class="acblk"><span class="mono ${f.status==='resolved'?'s-ok':'s-warn'}">${acEsc(f.id)} [${acEsc(f.priority||'')}] ${acEsc(f.status||'')}</span> `+
        `${f.file?`<span class="faint mono">${acEsc(f.file)}${f.start?':'+f.start:''}</span> `:''}${acEsc(f.title||'')}</div>`).join('')+`</div>`;
  }
  if((d.escalations||[]).length) h+=`<div class="sec"><h3>Escalations <span class="cnt">${d.escalations.length}</span></h3><table><tr><th>when</th><th>run</th><th>#</th><th>trigger</th><th>cell → model</th><th>why this cell</th><th>result</th><th class="num">wall</th><th class="num">cost</th><th class="num">tokens</th><th class="num">files</th></tr>`+
    d.escalations.map(e=>`<tr><td class="faint">${acEsc((e.ts||'').slice(5,16).replace('T',' '))}</td><td class="mono">${acEsc((e.run_id||'').slice(4,19))}</td><td>${e.escalation_no||''}/${e.cap||''}</td>`+
      `<td class="mono">${acEsc(e.stall_kind||'')}</td><td class="mono">${acEsc((e.cell||{}).name||'')} <span class="faint">${acEsc((e.cell||{}).model||'')}${(e.cell||{}).effort?' · '+acEsc(e.cell.effort):''}${(e.cell||{}).mode?' · '+acEsc(e.cell.mode):''}</span></td>`+
      `<td class="faint wrap" title="${acEsc((e.route||{}).reason||'')}">${acEsc((e.route||{}).rule||'')}</td>`+
      `<td class="${e.exit_code===0?'s-ok':'s-warn'}">${acEsc(e.termination||'')}${e.exit_code!=null&&e.exit_code!==0?' ('+e.exit_code+')':''}</td>`+
      `<td class="num">${e.wall_seconds!=null?acDur(e.wall_seconds):''}</td><td class="num">${e.cost_usd!=null?'$'+Number(e.cost_usd).toFixed(2):''}</td>`+
      `<td class="num">${acTok((e.prompt_tokens||0)+(e.completion_tokens||0))}</td><td class="num">${e.files_changed!=null?e.files_changed:''}</td></tr>`).join('')+`</table></div>`;
  h+=`<div class="sec"><h3>Gateway trace <span class="cnt" title="Every gateway request this task made, joined by the run/task headers agent-ci sends: stage, model, route, GPU, queue and generation time. Runs from before 2026-09-27 sent no headers and have no trace.">?</span></h3><div id="actrace" class="dim">loading…</div></div>`;
  setTimeout(()=>acLoadTrace(d.id),0);
  if((d.runs||[]).length) h+=`<div class="sec"><h3>Runs</h3><table><tr><th>run</th><th>status</th><th>attempts</th><th>started</th><th>why it stopped</th><th></th></tr>`+
    d.runs.map(r=>`<tr><td class="mono">${acEsc((r.run_id||'').slice(4,19))}</td><td>${acEsc(r.status||'')}</td><td>${r.attempt||''}</td>`+
      `<td class="faint">${acEsc((r.started_at||'').slice(0,16).replace('T',' '))}</td>`+
      `<td class="faint wrap">${acEsc(r.stall_kind||'')}${r.failure_reason?' — '+acEsc(r.failure_reason.slice(0,120)):''}${r.commit?' · '+acEsc(r.commit):''}</td>`+
      `<td><a href="#" onclick="acShowRun('${acEsc(r.run_id||'')}');return false">transcript</a></td></tr>`).join('')+`</table></div>`;
  return h+'</div>';
}

// ---- gateway trace of a task / a run (GW-ACI-002..010)
function acProjectDir(){const r=(_acStatus&&_acStatus.project_root)||'';return r.split(/[\\/]/).filter(Boolean).pop()||'';}
function acTraceStages(t){
  const stages=t.stages||[];if(!stages.length)return '';
  return table([
    {h:'Stage',f:s=>`<b>${esc(s.stage)}</b>`},{h:'Req',num:1,f:s=>nf(s.requests)},
    {h:'Models',f:s=>Object.entries(s.models||{}).map(([m,n])=>`${linkModel(m)}<span class="faint"> ×${n}</span>`).join(' ')},
    {h:'Route',f:s=>Object.entries(s.routes||{}).map(([r,n])=>`<span class="${r==='fallback'?'s-warn':'dim'}">${esc(r)} ×${n}</span>`).join(' ')},
    {h:'GPU time',f:s=>Object.entries(s.gpu_ms||{}).map(([g,ms])=>`${linkGpu(g,'GPU '+g)} ${msf(ms)}`).join(' · ')||'<span class="faint">placement unknown</span>',title:'generation seconds attributed to each GPU holding the model (a split model charges both)'},
    {h:'Queue Σ',num:1,f:s=>msf(s.queue_ms)},{h:'Queue p95',num:1,dim:1,f:s=>msf(s.queue_p95_ms)},{h:'Gen Σ',num:1,f:s=>msf(s.gen_ms)},
    {h:'TTFT p50',num:1,dim:1,f:s=>msf(s.ttft_p50_ms)},{h:'In → out',num:1,f:s=>`<span class="mono">${ktok(s.tin)} <span class="faint">→</span> ${ktok(s.tout)}</span>`},
    {h:'Wall',num:1,dim:1,f:s=>s.wall_s+' s'},{h:'Failed',num:1,f:s=>s.failed?`<span class="s-bad">${s.failed}</span>`:'0'},{h:'Fallback',num:1,f:s=>s.fallback?`<span class="s-warn">${s.fallback}</span>`:'0'}],stages);}
function acTraceSummary(t){
  const w=t.window||{};const g=(t.gpu||[]);
  const gpuLine=g.length?g.map(x=>`${linkGpu(x.gpu)} active ${Math.round((x.active_ratio||0)*100)}% · idle-allocated ${Math.round((x.idle_alloc_ratio||0)*100)}% · ${x.energy_wh} Wh`).join(' · '):'<span class="faint">window too short for GPU samples</span>';
  return metricRows([
    {k:'gateway requests',v:nf(t.requests)},{k:'failed',v:nf(t.failed||0),cls:t.failed?'bad':''},
    {k:'wall (first → last request)',v:w.wall_s!=null?acDur(w.wall_s):'—'},
    {k:'gateway generating',v:acDur(t.gateway_busy_s||0),u:t.busy_ratio!=null?Math.round(t.busy_ratio*100)+'% of wall':'',title:'sum of generation time over the wall clock of the run: the rest is the pipeline thinking, testing, or waiting'},
    {k:'waiting for the slot',v:acDur(t.queue_s||0)},{k:'tokens',v:`${ktok((t.tokens||{}).in)} → ${ktok((t.tokens||{}).out)}`}])+
    `<div class="s dim" style="margin-top:6px">GPU activity during the run: ${gpuLine}</div>`;}
async function acLoadTrace(taskId){
  const el=$('actrace');if(!el)return;
  let t;try{t=await(await fetch(withTok('/_dash/trace?task='+encodeURIComponent(taskId)+'&project='+encodeURIComponent(acProjectDir())+'&limit=60'),{cache:'no-store'})).json();}catch(e){el.innerHTML='<span class="s-bad">trace unavailable</span>';return;}
  if(!t||!t.requests){el.innerHTML=emptyState('no gateway records carry this task id (runs before 2026-09-27 sent no correlation headers)');return;}
  el.className='';
  el.innerHTML=acTraceSummary(t)+`<div style="margin-top:10px">${acTraceStages(t)}</div>`+
    `<div style="margin-top:10px"><div class="ctitle">last ${t.rows.length} of ${t.requests} requests · click a row for the record</div>`+
    table([{h:'Time',f:r=>`<span class="mono dim">${esc(r.t)}</span>`},{h:'Run',f:r=>`<span class="mono faint">${esc((r.run_id||'').slice(4,19))}</span>`},{h:'Stage',f:r=>esc(r.stage||'')},
      {h:'Model',f:r=>linkModel(r.model)},{h:'Route',f:r=>`<span class="${r.route==='fallback'?'s-warn':'dim'}">${esc(r.route||'')}</span>`},
      {h:'GPU',f:r=>(r.gpus||[]).map(g=>linkGpu(g,String(g))).join('+')||'<span class="faint">—</span>'},
      {h:'Queue',num:1,dim:1,f:r=>msf(r.queue_ms)},{h:'Gen',num:1,f:r=>msf(r.gen_ms)},{h:'Total',num:1,f:r=>`<b>${msf(r.ms)}</b>`},
      {h:'In → out',num:1,f:r=>`<span class="mono">${ktok(r.in)} <span class="faint">→</span> ${ktok(r.out)}</span>`},
      {h:'Status',f:r=>statusCell(r.status)}],t.rows.slice().reverse().map(r=>Object.assign({},r,{_onclick:`openRequest(${r._id})`})))+`</div>`;
}
let _acGwAt=0,_acGwRun='',_acGwHtml='';
async function acRenderGw(st){
  const el=$('acgw');if(!el)return;
  const a=st.active_run;const runId=a?a.run_id:((st.last_finished||{}).run_id||'');
  if(!runId){el.innerHTML='';return;}
  if(runId===_acGwRun&&Date.now()-_acGwAt<10000){el.innerHTML=_acGwHtml;return;}
  _acGwRun=runId;_acGwAt=Date.now();
  let t;try{t=await(await fetch(withTok('/_dash/trace?run='+encodeURIComponent(runId)+'&limit=1'),{cache:'no-store'})).json();}catch(e){return;}
  if(!t||!t.requests){_acGwHtml='';el.innerHTML='';return;}
  const g=(t.gpu||[]);
  _acGwHtml=`<div class="acgw"><span class="ctitle">${a?'this run':'last run'} through the gateway · ${esc((runId||'').slice(4,19))}</span>`+
    `<span><b>${nf(t.requests)}</b><span class="u"> requests</span></span><span><b>${acDur(t.gateway_busy_s||0)}</b><span class="u"> generating · ${Math.round((t.busy_ratio||0)*100)}% of wall</span></span>`+
    `<span><b>${acDur(t.queue_s||0)}</b><span class="u"> queued</span></span>`+
    g.map(x=>`<span>${linkGpu(x.gpu)} <b>${Math.round((x.active_ratio||0)*100)}%</b><span class="u"> active</span></span>`).join('')+
    `<span>${(t.stages||[]).map(s=>`${esc(s.stage)} ${msf(s.gen_ms)}`).join(' · ')}</span></div>`;
  el.innerHTML=_acGwHtml;
}

// ---- ask the local model about this project
let _acAskHist=[], _acAskBusy=false;
function acAskToggle(){
  const b=$('acaskbody'); if(!b)return;
  b.hidden=!b.hidden;
  $('acasktoggle').textContent=b.hidden?'open':'hide';
  if(!b.hidden && !_acAskHist.length) acAsk('How are we doing right now?');
}
function acAskAdd(role,text){
  _acAskHist.push({role,content:text});
  const log=$('acasklog'); if(!log)return;
  const who=role==='user'?'you':'local model';
  log.insertAdjacentHTML('beforeend',
    `<div class="acaskmsg ${role}"><span class="acaskwho">${who}</span>`+
    `<div>${acEsc(text).replace(/\n/g,'<br>')}</div></div>`);
  log.scrollTop=log.scrollHeight;
}
async function acAsk(preset){
  if(_acAskBusy)return;
  const input=$('acaskin');
  const text=(preset||(input?input.value:'')||'').trim();
  if(!text)return;
  if(input && !preset)input.value='';
  acAskAdd('user',text);
  _acAskBusy=true; $('acasksend').textContent='…';
  const log=$('acasklog');
  log.insertAdjacentHTML('beforeend','<div class="acaskmsg pending" id="acaskpending">'+
    '<span class="acaskwho">local model</span><div class="faint">reading the live state…</div></div>');
  log.scrollTop=log.scrollHeight;
  try{
    const r=await fetch(acUrl('/_dash/agentci/chat'),{method:'POST',
      headers:{'Content-Type':'application/json','X-Gateway-Token':TOK},
      body:JSON.stringify({message:text,history:_acAskHist.slice(0,-1)})});
    const b=await r.json();
    document.getElementById('acaskpending')?.remove();
    acAskAdd('assistant',b.reply||'(no answer)');
  }catch(e){
    document.getElementById('acaskpending')?.remove();
    acAskAdd('assistant','I could not reach the gateway: '+e.message);
  }
  _acAskBusy=false; $('acasksend').textContent='ask';
}

async function acAct(action,task_id){
  const msg=$('acmsg'); msg.textContent='working…';
  try{
    const res=await fetch(acUrl('/_dash/agentci/action'),{method:'POST',
      headers:{'Content-Type':'application/json','X-Gateway-Token':TOK},
      body:JSON.stringify(task_id?{action,task_id}:{action})});
    const b=await res.json();
    msg.textContent=(res.ok?'started: ':'refused: ')+(b.detail||JSON.stringify(b));
    msg.className='acmsg '+(res.ok?'s-ok':'s-warn');
  }catch(e){ msg.textContent='request failed: '+e; msg.className='acmsg s-bad' }
  _acSig='';                       // force a redraw on the next poll
  setTimeout(()=>PAGES.agentci.update(),700);
}
function acBtn(label,action,task_id,warn){
  return `<button class="btn${warn?' warn':''}" onclick="acAct('${action}'`+
         (task_id?`,'${acEsc(task_id)}'`:'')+`)">${label}</button>`;
}

function acStepper(st){
  const a=st.active_run;
  if(!a||!AC_STAGES.includes(a.status))return '';
  const i=AC_STAGES.indexOf(a.status);
  return AC_STAGES.map((s,j)=>
    `<span class="acs ${j<i?'done':(j===i?'now':'')}">${s}</span>`).join('');
}

function acNext(st){
  const g=st.suggestion; if(!g)return '';
  const cls={running:'run',human_required:'warn',error:'bad',stale:'warn'}[g.kind]||'ok';
  const link=g.link?` <a href="${acUrl('/_dash/agentci/human_required')}" target="_blank">full report →</a>`:'';
  // name each blocker with its command, so the fix can start here rather than
  // in a report the reader has to go find
  const det=(g.detail||[]).map(d=>
    `<div class="acblk"><span class="mono ${d.result==='TIMEOUT'?'s-warn':'s-bad'}">`+
    `${acEsc(d.result)}</span> <b>${acEsc(d.check_id)}</b>`+
    (d.error?`<div class="acerr mono">${acEsc(d.error)}</div>`:'')+
    `<div class="faint mono wrap">${acEsc(d.command)}</div></div>`).join('');
  // the required action, when the pipeline has worked out what a person must
  // change before a re-run can help
  const r=g.required||null;
  const steps=r&&r.steps&&r.steps.length?`<ol class="acsteps">${r.steps.map(x=>`<li>${acEsc(x)}</li>`).join('')}</ol>`:'';
  const why=r&&r.why?`<div class="faint">${acEsc(r.why)}</div>`:'';
  const rr=r?`<div class="faint">Does a plain re-run help? <b>${acEsc(r.rerun_helps||'')}</b></div>`:'';
  return `<div class="acnext ${cls}"><b>${r?'Required action':'Next'}</b> ${acEsc(g.text)}${link}${why}${steps}${rr}${det}</div>`;
}

function acButtons(st){
  const a=st.active_run,busy=a&&!st.active_stale,g=st.suggestion||{};
  const b=[];
  if(busy){ b.push(acBtn('■ stop','stop',null,1)) }
  else{
    if(g.action==='run'&&g.task_id) b.push(acBtn('▶ run '+acEsc(g.task_id),'run',g.task_id));
    if(a&&st.active_stale) b.push(acBtn('⟲ resume','resume'));
    b.push(acBtn('▶ next eligible','next'));
    b.push(acBtn('▶▶ auto (all)','auto'));
  }
  if(st.stop_requested) b.push('<span class="chip warn">STOP requested</span>');
  return b.join('');
}

function acProgress(st){
  const t=st.tasks||[]; if(!t.length)return '';
  const a=st.active_run;
  const n={PASSED:0,ELIGIBLE:0,BLOCKED:0};
  t.forEach(x=>{n[x.state]=(n[x.state]||0)+1});
  const running=a?1:0, passed=n.PASSED||0, total=t.length;
  const pct=Math.round(100*passed/total);
  const seg=(cnt,cls)=>cnt?`<span class="acpseg ${cls}" style="flex:${cnt}"></span>`:'';
  return `<div class="acpbar">${seg(passed,'p')}${seg(running,'r')}`+
    `${seg((n.ELIGIBLE||0)-running,'e')}${seg(n.BLOCKED||0,'b')}</div>`+
    `<div class="acplbl"><b>${passed}/${total} passed (${pct}%)</b>`+
    (a?` · <span class="s-acc">1 running (${acEsc(a.task_id)})</span>`:'')+
    ` · ${(n.ELIGIBLE||0)-running} eligible · ${n.BLOCKED||0} blocked</div>`;
}

function acChain(st){
  // the journey in DEPENDENCY order — the table below sorts by state, which
  // scrambles the actual path through the work
  const t=st.tasks||[]; if(!t.length)return '';
  const by={}; t.forEach(x=>by[x.id]=x);
  const seen=new Set(), order=[];
  const visit=id=>{ if(seen.has(id)||!by[id])return; seen.add(id);
    (by[id].depends_on||[]).forEach(visit); order.push(by[id]); };
  t.map(x=>x.id).sort().forEach(visit);
  const a=st.active_run, esc=st.escalation;
  return '<div class="acchain">'+order.map(x=>{
    let cls='b', ico='○';
    if(x.state==='PASSED'){cls='p';ico='✓'}
    else if(a&&x.id===a.task_id){cls='r';ico='▶'}
    else if(esc&&esc.alive&&x.id===esc.task_id){cls='r';ico='☁'}
    else if(x.state==='ELIGIBLE'){cls='e';ico='◌'}
    return `<span class="acch ${cls}" title="${acEsc(x.title)} [${acEsc(x.state)}] — click for the task page" `+
           `onclick="acOpenTask('${acEsc(x.id)}')">`+
           `${ico} ${acEsc(x.id.replace('TASK-',''))}</span>`;
  }).join('<span class="faint">→</span>')+'</div>';
}

function acActivity(st){
  const esc=st.escalation;
  if(esc&&esc.alive){
    const lines=(esc.log_tail&&esc.log_tail.length)?esc.log_tail
      :['(waiting for Claude\'s first streamed event…)'];
    return `<div class="acactbox" style="border-left-color:var(--purple)">`+
      `<div><span class="dim">Claude is working ${acEsc(esc.task_id)} — live:</span></div>`+
      `<div class="acactlog mono">`+lines.map(l=>acEsc(l)).join('<br>')+`</div></div>`;
  }
  const a=st.active_run, act=st.activity;
  if(!a||!act)return '';
  let h='<div class="acactbox">';
  if(act.files_changed){
    const more=act.files_changed>act.files.length?` … +${act.files_changed-act.files.length} more`:'';
    h+=`<div><span class="dim">✎ ${act.files_changed} file${act.files_changed!==1?'s':''} changing:</span> `+
       `<span class="mono wrap">${act.files.map(acEsc).join(', ')}${more}</span></div>`;
  }
  if(act.log&&act.log.length){
    h+=`<div class="acactlog mono">`+
       act.log.slice(-6).map(l=>acEsc(l)).join('<br>')+`</div>`;
  }
  return h+'</div>';
}

function acGates(st){
  const r=st.active_run||st.last_finished;
  const v=(r&&r.validation_results)||[];
  if(!v.length)return '<span class="dim">no validation yet</span>';
  return '<table>'+v.map(c=>{
    const cls=c.result==='PASS'?'s-ok':(c.result==='TIMEOUT'?'s-warn':'s-bad');
    return `<tr><td class="mono ${cls}">${c.result==='PASS'?'✓':'✗'} ${acEsc(c.check_id)}</td>`+
      `<td class="dim mono wrap">${acEsc(c.command||'')}</td>`+
      `<td class="num dim">${c.duration_seconds!=null?c.duration_seconds+'s':''}</td>`+
      `<td class="dim">${c.required?'required':'optional'}</td></tr>`;
  }).join('')+'</table>';
}

function acFinalizer(x){
  // who actually got this task over the line: the local builder/reviewer, or
  // the Claude Code escalation that runs after max_attempts. Validation stays
  // the only completion authority either way.
  const att = x.attempts?`<span class="dim"> ${x.attempts} att</span>`:'';
  if(x.finalized_by==='claude') return `<span class="s-warn">Claude</span>${att}`;
  if(x.finalized_by==='local')  return `<span class="s-ok">local</span>${att}`;
  if(x.escalations)             return `<span class="s-warn">Claude ran</span>${att}`;
  return att;
}

/* The Tasks table's own state filter. The Stages table's filter lists only the
   states of tasks that have RUN, so ELIGIBLE and BLOCKED -- the ones a reader
   asks for ("what is waiting?") -- could never appear in it (2026-09-11). */
function acTaskFLoad(){
  try{ const f=JSON.parse(localStorage.getItem('acTaskF')||'null');
       if(Array.isArray(f)) return f; }catch(e){}
  return [];
}
let _acTaskF=acTaskFLoad();
function acTaskRedraw(){
  // from the status we already hold: waiting for the next 3 s poll left the
  // table showing every row while the reader had just ticked a state
  if(_acStatus) acSet('actasks',acTasks(_acStatus));
  else if(page==='agentci'&&D) PAGES.agentci.update();
}
function acTaskToggle(v,on){
  const s=new Set(_acTaskF); if(on)s.add(v); else s.delete(v);
  _acTaskF=[...s];
  try{localStorage.setItem('acTaskF',JSON.stringify(_acTaskF))}catch(e){}
  acTaskRedraw();
}
function acTaskClear(){
  _acTaskF=[];
  try{localStorage.setItem('acTaskF','[]')}catch(e){}
  acTaskRedraw();
}
// the same <details> + checkboxes control as the Stages filter, its own state
function acTaskMenu(states){
  const el=$('acts-state'); if(!el) return;
  const sel=new Set(_acTaskF);
  const all=Array.from(new Set(states.concat([...sel])));
  const ord={RUNNING:0,ELIGIBLE:1,BLOCKED:2,PASSED:3};
  all.sort((a,b)=>(ord[a]??9)-(ord[b]??9)||String(a).localeCompare(b));
  const sum=!sel.size?'state: all':sel.size<=2?`state: ${[...sel].join(', ')}`:`state: ${sel.size} selected`;
  const html=`<summary class="mxfs${sel.size?' on':''}">${acEsc(sum)} ▾</summary><div class="mxmsp">`+
    all.map(v=>`<label><input type="checkbox" value="${acEsc(v)}"${sel.has(v)?' checked':''}`+
      ` onchange="acTaskToggle(this.value,this.checked)"> `+
      `<span class="mxs ${acEsc(v)}">${acEsc(v)}</span></label>`).join('')+'</div>';
  if(el._html===html) return;
  if(el.open){ const s=el.querySelector('summary');
    if(s){ s.textContent=sum+' ▾'; s.className='mxfs'+(sel.size?' on':''); } return; }
  el.innerHTML=html; el._html=html;
}
function acTasks(st){
  if(st.tasks_error)return `<div class="s-bad wrap">${acEsc(st.tasks_error)}</div>`;
  const t=st.tasks||[];
  if(!t.length)return '<span class="dim">no tasks defined</span>';
  const runId=st.active_run&&st.active_run.task_id;
  const order={RUNNING:0,ELIGIBLE:1,BLOCKED:2,PASSED:3};
  const all=t.map(x=>({...x,state:x.id===runId?'RUNNING':x.state}))
    .sort((a,b)=>(order[a.state]??4)-(order[b.state]??4)||a.id.localeCompare(b.id));
  acTaskMenu(all.map(x=>x.state));
  const fs=new Set(_acTaskF);
  const rows=fs.size?all.filter(x=>fs.has(x.state)):all;
  $('actn').textContent=fs.size?`${rows.length} of ${all.length}`:all.length;
  const cl=$('actsx'); if(cl)cl.hidden=!fs.size;
  if(!rows.length)return '<span class="dim">no task in this state</span>';
  return '<table>'+rows.map(x=>{
    const cls={PASSED:'s-ok',ELIGIBLE:'s-acc',BLOCKED:'faint',RUNNING:'s-warn'}[x.state]||'';
    const mark=x.state==='RUNNING'?'▶ ':'';
    return `<tr class="acrow" title="click for the task page" `+
      `onclick="acOpenTask('${acEsc(x.id)}')"><td class="mono ${cls}">${mark}${acEsc(x.state)}</td>`+
      `<td class="mono acid">${acEsc(x.id)}</td><td class="wrap">${acEsc(x.title)}</td>`+
      `<td class="dim mono">${(x.depends_on||[]).map(acEsc).join(', ')}</td>`+
      `<td class="mono">${acFinalizer(x)}</td></tr>`;
  }).join('')+'</table>';
}

let _acBriefing = null;

async function acFetchBriefing(){
  if(_acBriefing !== null) return _acBriefing;
  const r = await fetch(acUrl('/_dash/agentci/briefing'), {cache:'no-store'});
  _acBriefing = await r.text();
  return _acBriefing;
}

async function acToggleBriefing(){
  const body = $('acbriefbody'), btn = $('acbrieftoggle');
  if(!body.hidden){ body.hidden = true; btn.textContent = 'show'; return }
  body.textContent = 'loading…'; body.hidden = false; btn.textContent = 'hide';
  body.textContent = (await acFetchBriefing()) || '(agent-ci is not running)';
}

async function acCopyBriefing(){
  const msg = $('acbriefmsg');
  const text = await acFetchBriefing();
  if(!text){ msg.textContent = 'agent-ci is not running'; return }
  try{
    await navigator.clipboard.writeText(text);
    msg.textContent = `copied ${text.length.toLocaleString()} chars`;
  }catch(e){
    // clipboard needs a secure context; fall back to selecting the text
    const body = $('acbriefbody');
    body.hidden = false; body.textContent = text; $('acbrieftoggle').textContent = 'hide';
    const r = document.createRange(); r.selectNodeContents(body);
    const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r);
    msg.textContent = 'selected — press Ctrl+C';
  }
  setTimeout(()=>{ msg.textContent = '' }, 4000);
}

let _acRoles=null, _acModels=null;
async function acLoadRoles(){
  try{
    if(!_acModels){
      const m=await(await fetch('/v1/models',{cache:'no-store'})).json();
      _acModels=(m.data||[]).map(x=>x.id).filter(x=>!x.includes('embedding'));
    }
    _acRoles=await(await fetch(acUrl('/_dash/agentci/roles'),{cache:'no-store'})).json();
  }catch(e){}
  acRenderRoles();
}
function acRenderRoles(){
  const el=$('acroles'); if(!el||!_acRoles||!_acModels)return;
  if(el.dataset.open!=='1'){ // collapsed summary line
    el.innerHTML=`<div class="acrolesbar"><span class="dim">model roles</span> `+
      ['builder','reviewer','test_audit'].map(r=>
        `<span class="mono">${r.replace('test_audit','auditor')}: <b>${acEsc(_acRoles[r]||'off')}</b></span>`).join(' · ')+
      ` <button class="btn" onclick="$('acroles').dataset.open='1';acRenderRoles()">change</button></div>`;
    return;
  }
  const sel=r=>{
    const opts=(r==='test_audit'?['',..._acModels]:_acModels).map(m=>
      `<option value="${acEsc(m)}"${m===(_acRoles[r]||'')?' selected':''}>${acEsc(m||'(off)')}</option>`).join('');
    return `<label class="acrole">${r.replace('test_audit','auditor')}
      <select id="acrole_${r}" class="inp">${opts}</select></label>`;
  };
  el.innerHTML=`<div class="acrolesbar open">`+
    ['builder','reviewer','test_audit'].map(sel).join('')+
    `<button class="btn" onclick="acApplyRoles()">apply</button>`+
    `<button class="btn" onclick="$('acroles').dataset.open='0';acRenderRoles()">cancel</button>`+
    `<span id="acrolemsg" class="dim"></span></div>`+
    `<div class="faint" style="font-size:11px;margin:4px 0 0">applies when the NEXT run starts — a running attempt keeps its models</div>`;
}
async function acApplyRoles(){
  const body={};
  for(const r of ['builder','reviewer','test_audit']){
    const v=document.getElementById('acrole_'+r).value;
    if(v!==(_acRoles[r]||'')) body[r]=v||'';
  }
  const msg=$('acrolemsg');
  if(!Object.keys(body).length){msg.textContent='no changes';return}
  try{
    const res=await fetch(acUrl('/_dash/agentci/roles'),{method:'POST',
      headers:{'Content-Type':'application/json','X-Gateway-Token':TOK},body:JSON.stringify(body)});
    const b=await res.json();
    msg.textContent=b.detail||JSON.stringify(b);
    _acRoles=null; $('acroles').dataset.open='0';
    setTimeout(acLoadRoles,600);
  }catch(e){msg.textContent='failed: '+e}
}

/* ---------- agent-ci transcript ---------- */
const AC_WHO={builder:{cls:'b',ini:'B',name:'Builder'},
              reviewer:{cls:'r',ini:'R',name:'Reviewer'},
              supervisor:{cls:'s',ini:'S',name:'Supervisor'},
              validator:{cls:'s',ini:'V',name:'Validator'},
              human:{cls:'s',ini:'H',name:'You'}};
let _acOpen={};

function acOffline(){
  // Every panel below remembers the markup it last showed -- acSet by string,
  // the transcript by _acSig -- so writing this notice straight into them
  // would outlive the outage: agent-ci coming back with the state it went
  // down in would render markup equal to what the cache still claims is on
  // screen, and the panel would sit on "not running" forever. Go through the
  // same door the renderer uses, and drop the transcript's signature.
  acSet('acbar','<span class="chip">agent-ci not running</span>');
  ['acnext','acstep','acact','acbtns'].forEach(i=>acSet(i,''));
  const m=$('acmsg'); if(m)m.innerHTML='';
  ['acgates','actasks'].forEach(i=>acSet(i,'<span class="dim">—</span>'));
  $('accnt').textContent='';
  _acSig='';
  $('acchat').innerHTML='<div class="dim">Start it with '+
    '<code class="mono">agent-ci dashboard</code> to see the Builder/Reviewer exchange here.</div>';
}

function acEsc(t){return String(t==null?'':t).replace(/[&<>"]/g,c=>(
  {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}

let _acTok=null, _acTokAt=0;
async function acTokens(){
  if(Date.now()-_acTokAt<30000 && _acTok) return _acTok;   // 30s cache
  try{ _acTok=await(await fetch(acUrl('/_dash/agentci/tokens'),{cache:'no-store'})).json();
       _acTokAt=Date.now(); }catch(e){}
  return _acTok;
}
function fmtTok(n){return n>=1e6?(n/1e6).toFixed(1)+'M':n>=1e3?(n/1e3).toFixed(0)+'K':''+n}
async function acRenderTokens(st){
  const t=await acTokens(); const el=$('actok'); if(!el)return;
  if(!t||!t.rows){el.innerHTML='';return}
  const l=t.by_source.local, x=t.by_source.external;
  let h='<span class="dim">tokens</span> ';
  if(l) h+=`local ${fmtTok(l.total_tokens)} <span class="faint">(${l.calls} calls)</span>`;
  if(x) h+=` · <span class="s-acc">Claude ${fmtTok(x.total_tokens)} `+
        `<b>$${x.cost_usd.toFixed(2)}</b></span> <span class="faint">(${x.calls} escalations)</span>`;
  // the task on screen, not just the lifetime totals
  const r=(st&&(st.active_run||st.last_finished));
  const bt=r&&t.by_task&&t.by_task[r.task_id];
  if(bt){
    h+=` <span class="faint">|</span> <span class="dim">${acEsc(r.task_id)}:</span> `+
       `${fmtTok(bt.local.total_tokens)} local`;
    if(bt.external.calls) h+=` · <span class="s-acc">${fmtTok(bt.external.total_tokens)} Claude `+
       `$${bt.external.cost_usd.toFixed(2)}</span>`;
  }
  el.innerHTML=h;
}

function acBar(st){
  const a=st.active_run,l=st.last_finished,r=a||l;
  const models=`<span class="dim mono">builder ${acEsc(st.builder_model)} · reviewer ${acEsc(st.reviewer_model)}</span>`;
  const esc=st.escalation;
  if(esc&&esc.alive){
    const since=(esc.started_at||'').slice(11,19);
    return `<span class="chip" style="color:var(--purple);border-color:#4a3f6b">ESCALATED</span>`+
      `<span><b>${acEsc(esc.task_id)}</b> <span class="dim">· Claude working headless</span></span>`+
      `<span class="dim">shot ${esc.attempt_no} of ${esc.cap} · since ${since} UTC</span>`+models;
  }
  if(!r){return '<span class="chip">IDLE — no runs yet</span>'+models}
  const now=new Date(st.now);
  let time='';
  if(a){
    time=`· ${acDur((now-new Date(a.started_at))/1000)} elapsed`;
  }else{
    time=`· took ${acDur((new Date(l.updated_at)-new Date(l.started_at))/1000)}`;
  }
  const cls=a?(st.active_stale?'warn':'acc')
             :({PASSED:'ok',HUMAN_REQUIRED:'warn',FAILED:'bad'}[r.status]||'');
  const label=a?(st.active_stale?'STALE':'RUNNING'):r.status;
  const stage=(a&&AC_STAGE_LABEL[a.status])?` <span class="dim">(${AC_STAGE_LABEL[a.status]})</span>`:'';
  return `<span class="chip ${cls}">${acEsc(label)}</span>`+
         `<span><b>${acEsc(r.task_id)}</b>${stage}</span>`+
         `<span class="dim">attempt ${r.attempt}${a?'':' of '+r.attempt}</span>`+
         `<span class="dim">${time}</span>`+models;
}

function acIssues(d){
  if(!d)return '';
  const out=[];
  (d.blocking_issues||[]).forEach(i=>out.push(
    `<div class="acissue"><b>${acEsc(i.severity||'blocking')}</b> ${acEsc(i.problem||i.description||'')}</div>`));
  (d.non_blocking_issues||[]).forEach(i=>out.push(
    `<div class="acissue minor"><b>${acEsc(i.severity||'minor')}</b> ${acEsc(i.problem||i.description||'')}</div>`));
  (d.repair_instructions||[]).forEach(i=>out.push(
    `<div class="acissue minor">→ ${acEsc(i)}</div>`));
  return out.join('');
}

function acChecks(d){
  if(!d||!d.results)return '';
  return d.results.map(r=>{
    const c=r.result==='PASS'?'s-ok':(r.result==='TIMEOUT'?'s-warn':'s-bad');
    return `<span class="acchk ${c}">${r.result==='PASS'?'✓':'✗'} ${acEsc(r.check_id)}</span>`;
  }).join('');
}

async function acToggle(runId,file,id){
  const el=$(id); if(!el)return;
  if(_acOpen[id]){el.innerHTML='';_acOpen[id]=false;return}
  el.innerHTML='<div class="dim">loading…</div>';
  const t=await(await fetch(acUrl(`/_dash/agentci/transcript/body?run_id=${encodeURIComponent(runId)}`+
                            `&file=${encodeURIComponent(file)}`),{cache:'no-store'})).text();
  el.innerHTML=`<pre class="acbody">${acEsc(t||'(empty)')}</pre>`;
  _acOpen[id]=true;
}

function acRow(r,runId){
  const who=AC_WHO[r.from]||AC_WHO.supervisor;
  // validator and final outcome are centred: neither is one model talking to another
  if(r.kind==='validation'){
    return `<div class="acrow mid"><div class="acval">`+
           `<span class="dim">validator</span>${acChecks(r.detail)}</div></div>`;
  }
  if(r.kind==='outcome'){
    const cls=r.summary.indexOf('PASSED')===0?'s-ok':'s-warn';
    return `<div class="acrow mid"><div class="acout ${cls}">${acEsc(r.summary)}</div></div>`;
  }
  const right=(r.from==='reviewer');
  const bodyId=`acb${r.seq}`;
  const more=r.body_file
    ? `<button class="acmore" onclick="acToggle('${acEsc(runId)}','${acEsc(r.body_file)}','${bodyId}')">show ${acEsc(r.kind)}</button>`
    : '';
  return `<div class="acrow ${right?'right':''}">`+
    `<div class="acav ${who.cls}">${who.ini}</div>`+
    `<div class="acbub"><div class="acwho"><span>${who.name} → ${acEsc(r.to)}</span>`+
    `<span class="faint">${acEsc((r.timestamp||'').slice(11,19))}</span>${more}</div>`+
    `<div class="acsum">${acEsc(r.summary)}</div>${acIssues(r.detail)}`+
    `<div id="${bodyId}"></div></div></div>`;
}

let _acSig='';
// Rewriting a panel's innerHTML throws away whatever the reader was doing
// inside it, and the poll below rewrote all of them every 3 s whether or not
// anything had changed. On a phone the task chain and the wide tables are
// horizontal scrollers: swiping one to the last task lasted until the next
// tick dragged it back to the first. Write only when the markup actually
// differs -- which on a quiet run is almost never -- and carry the scroll
// offsets across the writes that do happen.
function acSet(id,html){
  const el=$(id); if(!el||el._achtml===html)return;
  const sel='.acchain,table';
  const own=[el.scrollLeft,el.scrollTop];
  const inner=[...el.querySelectorAll(sel)].map(n=>[n.scrollLeft,n.scrollTop]);
  el.innerHTML=html; el._achtml=html;
  el.scrollLeft=own[0]; el.scrollTop=own[1];
  el.querySelectorAll(sel).forEach((n,i)=>{const p=inner[i];
    if(p){n.scrollLeft=p[0];n.scrollTop=p[1]}});
}
/* ---------- the stage matrix: one row per task, one column per stage ------- */
/* Jenkins' stage view answers "which step is slow and which step broke" at a
   glance, and nothing here did: the chain shows state but no time, the task
   table shows time but no stages. This is that view, plus the two columns a
   Jenkins job never needs -- how the task was RESOLVED (local, escalated, or
   the builder wrote nothing at all) and what is still ahead of the queue. */
let _acMatrix=null, _acMatrixAt=0, _acMxSort={k:'id',d:1};
/* The filters survive a reload: they are the reader's own view of the table,
   and a page that forgets them on every visit gets them re-typed on every visit. */
function acMxLoad(){
  try{ const f=JSON.parse(localStorage.getItem('acMxF')||'null');
       if(f) return {q:String(f.q||''),state:[].concat(f.state||[]),res:[].concat(f.res||[])}; }catch(e){}
  return {q:'',state:[],res:[]};
}
function acMxSave(){ try{ localStorage.setItem('acMxF',JSON.stringify(_acMxF)); }catch(e){} }
let _acMxF=acMxLoad();

function acFmtDur(sec){
  if(!sec) return '';
  if(sec < 60) return Math.round(sec)+'s';
  if(sec < 3600) return (sec/60).toFixed(1)+'m';
  return (sec/3600).toFixed(1)+'h';
}
/* A column is read DOWN, so its unit has to be the same all the way down.
   Switching per value (2.1m next to 1.3h) is what a log line does, and it
   forces arithmetic on every comparison -- which is the one thing this table
   exists to remove. One unit per column, chosen from that column's largest
   value, named once in the header. */
/* Spelled `min` and `hr`, never `m` and `h`. This table carries durations AND
   token counts, where M means millions -- so a single-letter `m` next to a
   `2.6M` is read as millions by anyone scanning, and was. Case is not a safe
   way to tell two units apart. */
function acUnitFor(max){
  if(!max) return {div:1, sfx:'', dp:0};
  if(max < 90) return {div:1, sfx:'sec', dp:0};
  if(max < 5400) return {div:60, sfx:'min', dp:1};
  return {div:3600, sfx:'hr', dp:1};
}
function acTok(n){
  if(!n) return '';
  if(n >= 1e6) return (n/1e6).toFixed(1)+'M tok';
  if(n >= 1e3) return Math.round(n/1e3)+'k tok';
  return n+' tok';
}
function acInUnit(sec,u){
  if(!sec) return '';
  return (sec/u.div).toFixed(u.dp);
}
/* Cell shading is RELATIVE TO THE COLUMN, not to the row: stages have wildly
   different natural costs (a review is ~1 min, a gate ~14), so one global
   scale would paint every gate red and every review white and say nothing. */
function acHeat(v,max){
  if(!v||!max) return '';
  const r=v/max;
  return r>=.75?' mx-hot':r>=.45?' mx-warm':r>=.15?' mx-mild':'';
}
async function acLoadMatrix(force){
  if(!force && _acMatrix && Date.now()-_acMatrixAt<15000) return;
  // Keep the last good answer. The endpoint intermittently answers 200 with an
  // EMPTY matrix (one poll in five while runs rewrite their state), and a
  // failed fetch used to null it outright -- either way the whole table and its
  // filter bar vanished and came back a poll later, which reads as the page
  // breaking (2026-09-12).
  try{
    const res=await fetch(acUrl('/_dash/agentci/matrix'),{cache:'no-store'});
    const fresh=res.ok?await res.json():null;   // 504/502 carry no table
    if(fresh && !fresh.offline && (fresh.tasks||[]).length){ _acMatrix=fresh; _acMatrixAt=Date.now(); }
    else if(!_acMatrix && fresh && !fresh.offline){ _acMatrix=fresh; }  // nothing better yet
  }catch(e){ if(!_acMatrix) _acMatrix=null; }   // a live table survives a blip
  acRenderMatrix();
}
function acMxFilter(field,v){ _acMxF[field]=v; acMxSave(); acRenderMatrix(); }
// status and resolution are SETS: "show me FAILED and HUMAN_REQUIRED" is one
// question, and a single-choice select made it two
function acMxToggle(field,v,on){
  const s=new Set(_acMxF[field]); if(on)s.add(v); else s.delete(v);
  _acMxF[field]=[...s]; acMxSave(); acRenderMatrix(); }
function acMxClear(){ _acMxF={q:'',state:[],res:[]}; acMxSave();
  const e=$('mxq'); if(e)e.value='';
  document.querySelectorAll('.mxms input[type=checkbox]').forEach(c=>{c.checked=false;});
  acRenderMatrix(); }
/* The filter bar is built ONCE and then only patched. It used to be part of the
   table's html, so the 1 s live clock rebuilt it with the table: the search box
   lost focus mid-word and an open select snapped shut. */
function acMxControls(states,reses,n,total){
  const host=$('acmatrix'); if(!host) return;
  if(!$('mxbody')){
    host.innerHTML=`<div class="mxf" id="mxctl">
      <input id="mxq" class="mxfi" type="search" placeholder="filter task or title…"
             oninput="acMxFilter('q',this.value)">
      <details class="mxms" id="mxms-state"></details>
      <details class="mxms" id="mxms-res"></details>
      <span class="dim mxcount" id="mxcount"></span>
      <button class="btn ghost mxfx" id="mxfx" onclick="acMxClear()" hidden>clear</button>
    </div><div id="mxbody"></div>`;
    host._achtml=null;
    $('mxq').value=_acMxF.q||'';
  }
  acMxMenu('mxms-state','state','status',states);
  acMxMenu('mxms-res','res','resolution',reses);
  $('mxcount').textContent=`${n} of ${total}`;
  $('mxfx').hidden=!(_acMxF.q||_acMxF.state.length||_acMxF.res.length);
}
// One multi-select: a <details> whose panel lists checkboxes. Rebuilt only when
// its options or selection change, and never while it is open.
function acMxMenu(id,field,label,opts){
  const el=$(id); if(!el) return;
  const sel=new Set(_acMxF[field]);
  // a selection that is no longer among the options still filters, so it stays listed
  const all=Array.from(new Set(opts.concat([...sel]))).sort();
  const sum=!sel.size?`${label}: all`:sel.size<=2?`${label}: ${[...sel].join(', ')}`:`${label}: ${sel.size} selected`;
  const html=`<summary class="mxfs${sel.size?' on':''}">${acEsc(sum)} ▾</summary><div class="mxmsp">`+
    all.map(v=>`<label><input type="checkbox" value="${acEsc(v)}"${sel.has(v)?' checked':''}`+
      ` onchange="acMxToggle('${field}',this.value,this.checked)"> `+
      `<span${field==='state'?` class="mxs ${acEsc(v)}"`:''}>${acEsc(v)}</span></label>`).join('')+
    (all.length?'':'<div class="dim">nothing to filter</div>')+'</div>';
  if(el._html===html) return;
  if(el.open){ // keep the open panel; only the summary may change under the reader
    const s=el.querySelector('summary');
    if(s){ s.textContent=sum+' ▾'; s.className='mxfs'+(sel.size?' on':''); }
    return;
  }
  el.innerHTML=html; el._html=html;
}
document.addEventListener('click',e=>{
  document.querySelectorAll('.mxms[open]').forEach(dt=>{ if(!dt.contains(e.target)) dt.open=false; });
});
// the one moving number on the page, written in place
function acMxTick(){
  const now=Date.now()/1000;
  document.querySelectorAll('#mxbody .mxlive').forEach(td=>{
    const secs=Math.max(0,Math.floor(now-Number(td.dataset.since||now)));
    const s=td.querySelector('.mxlt'), txt=acFmtDur(secs)||'0s';
    if(s&&s.textContent!==txt){ s.textContent=txt; td.title='running for '+txt; }
  });
}
/* Rewrite only what changed. Replacing the whole table, even through acSet,
   throws away the row the browser anchors the scroll position to, so when
   anything above the table grew, the page jumped under the reader. Unchanged
   rows now stay the same DOM nodes and a changed row is swapped alone; the full
   rebuild is kept for when the columns or the set of rows change. */
function acMxWrite(h,rowsH){
  const body=$('mxbody'); if(!body) return;
  const tb=body.querySelector('table.mx tbody');
  const foot=h.slice(h.indexOf('<tfoot>'));
  const shape=rowsH.map(x=>x[0]).join('|')+'#'+h.split('<tbody>')[0];
  if(!tb||body._shape!==shape||tb.children.length!==rowsH.length){
    acSet('mxbody',h); body._shape=shape; body._rows=rowsH.map(x=>x[1]); body._foot=foot;
    acMxTick(); return;
  }
  rowsH.forEach(([id,html],i)=>{
    if(body._rows[i]===html) return;
    const t=document.createElement('tbody'); t.innerHTML=html;
    tb.children[i].replaceWith(t.firstElementChild); body._rows[i]=html;
  });
  const tf=body.querySelector('table.mx tfoot');
  if(tf&&body._foot!==foot){
    const t=document.createElement('table'); t.innerHTML=foot.replace('</table></div>','');
    tf.replaceWith(t.querySelector('tfoot')); body._foot=foot;
  }
  body._achtml=h;
  acMxTick();
}
function acMxSort(k){
  _acMxSort = (_acMxSort.k===k) ? {k:k,d:-_acMxSort.d} : {k:k,d:(k==='id'?1:-1)};
  acRenderMatrix();
}
function acRenderMatrix(){
  const el=$('acmatrix'); if(!el) return;
  const m=_acMatrix;
  if(!m||!m.tasks||!m.tasks.length){
    // only when nothing has EVER loaded: a table already on screen is never
    // replaced by this message
    if(!$('mxbody')) acSet('acmatrix','<div class="idle">no task history yet</div>');
    return;
  }
  const stages=m.stages||[];
  const all=m.tasks.slice();
  // the filters run BEFORE the column maxima, so heat and averages describe
  // what is actually on screen rather than a table the reader cannot see
  const q=(_acMxF.q||'').toLowerCase();
  const fs=new Set(_acMxF.state), fr=new Set(_acMxF.res);
  const rows=all.filter(r=>
    (!q || r.id.toLowerCase().includes(q) || (r.title||'').toLowerCase().includes(q)) &&
    (!fs.size || fs.has(r.state)) &&
    (!fr.size || fr.has(r.resolution||'')));
  const states=Array.from(new Set(all.map(r=>r.state))).sort();
  const reses=Array.from(new Set(all.map(r=>r.resolution).filter(Boolean))).sort();
  acMxControls(states,reses,rows.length,all.length);
  if(!rows.length){
    acSet('mxbody','<div class="idle">no task matches this filter</div>'); return;
  }
  // column maxima drive the heat, and the averages under the header
  const val=(r,k)=> k==='gate'?r.gate : k==='escalation'?r.escalation : (r.stages&&r.stages[k])||0;
  const mx={}, avg={}, unit={};
  stages.forEach(k=>{
    const vals=rows.map(r=>val(r,k)).filter(v=>v>0);
    mx[k]=vals.length?Math.max.apply(null,vals):0;
    avg[k]=vals.length?vals.reduce((a,b)=>a+b,0)/vals.length:0;
    unit[k]=acUnitFor(mx[k]);
  });
  const totMax=Math.max.apply(null,rows.map(r=>r.total||0).concat([0]));
  const totUnit=acUnitFor(totMax);
  const S=_acMxSort;
  rows.sort((a,b)=>{
    let x,y;
    if(S.k==='id'){ // numeric, so 7.2 sorts before 7.11
      const n=v=>(v.id.match(/\d+/g)||[]).map(Number);
      const A=n(a),B=n(b);
      for(let i=0;i<Math.max(A.length,B.length);i++){
        if((A[i]||0)!==(B[i]||0)) return ((A[i]||0)-(B[i]||0))*S.d;
      }
      return 0;
    }
    if(S.k==='total'){x=a.total;y=b.total}
    else if(S.k==='tokens'){x=(a.tokens||{}).total||0;y=(b.tokens||{}).total||0}
    else if(S.k==='cost'){x=(a.tokens||{}).cost_usd||0;y=(b.tokens||{}).cost_usd||0}
    else if(S.k==='state'){x=a.state;y=b.state}
    else {x=val(a,S.k);y=val(b,S.k)}
    return (x<y?-1:x>y?1:0)*S.d;
  });
  const th=k=>`<th class="num mxh" onclick="acMxSort('${k}')" title="sort by ${k} — every value in this column is in ${unit[k].sfx||'seconds'}">`+
             `${k}${unit[k].sfx?' <span class="mxu">('+unit[k].sfx+')</span>':''}`+
             `<div class="mxavg">${avg[k]?'avg '+acInUnit(avg[k],unit[k]):''}</div></th>`;
  let h='<div class="mxwrap"><table class="mx"><thead><tr>'+
        `<th class="mxh" onclick="acMxSort('id')">Task</th>`+
        `<th class="mxh" onclick="acMxSort('state')">State</th>`+
        `<th>Resolution</th>`+
        stages.map(th).join('')+
        `<th class="num mxh" onclick="acMxSort('total')">Total`+
        `${totUnit.sfx?' <span class="mxu">('+totUnit.sfx+')</span>':''}`+
        `<div class="mxavg">per task</div></th>`+
        `<th class="num mxh" onclick="acMxSort('tokens')">Tokens<div class="mxavg">local + strong</div></th>`+
        `<th class="num mxh" onclick="acMxSort('cost')">Cost<div class="mxavg">strong tier only</div></th>`+
        '</tr></thead><tbody>';
  const rowsH=[];
  rows.forEach(r=>{
    const t=r.tokens||{local:0,external:0,total:0,cost_usd:0,calls:0,external_calls:0};
    const liveStage=(r.live&&r.live.stage)||'';
    const cells=stages.map(k=>{
      const v=val(r,k);
      // The stage a task is IN gets a clock that started when the stage did,
      // not a dash. A finished row reports what each stage cost; a running row
      // used to report nothing, which made the one moving row the only
      // unreadable one.
      if(k===liveStage){
        // The clock is NOT in the html: acMxTick writes it once a second.
        // Written here it changed the html every second, and the whole table
        // was rebuilt every second -- which is what made the page jump.
        return `<td class="num mono mxc mxlive" data-since="${Number(r.live.since)||0}">`+
               `<span class="mxspin"></span><span class="mxlt"></span></td>`;
      }
      // the exact value stays in the tooltip: one unit per column is for
      // scanning, and a reader who wants the precise number should not lose it
      return `<td class="num mono mxc${acHeat(v,mx[k])}"${v?` title="${acFmtDur(v)}"`:''}>`+
             `${v?acInUnit(v,unit[k]):'<span class="faint">·</span>'}</td>`;
    }).join('');
    // the resolution is the whole point of the view, so it is spelled out
    const res=r.resolution==='unaided'
        ? '<span class="mxr ok" title="the builder wrote code and no escalation was ever spent on this task">local, unaided</span>'
      : r.resolution==='escalated'
        ? `<span class="mxr esc" title="the strong tier was used ${r.escalations_used||1}x">escalated${r.escalations_used>1?' ×'+r.escalations_used:''}`+
          `${t.cost_usd?' · $'+t.cost_usd.toFixed(2):''}</span>`
      : r.resolution==='no builder edits'
        ? '<span class="mxr warn" title="the run passed, but the builder made ZERO file edits — the code came from an earlier escalation, not from this build">no builder edits</span>'
      : r.resolution==='local'
        ? '<span class="mxr ok">local</span>' : '<span class="faint">—</span>';
    rowsH.push([r.id,`<tr class="mxrow s-${acEsc(r.state)}" data-id="${acEsc(r.id)}" title="${acEsc(r.title||'')} — click for the task page"`+
       ` onclick="acOpenTask('${acEsc(r.id)}')">`+
       `<td class="mono mxid">${acEsc(r.id.replace('TASK-',''))}</td>`+
       `<td><span class="mxs ${acEsc(r.state)}">${acEsc(r.state)}</span></td>`+
       `<td>${res}</td>${cells}`+
       `<td class="num mono mxtot"${r.total?` title="${acFmtDur(r.total)}"`:''}>`+
       `${r.total?acInUnit(r.total,totUnit):'<span class="faint">·</span>'}</td>`+
       `<td class="num mono dim" title="${fmt(t.local)} local + ${fmt(t.external)} strong tier, over ${t.calls} call(s)">`+
       `${t.total?acTok(t.total):'<span class="faint">·</span>'}</td>`+
       `<td class="num mono ${t.cost_usd?'mxcost':''}" title="${t.cost_usd?('the strong tier, over '+t.external_calls+' call(s). Local inference is billed in electricity, not dollars, so it is not added in here.'):'no strong-tier spend'}">`+
       `${t.cost_usd?'$'+t.cost_usd.toFixed(2):'<span class="faint">·</span>'}</td></tr>`]);
  });
  h+=rowsH.map(x=>x[1]).join('');
  // a column of durations wants its sum: "where did the time go" is the
  // question this table exists for, and per-row numbers do not answer it
  const sum=k=>rows.reduce((a,r)=>a+val(r,k),0);
  const totTime=rows.reduce((a,r)=>a+(r.total||0),0);
  const totTok=rows.reduce((a,r)=>a+((r.tokens||{}).total||0),0);
  const totCost=rows.reduce((a,r)=>a+((r.tokens||{}).cost_usd||0),0);
  h+='</tbody><tfoot><tr class="mxsum">'+
     `<td colspan="3">total${rows.length!==all.length?' (filtered)':''}</td>`+
     stages.map(k=>{const v=sum(k);
       return `<td class="num mono"${v?` title="${acFmtDur(v)}"`:''}>${v?acInUnit(v,unit[k]):''}</td>`;}).join('')+
     `<td class="num mono" title="${acFmtDur(totTime)}">${totTime?acInUnit(totTime,totUnit):''}</td>`+
     `<td class="num mono">${totTok?acTok(totTok):''}</td>`+
     `<td class="num mono mxcost">${totCost?'$'+totCost.toFixed(2):''}</td>`+
     '</tr></tfoot></table></div>';
  // Never innerHTML on the whole table: acMxWrite keeps unchanged rows as the
  // same nodes. Writing directly rebuilt the table on every 3 s poll, so it
  // visibly vanished and came back, and any scroll position went with it.
  acMxWrite(h,rowsH);
}

let _acStatus=null;
function acRender(st,tr){
  _acStatus=st;
  acSet('acbar',acBar(st));
  acSet('acnext',acNext(st));
  acRenderTokens(st);
  acSet('acstep',acStepper(st));
  acSet('acprog',acProgress(st)+acChain(st));
  acRenderGw(st);
  acSet('acact',acActivity(st));
  // pin the action log to its newest lines: the whole point is what is
  // happening NOW, and a scrollbar that rests at the top hides exactly that
  const _lg=document.querySelector('.acactlog');
  if(_lg)_lg.scrollTop=_lg.scrollHeight;
  acSet('acbtns',acButtons(st));
  // redraw every render (idempotent) so SPA navigation never leaves the bar
  // blank; only FETCH when we don't yet have the data
  if(!_acRoles||!_acModels)acLoadRoles(); else acRenderRoles();
  acSet('acgates',acGates(st));
  acSet('actasks',acTasks(st));
  acLoadMatrix();
  acRenderTranscript(tr);
}

// the transcript of one run: the live one by default, or a run pinned from a
// task page until the reader lets go of it
let _acPinnedRun='';
function acUnpinRun(){ _acPinnedRun=''; _acSig=''; if(page==='agentci')PAGES.agentci.update(); }
async function acShowRun(runId){
  _acPinnedRun=runId; _acSig='';
  if(page==='agentci')await PAGES.agentci.update();
  const t=document.querySelector('#acchat'); if(t)t.scrollIntoView({behavior:'smooth'});
}
function acRenderTranscript(tr){
  const rows=(tr&&tr.rows)||[];
  $('accnt').textContent=(rows.length?`${rows.length} messages`:'')+
    (_acPinnedRun?` · pinned to ${_acPinnedRun.slice(4,19)} `:'');
  const pin=_acPinnedRun?`<div class="acdiv">showing run ${acEsc(_acPinnedRun)} `+
    `<a href="#" onclick="acUnpinRun();return false">back to the live run</a></div>`:'';
  // the poll runs every few seconds; re-rendering unchanged rows would slam
  // shut any diff or prompt the user just expanded
  const sig=`${tr&&tr.run_id}|${rows.length}`;
  if(sig===_acSig)return;
  _acSig=sig; _acOpen={}; _acBriefing=null;
  if(!rows.length){
    $('acchat').innerHTML=pin+'<div class="dim">No transcript for this run yet. '+
      'Runs started before this feature have none.</div>';
    return;
  }
  // newest first: the live end of the conversation belongs at the top,
  // where it is visible without scrolling past every earlier attempt
  let html='',seen=-1;
  [...rows].reverse().forEach(r=>{
    if(r.attempt!==seen){
      seen=r.attempt;
      html+=`<div class="acdiv">attempt ${r.attempt}`+
            (r.attempt>1?' · fresh builder, no memory of earlier attempts':'')+
            (seen!==rows[rows.length-1].attempt?' (earlier)':' · latest')+`</div>`;
    }
    html+=acRow(r,tr.run_id);
  });
  $('acchat').innerHTML=pin+html;
}

const PAGES={
agentci:{title:'agent-ci',
 skel:()=>`<div class="acproj" id="acproj"></div>
   <div class="acask" id="acask">
     <div class="acaskhead"><b>Ask about this project</b>
       <span class="faint">the local model, reading the live state</span>
       <button class="btn" onclick="acAskToggle()" id="acasktoggle">open</button></div>
     <div id="acaskbody" hidden>
       <div id="acasklog" class="acasklog"></div>
       <div class="acaskrow">
         <input id="acaskin" placeholder="how are we doing?" autocomplete="off"
                onkeydown="if(event.key==='Enter')acAsk()">
         <button class="btn" onclick="acAsk()" id="acasksend">ask</button>
       </div>
       <div class="acaskchips">
         <button class="btn" onclick="acAsk('How are we doing right now?')">status</button>
         <button class="btn" onclick="acAsk('What is blocking us and what should I do about it?')">what is blocking us</button>
         <button class="btn" onclick="acAsk('Is anything drifting or repeating that I should worry about?')">anything drifting</button>
       </div>
     </div>
   </div>
   <div class="acbar" id="acbar"></div>
   <div id="acprog"></div>
   <div id="acgw"></div>
   <div class="sec"><h3>Local builder <span class="cnt" title="Tasks that PASSED, by the week they landed. Local = no escalation at all; escalated = the local builder stalled and an escalation finished it; strong-direct tasks were routed to the strong tier before any local attempt (by design) and are left out of the rate. Same definitions as agent-ci's scorecard.">?</span></h3><div id="acbld"><div class="idle">loading…</div></div></div>
   <div class="sec mxsec"><div class="mxtitle">Stages
     <span class="dim">— every task, every stage, and how it was resolved</span>
     <button class="btn ghost mxref" onclick="acLoadMatrix(true)">refresh</button></div>
     <div id="acmatrix"><div class="idle">loading…</div></div></div>
   <div id="actask"></div>
   <div id="actok" class="actok"></div>
   <div id="acnext"></div>
   <div class="acbrief">
     <div class="acbriefbar">
       <b>Project briefing</b>
       <span class="dim">a self-contained progress summary — paste it into another
         model to have the state reviewed</span>
       <button class="btn" onclick="acCopyBriefing()">⧉ Copy</button>
       <button class="btn" onclick="acToggleBriefing()" id="acbrieftoggle">show</button>
       <span id="acbriefmsg" class="dim"></span>
     </div>
     <pre id="acbriefbody" hidden></pre>
   </div>
   <div id="acstep" class="acstep"></div>
   <div id="acact"></div>
   <div class="acbtns" id="acbtns"></div>
   <div class="acroles" id="acroles"></div>
   <div id="acmsg" class="acmsg"></div>
   <div class="cols2">
     <div class="sec"><h3>Validation gates</h3><div id="acgates" class="dim">—</div></div>
     <div class="sec"><h3>Tasks <span class="cnt" id="actn"></span></h3>
       <div class="mxf"><details class="mxms" id="acts-state"></details>
         <button class="btn ghost mxfx" id="actsx" onclick="acTaskClear()" hidden>clear</button></div>
       <div id="actasks" class="dim">—</div></div>
   </div>
   <div class="acnote">The Builder and the Reviewer never talk to each other directly.
   Every exchange is mediated by the supervisor, and <b>each attempt starts a brand-new
   Builder with no memory of the last one</b> &mdash; the repository is the memory.
   The validator is deterministic, not a model: it is the only actor with authority.</div>
   <div class="sec"><h3>Transcript <span class="cnt" id="accnt"></span></h3>
     <div id="acchat" class="dim">loading…</div></div>`,
 update:async()=>{
   let st,tr;
   await acLoadProjects();
   opsTick('bld|'+_acProject,acUrl('/_dash/agentci/weekly'),300,'acbld',opsBuilder);
   try{
     st=await(await fetch(acUrl('/_dash/agentci/status'),{cache:'no-store'})).json();
     if(st.offline){acOffline();return}
     tr=await(await fetch(acUrl('/_dash/agentci/transcript'+(_acPinnedRun?'?run_id='+encodeURIComponent(_acPinnedRun):'')),{cache:'no-store'})).json();
   }catch(e){acOffline();return}
   acRender(st,tr);
 }},
images:{title:'Images',
 skel:()=>`<div class="ic">
   <div class="iclist"><button class="btn" onclick="icNew()">+ New</button><div id="icsess"></div></div>
   <div class="icmain"><div id="icbar"></div><div class="icthread" id="icthread"></div>
     <div class="iccomp">
       <textarea id="ictext" rows="2" placeholder="Describe the picture, or what to fix in the last one…" onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();icSend()}"></textarea>
       <div class="icopts">
         <select id="icaspect" title="shape"><option value="">auto shape</option><option>square</option><option>portrait</option><option>landscape</option><option>wide</option><option>tall</option></select>
         <label title="Draft: 1 MP, no repair, about a third of the time. Untick for the full-quality picture (2 MP + face/hand repair + 2x upscale)."><input type="checkbox" id="icdraft"> draft</label>
         <label title="Face and hand repair, then a 2x upscale"><input type="checkbox" id="icrepair" checked> fix faces &amp; hands</label>
         <select id="icwriter" title="who writes the image prompt"><option value="claude">prompt: Claude Haiku</option></select>
         <span style="flex:1"></span><button class="btn warn" id="icsendb" onclick="icSend()">Send</button></div></div></div></div>`,
 update(d){icTick(d);}},
overview:{title:'Overview',
 skel:()=>`<div id="ovattn"></div>
   <div class="tiles" id="ovusage"></div>
   <div class="sec"><h3>Claude plan <span class="cnt" id="ovclaudn" title="Account-wide Claude usage (your own use included) as the pipeline last read it. No Claude job (escalation, spec writer, spec review, triage) starts while the 5-hour or weekly window is at or above the limit; local models keep working.">?</span></h3><div id="ovclaude"><div class="idle">loading…</div></div><div id="ovclaudeh" style="margin-top:14px"></div></div>
   <div class="tiles" id="ovtiles"></div>
   <div id="ovrecs"></div>
   <div class="sec"><h3>Backups <span class="cnt" id="ovbkn"></span></h3><div id="ovbk"><div class="idle">loading…</div></div></div>
   <div class="cols2">
     <div class="sec"><h3>Requests <span class="cnt" id="ovrng"></span></h3><div id="ovreq"></div></div>
     <div class="sec"><h3>Latency <span class="cnt" title="Percentiles over every completed request in the range. TTFT = time to the first streamed byte after the model got the request; queue = time waiting for the generation slot.">?</span></h3><div id="ovlat"></div></div>
   </div>
   <div class="sec"><h3>Traffic <span class="cnt" id="ovtrf"></span></h3><div class="cols3" id="ovtraffic"></div></div>
   <div class="sec"><h3>Compute <span class="cnt" id="ovcapn"></span></h3><div id="ovcap"></div><div class="cols3" id="ovgpus" style="margin-top:12px"></div></div>
   <div class="sec"><h3>Model workload <span class="cnt" title="Per model over the range: where its weights sit (from the Ollama journal at load), its share of requests, what is running or queued now, output speed and latency.">?</span></h3><div id="ovmodels"></div></div>
   <div class="cols2">
     <div class="sec"><h3>Routing <span class="cnt" id="ovrtn"></span></h3><div id="ovroute"></div><div id="ovreff" style="margin-top:10px"></div></div>
     <div class="sec"><h3>Recent events <span class="cnt"><a class="obj" href="#/logs">all events</a></span></h3><div id="ovevents"></div></div>
   </div>
   <div class="sec"><h3>Active now <span class="cnt" id="ifn"></span></h3><div class="ifwrap" id="inflight"></div></div>
   <div class="cols2">
     <div class="sec"><h3>Savings by model</h3><table id="ovsave"></table></div>
     <div class="sec"><h3>Reliability by model <span class="cnt" title="Of the generations that completed: how many carried no answer at all (empty), how many of those were reasoning that ran into the output cap before answering, how many stopped at a length cap, and how many replies failed the JSON schema the client asked for. Usable = replies that carried an answer and parsed.">?</span></h3><table id="ovrel"></table></div>
   </div>
   <div class="sec"><h3>By month <span class="cnt" title="Every row carries the cost and the tokens of the same month. Days = days the gateway was counting, so $/day is the fair way to compare a partial month with a full one. Click a row to show it in the card.">?</span></h3><div id="ovmonths"></div></div>
   <div class="sec"><h3>Latest requests</h3><table id="ovrecent"></table></div>`,
 update(d){
   const g=d.gateway,u=d.usage||{},ct=d.control||{},h=d.health||{state:'unknown',reasons:[]},st=ST||d.stats15||{};
   const req=st.requests||{},lat=st.latency_ms||{},ttft=st.ttft_ms||{},qu=st.queue_ms||{},gen=st.gen_ms||{},rate=st.rate||{},tok=st.tokens||{};
   const inf=d.inflight||[],queued=inf.filter(r=>r.phase==='queued').length,running=inf.length-queued;
   const pv=(IN&&IN.range===rangeName()&&IN.previous&&(IN.previous.requests||{}).total)?IN.previous:null;
   const gpus=(d.gpu&&d.gpu.length)?(_lastGpus=d.gpu):(_lastGpus||[]),vramUsed=gpus.reduce((a,x)=>a+(x.used||0),0),vramTot=gpus.reduce((a,x)=>a+(x.total||0),0);
   const utilAvg=gpus.length?Math.round(gpus.reduce((a,x)=>a+(x.util||0),0)/gpus.length):null;
   const powerSum=gpus.reduce((a,x)=>a+(x.power||0),0);
   const errs=(req.failed||0)+(req.aborted||0)+(req.drop||0);
   $('ovattn').innerHTML=attention(h);
   opsTick('bk',withTok('/_dash/backups'),60,'ovbk',opsBackups);
   opsTick('claude',acUrl('/_dash/agentci/usage'),60,'ovclaude',ovClaude);
   opsTick('claudeh',withTok('/_dash/claude/usage'),120,'ovclaudeh',ovClaudeHist);
   $('ovrng').textContent=rangeLabel();$('ovtrf').textContent=rangeLabel();
   $('ovtiles').innerHTML=
     kpi({label:'Health',value:badge(h.state),sub:h.reasons.length?`${h.reasons.length} condition${h.reasons.length>1?'s':''} · <a class="obj" href="#/overview">see above</a>`:'no rule fired in the last 15 min',title:'deterministic rules over the last 15 min'})+
     kpi({label:'Requests',value:nf(req.total||0),sub:`${nf(req.ok||0)} ok · <span class="${errs?'s-bad':''}">${nf(errs)} failed</span> · ${nf(req.passthrough||0)} passthrough${pv?'<br>'+delta(req.total||0,(pv.requests||{}).total||0):''}`,title:rangeLabel()})+
     kpi({label:'Queue',value:nf(queued),unit:'waiting',state:queued>=6?'critical':queued>=3?'degraded':'',sub:`${nf(running)} running · p95 wait ${msf(qu.p95)}`})+
     kpi({label:'Models',value:nf((d.loaded||[]).length),unit:'loaded',sub:`${nf((d.installed||[]).length)} installed · serving ${esc(ct.override||[...new Set(Object.values(g.config.aliases||{}))].join(', '))}`})+
     kpi({label:'GPU capacity',value:gpus.length?`${gib(vramUsed)}<span class="u">/ ${gib(vramTot)} GiB</span>`:null,sub:gpus.length?`${utilAvg}% util avg · ${Math.round(powerSum)} W${gpus.map(x=>`<span class="gpub">${linkGpu(x.index,x.index+': '+badge(x.state),true)}</span>`).join('')}`:'no nvidia-smi',onclick:"location.hash='#/gpus'"})+
     kpi({label:'Throughput',value:(rate.req_per_min||0).toFixed(rate.req_per_min>=10?0:1),unit:'req/min',sub:`${tok.out_per_s!=null?tok.out_per_s+' tok/s out · ':''}${kfmt(rate.in_per_min||0)} in/min`})+
     kpi({label:'Latency',value:lat.p50!=null?msf(lat.p50):null,unit:'p50',sub:`p95 ${msf(lat.p95)} · p99 ${msf(lat.p99)} · TTFT ${msf(ttft.p50)}${pv?'<br>'+delta(lat.p95,(pv.latency_ms||{}).p95,{lowerBetter:true,fmt:msf})+' p95':''}`})+
     kpi({label:'Errors',value:nf(errs),state:errs?'critical':'',sub:`${nf(req.failed||0)} failed · ${nf(req.aborted||0)} aborted · <span class="${req.fallback?'s-warn':''}">${nf(req.fallback||0)} fallback</span> · ${nf(req.capped||0)} capped${pv?'<br>'+delta(errs,((pv.requests||{}).failed||0)+((pv.requests||{}).aborted||0)+((pv.requests||{}).drop||0),{lowerBetter:true}):''}`});
   $('ovrecs').innerHTML=recsPanel(IN);
   $('ovreq').innerHTML=metricRows([
     {k:'active',v:nf(running)},{k:'queued',v:nf(queued),cls:queued>=3?'warn':''},{k:'completed',v:nf(req.ok||0)},
     {k:'failed',v:nf(req.failed||0),cls:req.failed?'bad':''},{k:'aborted by watchdog',v:nf(req.aborted||0),cls:req.aborted?'bad':''},
     {k:'client dropped',v:nf(req.drop||0)},{k:'fallback',v:nf(req.fallback||0),cls:req.fallback?'warn':''},{k:'capped',v:nf(req.capped||0)},
     {k:'empty replies',v:nf(req.empty||0),cls:req.empty?'warn':''},{k:'passthrough',v:nf(req.passthrough||0)},
     {k:'prefill timeouts',v:nf(req.prefill_timeout||0),cls:req.prefill_timeout?'bad':'',title:'ran out of time while the model was still reading the prompt'},
     {k:'client left early',v:nf(req.client_gone||0),cls:req.client_gone?'warn':'',title:'the client hung up before the first token'},
     {k:'refused (prompt too long)',v:nf(req.refused||0),cls:req.refused?'warn':'',title:'the prompt exceeds the context window: answered with HTTP 400 context_length_exceeded so the client compacts'},
     {k:'prompts truncated',v:nf(req.truncated||0),cls:req.truncated?'bad':'',title:'the prompt exceeded the context window and Ollama kept about half of it'},
     {k:'tokens in',v:kfmt(tok.in||0)},{k:'tokens out',v:kfmt(tok.out||0)}]);
   $('ovlat').innerHTML=metricRows([
     {k:'total p50',v:msf(lat.p50)},{k:'total p95',v:msf(lat.p95)},{k:'total p99',v:msf(lat.p99)},{k:'total max',v:msf(lat.max)},
     {k:'TTFT p50',v:msf(ttft.p50)},{k:'TTFT p95',v:msf(ttft.p95)},{k:'generation p50',v:msf(gen.p50)},{k:'generation p95',v:msf(gen.p95)},
     {k:'queue wait p50',v:msf(qu.p50)},{k:'queue wait p95',v:msf(qu.p95),cls:qu.p95>5000?'warn':''},{k:'queue wait max',v:msf(qu.max)},{k:'samples',v:nf(lat.n||0)}]);
   const ser=st.series||[],step=st.step||60;
   $('ovtraffic').innerHTML=ser.length?bars(seriesCols(ser,'req',step),{id:'tr_req',title:'requests per bucket',height:60})+
     bars(seriesCols(ser,'in',step),{id:'tr_in',title:'input tokens per bucket',height:60,fmt:kfmt})+
     bars(seriesCols(ser,'out',step),{id:'tr_out',title:'output tokens per bucket',height:60,fmt:kfmt}):emptyState('no requests in this range');
   // compute (GW-OV-003) + per-GPU cards with the models placed on them (from the journal)
   const pl=Object.values(d.placements||{});
   const onGpu=i=>pl.filter(p=>p.gpus&&p.gpus[i]&&(p.gpus[i].model_mib||0)>0).map(p=>({name:p.model||p.digest.slice(0,12),mib:(p.gpus[i].model_mib||0)+(p.gpus[i].kv_mib||0)}));
   const loadedNames=new Set((d.loaded||[]).map(m=>m.name));
   const byState=gpus.reduce((a,x)=>{a[x.state]=(a[x.state]||0)+1;return a;},{});
   $('ovcapn').textContent=gpus.length?`${gpus.length} GPUs`:'';
   $('ovcap').innerHTML=gpus.length?metricRows([
     {k:'GPUs',v:nf(gpus.length)},{k:'active',v:nf((byState.active||0)+(byState.saturated||0)),cls:'ok'},{k:'idle',v:nf(byState.idle||0)},
     {k:'allocated / idle',v:nf(byState.allocated||0),cls:byState.allocated?'warn':''},{k:'throttled',v:nf(byState.throttled||0),cls:byState.throttled?'warn':''},
     {k:'VRAM allocated',v:`${gib(vramUsed)} / ${gib(vramTot)}`,u:'GiB'},{k:'utilization',v:utilAvg!=null?utilAvg:'—',u:'%'},{k:'power draw',v:Math.round(powerSum),u:'W'}]):emptyState('no nvidia-smi on this host');
   $('ovgpus').innerHTML=gpus.map(x=>{
     const pct=x.total?Math.round(x.used/x.total*100):0;const models=onGpu(x.index);
     return `<div class="gcard"><div class="gh1"><b>${linkGpu(x.index)}</b> ${badge(x.state)} <span class="faint">${esc((x.name||'').replace('NVIDIA GeForce ',''))}</span></div>
       <div class="mrows" style="grid-template-columns:1fr 1fr"><div class="mr"><span class="mk">VRAM</span><span class="mv">${gib(x.used)} / ${gib(x.total)}<span class="u">GiB · ${pct}%</span></span></div>
       <div class="mr"><span class="mk">compute</span><span class="mv">${x.util==null?'—':x.util}<span class="u">%</span></span></div>
       <div class="mr"><span class="mk">temp</span><span class="mv ${x.temp>=88?'s-bad':x.temp>=80?'s-warn':''}">${x.temp==null?'—':x.temp}<span class="u">°C</span></span></div>
       <div class="mr"><span class="mk">power</span><span class="mv">${x.power==null?'—':Math.round(x.power)}<span class="u">/ ${x.plimit==null?'—':Math.round(x.plimit)} W</span></span></div></div>
       <div class="bar" title="VRAM"><div style="width:${pct}%"></div></div>
       <div class="s" style="margin-top:6px">${models.length?models.map(m=>`${linkModel(m.name)} <span class="faint">${gib(m.mib)} GiB${loadedNames.has(m.name)?'':' · not loaded now'}</span>`).join(' · '):'<span class="dim">no model placed (per the Ollama journal)</span>'}</div>
       ${(x.throttle_reasons||[]).filter(r=>r!=='idle'&&r!=='power_cap').length?`<div class="s s-warn">throttle: ${esc(x.throttle_reasons.join(', '))}</div>`:''}</div>`;}).join('');
   // model workload (GW-OV-006)
   const bym=st.by_model||[];const infBy=inf.reduce((a,r)=>{const k=r.model;a[k]=a[k]||{run:0,q:0};if(r.phase==='queued')a[k].q++;else a[k].run++;return a;},{});
   const plBy=pl.reduce((a,p)=>{if(p.model)a[p.model]=p;return a;},{});
   const rows=[...new Set([...bym.map(m=>m.model),...(d.loaded||[]).map(m=>m.name)])].map(name=>{
     const m=bym.find(x=>x.model===name)||{},p=plBy[name],ib=infBy[name]||{run:0,q:0};
     const where=p?Object.entries(p.gpus).filter(([,v])=>v.model_mib>0).map(([i,v])=>linkGpu(i,'GPU '+i+' '+gib(v.model_mib+v.kv_mib)+' GiB')).join(' + '):'<span class="dim">unknown</span>';
     return {name,state:loadedNames.has(name)?'loaded':'unloaded',where,share:m.share,req:m.req||0,run:ib.run,q:ib.q,tok_s:m.tok_s,p50:m.p50_ms,p95:m.p95_ms,ttft:m.ttft_p50_ms,fb:m.fallback||0,failed:m.failed||0};});
   rows.sort((a,b)=>b.req-a.req);
   $('ovmodels').innerHTML=table([
     {h:'Model',f:r=>linkModel(r.name)},{h:'State',f:r=>badge(r.state)},{h:'GPU',f:r=>r.where,title:'weights + KV cache per GPU, from the Ollama journal at load'},
     {h:'Share',num:1,f:r=>r.share!=null?r.share+'%':'—'},{h:'Req',num:1,f:r=>nf(r.req)},{h:'Active',num:1,f:r=>r.run?`<span class="s-info">${r.run}</span>`:'0'},
     {h:'Queued',num:1,f:r=>r.q?`<span class="s-warn">${r.q}</span>`:'0'},{h:'tok/s',num:1,f:r=>r.tok_s!=null?r.tok_s:'—',title:'output tokens per generation second'},
     {h:'TTFT p50',num:1,f:r=>msf(r.ttft)},{h:'p50',num:1,f:r=>msf(r.p50)},{h:'p95',num:1,f:r=>msf(r.p95)},
     {h:'Fallback',num:1,f:r=>r.fb?`<span class="s-warn">${r.fb}</span>`:'0'},{h:'Failed',num:1,f:r=>r.failed?`<span class="s-bad">${r.failed}</span>`:'0'}],rows,{empty:'no model traffic in this range'});
   // routing transparency + effectiveness (GW-OV-010)
   $('ovroute').innerHTML=routeStrip(d.routing)+`<div style="margin-top:8px">${policyLine(d.policy)}</div>`;
   const rt=st.routing||{},rtot=Object.values(rt).reduce((a,b)=>a+b,0);
   $('ovrtn').textContent=rangeLabel();
   $('ovreff').innerHTML=rtot?metricRows(['explicit','alias','override','capability','complexity','fallback'].filter(k=>rt[k]).map(k=>({k:k==='alias'?'alias default':k==='capability'?'capability reroute':k,v:pctf(rt[k],rtot),u:nf(rt[k]),cls:k==='fallback'?'warn':''})).concat([
     {k:'capped',v:pctf(req.capped||0,rtot),u:nf(req.capped||0)},{k:'passthrough',v:nf(req.passthrough||0),u:'req'}])):emptyState('no routed requests in this range');
   $('ovevents').innerHTML=(d.events||[]).length?(d.events||[]).slice(0,10).map(evRow).join(''):emptyState('no events recorded yet');
   renderInflight();
   $('ovusage').innerHTML=saveTile(u);
   $('ovsave').innerHTML=saveTable(u);
   $('ovmonths').innerHTML=saveMonthsTable(u);
   $('ovrel').innerHTML=relTable(u);
   $('ovrecent').innerHTML=RECENT_HEAD+recentRows(d.recent,7);
 }},
activity:{title:'Activity',
 skel:()=>`<div class="tiles" id="attiles"></div>
   <div class="cols2">
     <div class="sec"><h3>Queue <span class="cnt" title="Requests wait for the single generation slot; wait = time from arrival to the slot.">?</span></h3><div id="atqueue"></div></div>
     <div class="sec"><h3>Throughput <span class="cnt" id="atrng"></span></h3><div id="attp"></div></div>
   </div>
   <div class="sec"><h3>In-flight <span class="cnt" id="ifn"></span></h3><div class="ifwrap" id="inflight"></div></div>
   <div class="cols2">
     <div class="sec"><h3>Routing effectiveness <span class="cnt" title="What happened after each kind of routing decision over the range: how often it happened, how often it ended ok, its latency and how often the reply was capped. 'capability' and 'complexity' are the gateway changing the model; 'fallback' is a retry after a failure.">?</span></h3><div id="atroute"></div></div>
     <div class="sec"><h3>Queue bottlenecks <span class="cnt" title="Who held the single generation slot (generation seconds per model) and who waited for it (queue seconds per model, stage and source) over the range.">?</span></h3><div id="atbottle"></div></div>
   </div>
   <div class="sec"><h3>Routing history <span class="cnt" id="rcn"></span></h3>
     <div class="row" style="margin-bottom:10px" id="atfilters">
       <input class="inp" id="fq" placeholder="search id, model, source, task…" style="max-width:220px" oninput="atQueueFetch()" value="${esc(PQ.q||'')}">
       <select class="inp" id="fmodel" onchange="atFetch()"><option value="">any model</option></select>
       <select class="inp" id="fsource" onchange="atFetch()"><option value="">any source</option></select>
       <select class="inp" id="fstatus" onchange="atFetch()"><option value="">any status</option><option>ok</option><option>FAILED</option><option>aborted</option><option>cancelled</option><option>drop</option><option>refused</option></select>
       <select class="inp" id="froute" onchange="atFetch()"><option value="">any route</option><option>explicit</option><option>alias</option><option>override</option><option>capability</option><option>complexity</option><option>fallback</option></select>
       <select class="inp" id="fgpu" onchange="atRender()"><option value="">any GPU</option></select>
       <select class="inp" id="fkind" onchange="atFetch()"><option value="smart">generations</option><option value="passthrough">passthrough</option></select>
       <select class="inp" id="fmin" onchange="atFetch()"><option value="0">any latency</option><option value="2000">≥ 2 s</option><option value="10000">≥ 10 s</option><option value="30000">≥ 30 s</option><option value="60000">≥ 1 min</option></select>
       <label class="dim" style="font-size:12px;display:flex;gap:6px;align-items:center"><input type="checkbox" id="fanom" onchange="atRender()"> anomalies only</label>
     </div>
     <div id="athist"></div>
     <div class="row" style="margin-top:8px"><button class="btn sm" id="atmore" onclick="atMore()">load more</button><span class="dim" style="font-size:11.5px" id="atnote"></span></div></div>`,
 update(d){
   const st=ST||d.stats15||{},req=st.requests||{},lat=st.latency_ms||{},ttft=st.ttft_ms||{},qu=st.queue_ms||{},gen=st.gen_ms||{},rate=st.rate||{},tok=st.tokens||{},rt=st.routing||{};
   const inf=d.inflight||[],queued=inf.filter(r=>r.phase==='queued').length,running=inf.length-queued;
   const rtot=Object.values(rt).reduce((a,b)=>a+b,0)||0;const smart=(k)=>rtot?pctf(rt[k]||0,rtot):'—';
   $('atrng').textContent=rangeLabel();
   $('attiles').innerHTML=
     kpi({label:'Traffic',value:nf(req.total||0),unit:'req',sub:`${(rate.req_per_min||0).toFixed(rate.req_per_min>=10?0:1)} req/min · ${nf(req.passthrough||0)} passthrough`,title:rangeLabel()})+
     kpi({label:'Routing',value:smart('explicit')==='—'?null:pctf((rt.explicit||0)+(rt.alias||0)+(rt.override||0),rtot),unit:'direct',sub:`${smart('capability')} capability · ${smart('complexity')} smart · <span class="${rt.fallback?'s-warn':''}">${smart('fallback')} fallback</span> · ${pctf(req.capped||0,rtot)} capped`,title:'explicit + alias + override = the model the client (or the operator) chose'})+
     kpi({label:'Latency',value:lat.p50!=null?msf(lat.p50):null,unit:'p50',sub:`p95 ${msf(lat.p95)} · p99 ${msf(lat.p99)} · max ${msf(lat.max)}`})+
     kpi({label:'TTFT',value:ttft.p50!=null?msf(ttft.p50):null,unit:'p50',sub:`p95 ${msf(ttft.p95)} · streamed ${nf(tok.streamed||0)} <span class="faint" title="a non-streaming reply arrives whole: its TTFT is its whole upstream time">?</span>`})+
     kpi({label:'Concurrency',value:nf(running),unit:'running',state:queued>=3?'degraded':'',sub:`${nf(queued)} queued · 1 generation slot`})+
     kpi({label:'Failures',value:nf((req.failed||0)+(req.aborted||0)+(req.cancelled||0)+(req.drop||0)),state:((req.failed||0)+(req.aborted||0))?'critical':'',sub:`${nf(req.failed||0)} failed · ${nf(req.aborted||0)} aborted · ${nf(req.cancelled||0)} cancelled · ${nf(req.drop||0)} dropped`});
   $('atqueue').innerHTML=metricRows([
     {k:'depth now',v:nf(queued),cls:queued>=3?'warn':''},{k:'running now',v:nf(running)},
     {k:'wait avg',v:msf(qu.avg)},{k:'wait p95',v:msf(qu.p95),cls:qu.p95>5000?'warn':''},{k:'wait max',v:msf(qu.max)},{k:'waited (n)',v:nf(qu.n||0)}]);
   $('attp').innerHTML=metricRows([
     {k:'output tokens / s',v:tok.out_per_s!=null?tok.out_per_s:'—',title:'output tokens over measured generation seconds'},
     {k:'input tokens / s (prefill)',v:tok.in_per_s!=null?nf(tok.in_per_s):'—',title:'prompt tokens over time-to-first-byte of streamed replies only'},
     {k:'tokens in / min',v:kfmt(rate.in_per_min||0)},{k:'tokens out / min',v:kfmt(rate.out_per_min||0)},
     {k:'generation p50',v:msf(gen.p50)},{k:'generation p95',v:msf(gen.p95)}]);
   renderInflight();
   $('atroute').innerHTML=table([{h:'Decision',f:g=>`<span class="${g.route==='fallback'||g.route==='capability'?'s-warn':''}">${esc(g.route)}</span>`},{h:'Req',num:1,f:g=>nf(g.req)},
     {h:'ok',num:1,f:g=>g.ok_rate!=null?`<span class="${g.ok_rate<0.9?'s-bad':''}">${Math.round(g.ok_rate*100)}%</span>`:'—'},{h:'p50',num:1,dim:1,f:g=>msf(g.p50_ms)},{h:'p95',num:1,dim:1,f:g=>msf(g.p95_ms)},
     {h:'Capped',num:1,f:g=>g.req?pctf(g.capped,g.req):'—'},{h:'Queue Σ',num:1,dim:1,f:g=>g.queue_s+' s'},{h:'Gen Σ',num:1,dim:1,f:g=>g.gen_s+' s'}],st.by_route||[],{empty:'no routed requests in this range'});
   const qb=(IN&&IN.range===rangeName()&&IN.queue)||null;
   $('atbottle').innerHTML=qb?metricRows([{k:'requests that waited',v:qb.queued_share!=null?Math.round(qb.queued_share*100)+'%':'—',cls:qb.queued_share>=0.3?'warn':''},{k:'wait p95',v:msf((qb.wait||{}).p95)},{k:'wait max',v:msf((qb.wait||{}).max)}])+
     `<div class="cols2" style="margin-top:8px"><div><div class="ctitle">held the slot (generation s)</div>${(qb.held_by||[]).filter(x=>x[1]>0).map(([m,v])=>`<div class="mr"><span class="mk">${linkModel(m)}</span><span class="mv">${acDur(v)}</span></div>`).join('')||emptyState('nothing generated')}</div>`+
     `<div><div class="ctitle">waited (queue s) · by model</div>${(qb.waited||[]).filter(x=>x[1]>0).map(([m,v])=>`<div class="mr"><span class="mk">${linkModel(m)}</span><span class="mv">${acDur(v)}</span></div>`).join('')||emptyState('no request waited')}</div>`+
     `<div><div class="ctitle">waited · by stage</div>${(qb.stages||[]).filter(x=>x[1]>0).map(([m,v])=>`<div class="mr"><span class="mk">${esc(m)}</span><span class="mv">${acDur(v)}</span></div>`).join('')||emptyState('no agent-ci stage waited')}</div>`+
     `<div><div class="ctitle">waited · by source</div>${(qb.sources||[]).filter(x=>x[1]>0).map(([m,v])=>`<div class="mr"><span class="mk">${esc(m)}</span><span class="mv">${acDur(v)}</span></div>`).join('')||emptyState('no source waited')}</div></div>`:emptyState('loading…');
   if(!_atSig)atFetch(); else atRender();
 }},
gpus:{title:'GPUs',
 skel:()=>`<div class="tiles" id="gtiles"></div>
   <div class="sec"><h3>Orchestrator <span class="cnt">who holds the cards · the switch</span></h3><div id="orchpanel"><div class="idle">loading…</div></div>
     <div class="note">Named workloads over the lease arbiter. <b>AUTO</b> lets the arbiter mediate — it unloads idle Ollama models to seat a lease and asks a lease to yield for an Ollama load that does not fit. <b>MANUAL</b> is a one-click switch: <b>Voice mode</b> pauses the pipeline's auto loop and seats VoiceStudio (retrying until its lease lands); <b>Image mode</b> pauses the loop, releases voice and starts ComfyUI on both cards (a session lease per card); <b>Pipeline mode</b> releases voice and resumes the loop. Running / waiting / ending and the recent arbiter events are shown live.</div></div>
   <div id="ginsights"></div>
   <div class="sec"><h3>Host GPU link (GPU-PV) <span class="cnt" id="gpvrng"></span></h3><div id="gpv"></div>
     <div class="note">Under WSL2 every CUDA call and every nvidia-smi query crosses the GPU paravirtualization bridge to the Windows driver. The kernel logs each failed crossing as a <span class="mono">misc dxg</span> line; the gateway counts them from the kernel journal and measures how late its streamed nvidia-smi samples arrive. Both rise for hours before the host driver stops answering (the 2026-10-05 freeze). The state lives in the host driver and survives <span class="mono">wsl --shutdown</span>; a GPU device restart or a reboot clears it (microsoft/WSL#41701).</div></div>
   <div class="sec"><h3>GPU leases <span class="cnt" id="glcnt"></span></h3><div id="gleases"></div>
     <div class="ctitle" style="margin-top:10px">last 24 h</div><div id="glhist"><div class="idle">loading…</div></div>
     <div class="note">The gateway is the single arbiter of the cards. A program that is not Ollama (the voice lab first) leases VRAM here before it loads and renews the lease while resident; an unrenewed lease expires. Loads never overlap: one load at a time across both cards (the load gate). Plannable = the cap (90% of the card, <span class="mono">GPU_LEASE_CAP_FRAC</span>) − VRAM in use − what leases reserved and have not allocated yet. To make room the gateway unloads idle Ollama models (never one that is generating), and while leases exist an Ollama load that does not fit is held, the lease asked to yield when idle, and refused with 503 <span class="mono">gpu_leased</span> after its wait. API: <span class="mono">/api/gpu/status</span>, <span class="mono">/api/gpu/lease</span>.</div></div>
   <div class="sec"><h3>Model swaps <span class="cnt">last 14 days · per day</span></h3><div id="gswap"><div class="idle">loading…</div></div>
     <div class="note">A load is one <span class="mono">using llama-server</span> line in the Ollama journal; its time is what Ollama itself logs when the runner answers (<span class="mono">llama-server started in N s</span>), so minutes loading are measured, not estimated. Every load is time no request is served. The dxg chart counts the GPU-PV kernel lines per day (kept 8 days), the evidence for the wslquiet Ollama patch.</div></div>
   <div id="gcards"></div>
   <div class="sec"><h3>Efficiency <span class="cnt" id="grng"></span></h3><div id="geff"></div>
     <div class="note">Active-time ratio = samples with compute ≥ 5% over all samples in the range. Idle-allocated = samples with compute &lt; 5% while more than 30% of VRAM was held. VRAM-hours = average VRAM held × hours. GPU-seconds per request = generation seconds attributed to this card ÷ completed requests of the models placed on it (a split model charges both cards). Energy = average draw × hours.</div></div>
   <div class="unav" id="gunav"></div>`,
 update(d){
   const gpus=d.gpu||[];
   opsTick('swaps',withTok('/_dash/swaps?days=14'),120,'gswap',opsSwaps);
   orchRender(d.orchestrator);
   leasesRender(d.gpu_leases);
   opsTick('leases',withTok('/_dash/leases?range=24h&limit=30'),20,'glhist',leasesHist);
   if(!gpus.length){$('gtiles').innerHTML='';$('gcards').innerHTML=emptyState('no nvidia-smi on this host');return;}
   $('grng').textContent=rangeLabel();
   const byState=gpus.reduce((a,x)=>{a[x.state]=(a[x.state]||0)+1;return a;},{});
   const vramUsed=gpus.reduce((a,x)=>a+(x.used||0),0),vramTot=gpus.reduce((a,x)=>a+(x.total||0),0);
   $('gtiles').innerHTML=
     kpi({label:'GPUs',value:nf(gpus.length),sub:Object.entries(byState).map(([k,v])=>`${v} ${badge(k)}`).join(' ')})+
     kpi({label:'VRAM',value:`${gib(vramUsed)}<span class="u">/ ${gib(vramTot)} GiB</span>`,sub:`${pctf(vramUsed,vramTot)} allocated`})+
     kpi({label:'Compute',value:Math.round(gpus.reduce((a,x)=>a+(x.util||0),0)/gpus.length),unit:'% avg',sub:gpus.map(x=>`${x.index}: ${x.util==null?'—':x.util+'%'}`).join(' · ')})+
     kpi({label:'Power',value:Math.round(gpus.reduce((a,x)=>a+(x.power||0),0)),unit:'W',sub:`limit ${Math.round(gpus.reduce((a,x)=>a+(x.plimit||0),0))} W`})+
     kpi({label:'Hottest',value:Math.max(...gpus.map(x=>x.temp||0)),unit:'°C',state:Math.max(...gpus.map(x=>x.temp||0))>=88?'critical':Math.max(...gpus.map(x=>x.temp||0))>=80?'degraded':'',sub:`warn ${80}° · critical ${88}°`})+
     pvTile(d.gpu_pv);
   if(!_gpuSig||_gpuSig!==rangeName()+'|'+Math.floor(Date.now()/10000)){_gpuSig=rangeName()+'|'+Math.floor(Date.now()/10000);gpuFetch();}
   else gpuRender();
 }},
models:{title:'Models',
 skel:()=>`<div class="sec"><h3>Serving Cline</h3><div id="mctl"></div></div>
   <div class="sec"><h3>Models <span class="cnt" id="mcnt"></span><span class="cnt" id="mrng"></span></h3>
     <div class="row" style="margin-bottom:8px">
       <input class="inp" id="mfilter" placeholder="filter by name, family, capability…" oninput="modelsRender()" style="max-width:300px" value="${esc(PQ.q||'')}">
       <label class="dim" style="font-size:12px;display:flex;gap:6px;align-items:center"><input type="checkbox" id="mloadedonly" onchange="modelsRender()"> loaded only</label></div>
     <div id="minsights"></div>
     <div id="mtable"></div>
     <div class="row" style="margin-top:10px"><label class="dim" style="font-size:12px;display:flex;gap:6px;align-items:center"><input type="checkbox" id="mcompare" onchange="modelsRender()"> comparison view (raw efficiency and workload distribution, no score)</label></div>
     <div class="note">State is read from Ollama (loaded / loading / unloaded) and the switch routine (error). GPU placement comes from the Ollama journal at load; capabilities, context and quantization from <span class="mono">/api/show</span> — nothing is inferred. Workload, performance and usage columns follow the global range; click a model for its detail.</div></div>
   <div class="sec"><h3>Install model</h3>
     <div class="row" style="margin-bottom:8px">
       <input class="inp" id="libsearch" placeholder="🔎 filter catalog by name…" oninput="filterLib()" style="flex:1;max-width:340px" autocomplete="off"></div>
     <div class="row">
       <button class="btn" onclick="refreshLib(1)" id="libbtn">↻ Refresh catalog</button>
       <select id="libmodel" class="inp" style="flex:1;min-width:210px;max-width:340px" onchange="onLibModel()">
         <option value="">— catalog not loaded —</option></select>
       <select id="libtag" class="inp" style="min-width:170px;max-width:280px"><option value="">tag…</option></select>
       <button class="btn pri" onclick="pullSelected()">Pull</button></div>
     <div id="libinfo" class="note" style="margin-top:8px"></div>
     <div class="row" style="margin-top:12px">
       <input class="inp" id="pullname" placeholder="or type any model:tag manually" style="flex:1;max-width:340px">
       <button class="btn" onclick="pullModel()">Pull tag</button></div>
     <div id="mpull" style="margin-top:10px"></div>
     <div class="note">Catalog comes from ollama.com/library (cached 1 h — Refresh forces a re-fetch).
     Pulls stream through the local Ollama server; progress shows here and you can leave the page.</div></div>`,
 update(d){
   const ct=d.control||{}, sw=ct.switch||{}, c=d.gateway.config;
   const defT=[...new Set(Object.values(c.aliases||{}))].join(', ');
   const loaded=(d.loaded||[]).map(m=>m.name);
   const sig=JSON.stringify([(d.installed||[]).map(m=>m.name),ct.override,sw.state,sw.model,loaded]);
   if(sig!==_mctlSig){
     _mctlSig=sig;
     let st='';
     if(sw.state==='waiting')st=`<span class="chip">waiting for current generation…</span>`;
     else if(sw.state==='unloading')st=`<span class="chip warn">unloading other models…</span>`;
     else if(sw.state==='loading')st=`<span class="chip warn">loading ${esc(sw.model)} into VRAM…</span>`;
     else if(sw.state==='ready')st=`<span class="chip ok">${esc(sw.model)} loaded &amp; ready</span>`;
     else if((sw.state||'').startsWith('error'))st=`<span class="chip bad">${esc(sw.state)}</span>`;
     const opts=(d.installed||[]).filter(m=>!/embedding/.test(m.name||''))
       .map(m=>`<option value="${esc(m.name)}"${m.name===(ct.override||'')?' selected':''}>${esc(m.name)} — ${gb(m.size)}${loaded.includes(m.name)?' · loaded':''}</option>`).join('');
     $('mctl').innerHTML=`
       <div class="row" style="margin-bottom:12px">
         <span class="chip acc mono">${esc(ct.override||defT)}</span>
         ${ct.override?'<span class="chip acc">override</span>':'<span class="chip ok">default</span>'}${st}
       </div>
       <div class="row">
         <select id="mselect" class="inp" style="flex:1;max-width:420px">${opts}</select>
         <button class="btn pri" onclick="switchModel()">Switch</button>
         ${ct.override?'<button class="btn" onclick="useDefault()">Back to default</button>':''}
       </div>
       <div class="note">Transparent to Cline — it keeps its configured tag (${esc(Object.keys(c.aliases||{}).join(', '))});
       the gateway serves those requests with the model selected here. Switching unloads the other models, then pre-loads the new one.</div>
       <div style="margin-top:10px" id="mroute"></div>`;
   }
   if($('mroute'))$('mroute').innerHTML=routeStrip(d.routing);
   $('mrng').textContent=rangeLabel();
   if(!_mdSig||_mdSig!==rangeName()+'|'+Math.floor(Date.now()/10000)||_mdInvalid){_mdSig=rangeName()+'|'+Math.floor(Date.now()/10000);_mdInvalid=false;modelsFetch();}
   else modelsRender();
   if(D&&D.pull)renderPull(D.pull);
 }},
logs:{title:'Logs',
 skel:()=>`<div class="sec"><h3>Events <span class="cnt" id="evn"></span></h3>
     <div class="row" style="margin-bottom:10px">
       <select class="inp" id="evsev" onchange="fetchEvents()"><option value="">any severity</option><option value="critical">critical</option><option value="error">error</option><option value="warning">warning</option><option value="info">info</option></select>
       <select class="inp" id="evsrc" onchange="fetchEvents()"><option value="">any source</option><option>gateway</option><option>ollama</option><option>nvidia-smi</option><option>agent-ci</option><option>policy</option></select>
       <input class="inp" id="evtype" placeholder="type prefix… model. route. request. gpu. agentci." oninput="fetchEvents()" style="max-width:280px" value="${esc(PQ.type||'')}">
       <input class="inp" id="event" placeholder="entity (model, GPU, task)" oninput="fetchEvents()" style="max-width:200px" value="${esc(PQ.entity||'')}">
       <input class="inp" id="evcorr" placeholder="correlation (request / run id)" oninput="fetchEvents()" style="max-width:220px" value="${esc(PQ.correlation||'')}">
       <span class="dim" style="font-size:11.5px">${rangeLabel()}</span></div>
     <div id="evlist"></div></div>
   <div class="sec"><h3>Anomaly history <span class="cnt" title="Episodes paired from onset and clearing events: GPU thermal and throttle, GPU and backend availability, and the gateway's own health state. Duration is measured; open episodes are still running.">?</span></h3><div id="lanom"></div></div>
   <div class="sec"><h3>Gateway log <span class="cnt" id="lcount"></span></h3>
     <div class="row" style="margin-bottom:10px">
       <input class="inp" id="lfilter" placeholder="filter… text, #request id, model=name, task=id, [component]" style="flex:1;max-width:340px" oninput="renderLogs()" value="${esc(PQ.q||'')}">
       <select class="inp" id="lsev" onchange="renderLogs()"><option value="">any severity</option><option value="error">errors</option><option value="warn">warnings</option><option value="action">actions</option></select>
       <select class="inp" id="lcomp" onchange="renderLogs()"><option value="">any component</option></select>
       <label class="dim" style="font-size:12px;display:flex;gap:6px;align-items:center"><input type="checkbox" id="lraw" onchange="renderLogs()"> raw</label>
       <label class="dim" style="font-size:12px;display:flex;gap:6px;align-items:center"><input type="checkbox" id="lfollow" ${PQ.q?'':'checked'}> follow</label>
       <button class="btn sm" id="lpause" onclick="logsPause()">pause</button></div>
     <div id="logbox" class="logtbl"></div>
     <div class="note">The gateway's own log, newest at the bottom. Every request line carries its <span class="mono">#id</span>, so a request opened on Activity links straight to its lines; events link the same way. Components are the bracketed tags ([switch], [caps], [watchdog], [journal], [policy], [dash], [usage]). Formatted view splits time, component and message; raw shows the line as written.</div></div>`,
 update(){ if(!_logPaused)fetchLogs(); fetchEvents(); renderAnomalies(); }},
settings:{title:'Settings',
 skel:()=>`<div class="sec"><h3>Gateway configuration</h3><div class="cfglist" id="cfg"></div>
     <div class="note">Config is defined at the top of <span class="mono">gateway.py</span> — editing from the UI is a planned addition.</div></div>
   <div class="sec"><h3>Backend processes</h3><table id="sprocs"></table></div>
   <div class="sec"><h3>Savings meter</h3><div id="susage"></div></div>`,
 update(d){
   const c=d.gateway.config, u=d.usage||{}, pr=u.pricing||{};
   const pg=[];
   (d.procs||[]).forEach(p=>{let g=pg.find(x=>x.role===p.group);
     if(!g){g={role:p.group,ps:[]};pg.push(g);} g.ps.push(p);});
   $('sprocs').innerHTML=`<tr><th>Role</th><th>Processes</th><th class="num">CPU s</th><th class="num">Mem</th></tr>`+
     (pg.map(g=>{
       const names=[...new Set(g.ps.map(p=>String(p.name||'').replace(/\.exe$/i,'')))].join(', ');
       const pids=g.ps.map(p=>p.pid+(p.self?' ★':'')).join(' · ');
       const cpu=g.ps.reduce((a,p)=>a+(+p.cpu||0),0), mem=g.ps.reduce((a,p)=>a+(+p.mem||0),0);
       return `<tr><td>${esc(g.role)}${g.ps.length>1?` <span class="faint">×${g.ps.length}</span>`:''}</td>
         <td class="wrap">${esc(names)}<div class="sub mono" title="★ = this gateway">pid ${pids}</div></td>
         <td class="num">${cpu.toFixed(1)}</td><td class="num">${fmt(Math.round(mem))} MB</td></tr>`;
     }).join('')||`<tr><td colspan="4" class="idle">none</td></tr>`);
   $('cfg').innerHTML=`
     <div><b>listen → upstream</b><span class="mono">:${d.gateway.port} → ${esc(d.gateway.upstream)}</span></div>
     <div><b>ctx buckets</b><span class="mono">${c.buckets.map(ktok).join(' · ')} <span class="dim">· cap ${ktok(c.cap)}</span></span></div>
     <div><b>agentic ctx</b><span class="mono">${c.agentic_ctx?ktok(c.agentic_ctx)+' <span class="dim">· pinned (Cline) — no mid-task reloads</span>':'dynamic'}</span></div>
     <div><b>output cap</b><span class="mono">${c.num_predict_cap?`num_predict ≤ ${fmt(c.num_predict_cap)} <span class="dim">· agentic requests only</span>`:'off'}</span></div>
     <div><b>fallback chain</b><span class="mono">${c.fallback.map(esc).join(' → ')}</span></div>
     <div><b>aliases</b><span class="mono">${Object.entries(c.aliases).map(([k,v])=>`${esc(k)} <span class="faint">→</span> ${esc(v)}`).join('<br>')}</span></div>
     <div><b>oversized prompts</b><span>${c.refuse_oversized?'refused with HTTP 400 <span class="mono">context_length_exceeded</span> <span class="dim">· never cut: the client is told to compact</span>':'left to Ollama <span class="s-warn">(cut silently)</span>'}</span></div>
     <div><b>agentic keep-alive</b><span class="mono">${c.agentic_keep_alive?esc(c.agentic_keep_alive)+' <span class="dim">· an agentic task keeps its model and the prompt it has read loaded this long</span>':'left to Ollama'}</span></div>
     <div><b>early headers</b><span class="mono">${c.timeouts.early_headers?`after ${c.timeouts.early_headers.hold_s}s of silence · keep-alive every ${c.timeouts.early_headers.heartbeat_s}s <span class="dim">· streaming only · ${c.timeouts.early_headers.hold_oversize_s}s when the prompt may not fit</span>`:'off'}</span></div>
     <div><b>complexity routing</b><span>${c.complexity_routing?'on':'off'}</span></div>
     <div><b>timeouts</b><span class="mono">stream ${c.timeouts.stream}s · non-stream ${c.timeouts.nonstream}s</span></div>
     <div><b>watchdog</b><span class="mono">${c.timeouts.watchdog?`abort on stall ${c.timeouts.watchdog.stall}s · max ${c.timeouts.watchdog.max}s of output <span class="dim">· prevents stuck clients</span>`:'off'}</span></div>
     <div><b>first-token allowance</b><span class="mono">${(c.timeouts.prefill)?`max(${c.timeouts.stream}s, ${c.timeouts.prefill.load_s}s load + prompt tokens ÷ ${c.timeouts.prefill.floor_tok_s} tok/s) <span class="dim">· prompt tokens = estimate × learned ratio (${Object.entries(c.timeouts.prefill.ratios||{}).map(([k,v])=>esc(k)+' '+v).join(', ')||'default '+c.timeouts.prefill.ratio_default}) · no fallback above ${ktok(c.timeouts.prefill.no_fallback_above)} tokens · client-gone check ${c.timeouts.prefill.client_gone?'on':'off'}</span>`:'fixed'}</span></div>
     <div><b>autostart task</b><span>${esc(d.task.name)} — <span class="${d.task.status==='Running'?'s-ok':'s-warn'}">${esc(d.task.status)}</span></span></div>`;
   const gp=u.gpu_pricing||{}, gc=u.gpu_by_client||[], hasGpu=(u.gpu_saved_usd!=null);
   const avoided=hasGpu?u.total_avoided_usd:u.saved_usd;
   $('susage').innerHTML=`<div class="row" style="gap:20px;margin-bottom:10px">
       <span>cost avoided <b class="s-ok">${usd(avoided)}</b> since ${esc(u.since||'')}</span>
       ${hasGpu?`<span class="dim">= LLM ${usd(u.saved_usd)} + GPU leases ${usd(u.gpu_saved_usd)}</span>`:''}</div>
     <div class="row" style="gap:20px;margin-bottom:10px">
       <span class="dim mono">tokens: $${pr.input_per_mtok} in · $${pr.output_per_mtok} out /1M (${esc(pr.label||'')})</span>
       ${hasGpu?`<span class="dim mono">GPU: $${gp.per_gpu_hr}/hr (${esc(gp.label||'')})</span>`:''}</div>
     ${hasGpu&&gc.length?`<table style="margin-bottom:10px"><tr><th>lease client</th><th class="num">GPU-hours</th><th class="num">avoided</th></tr>${gc.map(x=>`<tr><td class="mono">${esc(x.client)}</td><td class="num">${(+x.gpu_hours||0).toFixed(2)}</td><td class="num s-ok">${usd(x.saved)}</td></tr>`).join('')}</table>`:''}
     ${saveMonthsTable(u)}
     <button class="btn danger" onclick="resetUsage()">Reset counters</button>`;
 }},
};

/* ---------- actions ---------- */
function switchModel(){
  const m=($('mselect')||{}).value; if(!m)return;
  if(!confirm('Switch the serving model to '+m+'?\n\nOther loaded models will be unloaded and '+m+' pre-loaded. Cline needs no config change.'))return;
  post('switch',{model:m}).then(()=>{_mctlSig='';tick();});
}
function serveModel(m){
  if(!confirm('Serve Cline with '+m+'?\n\nOther loaded models will be unloaded and '+m+' pre-loaded.'))return;
  post('switch',{model:m}).then(()=>{_mctlSig='';tick();});
}
function useDefault(){
  if(!confirm('Back to the default alias targets?'))return;
  post('use_default').then(()=>{_mctlSig='';tick();});
}
function unload(m){
  if(!confirm('Unload '+m+' from VRAM?'))return;
  post('unload',{model:m}).then(async r=>{ if(!r.ok){const e=await r.json().catch(()=>({}));alert('Unload failed: '+(e.error||r.status));} tick(); });
}
function delModel(m){
  const t=prompt('DELETE '+m+' from disk permanently.\n\nType the model name to confirm:');
  if(t!==m){ if(t!=null)alert('Name did not match — not deleted.'); return; }
  post('delete',{model:m}).then(async r=>{ if(!r.ok){const e=await r.json().catch(()=>({}));alert('Delete failed: '+(e.error||r.status));} _mctlSig=''; tick(); });
}
function pullModel(){
  const m=($('pullname')||{}).value.trim(); if(!m)return;
  post('pull',{model:m}).then(async r=>{ if(!r.ok){const e=await r.json().catch(()=>({}));alert(e.error||'pull failed');} tick(); });
}
function msort(k){ _msort=(_msort.k===k)?{k,d:-_msort.d}:{k,d:1}; modelsRender(); }
let _mdSig='',_mdData=null,_mdInvalid=false;
async function modelsFetch(){
  try{_mdData=await(await fetch(withTok('/_dash/models?range='+rangeName()),{cache:'no-store'})).json();}catch(e){return;}
  modelsRender();
}
function capChips(caps){
  if(!caps)return '<span class="faint">unknown</span>';
  const show=caps.filter(c=>c!=='completion');
  return show.length?show.map(c=>`<span class="chip" style="padding:0 6px;font-size:10px">${esc(c)}</span>`).join(' '):'<span class="faint">text only</span>';}
function modelsRender(){
  const el=$('mtable');if(!el||!_mdData)return;
  const q=(($('mfilter')||{}).value||'').trim().toLowerCase();const lo=($('mloadedonly')||{}).checked;
  let rows=(_mdData.models||[]).filter(m=>!lo||m.state==='loaded');
  if(q)rows=rows.filter(m=>(m.name+' '+((m.meta||{}).family||'')+' '+(((m.meta||{}).caps)||[]).join(' ')).toLowerCase().includes(q));
  const k=_msort.k,dir=_msort.d;
  rows.sort((a,b)=>{let va,vb;
    if(k==='req'){va=(a.range||{}).req||0;vb=(b.range||{}).req||0}else if(k==='size'){va=a.size||0;vb=b.size||0}
    else if(k==='state'){va=a.state;vb=b.state}else if(k==='tok_s'){va=(a.range||{}).tok_s||0;vb=(b.range||{}).tok_s||0}
    else{va=a.name||'';vb=b.name||''}
    return (va<vb?-1:va>vb?1:0)*dir;});
  $('mcnt').textContent=rows.length+' models · ';
  const ins=(_mdData.insights||[]);const mi=$('minsights');
  if(mi)mi.innerHTML=ins.length?`<div class="attn st-warn" style="margin-bottom:10px"><div class="attn-h">${badge('degraded')} <b>${ins.length} over-provisioned model${ins.length>1?'s':''}</b> <span class="faint">resident ≥ 1 h, ≤ 3 requests in ${esc(rangeLabel())}</span></div>`+ins.map(i=>`<div class="attn-r"><span>${sevBadge(i.severity)}</span><span class="attn-m">${esc(i.message)}</span><span class="mono faint">${esc(Object.entries(i.numbers||{}).map(([k,v])=>k+'='+v).join(' '))}</span><span class="faint">→ ${esc(i.recommendation||'')}</span></div>`).join('')+`</div>`:'';
  const sth=(key,l,num)=>({h:`<span style="cursor:pointer" onclick="msort('${key}')">${l}${_msort.k===key?(_msort.d>0?' ▲':' ▼'):''}</span>`,num});
  if(($('mcompare')||{}).checked){
    const used=rows.filter(m=>(m.range||{}).req);
    el.innerHTML=table([
      Object.assign(sth('name','Model'),{f:m=>`<span class="mono">${esc(m.name)}</span>`}),{h:'State',f:m=>badge(m.state)},
      Object.assign(sth('req','Req'),{num:1,f:m=>nf((m.range||{}).req||0)}),{h:'ok',num:1,f:m=>{const r=m.range||{};return r.req?pctf(r.ok||0,r.req):'—';}},
      Object.assign(sth('tok_s','tok/s'),{num:1,f:m=>(m.range||{}).tok_s!=null?m.range.tok_s:'—'}),{h:'TTFT p50',num:1,dim:1,f:m=>msf((m.range||{}).ttft_p50_ms)},{h:'p50',num:1,dim:1,f:m=>msf((m.range||{}).p50_ms)},{h:'p95',num:1,dim:1,f:m=>msf((m.range||{}).p95_ms)},
      {h:'GPU-s/req',num:1,f:m=>(m.range||{}).gen_s_per_req!=null?m.range.gen_s_per_req+' s':'—'},{h:'tok/GPU-s',num:1,dim:1,f:m=>{const r=m.range||{};return r.gen_s&&r.out?(r.out/r.gen_s).toFixed(1):'—';}},
      {h:'Queue Σ',num:1,dim:1,f:m=>(m.range||{}).queue_s!=null?m.range.queue_s+' s':'—',title:'seconds this model\'s requests waited for the slot'},{h:'Gen Σ',num:1,dim:1,f:m=>(m.range||{}).gen_s!=null?acDur(m.range.gen_s):'—',title:'seconds this model held the slot'},
      {h:'Traffic %',num:1,f:m=>(m.distribution||{}).traffic!=null?m.distribution.traffic+'%':'—'},{h:'Compute %',num:1,f:m=>(m.distribution||{}).compute!=null?m.distribution.compute+'%':'—'},{h:'Tokens %',num:1,f:m=>(m.distribution||{}).tokens!=null?m.distribution.tokens+'%':'—'},{h:'VRAM %',num:1,f:m=>(m.distribution||{}).vram!=null?m.distribution.vram+'%':'—',title:'weights + KV of this model over all VRAM on the box'},
      {h:'Resident',num:1,dim:1,f:m=>m.residency_s!=null?acDur(m.residency_s):'—'}],
      used.map(m=>Object.assign({},m,{_onclick:`openModel('${esc(m.name)}')`})),{empty:'no model served a request in this range'});
    return;}
  el.innerHTML=table([
    Object.assign(sth('name','Model'),{f:m=>`<span class="mono">${esc(m.name)}</span>${m.override?' <span class="chip acc" style="padding:0 6px;font-size:10px">serving</span>':m.alias_default?' <span class="chip" style="padding:0 6px;font-size:10px">default</span>':''}`}),
    Object.assign(sth('state','State'),{f:m=>badge(m.state)}),
    {h:'GPU',f:m=>`<span style="white-space:nowrap">${m.gpus?Object.entries(m.gpus).map(([g,v])=>linkGpu(g,g+': '+gib(v.model_mib))).join(' · ')+' <span class="faint">GiB</span>':'<span class="faint">—</span>'}</span>`,title:'weights per GPU (GiB) from the journal at load'},
    {h:'Capabilities',f:m=>`<span class="dim" style="white-space:nowrap">${(m.meta||{}).caps?esc(((m.meta.caps).filter(c=>c!=='completion').join(', '))||'text only'):'unknown'}</span>`},
    {h:'ctx',num:1,dim:1,f:m=>(m.meta||{}).ctx?ktok(m.meta.ctx):'—',title:'context length the model file declares; the gateway pins its own window per request'},
    Object.assign(sth('size','Size'),{num:1,dim:1,f:m=>`<span title="${esc((m.meta||{}).quant||'')}">${gb(m.size)}</span>`}),
    {h:'Live',num:1,f:m=>m.live.active?`<span class="s-info">${m.live.active}</span>${m.live.queued?' +'+m.live.queued+' q':''}`:(m.live.queued?`<span class="s-warn">${m.live.queued} queued</span>`:'0')},
    {h:'Share',num:1,dim:1,f:m=>(m.range||{}).share!=null?m.range.share+'%':'—'},
    Object.assign(sth('req','Req'),{num:1,f:m=>nf((m.range||{}).req||0)}),
    Object.assign(sth('tok_s','tok/s'),{num:1,f:m=>(m.range||{}).tok_s!=null?m.range.tok_s:'—'}),
    {h:'p50 / p95',num:1,dim:1,f:m=>`<span style="white-space:nowrap">${msf((m.range||{}).p50_ms)} / ${msf((m.range||{}).p95_ms)}</span>`,title:'total latency percentiles over the range; TTFT and GPU-seconds per request are in the detail'},
    {h:'',f:m=>m.state==='unavailable'?'':`<span style="white-space:nowrap"><button class="btn sm" onclick="event.stopPropagation();serveModel('${esc(m.name)}')">Serve</button> ${m.state==='loaded'?`<button class="btn sm" onclick="event.stopPropagation();unload('${esc(m.name)}')">Unload</button> `:''}<button class="btn sm" onclick="event.stopPropagation();editNote('${esc(m.name)}')" title="${esc(((D&&D.notes)||{})[m.name]||'add a note')}">Note</button> <button class="btn sm danger" onclick="event.stopPropagation();delModel('${esc(m.name)}')" title="delete from disk">✕</button></span>`}],
    rows.map(m=>Object.assign({},m,{_onclick:`openModel('${esc(m.name)}')`,_cls:PQ.m===m.name?'hilite':''})),{empty:'no installed model matches'});
}
async function openModel(name){
  const m=((_mdData&&_mdData.models)||[]).find(x=>x.name===name);if(!m)return;
  const box=$('_drawer')||(()=>{const b=document.createElement('div');b.id='_drawer';b.className='drawer';document.body.appendChild(b);return b;})();
  const meta=m.meta||{},r=m.range||{},a=m.all_time||{};
  let ev=[];try{ev=(await(await fetch(withTok(`/_dash/events?range=7d&entity_type=model&entity_id=${encodeURIComponent(name)}&limit=12`),{cache:'no-store'})).json()).rows||[];}catch(e){}
  const rel=a.rel_req?`${((a.rel_req-(a.empty||0)-(a.bad_json||0))/a.rel_req*100).toFixed(1)}% usable of ${nf(a.rel_req)} · ${nf(a.empty||0)} empty · ${nf(a.capped||0)} capped · ${nf(a.bad_json||0)} bad JSON`:'<span class="dim">no reliability counts yet</span>';
  const rows=[['state',badge(m.state)+(m.loaded?` <span class="dim">${gb(m.loaded.vram)} VRAM · ctx ${ktok(m.loaded.ctx)} · expires in ${esc(m.loaded.until)}</span>`:'')],
    ['GPU placement',m.gpus?Object.entries(m.gpus).map(([g,v])=>`${linkGpu(g)} weights ${gib(v.model_mib)} GiB${v.kv_mib?' · KV ${gib(v.kv_mib)} GiB':''}`).join('<br>')+(m.placed_at?` <span class="faint">(loaded ${new Date(m.placed_at*1000).toLocaleString()})</span>`:''):'<span class="dim">unknown — loaded before the journal follower, or never loaded</span>'],
    ['capabilities',capChips(meta.caps)],['context length',meta.ctx?nf(meta.ctx)+' tokens':'<span class="dim">unknown</span>'],
    ['file',`${gb(m.size)} · ${esc(meta.family||'?')} · ${esc(meta.params||'?')} · ${esc(meta.quant||'?')} · ${esc(meta.format||'')}`],
    ['routing',(m.override?'serving the alias tags (override)':m.alias_default?'alias default target':'served only when requested explicitly')],
    ['live workload',`${m.live.active} active · ${m.live.queued} queued`],
    ['workload · '+rangeLabel(),`${nf(r.req||0)} req (${r.share!=null?r.share+'%':'—'} share) · ${nf(r.ok||0)} ok · <span class="${r.failed?'s-bad':''}">${nf(r.failed||0)} failed</span> · ${nf(r.fallback||0)} as fallback · ${nf(r.capped||0)} capped`],
    ['performance',`TTFT p50 ${msf(r.ttft_p50_ms)} · p50 ${msf(r.p50_ms)} · p95 ${msf(r.p95_ms)} · queue p95 ${msf(r.queue_p95_ms)} · <b>${r.tok_s!=null?r.tok_s:'—'}</b> tok/s`],
    ['efficiency',`${r.gen_s!=null?acDur(r.gen_s):'—'} of generation · ${r.gen_s_per_req!=null?r.gen_s_per_req+' s':'—'} per request · ${r.gen_s&&r.out?(r.out/r.gen_s).toFixed(1):'—'} tokens per GPU-second`],
    ['tokens · range',`${ktok(r.in||0)} in → ${ktok(r.out||0)} out`],
    ['all time',`${nf(a.req||0)} req · ${ktok(a.in||0)} in → ${ktok(a.out||0)} out · saved ${usd(a.saved||0)}`],
    ['reliability · all time',rel]];
  box.innerHTML=`<div class="drawer-h"><b class="mono">${esc(name)}</b>${badge(m.state)}<button class="btn sm" onclick="closeDrawer()">close</button></div>`+
    `<div class="cfglist">`+rows.map(([k,v])=>`<div><b>${esc(k)}</b><span>${v}</span></div>`).join('')+`</div>`+
    `<div class="row" style="margin-top:10px;gap:12px"><a class="obj" href="#/activity?model=${encodeURIComponent(name)}">requests on Activity</a><a class="obj" href="#/logs?q=${encodeURIComponent('model='+name)}">log lines</a><a class="obj" href="#/logs?entity=${encodeURIComponent(name)}">events</a></div>`+
    `<div class="sec" style="margin-top:14px"><h3>Recent events</h3>${ev.length?ev.map(evRow).join(''):emptyState('no events for this model in 7 days')}</div>`;
  box.style.display='block';
}
function renderPull(p){
  const el=$('mpull');if(!el)return;
  if(!p||!p.state){el.innerHTML='';return;}
  const pct=p.total?Math.round(100*p.done/p.total):0;
  el.innerHTML=`<div class="row"><span class="chip ${p.state==='done'?'ok':p.state==='error'?'bad':'warn'}">${esc(p.state)}</span><span class="mono">${esc(p.model||'')}</span><span class="dim">${esc(p.status||'')}${p.total?' · '+pct+'%':''}</span></div>${p.total?`<div class="bar" style="max-width:420px"><span style="width:${pct}%"></span></div>`:''}`;
}
function editNote(m){
  const cur=((D&&D.notes)||{})[m]||'';
  const t=prompt('Note for '+m+' (empty to remove):',cur);
  if(t==null)return;
  post('set_note',{model:m,note:t}).then(tick);
}
async function refreshLib(force){
  if(_libLoading)return; _libLoading=true;
  const b=$('libbtn'); if(b)b.textContent='loading…';
  try{
    const r=await(await fetch(withTok('/_dash/library')+(force?'?refresh=1':''),{cache:'no-store'})).json();
    if(r.error)throw r.error;
    _lib=r.models||[];
    fillLib();
  }catch(e){ const i=$('libinfo'); if(i)i.textContent='catalog fetch failed: '+e; }
  finally{ _libLoading=false; if(b)b.textContent='↻ Refresh catalog'; }
}
function fillLib(){
  const s=$('libmodel'); if(!s||!_lib)return;
  const cur=s.value;
  const q=((($('libsearch')||{}).value)||'').trim().toLowerCase();
  const list=q?_lib.filter(m=>((m.name||'')+' '+(m.desc||'')).toLowerCase().includes(q)):_lib;
  const head=q?`${list.length} of ${_lib.length} match "${esc(q)}"`:`select from catalog (${_lib.length} models)`;
  s.innerHTML=`<option value="">— ${head} —</option>`+
    list.map(m=>`<option value="${esc(m.name)}">${esc(m.name)}${m.pulls?' · '+esc(m.pulls)+' pulls':''}</option>`).join('');
  if(cur&&list.some(m=>m.name===cur))s.value=cur;
  s.dataset.ready='1';
}
function filterLib(){ fillLib(); }
function initLib(){
  const s=$('libmodel'); if(!s)return;
  if(s.dataset.ready==='1')return;
  if(_lib)fillLib(); else refreshLib(0);
}
async function onLibModel(){
  const m=($('libmodel')||{}).value, info=$('libinfo'), t=$('libtag');
  if(!m){ if(t)t.innerHTML='<option value="">tag…</option>'; if(info)info.textContent=''; return; }
  const meta=(_lib||[]).find(x=>x.name===m);
  if(info&&meta)info.innerHTML=`${esc(meta.desc)} <span class="faint">· ${esc((meta.caps||[]).concat(meta.sizes||[]).join(' · '))}</span>`;
  if(t)t.innerHTML='<option value="">loading tags…</option>';
  try{
    const r=await(await fetch('/_dash/library/tags?model='+encodeURIComponent(m),{cache:'no-store'})).json();
    if(r.error)throw r.error;
    t.innerHTML=(r.tags||[]).map(x=>`<option value="${esc(x.tag)}">${esc(x.tag)} — ${esc(x.size)}${x.ctx?' · '+esc(x.ctx)+' ctx':''}</option>`).join('')
      ||'<option value="">no tags found</option>';
  }catch(e){ if(t)t.innerHTML='<option value="">tags fetch failed</option>'; }
}
function pullSelected(){
  const m=($('libmodel')||{}).value, tg=($('libtag')||{}).value;
  if(!m){ alert('Select a model from the catalog first, or use the manual box below.'); return; }
  const full=(tg&&tg!=='latest')?m+':'+tg:m;
  if(!confirm('Pull '+full+' ?'))return;
  post('pull',{model:full}).then(async r=>{ if(!r.ok){const e=await r.json().catch(()=>({}));alert(e.error||'pull failed');} tick(); });
}
function resetUsage(){
  if(!confirm('Reset the savings / token counters to zero?'))return;
  post('reset_usage').then(tick);
}
let _evSig='';
async function fetchEvents(){
  const v=id=>(($(id)||{}).value||'').trim();
  const sev=v('evsev'),ty=v('evtype'),co=v('evcorr'),src=v('evsrc'),ent=v('event');
  const q=`range=${rangeName()}&limit=300`+(sev?'&severity='+encodeURIComponent(sev):'')+(ty?'&type='+encodeURIComponent(ty.endsWith('*')?ty:ty+'*'):'')+(co?'&correlation='+encodeURIComponent(co):'')+(ent?'&entity_id='+encodeURIComponent(ent):'');
  let rows=[];try{rows=(await(await fetch(withTok('/_dash/events?'+q),{cache:'no-store'})).json()).rows||[];}catch(e){}
  if(src)rows=rows.filter(r=>r.source===src);
  const sig=JSON.stringify(rows.map(r=>r.id))+src;if(sig===_evSig)return;_evSig=sig;
  const el=$('evlist');if(!el)return;
  el.innerHTML=rows.length?rows.map(evRow).join(''):emptyState('no events in this range');
  const n=$('evn');if(n)n.textContent=rows.length?rows.length+' in range':'';
}
function renderAnomalies(){
  const el=$('lanom');if(!el)return;const ep=(IN&&IN.range===rangeName()&&IN.episodes)||null;
  if(!ep){el.innerHTML=emptyState('loading…');return;}
  const eps=ep.episodes||[],fr=ep.frequency||[];
  el.innerHTML=(fr.length?`<div class="row" style="gap:14px;margin-bottom:8px;font-size:12px">${fr.map(f=>`<span>${badge(f.open?'degraded':'healthy',f.kind.replace(/^[a-z]+\./,''))} ${f.entity_type==='gpu'?linkGpu(f.entity_id):esc(f.entity_type||'')} <b>×${f.count}</b> <span class="dim">${acDur(f.total_s)} total</span></span>`).join('')}</div>`:'')+
    table([{h:'Started',f:e=>`<span class="mono dim">${esc(new Date(e.start*1000).toLocaleString([],{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'}))}</span>`},{h:'Kind',f:e=>`<span class="mono">${esc(e.kind)}</span>`},{h:'Severity',f:e=>sevBadge(e.severity)},
      {h:'Entity',f:e=>e.entity_type==='gpu'?linkGpu(e.entity_id):esc((e.entity_type||'')+(e.entity_id!=null?' '+e.entity_id:''))},{h:'Duration',num:1,f:e=>acDur(e.duration_s)+(e.open?' <span class="s-warn">open</span>':'')},{h:'What fired',f:e=>`<span class="wrap">${esc(e.message||'')}</span>`}],eps,{empty:'no anomaly episodes in this range'});
}
let _logPaused=false;
function logsPause(){_logPaused=!_logPaused;const b=$('lpause');if(b)b.textContent=_logPaused?'resume':'pause';if(!_logPaused)fetchLogs();}
const LOG_RE=/^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (.*)$/;
function parseLog(l){
  l=String(l).replace(/\s+$/,'');
  const m=LOG_RE.exec(l);const msg=m?m[2]:l;const t=m?m[1].slice(11):'';
  const cm=/^\s*(#\d+)?\s*\[([a-z-]+)(?::[a-z]+)?\]/i.exec(msg);const rid=/#(\d+)/.exec(msg);
  const comp=cm?cm[2].toLowerCase():(/^#\d+ \//.test(msg.trim())||/^\s+#\d+ /.test(msg)?'request':'');
  const sev=/failed|error|traceback|aborted|cancelled/i.test(msg)?'error':/fallback|BIG-CTX|\[caps\]|\[VETO\]|CAPPED|EMPTY|BAD-JSON|WARNING/i.test(msg)?'warn':/\[(dash|switch|pull|usage)\]/.test(msg)?'action':'info';
  return {t,msg,comp,sev,rid:rid?rid[1]:''};}
async function fetchLogs(){
  try{ const r=await(await fetch(withTok('/_dash/logs'),{cache:'no-store'})).json(); _loglines=r.lines||[]; }
  catch(e){ _loglines=['(log fetch failed)']; }
  renderLogs();
}
function renderLogs(){
  const box=$('logbox'); if(!box)return;
  const q=(($('lfilter')||{}).value||'').toLowerCase().trim();const sev=($('lsev')||{}).value||'';const comp=($('lcomp')||{}).value||'';const raw=($('lraw')||{}).checked;
  const parsed=_loglines.map(l=>{l=String(l).replace(/\s+$/,'');return {l,p:parseLog(l)};});
  const comps=[...new Set(parsed.map(x=>x.p.comp).filter(Boolean))].sort();
  const cs=$('lcomp');if(cs&&cs.dataset.n!==String(comps.length)){const cur=cs.value;cs.innerHTML='<option value="">any component</option>'+comps.map(c=>`<option${c===cur?' selected':''}>${esc(c)}</option>`).join('');cs.dataset.n=String(comps.length);}
  const lines=parsed.filter(x=>(!q||x.l.toLowerCase().includes(q))&&(!sev||x.p.sev===sev)&&(!comp||x.p.comp===comp));
  if(raw){
    box.innerHTML=`<pre>${lines.map(x=>{const e=esc(x.l);return x.p.sev==='error'?`<span class="lg-err">${e}</span>`:x.p.sev==='action'?`<span class="lg-act">${e}</span>`:x.p.sev==='warn'?`<span class="lg-fb">${e}</span>`:e;}).join('\n')}</pre>`;
  } else {
    box.innerHTML=`<table class="lgt"><tr><th>time</th><th>component</th><th>req</th><th>message</th></tr>`+lines.map(x=>{const p=x.p;
      return `<tr class="lg-${p.sev}"><td class="mono dim">${esc(p.t)}</td><td class="mono dim">${esc(p.comp)}</td><td class="mono">${p.rid?linkRequestByRid(p.rid):''}</td><td class="mono wrap">${esc(p.msg.replace(/^\s*#\d+\s*/,''))}</td></tr>`;}).join('')+`</table>`;
  }
  const c=$('lcount'); if(c)c.textContent=lines.length+' / '+_loglines.length+' lines';
  if(($('lfollow')||{}).checked)box.scrollTop=box.scrollHeight;
}
function linkRequestByRid(rid){return `<a class="obj" href="#" onclick="openRequestByRid(${Number(rid)});return false" title="the request record">#${esc(rid)}</a>`;}
async function openRequestByRid(rid){
  let d;try{d=await(await fetch(withTok('/_dash/requests?range=7d&q='+rid+'&limit=1'),{cache:'no-store'})).json();}catch(e){return;}
  const r=(d.rows||[]).find(x=>String(x.id)===String(rid));if(r)openRequest(r._id);
}

/* ---------- routing + data loop ---------- */
function setPage(){
  const raw=(location.hash||'').replace(/^#\/?/,'')||'overview';
  const [p,qs]=raw.split('?');PQ={};
  (qs||'').split('&').filter(Boolean).forEach(kv=>{const [k,v]=kv.split('=');PQ[decodeURIComponent(k)]=decodeURIComponent(v||'');});
  page=PAGES[p]?p:'overview';
  document.querySelectorAll('#nav a').forEach(a=>a.classList.toggle('on',a.dataset.page===page));
  $('ptitle').textContent=PAGES[page].title;
  $('trange').innerHTML=rangeSelector();
  $('page').innerHTML=PAGES[page].skel();
  _atSig='';
  closeDrawer();
  if(D)PAGES[page].update(D);
  if(page==='agentci'&&PQ.task)setTimeout(()=>{if(_acTaskOpen!==PQ.task)acOpenTask(PQ.task);},400);
}
function onRangeChange(){_evSig='';_atSig='';_gpuSig='';_mdInvalid=true;fetchStats().then(()=>{if(D)PAGES[page].update(D);});}
let IN=null,_inAt=0;
async function fetchStats(){
  try{ST=await(await fetch(withTok('/_dash/stats?range='+rangeName()),{cache:'no-store'})).json();}catch(e){}
  if(!IN||IN.range!==rangeName()||Date.now()-_inAt>20000){
    try{IN=await(await fetch(withTok('/_dash/intel?range='+rangeName()),{cache:'no-store'})).json();_inAt=Date.now();}catch(e){}
  }
}
// signed change vs the previous equal-length period (GW-INT-008)
function delta(cur,prev,o){
  o=o||{};if(cur==null||prev==null)return '';
  const d=cur-prev;if(!prev&&!cur)return '';
  const pct=prev?Math.round(100*d/prev):null;
  const good=o.lowerBetter?d<=0:d>=0;const cls=d===0?'faint':good?'s-ok':'s-warn';
  const txt=(d>0?'+':'')+(o.fmt?o.fmt(d):nf(d))+(pct!=null?' ('+(pct>0?'+':'')+pct+'%)':'');
  return `<span class="${cls}" title="vs the previous ${escC(rangeLabel().replace('live · ',''))}">${txt} vs prev</span>`;}
function renderHeader(d){
  const h=d.health||{state:'unknown',reasons:[]},st=ST||d.stats15||{},rate=st.rate||{},tok=st.tokens||{};
  const inf=d.inflight||[],queued=inf.filter(r=>r.phase==='queued').length,running=inf.length-queued;
  const gpus=d.gpu||[];
  const reason=h.reasons&&h.reasons.length?h.reasons[0].message:'no rule fired';
  $('ghead').innerHTML=
    `<span class="gh link" onclick="location.hash='#/overview'" title="${escC(reason)}">${badge(h.state)}</span><span class="sep"></span>`+
    `<span class="gh"><b>${running}</b><span class="u">active</span></span>`+
    `<span class="gh"><b class="${queued>=3?'s-warn':''}">${queued}</b><span class="u">queued</span></span>`+
    `<span class="gh"><b>${(d.loaded||[]).length}</b><span class="u">models</span></span>`+
    `<span class="gh" title="compute utilization per GPU">${gpus.map(x=>`<span class="badge st-${STATE_CLASS[x.state]||'dim'}" title="GPU ${x.index}: ${x.state}"><i></i>${x.index}: ${x.util==null?'—':x.util+'%'}</span>`).join(' ')||'<span class="u">no GPU</span>'}</span><span class="sep"></span>`+
    `<span class="gh"><b>${(rate.req_per_min||0).toFixed(1)}</b><span class="u">req/min</span></span>`+
    `<span class="gh"><b>${tok.out_per_s!=null?tok.out_per_s:'—'}</b><span class="u">tok/s</span></span>`+
    `<span class="gh"><b>${nf(d.gateway.stats.total)}</b><span class="u">req since restart</span></span><span class="sep"></span>`+
    `<span class="gh"><b>${new Date().toLocaleTimeString()}</b></span>`;
}
document.querySelectorAll('#nav a').forEach(a=>a.onclick=()=>{location.hash='#/'+a.dataset.page;});
window.addEventListener('hashchange',setPage);

async function tick(){
  let d;
  try{ d=await(await fetch(withTok('/_dash/data'),{cache:'no-store'})).json(); }
  catch(e){ $('sdot').className='dot'; $('sfoot').textContent='gateway unreachable'; return; }
  D=d;
  const g=d.gateway, ct=d.control||{};
  _if=d.inflight||[]; _ifAt=Date.now();
  $('sdot').className='dot up';
  $('sfoot').textContent=`up ${upt(g.uptime_s)} · :${g.port}`;
  if(!ST||RANGE==='live'||Date.now()-_stAt>15000){await fetchStats();_stAt=Date.now();}
  renderHeader(d);
  PAGES[page].update(d);
}
let _stAt=0;
setPage(); tick();
setInterval(tick,3000); setInterval(renderInflight,250);
// a live stage counter has to move: acMxTick rewrites just its text, so the
// table itself is never rebuilt for it
setInterval(()=>{ if(page==='agentci') acMxTick(); }, 1000);

/* chat link: Open WebUI on the same host */
(function(){var a=document.getElementById("chatlink");if(a){a.href=location.protocol+"//"+location.hostname+":8080/";}})();


/* ---------- host GPU link (GPU-PV): tile + section on the GPUs page ---------- */
function pvTile(pv){
  if(!pv)return kpi({label:'Host GPU link',value:null,sub:'no kernel journal'});
  const st=pv.state==='ok'?'healthy':pv.state;
  const r=pv.dxg||{};
  return kpi({label:'Host GPU link',value:(r.per_min_15m==null?'—':r.per_min_15m.toFixed(1)),unit:'dxg err/min',state:pv.state==='ok'?'':st,
    sub:`${badge(st)} ${nf(r.since_boot||0)} since boot · nvidia-smi ${pv.smi_latency_s==null?'—':pv.smi_latency_s.toFixed(1)+' s late'}${pv.smi_age_s!=null&&pv.smi_age_s>=30?` · last sample ${Math.round(pv.smi_age_s)} s ago`:''}`,
    title:'misc dxg kernel lines per minute over 15 min (warn ≥ '+(pv.thresholds?pv.thresholds.warn_per_min:2)+', critical ≥ '+(pv.thresholds?pv.thresholds.crit_per_min:20)+')',onclick:"document.getElementById('gpv').scrollIntoView({behavior:'smooth'})"});}
function pvRender(pv,G){
  const el=$('gpv');if(!el)return;
  $('gpvrng').textContent=rangeLabel();
  if(!pv){el.innerHTML=emptyState('the gateway is not following the kernel journal');return;}
  const ser=(G&&G.pv_series)||[],summ=(G&&G.pv_summary)||{};
  const wide=(G&&G.step||60)>=3600;const ft=t=>wide?dayhh(t):hhmm(t);
  const r=pv.dxg||{},kinds=r.kinds_24h||{};
  const facts=metricRows([
    {k:'state now',v:badge(pv.state==='ok'?'healthy':pv.state)},
    {k:'dxg errors / min',v:r.per_min_15m==null?'—':r.per_min_15m.toFixed(1),u:` over 15 min · ${r.per_min_60m==null?'—':r.per_min_60m.toFixed(1)} over 60 min`,cls:pv.state==='critical'?'bad':pv.state==='degraded'?'warn':''},
    {k:'since boot',v:nf(r.since_boot||0),u:pv.boot_at?` · up ${fmtDurS(Date.now()/1000-pv.boot_at)}`:'',title:'the upstream report measured the degradation growing with HOST uptime; the guest count restarts with the VM'},
    {k:'kernel WARNINGs',v:nf(r.warnings_15m||0),u:' in 15 min',cls:(r.warnings_15m||0)>0?'bad':'',title:'a dxgkrnl WARNING trace is the guest driver hitting a bug path'},
    {k:'nvidia-smi lateness',v:pv.smi_latency_s==null?'—':pv.smi_latency_s.toFixed(1),u:` s median · worst ${pv.smi_worst_latency_s==null?'—':pv.smi_worst_latency_s.toFixed(1)} s`,cls:(pv.smi_latency_s||0)>=5?'warn':''},
    {k:'last sample',v:pv.smi_age_s==null?'none yet':Math.round(pv.smi_age_s),u:pv.smi_age_s==null?'':' s ago',cls:(pv.smi_age_s||0)>=60?'bad':''},
    {k:'sampler restarts',v:nf(pv.smi_restarts||0),title:'the only time the gateway ends an nvidia-smi process: after 5 min of total silence'},
    {k:'kinds (24 h)',v:Object.keys(kinds).length?Object.entries(kinds).sort((a,b)=>b[1]-a[1]).map(([k,v])=>`${k} ${nf(v)}`).join(' · '):'none',title:'timeout = a wait on the host ended by a signal; orphan = the host answered after the waiter was gone; nvml = an aborted nvidia-smi query; alloc = an allocation the host refused'}]);
  const cols=ser.map(b=>({v:b.dxg||0,lab:ft(b.t),title:ft(b.t),rows:[[nf(b.dxg||0),'dxg lines'],[nf(b.warn||0),'kernel WARNINGs'],[b.smi_latency==null?'—':b.smi_latency.toFixed(1)+' s','worst nvidia-smi lateness']]}));
  const chart=cols.length?bars(cols,{id:'pvbars',title:`dxg kernel lines per bucket · ${nf(summ.dxg||0)} in ${escC(rangeLabel())}${(summ.warn||0)?` · ${nf(summ.warn)} WARNING${summ.warn>1?'s':''}`:''}${(summ.critical_min||0)?` · ${nf(summ.critical_min)} min critical`:(summ.degraded_min||0)?` · ${nf(summ.degraded_min)} min degraded`:''}`,height:72,fmt:nf}):emptyState('no link samples in this range yet (one per minute while the gateway runs)');
  const reasons=(pv.reasons||[]).map(x=>`<div class="insight"><span>${sevBadge(x.severity)}</span><span>${esc(x.message)}</span><span class="mono faint">${esc(Object.entries(x.numbers||{}).map(([k,v])=>k+'='+v).join(' '))}</span></div>`).join('');
  el.innerHTML=`<div class="gpugrid"><div>${facts}</div><div>${chart}</div></div>${reasons?`<div class="attn st-${pv.state==='critical'?'bad':'warn'}" style="margin-top:10px">${reasons}</div>`:''}`;}
function fmtDurS(s){s=Math.max(0,Math.round(s));const d=Math.floor(s/86400),h=Math.floor(s%86400/3600),m=Math.floor(s%3600/60);return d?`${d} d ${h} h`:h?`${h} h ${m} min`:`${m} min`;}


/* ---------- operator panels (2026-10-19): backups, model swaps, local builder ----------
   Slow-changing data: fetched at most every `ttl` seconds and re-rendered only when the
   JSON changed or the page skeleton was rebuilt (never a table rebuilt on a timer). */
const OPS={};
function opsTick(key,url,ttl,elId,render){
  const el=$(elId);if(!el)return;
  const o=OPS[key]||(OPS[key]={at:0,sig:'',data:null,busy:false});
  const paint=()=>{const e=$(elId);if(e&&o.data&&e.dataset.sig!==o.sig){e.innerHTML=render(o.data);e.dataset.sig=o.sig;}};
  paint();
  if(o.busy||Date.now()-o.at<ttl*1000)return;
  o.busy=true;
  fetch(url,{cache:'no-store'}).then(r=>r.text()).then(t=>{o.at=Date.now();
    if(t!==o.sig){try{o.data=JSON.parse(t);o.sig=t;}catch(e){return;}}paint();})
    .catch(()=>{}).finally(()=>{o.busy=false;});}
const opsAgo=t=>t?fmtDurS(Date.now()/1000-t)+' ago':'never';
const opsWhen=t=>t?new Date(t*1000).toLocaleString([],{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'}):'—';
const OPS_STATE={ok:['healthy','current'],pending:['queued','pending'],stale:['critical','stale'],unreachable:['critical','unreachable'],
  missing:['unknown','not created'],error:['failed','error'],failed:['failed','failed'],running:['running','running'],unknown:['unknown','unknown']};
const opsBadge=(s,title)=>{const m=OPS_STATE[s]||['unknown',s||'unknown'];return badge(m[0],m[1],title);};
const opsBad=s=>s==='stale'||s==='unreachable'||s==='error'||s==='failed';
// a delta against a named baseline, coloured by whether the move is good
function opsDelta(cur,base,label,o){o=o||{};if(cur==null||base==null)return '';const d=cur-base;if(!d)return `<span class="faint">= ${escC(label)}</span>`;
  const good=o.lowerBetter?d<0:d>0;const pct=base?Math.round(100*d/base):null;
  return `<span class="${good?'s-ok':'s-warn'}">${d>0?'+':'−'}${o.fmt?o.fmt(Math.abs(d)):nf(Math.abs(d))}${pct!=null?' ('+(pct>0?'+':'')+pct+'%)':''}</span> <span class="faint">vs ${escC(label)}</span>`;}

/* Claude plan usage + the guard's limit (agent-ci usage.py; slider = state/usage-limit.json) */
let _ccDrag=false;
function ovClaude(U){
  const el=$('ovclaude');
  if(_ccDrag&&el)return el.innerHTML;                      // never repaint under a moving slider
  const n=$('ovclaudn');
  if(n)n.textContent=U.age_min==null?'no reading yet':`read ${fmtDurS(U.age_min*60)} ago`;
  const lim=U.limit||0,pct=v=>Math.round((v||0)*100);
  const row=(k,name)=>{
    const v=U[k],r=(U.resets||{})[k];
    const cls=v==null?'':lim&&v>=lim?'bad':lim&&v>=lim*0.8?'warn':'ok';
    return `<div style="display:grid;grid-template-columns:70px 1fr 54px;gap:10px;align-items:center;margin:6px 0">
      <span class="dim">${name}</span>
      <div style="position:relative;height:12px;background:var(--panel2);border:1px solid var(--line2);border-radius:6px;overflow:hidden">
        <div style="height:100%;width:${Math.min(100,pct(v))}%;background:var(--${cls||'faint'})"></div>
        ${lim?`<div title="limit ${pct(lim)}%" style="position:absolute;top:0;bottom:0;left:${Math.min(100,pct(lim))}%;width:2px;background:var(--fg)"></div>`:''}
      </div>
      <b class="mono ${cls?'s-'+cls:''}" style="text-align:right">${v==null?'—':pct(v)+'%'}</b>
      <span></span><span class="faint" style="font-size:11px;margin-top:-4px">${r?'resets '+opsWhen(r):''}</span><span></span></div>`;};
  const base=pct(U.base||U.limit||0.5);
  const state=U.paused?`<span class="s-bad">Claude jobs paused</span>`:`<span class="s-ok">Claude jobs allowed</span>`;
  const why=U.raised?` · raised to <b>${pct(lim)}%</b> until the reset (phone answer or temporary override)`:'';
  return row('five_hour','5-hour')+row('seven_day','weekly')+
    `<div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-top:12px">
      <label class="dim" for="ccslider">stop Claude jobs at</label>
      <input id="ccslider" type="range" min="5" max="100" step="5" value="${base}" style="flex:1;min-width:160px;accent-color:var(--blue)"
        onpointerdown="_ccDrag=true" onpointerup="_ccDrag=false" onchange="_ccDrag=false"
        oninput="$('ccval').textContent=this.value+'%';$('ccsave').disabled=(+this.value===${base})">
      <b class="mono" id="ccval" style="min-width:42px">${base}%</b>
      <button class="btn" id="ccsave" disabled onclick="ovClaudeSave()">set</button>
      <button class="btn" onclick="$('ccslider').value=50;$('ccslider').oninput()" title="the agreed default">50%</button>
    </div>
    <div class="faint" style="font-size:12px;margin-top:6px">${state}${why} · limit from ${U.source==='slider'?'this slider':'config.yaml'} <span id="ccmsg"></span></div>`;
}
/* Claude usage history (gateway claude_usage.py, from the Claude Code transcripts): plan weeks and months */
let _chMode='week',_chPg=0;
function chFlip(mode,pg){if(mode)_chMode=mode;_chPg=pg;const d=(OPS.claudeh||{}).data,e=$('ovclaudeh');if(d&&e)e.innerHTML=ovClaudeHist(d);}
function chLabel(p){
  if(_chMode==='month')return `${mon(p.ym)} ${p.ym.slice(0,4)}`;
  return `week of ${mon(p.start.slice(0,7))} ${mday(p.start)}`;}
function ovClaudeHist(H){
  if(H.error)return `<div class="s-bad">history unavailable: ${esc(H.error)}</div>`;
  const ps=_chMode==='month'?(H.months||[]):(H.weeks||[]);
  if(!ps.length)return `<div class="idle">${H.scan&&H.scan.scanning?'first scan of the transcripts running…':'no Claude usage recorded yet'}</div>`;
  _chPg=Math.max(0,Math.min(_chPg,ps.length-1));
  // compare only with the period right before: a gap (transcripts deleted) is not a trend
  const adj=(x,y)=>y&&(_chMode==='month'?dayN(y.end,x.start)===1:dayN(y.start,x.start)===7);
  const p=ps[_chPg],prev=adj(p,ps[_chPg+1])?ps[_chPg+1]:null,perDay=v=>v.cost/Math.max(1,v.days||1);
  const tok=v=>v.in+v.out+v.cr+v.cw;
  const tabs=['week','month'].map(m=>`<a class="${_chMode===m?'s-acc':'dim'}" style="cursor:pointer;margin-right:10px" onclick="chFlip('${m}',0)">${m==='week'?'Weeks':'Months'}</a>`).join('');
  const nav=`<span class="savenav"><a onclick="chFlip(null,${_chPg+1})" title="earlier">&#8249;</a>${_chPg+1}/${ps.length}<a onclick="chFlip(null,${Math.max(0,_chPg-1)})" title="later">&#8250;</a></span>`;
  const tag=p.current?`<span class="chip acc">${_chMode==='week'?'this plan week':'month to date'} · ${Math.round(p.days)} of ${_chMode==='week'?7:p.days_in_month} days</span>`:'';
  let delta='';
  if(prev){const rd=pct(perDay(p),perDay(prev)),td=pct(p.cost,prev.cost);
    delta=`<div class="udelta">vs ${esc(chLabel(prev))}: ${rd!=null?pctTxt(rd)+' per day · ':''}${signed(p.cost-prev.cost,usd0)} (${pctTxt(td)}) total`+
      (_chMode==='week'&&prev.peak_weekly!=null?` · peak ${Math.round(prev.peak_weekly*100)}% then`:'')+`</div>`;}
  // one column per day of the period, stacked: you (blue) under pipeline (purple)
  const byd={};(H.days||[]).forEach(d=>byd[d.d]=d);
  const n=_chMode==='week'?7:p.days_in_month,t0=Date.parse(p.start);
  const cols=[];for(let i=0;i<n;i++){const d=new Date(t0+i*864e5).toISOString().slice(0,10);cols.push({d,v:byd[d]});}
  const mx=Math.max(...cols.map(c=>c.v?c.v.cost:0),1e-9);
  const chart=`<div style="display:flex;align-items:flex-end;gap:2px;height:64px;margin:10px 0 2px">`+cols.map(c=>{
    const v=c.v,h=v?Math.max(2,Math.round(60*v.cost/mx)):0,hy=v?Math.round(h*v.you/Math.max(v.cost,1e-9)):0;
    const t=v?`${c.d}: ${usd(v.cost)} (you ${usd(v.you)} · pipeline ${usd(v.pipeline)}) · ${ktok(v.out)} out · ${fmt(v.req)} msgs`:`${c.d}: nothing`;
    return `<div title="${esc(t)}" style="flex:1;display:flex;flex-direction:column;justify-content:flex-end;height:64px;${c.d===H.today?'outline:1px solid var(--line2)':''}">
      <div style="height:${h-hy}px;background:var(--purple)"></div><div style="height:${hy}px;background:var(--blue)"></div></div>`;}).join('')+`</div>
    <div class="faint" style="display:flex;justify-content:space-between;font-size:10px">${_chMode==='week'?cols.map(c=>`<span>${['Su','Mo','Tu','We','Th','Fr','Sa'][new Date(c.d+'T12:00').getDay()]} ${mday(c.d)}</span>`).join(''):`<span>${mday(cols[0].d)}</span><span>${mday(cols[cols.length-1].d)}</span>`}</div>`;
  const met=[`<span><b>${usd(perDay(p))}</b>/day</span>`,
    `<span title="interactive sessions"><span style="color:var(--blue)">■</span> you <b>${usd0(p.you)}</b></span>`,
    `<span title="headless claude -p jobs: escalations, spec writer, triage"><span style="color:var(--purple)">■</span> pipeline <b>${usd0(p.pipeline)}</b></span>`,
    `<span><b>${ktok(p.out)}</b> out · <b>${ktok(p.in+p.cw)}</b> in · <b>${ktok(p.cr)}</b> cache read</span>`,
    `<span><b>${fmt(p.req)}</b> msgs</span>`,
    p.models&&p.models[0]?`<span title="${esc(p.models.map(m=>m.model+' '+usd(m.cost)).join(' · '))}">top <b>${esc(p.models[0].model.replace('claude-',''))}</b></span>`:''].filter(Boolean).join('');
  const peak=_chMode==='week'?(p.peak_weekly!=null?`<div><div class="v">${Math.round(p.peak_weekly*100)}%</div><div class="s">peak weekly plan usage</div></div>`:`<div><div class="v dim">—</div><div class="s">no plan reading that week</div></div>`):
    `<div><div class="v">${ktok(tok(p))}</div><div class="s">tokens (cache reads included)</div></div>`;
  const rows=ps.map((x,i)=>{const pv=adj(x,ps[i+1])?ps[i+1]:null,rd=pv?pct(perDay(x),perDay(pv)):null;
    return `<tr class="${i===_chPg?'ucur':''}" style="cursor:pointer" onclick="chFlip(null,${i})">
      <td>${esc(chLabel(x))}${x.current?' <span class="chip acc" style="padding:0 6px;font-size:10px">now</span>':''}</td>
      <td class="num"><b>${usd0(x.cost)}</b></td><td class="num dim">${rd==null?'—':pctTxt(rd)}</td><td class="num">${usd(perDay(x))}</td>
      <td class="num" style="color:var(--blue)">${usd0(x.you)}</td><td class="num" style="color:var(--purple)">${usd0(x.pipeline)}</td>
      <td class="num">${ktok(x.out)}</td><td class="num dim">${ktok(x.cr)}</td><td class="num dim">${fmt(x.req)}</td>
      ${_chMode==='week'?`<td class="num">${x.peak_weekly==null?'—':Math.round(x.peak_weekly*100)+'%'}</td>`:''}</tr>`;}).join('');
  return `<div class="tile ucard"><div class="l"><span>${tabs}</span><span>Claude API value · ${esc(chLabel(p))}</span>${tag}${nav}</div>
    <div class="uhero"><div><div class="v">${usd(p.cost)}</div><div class="s">what these tokens cost at API list prices · your plan covered it</div></div>${peak}</div>
    ${delta}${chart}<div class="umetrics">${met}</div></div>
    <table style="margin-top:10px"><tr><th>${_chMode==='week'?'Plan week (Tue 03:00)':'Month'}</th><th class="num">API value</th><th class="num" title="per-day rate vs the period before">Δ /day</th><th class="num">$ / day</th><th class="num">You</th><th class="num">Pipeline</th><th class="num">Output</th><th class="num">Cache read</th><th class="num">Msgs</th>${_chMode==='week'?'<th class="num" title="highest weekly plan utilization agent-ci read that week">Peak weekly</th>':''}</tr>${rows}</table>
    <div class="faint" style="font-size:11px;margin-top:6px">From the Claude Code transcripts on this machine (both homes)${H.since?' since '+esc(H.since):''}; Claude Code deletes transcripts after 30 days, the gateway keeps every row it has read. ${H.scan&&H.scan.last_scan?'Scanned '+opsAgo(H.scan.last_scan)+'.':''}</div>`;
}
/* ---------- Images: chat -> prompt writer -> ComfyUI FLUX.2 -> picture (gateway imagechat.py) ---------- */
let _icSid=(()=>{try{return localStorage.getItem('icSid')||''}catch(e){return ''}})(),_icS=null,_icSig='',_icAt=0,_icListAt=0,_icBusy=false;
const icPending=s=>s&&(s.turns||[]).some(t=>['queued','writing','rendering'].includes(t.status));
function icSetSid(id){_icSid=id||'';try{localStorage.setItem('icSid',_icSid)}catch(e){};_icS=null;_icSig='';_icAt=0;_icListAt=0;}
function icNew(){icSetSid('');icPaint();const t=$('ictext');if(t)t.focus();}
function icOpen(id){icSetSid(id);icTick(D,true);}
async function icTick(d,force){
  if(page!=='images')return;
  const now=Date.now();
  // writer choices: Claude, or a local model (fits only when ComfyUI leaves the cards room)
  const w=$('icwriter');if(w&&w.options.length===1&&d&&(d.installed||[]).length){
    (d.installed||[]).map(m=>m.name).filter(n=>!/embed/.test(n)).forEach(n=>{const o=document.createElement('option');o.value=n;o.textContent='prompt: '+n+' (local)';w.appendChild(o);});}
  if(force||now-_icListAt>15000){_icListAt=now;
    try{const L=await(await fetch(withTok('/_dash/image/sessions'),{cache:'no-store'})).json();icList(L);}catch(e){}}
  if(_icSid&&(force||!_icS||(icPending(_icS)&&now-_icAt>2000)||now-_icAt>30000)){_icAt=now;
    try{const r=await fetch(withTok('/_dash/image/session?id='+_icSid),{cache:'no-store'});
      if(r.ok){_icS=await r.json();}else{icSetSid('');}}catch(e){}}
  icPaint();
}
function icList(L){
  const el=$('icsess');if(!el)return;_icComfy=L.comfy_up;
  el.innerHTML=(L.sessions||[]).map(x=>`<div class="icsi${x.id===_icSid?' on':''}" onclick="icOpen('${x.id}')">
     ${x.thumb?`<img loading="lazy" src="${withTok('/_dash/image/file?f='+encodeURIComponent(x.thumb_preview||x.thumb))}">`:'<span class="icph"></span>'}
     <span>${esc(x.title||'untitled')}<br><span class="faint">${opsAgo(x.updated)} · ${x.turns}</span></span></div>`).join('')||'<div class="faint" style="padding:8px">no chats yet</div>';
}
let _icComfy=null;
function icBar(){
  const o=(D&&D.orchestrator&&D.orchestrator.mode)||{},img=o.target==='image',up=_icS?_icS.comfy_up:_icComfy;
  if(up)return `<div class="icbanner ok"><span>Image mode is on · ComfyUI ready on both GPUs · the fxplat pipeline is paused while you work.</span><span style="flex:1"></span>
    <button class="btn" onclick="if(confirm('Stop ComfyUI and resume the pipeline?'))orchAct('orch_pipeline_mode')">Done: back to Pipeline mode</button></div>`;
  return `<div class="icbanner"><span>${o.busy?'Switching… ComfyUI is starting (about a minute).':img?'ComfyUI is starting…':'Image mode is off. Starting it pauses the fxplat pipeline and gives ComfyUI both GPUs.'}</span><span style="flex:1"></span>
    ${o.busy||img?'':`<button class="btn warn" onclick="orchAct('orch_image_mode');setTimeout(()=>icTick(D,true),1500)">Start Image mode</button>`}</div>`;
}
function icTurn(t,i){
  const img=f=>withTok('/_dash/image/file?f='+encodeURIComponent(f));
  const el=s=>s?Math.round((Date.now()/1000-s)):0,mm=x=>`${Math.floor(x/60)}:${String(x%60).padStart(2,'0')}`;
  let body='';
  if(t.status==='queued')body=`<div class="dim">waiting for the previous picture…</div>`;
  else if(t.status==='writing')body=`<div class="dim"><span class="icspin"></span>writing the prompt…</div>`;
  else if(t.status==='rendering')body=`<div class="dim"><span class="icspin"></span>${t.mode==='edit'?'editing the last picture':'rendering'} · ${mm(el(t.render_started))} <span class="faint">(${t.options&&t.options.draft?'draft: about 1 min':'full quality: about 3–4 min; the first after a start also loads the model (+3 min)'})</span></div>`;
  else if(t.status==='error')body=`<div class="s-bad">${esc(t.error||'failed')}</div>`;
  else if(t.image)body=`<a href="${img(t.image)}" target="_blank" rel="noopener" title="open the full-size PNG"><img class="icimg" src="${img(t.preview||t.image)}"></a>`;
  const meta=t.prompt?`<details class="icmeta"><summary>${esc(t.mode||'')} · ${esc(t.aspect||'')} · seed ${t.seed}${t.finished&&t.render_started?' · '+mm(Math.round(t.finished-t.render_started)):''}</summary><div class="mono">${esc(t.prompt)}</div></details>`:'';
  const acts=t.status==='done'?`<div class="icacts">
     <button class="btn" onclick="icVariation(${i})" title="same prompt, new seed">↻ variation</button>
     ${t.base_image&&t.base_image!==t.image?`<a class="btn" href="${img(t.base_image)}" target="_blank" rel="noopener" title="the render before face/hand repair">before repair</a>`:''}
     <a class="btn" href="${img(t.image)}" download>download</a></div>`:t.status==='error'?`<div class="icacts"><button class="btn" onclick="icRetry(${i})">try again</button></div>`:'';
  return `<div class="icu"><div>${esc(t.text)}</div></div>
    <div class="ica">${t.reply?`<div>${esc(t.reply)}</div>`:''}${body}${meta}${acts}</div>`;
}
function icPaint(){
  const b=$('icbar');if(b){const h=icBar();if(b.innerHTML!==h)b.innerHTML=h;}
  const th=$('icthread');if(!th)return;
  // the clock only ticks the view while something renders: a repaint closes open prompt details
  const sig=JSON.stringify(_icS&&_icS.turns)+'|'+(icPending(_icS)?Math.floor(Date.now()/5000):'')+'|'+_icSid;
  if(sig===_icSig)return;_icSig=sig;
  const atBottom=th.scrollHeight-th.scrollTop-th.clientHeight<80;
  th.innerHTML=_icS&&_icSid?(_icS.turns||[]).map(icTurn).join(''):
    `<div class="icempty"><b>Type what you want to see.</b><br>A prompt writer turns it into a proper image prompt, FLUX.2 renders it and the faces and hands get a repair pass.<br>Then just say what to change ("make her smile", "the left hand looks wrong", "warmer light", "now at night") and send again.</div>`;
  document.querySelectorAll('.icsi').forEach(x=>x.classList.toggle('on',x.getAttribute('onclick')===`icOpen('${_icSid}')`));
  if(atBottom||!th.dataset.seen){th.scrollTop=th.scrollHeight;th.dataset.seen='1';}
}
async function icPost(text,extra){
  if(_icBusy)return;_icBusy=true;
  const opts={draft:$('icdraft')?$('icdraft').checked:false,repair:$('icrepair')?$('icrepair').checked:true,writer:$('icwriter')?$('icwriter').value:'claude',aspect:$('icaspect')?$('icaspect').value:'',...(extra||{})};
  try{
    const r=await fetch(withTok('/_dash/image/send'),{method:'POST',headers:{'Content-Type':'application/json','X-Gateway-Token':TOK},
      body:JSON.stringify({sid:_icSid||null,text,options:opts})});
    const b=await r.json();
    if(!r.ok){alert(b.error||'refused');return false;}
    if(b.sid!==_icSid)icSetSid(b.sid);
    _icListAt=0;await icTick(D,true);const th=$('icthread');if(th)th.scrollTop=th.scrollHeight;return true;
  }catch(e){alert('failed: '+e);return false;}finally{_icBusy=false;}
}
async function icSend(){const t=$('ictext');const v=(t.value||'').trim();if(!v)return;if(await icPost(v))t.value='';}
function icVariation(i){const t=_icS.turns[i];icPost('Variation: same prompt, new seed',{prompt:t.prompt,aspect:t.aspect,mode:'new'});}
function icRetry(i){const t=_icS.turns[i];icPost(t.text,t.options&&t.options.prompt?{prompt:t.options.prompt}:{});}
async function ovClaudeSave(){
  const v=+$('ccslider').value/100,msg=$('ccmsg');
  try{
    const r=await fetch(acUrl('/_dash/agentci/usage'),{method:'POST',
      headers:{'Content-Type':'application/json','X-Gateway-Token':TOK},body:JSON.stringify({max:v})});
    const b=await r.json();
    if(b.limit!=null&&OPS.claude){OPS.claude.data=b;OPS.claude.sig=JSON.stringify(b);const e=$('ovclaude');if(e){e.innerHTML=ovClaude(b);e.dataset.sig=OPS.claude.sig;}}
    const m=$('ccmsg');if(m)m.textContent='· '+(b.detail||JSON.stringify(b));
  }catch(e){if(msg)msg.textContent='· failed: '+e}
}
function opsBackups(B){
  const now=Date.now()/1000,th=B.thresholds||{};
  const n=$('ovbkn');if(n)n.textContent=B.probed_at?`checked ${opsAgo(B.probed_at)}`+(B.probe_running?' · checking…':''):'first check running…';
  const name={nas:'NAS git copies',github:'GitHub',remote:'other remote'};
  const tiles=(B.destinations||[]).map(d=>{
    const lag=d.oldest_unbacked?now-d.oldest_unbacked:null;
    const v=d.state==='ok'?'current':d.state==='missing'?'not set up':lag!=null?fmtDurS(lag):opsBadge(d.state);
    const parts=Object.entries(d.states).map(([k,c])=>`${c} ${OPS_STATE[k]?OPS_STATE[k][1]:k}`).join(' · ');
    return kpi({label:name[d.kind]||d.kind,value:v,unit:d.state!=='ok'&&lag!=null?'behind':'',state:opsBad(d.state)?'critical':d.state==='pending'?'degraded':'',
      sub:`${opsBadge(d.state)} last push ${opsAgo(d.last_push)}<br>${d.repos} repo${d.repos>1?'s':''}: ${escC(parts)}${d.reason?'<br><span class="s-bad">'+escC(d.reason)+'</span>':''}`,
      title:`behind = age of the oldest local commit this destination does not have; red after ${Math.round((th.git_stale_s||7200)/3600)} h`});});
  const f=B.full||{};
  tiles.push(kpi({label:'Weekly full copy',value:f.last_success?fmtDurS(now-f.last_success):'none yet',unit:f.last_success?'ago':'',
    state:opsBad(f.state)?'critical':'',
    sub:`${opsBadge(f.state)} ${f.running?'running since '+opsWhen(f.last_start):'next '+opsWhen(f.next_run)}${f.size?' · '+escC(f.size):''}${f.state==='failed'&&f.failure_note?'<br><span class="s-bad">'+escC(f.failure_note)+'</span>':''}`,
    title:`msi31-backup.service: rsync of /home, /etc, /usr/local, /root to the NAS 6TB drive; read from /var/log/msi31-backup.log; red when the last success is older than ${Math.round((th.full_stale_s||691200)/86400)} days or the last run failed`}));
  const u=B.unit||{};
  tiles.push(kpi({label:'git-backup run',value:u.last_exit?fmtDurS(now-u.last_exit):null,unit:u.last_exit?'ago':'',state:opsBad(u.state)?'critical':'',
    sub:`${opsBadge(u.state)} result ${escC(u.result||'—')} · timer ${escC(u.timer_active||'—')}${u.reason?'<br><span class="s-bad">'+escC(u.reason)+'</span>':''}`,
    title:'the hourly user unit itself: red when its last run failed or it has not finished one in '+Math.round((th.unit_stale_s||7200)/3600)+' h. Its NAS and GitHub pushes are allowed to fail without failing the unit, so each destination is checked on its own above.'}));
  const warn=B.probe_stuck?`<div class="attn st-bad"><div class="attn-h">${badge('critical')} <b>the backup check has been waiting on the NAS since ${opsWhen(B.probe_running_since||null)}</b> <span class="faint">the gateway keeps serving; the figures below are from the last finished check</span></div></div>`:
    B.probe_error?`<div class="attn st-warn"><div class="attn-h">${badge('degraded')} <b>backup check error</b> <span class="mono faint">${escC(B.probe_error)}</span></div></div>`:'';
  const rows=(B.rows||[]).map(r=>({...r,_cls:opsBad(r.state)?'s-bad':''}));
  const tbl=table([{h:'Repo',f:r=>`<span class="mono">${escC(r.repo)}</span>`},{h:'Destination',f:r=>`${escC(name[r.kind]||r.kind)} <span class="faint mono">${escC(r.remote)}</span>`},
    {h:'State',f:r=>opsBadge(r.state,r.reason||'')},{h:'Branches',num:1,f:r=>r.branches==='all'?`${nf(r.branches_total)} all`:escC((r.branches||[]).join(', '))},
    {h:'Unbacked',num:1,f:r=>r.unbacked==null?'—':nf(r.unbacked),title:'commits on the local branches that this destination does not have'},
    {h:'Oldest unbacked',num:1,f:r=>r.oldest_unbacked?fmtDurS(now-r.oldest_unbacked):'—'},
    {h:'Last push',num:1,f:r=>r.last_push?`<span title="${escC(opsWhen(r.last_push))}">${opsAgo(r.last_push)}</span>`:'—',title:'the last time a push changed this destination (the remote-tracking reflog)'},
    {h:'Checked',f:r=>r.verified===true?'<span title="read from the NAS bare repo itself">read</span>':r.verified===false?'<span class="s-bad">unreadable</span>':'<span class="faint" title="from the remote-tracking refs the last successful push left; no request leaves the host">push record</span>'}],rows,{empty:'no destinations parsed from git-backup.service'});
  return `${warn}<div class="tiles" style="margin-bottom:10px">${tiles.join('')}</div>
    <details class="opsdet"${OPS.bkOpen?' open':''} ontoggle="OPS.bkOpen=this.open"><summary class="dim">per repository</summary>${tbl}</details>`;}

function opsSwaps(S){
  const days=S.days||[];if(!days.length)return emptyState('no model loads recorded');
  const today=days[days.length-1],prev=days.slice(-8,-1),avg=k=>prev.length?prev.reduce((a,x)=>a+(x[k]||0),0)/prev.length:null;
  const mins=s=>(s/60).toFixed(s>=600?0:1);
  const lab=d=>new Date(d+'T12:00:00').toLocaleDateString([],{month:'short',day:'numeric'});
  const pvSince=S.pv_since?new Date(S.pv_since*1000).toISOString().slice(0,10):null;
  const fullRows=x=>[[nf(x.loads),'loads'],[nf(x.embed_loads),'of them embedding models'],[x.measured?mins(x.load_s)+' min':'—','loading (measured)'],
    [x.loads?nf(x.measured)+' / '+nf(x.loads):'—','loads with a measured time'],...x.models.slice(0,3).map(m=>[mins(m.load_s)+' min',m.model+' · '+m.loads+' loads']),
    [pvSince&&x.d>=pvSince?nf(x.dxg):'—','dxg kernel lines'],[pvSince&&x.d>=pvSince?nf(x.warn):'—','dxgkrnl WARNINGs']];
  const cols=(k,none)=>days.map(x=>({v:k==='load_s'?(x.load_s/60):x[k],lab:lab(x.d),title:lab(x.d)+(x===today?' · today so far':''),cur:x===today,none:none?none(x):false,rows:fullRows(x)}));
  const tiles=kpi({label:'Loads today so far',value:nf(today.loads),sub:`${nf(today.embed_loads)} embedding · ${opsDelta(today.loads,Math.round(avg('loads')),'7-day avg',{lowerBetter:true})}`,title:'model loads since local midnight; every load evicts or adds a model in VRAM'})+
    kpi({label:'Loading today so far',value:today.measured?mins(today.load_s):null,unit:'min',sub:`${opsDelta(+mins(today.load_s),+mins(avg('load_s')||0),'7-day avg',{lowerBetter:true,fmt:v=>v.toFixed(1)+' min'})}`,title:'sum of Ollama\'s own load times today'})+
    kpi({label:'14-day total',value:mins(S.totals.load_s),unit:'min loading',sub:`${nf(S.totals.loads)} loads · ${S.totals.loads?Math.round(S.totals.load_s/Math.max(1,S.totals.measured))+' s':'—'} avg per load`})+
    kpi({label:'dxg lines today so far',value:pvSince?nf(today.dxg):null,sub:`${opsDelta(today.dxg,Math.round(avg('dxg')),'7-day avg',{lowerBetter:true})}${today.warn?' · <span class="s-bad">'+nf(today.warn)+' WARNING</span>':''}`,title:'GPU-PV kernel lines since local midnight (pv_samples)'});
  return `<div class="tiles" style="margin-bottom:10px">${tiles}</div><div class="cols3">`+
    bars(cols('loads'),{id:'swloads',title:'model loads per day',height:64,fmt:nf})+
    bars(cols('load_s',x=>x.loads>0&&!x.measured),{id:'swmins',title:'minutes loading per day',height:64,fmt:v=>v.toFixed(0)+' min'})+
    bars(cols('dxg',x=>!pvSince||x.d<pvSince),{id:'swdxg',title:'dxg kernel lines per day',height:64,fmt:nf})+`</div>`;}

function opsBuilder(W){
  if(W.error)return emptyState(W.error);
  const c=W.current||{},p=W.previous||{},a=W.all_time||{};
  const wk=w=>new Date(w+'T12:00:00').toLocaleDateString([],{month:'short',day:'numeric'});
  const nowWeek=(W.weeks||[]).length?W.weeks[W.weeks.length-1].week:'';
  const ws=(W.weeks||[]).slice();while(ws.length>1&&!(ws[0].local+ws[0].escalated+ws[0].strong_direct))ws.shift();   // from the first week with a landed task
  const cols=ws.map(w=>({lab:wk(w.week),title:'week of '+wk(w.week)+(w.week===nowWeek?' · so far':''),segs:[w.local,w.escalated],
    rows:[[nf(w.local),'landed by the local builder unaided'],[nf(w.escalated),'needed an escalation after a local stall'],[nf(w.strong_direct),'strong-direct (no local attempt, by design)'],[w.rate==null?'—':w.rate+'%','local rate']]}));
  const tiles=kpi({label:'Local rate · last 28 days',value:c.rate==null?null:c.rate.toFixed(0),unit:'%',hl:1,
      sub:`${nf(c.local)} local · ${nf(c.escalated)} escalated · ${nf(c.strong_direct)} strong-direct<br>${p.rate!=null&&c.rate!=null?opsDelta(+c.rate.toFixed(0),+p.rate.toFixed(0),'previous 28 days',{fmt:v=>v+' pts'}):'<span class="faint">no previous 28 days to compare</span>'}`,
      title:'local ÷ (local + escalated) over tasks that passed in the last 28 days; strong-direct tasks never had a local attempt and are left out'})+
    kpi({label:'All time',value:a.rate==null?null:a.rate.toFixed(0),unit:'%',sub:`${nf(a.local)} local · ${nf(a.escalated)} escalated · ${nf(a.strong_direct)} strong-direct · ${nf(W.tasks)} passed`});
  return `<div class="tiles" style="margin-bottom:10px">${tiles}</div>`+stackBars(cols,{id:'bldwk',height:80,title:'tasks landed per week',
    legend:[['local unaided','sa'],['escalated after a local stall','sb']],axisR:'this week'});}

/* ---------- GPU leases (gpulease.py): who holds how much of which card, since when ---------- */
const LEASE_STATE={pending:'queued',loading:'loading',held:'healthy',ended:'idle',refused:'failed'};
/* ---------- GPU orchestrator (the switch + the live view) ---------- */
const _OST={running:['running','var(--ok)'],yielding:['yielding','var(--acc)'],idle:['idle','#8899aa'],off:['off','#5c6b7a']};
async function orchAct(action,extra){
  const m=$('orchmsg'); if(m){m.textContent='working…';m.className='acmsg';}
  try{
    const r=await post(action,extra); const b=await r.json();
    if(m){m.textContent=(r.ok?'started':'refused')+(b.error?': '+b.error:'');m.className='acmsg '+(r.ok?'s-ok':'s-warn');}
  }catch(e){ if(m){m.textContent='failed: '+e;m.className='acmsg s-bad';} }
  _gpuSig=''; setTimeout(()=>{ if(page==='gpus'&&PAGES.gpus) PAGES.gpus.update(D); },700);
}
function orchRender(o){
  const el=$('orchpanel'); if(!el) return;
  if(!o||o.error){ el.innerHTML=emptyState(o&&o.error?('orchestrator error: '+esc(o.error)):'orchestrator: no data'); return; }
  const m=o.mode||{}, busy=m.busy;
  const modeLabel=m.mode==='manual'?('MANUAL · '+(m.target||'')):'AUTO';
  const dis=busy?'disabled':'';
  const btn=(label,action,cls)=>`<button class="btn${cls?' '+cls:''}" ${dis} onclick="orchAct('${action}')">${label}</button>`;
  const controls=`<div class="row" style="gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:10px">
     <span class="dim">mode</span> <b style="font-size:14px">${esc(modeLabel)}</b>
     ${busy?`<span class="acmsg s-warn">switching… (${esc(busy)})</span>`:''}
     <span style="flex:1"></span>
     ${btn('Auto','orch_auto', m.mode==='auto'?'':'')}
     ${btn('Voice mode','orch_voice_mode','warn')}
     ${btn('Image mode','orch_image_mode','warn')}
     ${btn('Pipeline mode','orch_pipeline_mode','')}
     ${m.target==='image'?'<a class="btn" href="http://localhost:8188" target="_blank" rel="noopener">Open ComfyUI</a>':''}
     <span class="acmsg" id="orchmsg">${m.last?((m.last.ok?'last ✓ ':'last ✗ ')+esc(m.last.action||'')):''}</span></div>`;
  const wl=(o.workloads||[]).map(w=>{
     const st=_OST[w.state]||[w.state,'#888'];
     const gpus=(w.gpus||[]).length?('GPU '+w.gpus.join(', ')):'';
     const mb=w.mb?`${(w.mb/1024).toFixed(1)} GiB`:'';
     const last=(w.ollama&&w.ollama.length)?w.ollama[0]:null;
     const act=last?(esc(last.model||'')+(last.task_id?(' · '+esc(last.task_id)):'')+' '+esc(last.rel||'')):'';
     const sub=[gpus,mb,act].filter(Boolean).join(' · ');
     return `<div style="border:1px solid var(--line);border-radius:8px;padding:9px 11px">
        <div><b>${esc(w.label)}</b> <span style="color:${st[1]};font-weight:600;font-size:12px">● ${st[0]}</span></div>
        <div class="faint mono" style="font-size:11px;margin-top:3px">${sub||'—'}</div></div>`;}).join('');
  const grid=`<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px">${wl||emptyState('no workloads')}</div>`;
  const wait=(o.waiting||[]).length?`<div class="ctitle" style="margin-top:12px">waiting / ending</div>`+
     (o.waiting||[]).map(x=>`<div class="mr"><span class="mk">${esc(x.what||x.kind||'')}</span><span class="mv faint">${esc(x.detail||'')}</span></div>`).join(''):'';
  const evs=(o.recent_events||[]).length?`<div class="ctitle" style="margin-top:12px">recent</div>`+
     (o.recent_events||[]).map(e=>`<div class="mr"><span class="mk mono faint">${esc(e.rel||'')}</span><span class="mv">${sevBadge(e.severity)} ${esc(e.message||'')}</span></div>`).join(''):'';
  el.innerHTML=controls+grid+wait+evs;
}
function leasesRender(L){
  const el=$('gleases');if(!el)return;
  if(!L){el.innerHTML=emptyState('the gateway reports no lease state');return;}
  const ls=L.leases||[],g=L.gate;
  $('glcnt').textContent=ls.length?`${ls.length} active · ${nf(ls.reduce((a,x)=>a+(x.mb||0),0))} MB reserved`:'none active';
  const cards=metricRows((L.cards||[]).map(c=>({k:`GPU ${c.gpu} plannable`,v:`${nf(Math.max(0,c.budget_mb))} MB`,cls:c.budget_mb<2048?'warn':'',
    title:`cap ${nf(c.cap_mb)} MB (${Math.round(c.cap_frac*100)}% of ${nf(c.total_mb)}) − used ${nf(c.used_mb)} − leases outstanding ${nf(c.outstanding_mb)}; leased ${nf(c.leased_mb)} MB`})).concat([
    {k:'load gate',v:g?`${esc(g.kind)}: ${esc(g.model||g.who||'')} · ${Math.round(g.held_s)} s`:'free',cls:g&&g.held_s>120?'warn':''},
    {k:'Ollama loads waiting',v:nf(L.waiting_ollama_loads||0),cls:L.waiting_ollama_loads?'warn':''}]));
  const tbl=table([
    {h:'Client',f:x=>`<b>${esc(x.client)}</b>${x.purpose?` <span class="dim">${esc(x.purpose)}</span>`:''}`},
    {h:'GPU',num:1,f:x=>linkGpu(x.gpu)},
    {h:'Reserved',num:1,f:x=>nf(x.mb)+' MB'},
    {h:'Holds',num:1,f:x=>x.used_mb==null?'—':nf(x.used_mb)+' MB',title:'what the client reports it holds'},
    {h:'State',f:x=>badge(LEASE_STATE[x.state]||'unknown',x.state)+(x.revoke_requested?` <span class="s-warn" title="${esc(x.revoke_reason||'')}">asked to yield</span>`:'')+(x.resident?' <span class="dim">re-registered</span>':'')},
    {h:'Since',num:1,f:x=>fmtDurS(x.age_s||0)},
    {h:'Expires in',num:1,dim:1,f:x=>x.expires_in_s==null?'—':Math.max(0,Math.round(x.expires_in_s))+' s'},
    {h:'Made room',dim:1,f:x=>(x.evicted||[]).length?esc(x.evicted.join(', ')):'—'}],ls,{empty:'no program holds a GPU lease'});
  el.innerHTML=`<div class="cols2"><div>${cards}</div><div>${tbl}</div></div>`;
}
function leasesHist(H){
  const rows=(H&&H.history)||[];
  return table([
    {h:'Requested',f:x=>opsWhen(x.requested_at)},{h:'Client',f:x=>esc(x.client)+(x.purpose?` <span class="dim">${esc(x.purpose)}</span>`:'')},
    {h:'GPU',num:1,f:x=>esc(x.gpu)},{h:'MB',num:1,f:x=>nf(x.mb)},
    {h:'Held for',num:1,f:x=>x.granted_at?fmtDurS((x.ended_at||Date.now()/1000)-x.granted_at):'—'},
    {h:'Ended',f:x=>x.ended_at?`<span class="${x.end_reason==='refused'||x.end_reason==='expired'?'s-warn':''}">${esc(x.end_reason||'')}</span>`:badge('healthy','active')},
    {h:'Detail',dim:1,f:x=>esc((x.detail&&x.detail.message)||((x.evicted||[]).length?'unloaded '+x.evicted.join(', '):''))}],rows,{empty:'no leases in the last 24 h'});
}
