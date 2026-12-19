"use strict";
const $ = id => document.getElementById(id);
const repo = "https://github.com/nazeeh111/NeuroRelay";
const animalNames = {m1a:"M1-A",m1b:"M1-B",m2:"M2","C-CO":"C-CO","C-RT":"C-RT","J-CO":"J-CO","M-CO":"M-CO","M-RT":"M-RT","T-CO":"T-CO","T-RT":"T-RT"};
const policies = {
  cap_fixed:"Entry · capped", cap_delayed:"30 s · capped", cap_relay:"Controller · capped",
  switch:"Original switch", hold:"Hold for 10 s", continue:"Continue clipping",
  delayed:"Scheduled at 30 s", startup_delayed:"Scheduled at 30 s",
  input_guard:"Simultaneous outlier check", no_guard:"Unfiltered packet",
  startup_full_fit:"Fixed · all labels", startup_align:"Always align", startup_no_align:"No alignment",
  mlp_startup:"MLP · startup", startup_running:"Running normalization", startup_relay:"Controller",
  startup_fixed:"Fixed 20 s", startup_no_request:"Requests disabled", startup_half:"Even files",
  startup_odd:"Odd files", startup_blind_relay:"Controller · no labels",startup_unguarded:"No audit veto",
  relay:"Controller", running:"Running normalization", fixed:"Fixed 20 s", no_request:"Requests disabled",
  threshold:"Drift threshold", cusum:"Cumulative drift", blind_relay:"Controller · no labels",
  full_fit:"Fixed · all labels", unguarded:"No audit veto", mlp_running:"MLP · running",
  mlp_relay:"MLP · controller", mlp_fixed:"MLP · fixed", spint:"SPINT · reduced",
  retain:"Frozen ridge", align:"Covariance alignment", single:"Single average", ols:"Least squares",
  kalman:"Kalman", odd:"Odd files",half:"Even files",periodic:"Every 5 min",no_align:"No alignment",
  mlp_no_request:"MLP · requests disabled", mlp:"Frozen MLP",blind_fixed:"Fixed · no labels"
};
const faults = {natural:"Recorded only",loss:"Channel loss",swap:"Channel permutation",burst:"Count corruption", timing:"Late packets",sparse:"Sparse corruption",mild:"Mild corruption",endpoint:"M2 · Target clock"};
const viewTitle={trace:"Session replay",compare:"Policy comparison",ledger:"Calibration ledger",source:"Sources and method"};
const actionNames={hold:"Hold startup scale",resume:"Resume",end_startup:"End startup",retain:"Retain",align:"Align",normalize:"Normalize",recalibrate:"Recalibrate",accept:"Accept correction",rollback:"Roll back",incomplete:"Partial window",context:"Update context"};
const statuses={accepted:"Accepted", accepted_all:"Full fit", insufficient_fit:"Too few fit labels", insufficient_audit:"Audit unavailable",reverted:"Rolled back",interrupted:"Interrupted",truncated:"Truncated"};
const notes={hold:"Kept the last scale and clipping for the next ten seconds.",resume:"Resumed the mapping updated in the background.",end_startup:"Stopped startup scaling and kept the unscaled head.",retain:"Kept the current mapping for the next window.",align:"Adjusted the scale and aligned channel covariance.",normalize:"Updated the running mean and scale with observations through this window.",recalibrate:"Fitted a correction using only the paid interval. The change applies to later bins.",accept:"Kept the provisional correction after the paid audit.",rollback:"Restored the mapping in use immediately before the correction.",incomplete:"The recording ended or broke before a complete decision window.",context:"Encoded the preceding 10 s for the next SPINT context."};
let data,pack,report,cohort,run,fault,policy,stats,blocks,index=0,active="trace",filter="all",timer=null,zoom=false;
const keys=Object.keys;
const receiptForSelection=()=>fault!=="natural"&&pack.injections?pack.injections:pack.receipt;
const isCursor=()=>pack.source==="000688";
const isInjected=()=>!["natural","endpoint"].includes(fault);
const policyTitle=k=>report.stage!=="handoff"&&(fault==="endpoint"||report.stage==="dose")?(k.startsWith("startup_")?"Startup · ":"Ridge · ")+policies[k]:policies[k];
const number=(v,n=3)=>v==null?"—":(Math.abs(v)>=10000?Number(v).toExponential(n===0?1:2).replace("e+","e"):Number(v).toFixed(n)).replace("-","−");
const count=v=>v==null?"—":Number(v).toLocaleString("en-US");
const signed=(v,n=3)=>v==null?"—":(v>0?"+":"")+number(v,n);
const percent=v=>v==null?"—":number(100*v,2)+"%";
const sec=t=>t==null?"—":number(t,2).replace(/\.00$/,"")+" s";
const when=t=>Math.floor(t/3000).toString().padStart(2,"0")+":"+Math.floor((t%3000)/50).toString().padStart(2,"0");
const calDate=k=>k.slice(0,4)+"-"+k.slice(4,6)+"-"+k.slice(6,8)+(k.slice(8)?" · Run "+k.slice(11):"");
const peak=values=>values?Math.max(...values):null;
const ratio=v=>v==null?"—":number(v,2)+"×";
let floorCheck=false;
const qualityFloor=()=>floorCheck?Math.max(0,report.thresholds.floor):report.thresholds.floor;
const low=v=>v.quality!=null && v.quality<qualityFloor();
const missed=v=>low(v)&&v.corrected!=null&&peak(v.corrected)<=1;
const pushHash=()=>{
  const fragment="#"+[cohort,run,fault,policy,index,active].join("/")+(floorCheck?"/zero":"");
  try{history.replaceState(null,"",fragment)}catch(_){location.hash=fragment}
};
const selected=el=>el.setAttribute("aria-pressed","true");
const mark=(el,on)=>el.setAttribute("aria-pressed",String(on));
const opts=(el,items,value,name)=>{
  el.replaceChildren(...items.map(k=>new Option(name(k),k,false,k===value)));
  el.disabled=items.length<2;
};
const row=(label,v)=>`<div><span>${label}</span><div class="metric">${v}</div></div>`;
const table=(titles,rows,caption)=>`<div class="scroller"><table aria-label="${caption}"><thead><tr>${titles.map(x=>"<th scope=col>"+x+"</th>").join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
const message=t=>`<p class="message">${t}</p>`;
const link=(href,label)=>`<a href="${href}" target="_blank" rel="noopener noreferrer">${label} ↗</a>`;
function choose(next={}) {
  pause();
  if (!data) return;
  cohort=next.cohort in data && Object.hasOwn(data,next.cohort)?next.cohort:cohort||keys(data)[0];
  pack=data[cohort];
  report=pack.report;
  const allowed=isCursor()&&report.thresholds.floor<0;
  floorCheck=allowed&&(next.floorCheck??floorCheck);
  $("floorChoice").hidden=!allowed;
  $("toggleFloor").textContent=floorCheck?"Use pilot floor":"Use zero floor";
  mark($("toggleFloor"),floorCheck);
  const cutoff=number(report.thresholds.floor);
  $("floorHint").textContent=floorCheck?`Using 0 in this display only. The pilot floor was ${cutoff}. Actions are unchanged.`:`The pilot floor is negative (${cutoff}). Even a negative R² can pass this threshold.`;
  const runs=report.test.map(r=>r.run);
  run=runs.includes(next.run)?next.run:runs.includes(run)?run:runs[0];
  const availableFaults=keys(faults).filter(f=>report.results.some(r=>r.run===run&&r.fault===f));
  fault=availableFaults.includes(next.fault)?next.fault:availableFaults.includes(fault)?fault:"natural";
  const list=keys(policies).filter(k=>pack.windows[[run,fault,k].join("/")]);
  policy=list.includes(next.policy)?next.policy:list.includes(policy)?policy:list.includes("input_guard")?"input_guard":list.includes("relay")?"relay":list.includes("startup_no_request")?"startup_no_request":list[0];
  stats=report.results.find(s=>s.run===run&&s.policy===policy&&s.fault===fault);
  blocks=pack.windows[[run,fault,policy].join("/")];
  if(!stats||!blocks||!blocks.length) throw Error("missing timeline");
  const trial=report.stage==="trial";
  $("animals").innerHTML=keys(data).map(k=>`<button data-cohort="${k}" aria-pressed="${cohort===k}">${animalNames[k]}</button>`).join("");
  opts($("recording"),runs,run,calDate);
  opts($("fault"),availableFaults,fault,k=>faults[k]);
  $("fault").parentElement.hidden=availableFaults.length===1;
  $("filters").classList.toggle("recorded",availableFaults.length===1);
  const task=isCursor()?"Cursor velocity · "+(cohort.endsWith("CO")?"Center-out":"Random target"):cohort==="m2"?"Finger velocity":"Reach-to-grasp EMG";
  opts($("policy"),list,policy,policyTitle);
  $("save").disabled=false;
  $("origin").innerHTML=`${trial?"Development rehearsal · ":""}${animalNames[cohort]} · ${task} · ${link(repo+"/actions/runs/"+receiptForSelection().run,"Run "+receiptForSelection().run)} · ${link(repo+"/tree/"+receiptForSelection().code,receiptForSelection().code.slice(0,8))}`;
  const relevant=stats.blind.corrected;
  const drops=blocks.filter(missed);
  if((!floorCheck&&relevant.degraded!==drops.length)||stats.bins!==blocks.reduce((n,b)=>n+b.end-b.start,0))throw Error("inconsistent totals");
  const first=blocks.findIndex((b,i)=>missed(b)&&i>0&&blocks[i-1].quality!=null&&blocks[i-1].quality>=qualityFloor());
  let preferred=report.stage==="handoff"?0:first>=0?first:blocks.findIndex(missed);
  if(stats.requests&&policy!=="relay")preferred=blocks.findIndex(b=>b.action==="rollback"||b.action==="accept"||b.action==="recalibrate");
  index=Number.isInteger(next.index)?Math.max(0,Math.min(next.index,blocks.length-1)):Math.max(0,preferred);
  zoom=blocks.length>80;
  $("cursor").max=blocks.length-1;
  $("nextMiss").disabled=!drops.length;
  const finding=policy==="spint"?"Context updates use only the preceding 10 seconds.":relevant.scorable?
    `${count(drops.length)} of ${count(relevant.scorable)} scored windows with normal corrected drift fell below the quality floor.`:
    "No scorable window met all three corrected drift limits.";
  const condition=isInjected()?"Injected 00:10–00:30. ":fault==="endpoint"?"Prior completed bin. ":"";
  const repair=(report.stage==="dose"||policy.startsWith("cap_"))?"50 fit and 25 audit labels at most. ":stats.repaired_bins!=null?`Replaced counts in ${count(stats.repaired_bins)} bins. `:"";
  $("finding").textContent=condition+repair+finding;
  $("totals").innerHTML=[
    row("Recording R²",number(stats.r2)),row("Time charged",sec(stats.calibration_s)),
    row("Downtime",sec(stats.downtime_s)),row("On-time output",percent(stats.availability)),
    row("Usable service",percent(stats.service)),row("p99 latency",number(stats.latency_ms.p99)+' <small>ms</small>')].join("");
  show(Object.hasOwn(viewTitle,next.view)?next.view:active);
}
function show(name) {
  pause();
  active=name;
  for(const k of keys(viewTitle)) $(k).hidden=k!==name;
  document.querySelectorAll("[data-view]").forEach(el=>mark(el,el.dataset.view===name));
  $("title").textContent=viewTitle[name];
  $("policy").parentElement.hidden=name==="compare";
  if(name==="trace") focusWindow(index);
  else if(name==="ledger") ledger();
  else if(name==="source") source();
  else compare();
  pushHash();
}
function focusWindow(i) {
  index=Math.max(0,Math.min(i,blocks.length-1));
  const b=blocks[index];
  const labels=stats.releases.find(r=>r.released===b.end);
  const req=stats.ledger.find(r=>r.start===b.start||r.start<b.end&&r.stop>b.start);
  const head= b.request?"Request 20 s":actionNames[b.action];
  let desc=b.request?`${actionNames[b.neural_action]}. Request triggered by ${b.request}.`:notes[b.action];
  if (b.action==="accept" && policy.endsWith("unguarded"))desc="Kept the provisional correction without an audit veto.";
  if (b.action==="rollback" && req?.audit_ratio!=null)desc=`Audit error was ${ratio(req.audit_ratio)} the prior mapping’s error. Restored that mapping.`;
  if(b.audit_refresh)desc=b.action==="rollback"?"Discarded the correction and refreshed the shared base normalization.":"Kept the correction on the refreshed neural mapping.";
  if(b.repaired_bins)desc+=` Replaced ${count(b.repaired_values)} counts in ${count(b.repaired_bins)} bins.`;
  const drift=policy==="spint"?message("The reduced SPINT model uses prior snippets as channel context. It has no explicit drift alarm."):
    `<table aria-label="Drift relative to pilot limits"><thead><tr><th>Drift / limit</th><th>Raw</th><th>Corrected</th><th>Limit</th></tr></thead><tbody>${["Mean","Spread","Covariance"].map((s,i)=>`<tr><td>${s}</td><td>${ratio(b.raw?.[i])}</td><td>${ratio(b.corrected?.[i])}</td><td>1.00×</td></tr>`).join("")}</tbody></table>`;
  let rule= b.request ? "Reserved the next 20 s" : b.phase === "fit" ? "Paid fit interval" : b.phase === "audit" ? "Paid audit interval" : "Regular service";
  if (b.occupied && policy.endsWith("full_fit"))rule="Paid fit interval";
  if (b.action==="incomplete")rule=b.occupied?"Interrupted request":"End of recording";
  const context=`<div class="context"><div class="row"><span>Window use</span><span>${rule}</span></div><div class="row"><span>On-time service</span><span>${count(b.service_bins)} / ${count(b.end-b.start)} bins</span></div></div>`;
  $("decision").innerHTML=`<div class="row"><span>Decision at ${when(b.end)}</span><span>${labels?count(labels.count)+" paid labels":"No labels released"}</span></div><div><h3>${head}</h3><p class="desc">${desc}</p></div>${drift}${context}<div class="audit"><div class="row"><span>Retrospective R²</span><span class="metric ${low(b)?"loss":""}">${number(b.quality)}</span></div><div class="row"><span>${missed(b)?"Missed drop":low(b)?"Below floor":b.quality==null?"Unscored window":"At or above floor"}</span><small>Floor ${number(qualityFloor())}</small></div></div>`;
  $("time").textContent=when(b.start)+"–"+when(b.end);
  $("cursor").value=index;
  $("cursor").setAttribute("aria-valuetext",$("time").textContent);
  $("prev").disabled=index===0;
  $("next").disabled=index===blocks.length-1;
  $("detail").disabled=blocks.length<=12;
  if (blocks.length<=12) zoom=false;
  mark($("wide"),!zoom);mark($("detail"),zoom);
  draw();
  renderLog();
  pushHash();
}
function harmScope(){
  if(["handoff","feedback"].includes(report.stage))return " The first comparison freezes the last startup scale and clipping.";
  if (["paired","transfer","guard","dose","reaching"].includes(report.stage))return " Earlier startup results use the unscaled network at the first boundary. The first-transition replay uses the actual final scale.";
  return "";
}
function renderLog() {
  const list=blocks.map((b,i)=>[i,b]).filter(([,b])=>filter==="all"||(filter==="missed"?missed(b):b.occupied||b.request));
  const start=Math.max(0,Math.min(list.length-7,list.filter(([i])=>i<index).length-3));
  const shown=list.slice(start,start+7);
  const lines=shown.map(([i,b])=>`<tr data-i="${i}" class="${i===index?"sel":""}"><td><button class="link" aria-label="Inspect ${when(b.start)}">${when(b.start)}–${when(b.end)}</button></td><td>${b.request?"Request":actionNames[b.action]}</td><td>${ratio(peak(b.corrected))}</td><td class="${low(b)?"loss":""}">${number(b.quality)}</td><td>${count(b.permitted)}</td><td>${sec(b.occupied/50)}</td><td>${count(b.abstained)} / ${count(b.late)}</td><td>${signed(b.harm_delta)}</td></tr>`);
  $("log").innerHTML=lines.length?table(["Elapsed","Decision","Peak drift","R²","Scored bins","Calibration","Lost / late","Next ΔR²"],lines,"Inspected windows")+
  `<div class="row pages"><button id="backPage" ${!start?"disabled":""}>Earlier</button><small>${start+1}–${start+shown.length} of ${count(list.length)} windows</small><button id="nextPage" ${start+shown.length===list.length?"disabled":""}>Later</button></div>`+
  '<p class="desc">Peak drift uses corrected signals. Next ΔR² compares the changed mapping with keeping the previous one. A dash means no change or insufficient support.'+harmScope()+'</p>':
    message(filter==="paid"?"No calibration intervals in this replay.":"No missed drops in this replay.");
  if(lines.length) {
    $("backPage").onclick=()=>move(list[Math.max(0,start-4)][0]);
    $("nextPage").onclick=()=>move(list[Math.min(list.length-1,start+10)][0]);
  }
  document.querySelectorAll("[data-filter]").forEach(el=>mark(el,el.dataset.filter===filter));
}
function move(i) { pause();focusWindow(i); }
function pause() {
  if(timer) clearInterval(timer);
  timer=null;
  $("play").setAttribute("aria-label","Play");
  $("play").title="Play at ten seconds per step";
  $("play").querySelector("path").setAttribute("d","M6 4L20 12L6 20Z");
}
function toggle() {
  if(timer) return pause();
  if(index===blocks.length-1) focusWindow(0);
  $("play").setAttribute("aria-label","Pause");
  $("play").title="Pause";
  $("play").querySelector("path").setAttribute("d","M6 4H10V20H6ZM14 4H18V20H14Z");
  timer=setInterval(()=>{focusWindow(index+1);if(index===blocks.length-1)pause()},850);
}
function draw() {
  if(active!=="trace"||!blocks?.length)return;
  const chart=$("chart");
  const extreme=Math.abs(qualityFloor())>9999||blocks.some(v=>Math.abs(v.quality)>9999);
  const w=Math.max(240,Math.floor(chart.clientWidth)),left=extreme?74:48,right=w-12,small=w<440;
  const first=zoom?Math.min(blocks.length-12,Math.max(index-6,0)):0;
  const last=zoom?Math.min(first+12,blocks.length):blocks.length;
  const slice=blocks.slice(first,last),a=slice[0].start,b=slice.at(-1).end;
  const px=t=>left+(t-a)/(b-a)*(right-left);
  const mid=v=>px((v.start+v.end)/2);
  const x=mid(blocks[index]);
  const line=(x1,y1,x2,y2,stroke,dashed=false)=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" ${dashed?'stroke-dasharray="4 4"':""}/>`;
  const label=(x,y,text,anchor="start",cls="")=>`<text x="${x}" y="${y}" text-anchor="${anchor}" class="${cls}">${text}</text>`;
  const axis=small?212:274,end=axis-20,base=small?128:164;
  let svg="";
  for(const v of slice){
    if(v.occupied)svg+=`<rect x="${px(v.start)}" y="24" width="${px(v.end)-px(v.start)}" height="${end-28}" fill="#ffffff" opacity=".06"/>`;
    if(missed(v))svg+=line(mid(v),end-4,mid(v),end+2,"#ef7888");
  }
  function track(top,source,ref,title,color){
    const h=small?58:84;
    const vals=slice.map(source).filter(Number.isFinite);
    const min=Math.min(0,ref,...vals),max=Math.max(0,ref,...vals);
    const power=10**Math.floor(Math.log10(Math.max(.01,(max-min)/3)));
    const size=[1,2,2.5,5,10].find(t=>t*power>=(max-min)/3)*power;
    const lo=Math.floor(min/size)*size,hi=Math.ceil(max/size+.001)*size;
    const py=v=>top+h-(v-lo)/(hi-lo)*h;
    svg+=label(0,top-14,title,"start","legend");
    svg+=label(right,top-14,source===corrected?"Limit 1.00×":"Floor "+number(ref),"end");
    for(let i=0;i<=Math.round((hi-lo)/size);i++){
      const v=lo+i*size;
      svg+=line(left,py(v),right,py(v),"#303035");
      svg+=label(left-9,py(v)+4,number(v,size<.1?2:size<1?(size===.25?2:1):0),"end","scale");
    }
    svg+=line(left,py(ref),right,py(ref),"#858892",true);
    let path="",drawing=false;
    for(let j=0;j<slice.length;j++){
      const v=slice[j],value=source(v);
      if(value==null){drawing=false;continue}
      const isolated=!drawing&&(j===slice.length-1||source(slice[j+1])==null);
      if(isolated)svg+=line(px(v.start)+.5,py(value),px(v.end)-.5,py(value),color);
      else path+=(drawing?" L ":" M ")+mid(v)+" "+py(value);
      drawing=!isolated;
    }
    if(!vals.length)svg+=label((right+left)/2,top+h/2,"No estimates in this range","middle");
    svg+=`<path d="${path}" fill="none" stroke="${color}" stroke-width="1.65" stroke-linejoin="round"/>`;
    const val=source(blocks[index]);
    if(val!=null)svg+=`<circle cx="${x}" cy="${py(val)}" r="4" fill="${color}" stroke="#131217" stroke-width="1.5"/>`;
  }
  const corrected=v=>peak(v.corrected);
  if(policy!=="spint")track(32,corrected,1,"Corrected drift","#64a9f3");
  else {
    svg+=label(0,18,"Context refreshes","start","legend");
    svg+=label(right,18,"10 s each","end");
    for(const v of slice)if(v.action==="context")svg+=line(mid(v),56,mid(v),96,"#64a9f3");
  }
  track(base,v=>v.quality,qualityFloor(),"Retrospective R²","#f2f2f3");
  const ticks=small?3:5;
  for(let j=0;j<ticks;j++){
    const moment=a+(b-a)*j/(ticks-1);
    svg+=label(px(moment),axis,when(moment),j===ticks-1?"end":j?"middle":"start","scale");
  }
  svg+=line(x,26,x,end,"#64a9f3");
  chart.innerHTML=`<svg viewBox="0 0 ${w} ${axis+8}" role="img" aria-label="Drift relative to its limit and retrospective R squared over elapsed time"><title>${when(a)} to ${when(b)}. Cursor at ${when(blocks[index].end)}</title>${svg}</svg><div class="chartnote"><span>${stats.calibration_s?'Shading marks calibration':'No calibration requested'}</span><span>${slice.some(missed)?'<i></i> Missed drop':'Elapsed time'}</span></div>`;
  chart.onclick=e=>{
    const fraction=Math.min(1,Math.max(0,(e.clientX-chart.getBoundingClientRect().left-left)/(right-left)));
    const t=a+fraction*(b-a);
    move(blocks.findIndex(v=>v.end>t)===-1?last-1:Math.min(last-1,blocks.findIndex(v=>v.end>t)));
  };
}
function compare(){
  const rows=report.results.filter(s=>s.run===run&&s.fault===fault).sort((a,b)=>(b.r2??-Infinity)-(a.r2??-Infinity));
  const items=rows.map(s=>{
    const ok=!!pack.windows[[run,fault,s.policy].join("/")];
    const title=ok?`<button class="link" title="Inspect windows" data-open="${s.policy}">${policyTitle(s.policy)} ↗</button>`:policyTitle(s.policy);
    const bounds=s.interval?.r2;
    return `<tr ${ok?'data-policy="'+s.policy+'"':""} class="${s.policy===policy?"sel":""}"><td>${title}</td><td>${number(s.r2)}</td><td>${bounds?bounds.map(t=>number(t)).join(" to "):"—"}</td><td>${sec(s.calibration_s)}</td><td>${sec(s.downtime_s)}</td><td>${percent(s.service)}</td><td>${number(s.latency_ms.p99)}</td><td>${count(s.harmful)} / ${count(s.updates-s.unknown)}</td><td>${number(s.cost_s,1)}</td></tr>`;
  });
  $("compare").innerHTML=`<div class="lead"><h2>${rows.length} policies on ${calDate(run)} · ${faults[fault]}</h2></div>`+
    table(["Policy","R²","95% block range","Charged","Downtime","Service","p99 ms","Harm / known","Cost, s"],items,"Comparison of the selected run")+
    '<div class="prose"><p>Rows use all permitted bins, including calibration. Missing outputs receive the training intercept. An arrow opens a window timeline. A dash denotes insufficient support for an interval.</p><p>Harm counts a decline greater than 0.02 R² on the following full window. Unknown comparisons stay outside the denominator.'+harmScope()+' Cost adds charged seconds, unavailable seconds, CPU seconds and recording duration times normalized squared error.</p></div>';
}
function ledger(){
  const items=stats.ledger.map((s,i)=>{
    const label=statuses[s.status];
    const k=blocks.findIndex(b=>b.start===s.start);
    const dateCell=k>=0?`<button class="link">${when(s.start)} ↗</button>`:when(s.start);
    return `<tr ${k>=0?'data-i="'+k+'"':""}><td>${dateCell}</td><td>${sec(s.charged_s)}</td><td>${sec(s.observed/50)}</td><td>${count(s.fit_labels)}</td><td>${count(s.audit_labels)}</td><td>${ratio(s.audit_ratio)}</td><td>${label}</td><td>${s.reason}</td></tr>`;
  });
  const tableHTML=items.length?table(["Start","Charged","Occupied","First half","Second half","Error ratio","Disposition","Reason"],items,"Calibration ledger"):message("No paid interval was requested by this policy.");
  $("ledger").innerHTML=`<div class="lead"><h2>${policyTitle(policy)} · ${calDate(run)}</h2></div><div class="ledger-totals">${row("Requests",count(stats.requests))}${row("Charged",sec(stats.calibration_s))}${row("Occupied",sec(stats.occupied_s))}${row("Labels",count(stats.labels))}</div>${tableHTML}
  <div class="prose"><p>Each request costs 20 s, including failed or interrupted requests. The two halves count released target vectors. Only the guarded policies use the second half as an audit. The error ratio compares the proposed and prior mappings on that audit.</p>
  <p>Unfilled reservation time was ${sec(stats.unfilled_s)}. The late request filter excluded ${count(stats.request_late_bins)} bins. Total downtime includes unavailable service during calibration and missed outputs without double counting.</p></div>`;
}
function source(){
  const file=pack.assets[run],r=report.test.find(v=>v.run===run),receipt=receiptForSelection();
  const cp=pack.checkpoint||receipt;
  const names=stats.family==="spint"?["spint.npz"]:stats.family==="mlp"?["decoder.npz","mlp.npz"]:["decoder.npz"];
  const modelLinks=names.map(n=>`${n} · SHA-256<br><code>${cp.files[n]}</code>`).join("<br>");
  const external=isCursor();
  const credits=external?"M. G. Perich, L. E. Miller, M. Azabou and E. L. Dyer":cohort==="m2"?"S. R. Nason-Tomaszewski, M. J. Mender and C. Chestek":"A. G. Rouse and M. H. Schieber";
  const protocol=report.stage==="feedback"?"feedback-plan":report.stage==="handoff"?"handoff-plan":report.stage==="dose"?"dose-plan":report.stage==="guard"?"packet-plan":report.stage==="transfer"?"transfer-plan":external?"external-plan":report.stage==="paired"?"startup-plan":"lock";
  const detail=report.stage==="feedback"?"<p>These seven policies share the same clipped transformation. Each capped request has room for 50 fit and 25 audit vectors. The base mapping refreshes on the same clock even after a rollback.</p>":report.stage==="handoff"?"<p>Three label-free policies share the same network. First-boundary harm uses the last startup scale and clipping. Hold freezes that rule for ten seconds. Continue keeps clipping with running moments and no alignment.</p>":report.stage==="dose"?"<p>Each paid request reserves 20 s. Feedback is capped at 50 fit and 25 audit labels. Compare a drift trigger with the earliest allowed scheduled start. Only these two policies have window traces.</p>":report.stage==="guard"?"<p>The input check is exploratory. When 5% or more channels exceed a conservative training range together, replace those counts by their rounded training means. The M2 target-clock check uses the preceding packet and counts a first-bin abstention.</p>":external?`<p>${count(report.source_audit[run].active_electrodes)} electrodes carried spikes. CO is center-out and RT is random target. Only unique recorded velocity samples at the ends of 20 ms bins inside trials were scored.</p>`:
    report.stage==="paired"?"<p>Every arm uses the same startup MLP. During the first ten seconds it uses only preceding observations to adjust the next input.</p>":"";
  $("source").innerHTML=`<div class="lead"><h2>${calDate(run)} · ${animalNames[cohort]}</h2></div>
  <div class="panes"><article class="prose"><h3>Recorded inputs</h3>
  <p>${link("https://dandiarchive.org/dandiset/"+pack.source+(external?"/0.250122.1735":"/draft"),"DANDI "+pack.source)} · CC BY 4.0<br>
  ${credits} · One macaque</p>${detail}
  <p>${count(r.channels)} channels, ${count(r.dimensions)} outputs, ${count(r.bins)} replayed bins, ${count(r.permitted)} scored. The elapsed clock starts after ${count(r.prefix_bins)} excluded prefix bins.</p>
  <p>Checkpoint training dates<br>${report.train.map(s=>calDate(s.run)).join(", ")}</p>
  <p>Input SHA-256<br><code>${file.sha256}</code></p>
  <p>${modelLinks}</p>
  <p>${link(repo+"/tree/evidence/"+receipt.run,"Public evidence")} · ${link(repo+"/tree/evidence/"+cp.run,"Weights")} · ${link(repo+"/tree/"+receipt.code,"Source commit")}</p></article>
  <article class="prose"><h3>What the cursor means</h3><p>Each 10 s window covers 500 input bins. Decisions apply after the last prediction in that window. The three drift ratios compare observations with first-date pilot limits. A zero-floor display affects retrospective flags alone. Exports retain the measured outcomes under the original pilot rule. Corrected ratios use earlier running moments.</p>
  <p>A missed drop is a scored window with corrected ratios at or below 1 and R² below ${number(qualityFloor())}. R² uses retrospective labels. A window with fewer than 50 permitted bins or insufficient variance is unscored.</p>
  <p>${cohort==="m2"?"FALCON timestamps mark bin starts. The corresponding packet is complete 20 ms later. The separate target-clock check uses the previous bin.":"Spikes are binned up to the recorded target timestamp."}</p>
  <p>Paid replay assumes prior archived labels become available after a withholding interval. The archive contains offline processing, so target availability in real time is unknown. Blind comparisons withhold every test label.</p>
  <p>All values summarize recorded replay. ${external?"This comparison uses recorded inputs only.":"The injected conditions are separate simulations."} This viewer contains no raw counts, sample predictions or target vectors.</p>
  <p>${link(repo+"/blob/main/docs/"+protocol+".md","Study protocol")} · ${link(repo+"/blob/main/viewer/OFL.txt","Public Sans license")}</p></article></div>`;
}
function attach(){
  $("toggleFloor").onclick=()=>{
    filter="all";
    choose({floorCheck:!floorCheck,index});
  };
  $("prev").onclick=()=>move(index-1);
  $("next").onclick=()=>move(index+1);
  $("cursor").oninput=e=>move(Number(e.target.value));
  $("play").onclick=toggle;
  $("nextMiss").onclick=()=>{
    const i=blocks.findIndex((v,j)=>j>index&&missed(v));
    move(i<0?blocks.findIndex(missed):i);
  };
  $("wide").onclick=()=>{zoom=false;focusWindow(index)};
  $("detail").onclick=()=>{zoom=true;focusWindow(index)};
  for(const [key,id] of [["run","recording"],["fault","fault"],["policy","policy"]])
    $(id).onchange=e=>{filter="all";choose({[key]:e.target.value})};
  document.addEventListener("click",e=>{
    const el=e.target.closest("[data-view],[data-cohort],[data-i],[data-policy],[data-filter]");
    if(!el)return;
    const d=el.dataset;
    if(d.view)show(d.view);
    if(d.cohort){filter="all";choose({cohort:d.cohort})}
    if(d.i!=null){index=Number(d.i);if(active!=="trace"){show("trace");window.scrollTo(0,0)}else move(index)}
    if(d.policy){filter="all";choose({policy:d.policy,view:"trace"});window.scrollTo(0,0)}
    if(d.filter){filter=d.filter;renderLog()}
  });
  document.addEventListener("keydown",e=>{
    if(active!=="trace"||e.altKey||e.ctrlKey||e.metaKey||e.target.matches("input,select,button,a"))return;
    if(e.key==="ArrowRight")move(index+1);
    else if(e.key==="ArrowLeft")move(index-1);
    else if(e.key===" ")toggle();else return;
    e.preventDefault();
  });
  $("save").onclick=()=>{
    const json=JSON.stringify({receipt:receiptForSelection(),checkpoint:pack.checkpoint||receiptForSelection(),asset:pack.assets[run],thresholds:report.thresholds,displayFloor:qualityFloor(),
      outcome:stats,windows:blocks},null,2);
    const url=URL.createObjectURL(new Blob([json],{type:"application/json"}));
    const item=document.createElement("a");
    item.href=url;item.download=[cohort,run,fault,policy].join("-")+".json";item.click();
    setTimeout(()=>URL.revokeObjectURL(url),5000);
  };
  window.addEventListener("resize",()=>{if(blocks)draw()});
}
async function start(){
  const payload=atob($("payload").textContent.trim());
  const bytes=new Uint8Array(payload.length);
  for(let i=0;i<bytes.length;i++)bytes[i]=payload.charCodeAt(i);
  const source=new Blob([bytes]).stream();
  const response=new Response(source.pipeThrough(new DecompressionStream("gzip")));
  data=await response.json();
  const [c,r,f,p,i,v,mode]=location.hash.slice(1).split("/");
  await document.fonts.ready;
  attach();
  choose({cohort:c,run:r,fault:f,policy:p,index:parseInt(i,10),view:v,floorCheck:mode==="zero"});
  $("status").hidden=true;
  const label={feedback:"Clipped MLP · Feedback schedules",handoff:"Startup · First transition",dose:"Calibration timing · Capped labels",transfer:"Cursor velocity · Startup comparison",guard:"Packet and timing checks",trial:"Development rehearsal",paired:"Startup MLP · Exploratory",reaching:"Cursor velocity · External validation"}[report.stage];
  if(label){
    document.querySelector(".crumb").textContent="NeuroRelay / "+label;
    document.title="NeuroRelay · "+label;
  }
}
start().catch(error=>{
  $("status").textContent="Could not read the bundled results. Open the complete HTML file in a current browser.";
  $("status").hidden=false;console.error(error);
});
