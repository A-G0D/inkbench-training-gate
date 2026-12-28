"use strict";
const $ = id => document.getElementById(id);
const put = (id, text) => $(id).textContent = text;
const el = (tag,text="") => { const n=document.createElement(tag); n.textContent=text; return n };
const pct = n => (n*100).toFixed(2)+"%";
const names = {clean:"Clean", tilt12:"Tilt ±12°", tilt24:"Tilt ±24°", mask:"Center mask"};
const recipes = {plain:"Baseline", expanded:"Augmented"};
let state, pairs, pairPos, view, cases, casePos, cell, epoch=0;
const path = action => "/"+action+"/"+state.audit.dataset;
const result = () => state.report.results[view];

function error(e) {
  $("error").hidden=false;
  put("error",e.message);
  $("error").scrollIntoView();
}
async function request(url, body="") {
  const response = await fetch(url,{method:"POST",headers:{"X-Inkbench":"1"},body});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error||"Could not complete the operation.");
  return data;
}
async function work(msg,url,body) {
  $("error").hidden=true;
  put("activity",msg);
  $("busy").showModal();
  try {
    state = await request(url,body);
    $("digits").replaceChildren(...state.preview.map((src,i)=>{
      const img=new Image();img.alt="Digit "+i;img.src=src;return img;
    }));
    document.querySelectorAll(".identity").forEach(n=>n.textContent=state.meta ?
      state.meta.name+"　·　"+state.meta.side+" × "+state.meta.side+" px　·　"+state.audit.dataset.slice(0,12) : "");
    $("auditTab").disabled=!state.audit;
    $("runTab").disabled=!state.report;
    show(state.report?"run":state.audit?"audit":"data");
  } catch(e){ error(e) }
  finally { $("busy").close() }
}
function show(id){
  epoch++;
  for(const page of ["data","audit","run"]){
    $(page).hidden=page!==id;
    $(page+"Tab").classList.toggle("active",page===id);
  }
  if(id==="audit") audit();
  if(id==="run") compare("clean");
  window.scrollTo(0,0);
}
for(const page of ["data","audit","run"]) $(page+"Tab").onclick=()=>show(page);
$("busy").oncancel=e=>e.preventDefault();
$("sample").onclick=()=>work("Checking split overlap…","/sample");
$("file").onchange=e=>{
  const file=e.target.files[0];e.target.value="";
  if(file) work("Reading images and checking splits…","/import",file);
};
$("train").onclick=()=>work("Fitting both models and scoring test images…",path("fit"),"quarantine");
function audit(){
  const a=state.audit;
  const header=(id,cols)=>$(id).replaceChildren(...cols.map(x=>el("b",x)));
  header("splits",["Split","Imported","Excluded","Kept"]);
  header("balance",["Digit",0,1,2,3,4,5,6,7,8,9]);
  for(const s of ["train","val","test"]){
    const row=a.counts[s];
    if(!row) continue;
    $("splits").append(...[s,row.total,row.total-row.kept,row.kept].map(x=>el("span",x)));
    $("balance").append(...[s,...row.histogram].map(x=>el("span",x)));
  }
  put("source",[state.meta.split,state.meta.credit,state.meta.source,state.meta.license].join(" · "));
  const cross=a.issues.filter(i=>i.excluded).length;
  put("policy",cross+" cross-split "+(cross===1?"link. ":"links. ")+a.excluded.length+
    (a.excluded.length===1?" row excluded":" rows excluded")+" across training and validation. Test rows always stay. Similarity can flag distinct handwriting.");
  put("blocked",a.blockers.join(" · "));
  $("train").disabled=!!a.blockers.length;
  put("train",a.blockers.length?"Training blocked":a.excluded.length?"Quarantine & train　→":"Train both models　→");
  put("probe","Hamming distance ≤ "+a.radius+" bits. "+(a.windows?
    a.windows+" hash windows per frame. Region queries "+a.regions.queries+
    " · Extra matches "+a.regions.added+". Lime outlines show the tested crop."+
    (a.regions.large_trim.queries?" Large trims added "+a.regions.large_trim.added+
    " matches. Queries at the search limit "+a.regions.large_trim.capped+" / "+a.regions.large_trim.queries+".":""):"Whole frames only. Crop probes need at least 32 × 32 pixels."));
  $("match").value=cross?"cross":"all";
  matchFilter();
}
function matchFilter(){
  const m=$("match").value;
  pairs=state.audit.issues.map((x,i)=>({...x,i})).filter(x=>
    m==="all"||(m==="trim"&&x.region?.method==="large-trim")||(m==="regions"&&x.region)||(m==="cross"&&x.excluded)||x.kind===m||(m==="group"&&x.group));
  pairs.sort((a,b)=>Number(b.kind==="crop")-Number(a.kind==="crop"));
  pairPos=0;drawPair();
}
function pager(kind,pos,n){
  put(kind.toLowerCase()+"No",n?(pos+1)+" / "+n:"0 / 0");
  $("prev"+kind).disabled=pos===0;
  $("next"+kind).disabled=pos+1>=n;
}
function figure(src,caption,detail,insets){
  const fig=el("figure"),img=new Image();
  img.alt=caption+" "+detail;
  if(insets){
    const c=el("canvas");c.width=c.height=320;
    img.onload=()=>{
      const ctx=c.getContext("2d");ctx.imageSmoothingEnabled=false;
      ctx.drawImage(img,0,0,320,320);
      const [l,t,r,b]=insets.map(v=>Math.round(32*v/100)*10);
      ctx.strokeStyle="#ceff59";ctx.lineWidth=4;
      ctx.strokeRect(l,t,320-l-r,320-t-b);
    };
    fig.append(c);
  }else fig.append(img);
  img.src=src;
  fig.append(el("b",caption),el("figcaption",detail));return fig;
}
async function drawPair(){
  const ticket=++epoch,p=pairs[pairPos];
  pager("Pair",pairPos,pairs.length);
  $("pairs").replaceChildren();
  put("kind",p?.region?.method==="large-trim"?"LARGE TRIM · EXACT RENDER":p?.region?"REGION · "+p.region.votes+"/4":p?p.kind.toUpperCase()+(p.distance===null?"":" · "+p.distance+" bits"):"No matches");
  put("explain",p?(p.excluded?"Quarantine "+p.excluded+".":"Same split. Advisory only.")+
    (p.region?" Crop box [left, top, right, bottom] "+p.region.box.join(", ")+
    " px. "+p.region.filter+" resize. Mean absolute error "+p.region.mae.toFixed(2)+" / 255.":
    p.insets?" Insets (left, top, right, bottom) "+p.insets.join(" / ")+"%.":"")+
    (p.group?" Shared group.":""):"Choose another filter to see more pairs.");
  if(!p)return;
  try{
    const data=await request(path("pair")+"/"+p.i);
    if(ticket!==epoch)return;
    $("pairs").replaceChildren(...data.map((d,i)=>{
      if(i===2)return figure(d.png,"Recreated","from "+p.source);
      const key=i?p.b:p.a;
      return figure(d.png,key,"Digit "+d.label,key===p.source?p.insets:null);
    }));
  }catch(e){ error(e) }
}
$("match").onchange=matchFilter;
$("prevPair").onclick=()=>{pairPos--;drawPair()};
$("nextPair").onclick=()=>{pairPos++;drawPair()};

function compare(condition){
  view=condition;
  const r=state.report;
  $("export").href=path("export");
  put("validation",r.val.length?"Clean validation · Baseline "+pct(r.models.plain.validation.accuracy)+
    " · Augmented "+pct(r.models.expanded.validation.accuracy):"No validation split supplied");
  const h=el("div");
  for(const label of ["Condition","Baseline","Augmented","Δ points"]) h.append(el("b",label));
  $("scores").replaceChildren(h);
  for(const [v,label] of Object.entries(names)){
    const row=el("button"),scores=r.results[v];
    row.classList.toggle("selected",v===view);row.setAttribute("aria-pressed",v===view);
    row.append(el("b",label));
    for(const k of Object.keys(recipes)){
      const n=scores[k].accuracy,m=el("meter"),s=el("span");
      m.value=n;m.className=k==="plain"?"":"aug";m.setAttribute("aria-label",recipes[k]);
      s.append(m,pct(n));row.append(s);
    }
    const diff=(scores.expanded.accuracy-scores.plain.accuracy)*100;
    row.append(el("b",(diff>0?"+":"")+diff.toFixed(2)));
    row.onclick=()=>compare(v);$("scores").append(row);
  }
  const pair=result().paired;
  put("effect",names[view]+" · "+r.test.length+" test rows. Adding ±18° training copies fixed "+
      pair.gained+" predictions and broke "+pair.lost+". Select a condition to review cases.");
  $("filter").value="errors";resetCell();
}
function resetCell(){
  cell=null;$("cell").disabled=true;put("cell","Matrix cell");
  if($("filter").value==="cell")$("filter").value="errors";
  matrix();selectCases();
}
function matrix(){
  const panel=$("matrix"),scores=result()[$("model").value];
  panel.replaceChildren(el("b",""));
  for(let i=0;i<10;i++)panel.append(el("b",i));
  scores.matrix.forEach((row,y)=>{
    panel.append(el("b",y));
    row.forEach((n,x)=>{
      const b=el("button",n||"·");b.disabled=!n;
      b.setAttribute("aria-label","True "+y+", predicted "+x+", count "+n);
      if(n)b.className=x===y?"hit":n>=10?"high":"miss";
      if(cell&&cell[0]===y&&cell[1]===x)b.classList.add("chosen");
      b.onclick=()=>{
        cell=[y,x];$("cell").disabled=false;put("cell",y+" → "+x);
        $("filter").value="cell";matrix();selectCases();
      };
      panel.append(b);
    });
  });
}
function selectCases(){
  const filter=$("filter").value,k=$("model").value,r=state.report;
  cases=[];
  r.labels.forEach((y,i)=>{
    const pred=result()[k].predictions[i], wrong=pred!==y;
    const p=result().plain.predictions[i]===y,a=result().expanded.predictions[i]===y;
    if(filter==="all"||(filter==="errors"&&wrong)||(filter==="new"&&wrong&&r.results.clean[k].predictions[i]===y)||
       (filter==="gains"&&!p&&a)||(filter==="losses"&&p&&!a)||(filter==="cell"&&cell[0]===y&&cell[1]===pred))cases.push(i);
  });
  casePos=0;drawCase();
}
async function drawCase(){
  const ticket=++epoch,i=cases[casePos],r=state.report;
  pager("Case",casePos,cases.length);
  $("csv").disabled=!cases.length;
  $("cases").replaceChildren();
  put("truth",cases.length?r.test[i]+" · True digit "+r.labels[i]:"No cases");
  put("caseNote",cases.length?"The last two tiles show each classifier’s nearest training image. The angle identifies the training copy.":"Try another selection or condition.");
  if(!cases.length)return;
  try{
    const d=await request(path("case")+"/"+view+"/"+i);
    if(ticket!==epoch)return;
    $("cases").append(figure(d.clean,"Original",r.test[i]),figure(d.view,"Input",names[view]));
    for(const [k,label] of Object.entries(recipes))
      $("cases").append(figure(d[k].png,label+" → "+result()[k].predictions[i],d[k].key+" · "+d[k].angle+"°"));
  }catch(e){ error(e) }
}
$("model").onchange=resetCell;
$("filter").onchange=resetCell;
$("prevCase").onclick=()=>{casePos--;drawCase()};
$("nextCase").onclick=()=>{casePos++;drawCase()};
$("csv").onclick=()=>{
  const r=state.report;
  const lines=["dataset_sha256,condition,test_id,true,baseline,augmented",...cases.map(i=>
    [r.dataset,view,r.test[i],r.labels[i],result().plain.predictions[i],result().expanded.predictions[i]].join(","))];
  const a=el("a");a.href=URL.createObjectURL(new Blob([lines.join("\n")+"\n"],{type:"text/csv"}));
  a.download="inkbench-"+view+".csv";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000);
};
work("Loading session…","/state");
