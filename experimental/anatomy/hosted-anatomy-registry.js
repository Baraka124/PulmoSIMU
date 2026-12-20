/* LL.01–05: reference ontology and case-bound published anatomy evidence.
 * Reference entries are not patient-specific geometry or detected branches.
 * No generated anatomy, measurements, or clinical validation. */
(function(root,factory){const api=factory();if(typeof module==="object"&&module.exports)module.exports=api;else root.PulmoAnatomyRegistry=api;})(globalThis,function(){
"use strict";
const VERSION="LL-PHASE1/1",RECONSTRUCTED="RECONSTRUCTED",REFERENCE="REFERENCE",MODELED="MODELED",UNRESOLVED="UNRESOLVED";
const refs=Object.freeze({
 vascular:{label:"Kandathil & Chamarthy, Pulmonary vascular anatomy & anatomical variants (2018)",url:"https://pmc.ncbi.nlm.nih.gov/articles/PMC6039811/"},
 basal:{label:"Fine anatomical classification of the bronchi in left lower lobe (2025)",url:"https://pmc.ncbi.nlm.nih.gov/articles/PMC12263126/"},
 thorax:{label:"Anatomy, Thorax, Lungs — NCBI Bookshelf",url:"https://www.ncbi.nlm.nih.gov/books/NBK470197/"},
 bronchial:{label:"Anatomy, Thorax, Bronchial — NCBI Bookshelf",url:"https://www.ncbi.nlm.nih.gov/books/NBK537353/"},
 pleura:{label:"Anatomy, Thorax, Pleurae — NCBI Bookshelf",url:"https://www.ncbi.nlm.nih.gov/books/NBK541079/"},
 acinus:{label:"Gas and Aerosol Mixing in the Acinus (2008)",url:"https://pmc.ncbi.nlm.nih.gov/articles/PMC3386788/"}
});
const lobes=[
 ["RUL","Right upper lobe","right-lung",3,[["1","Apical"],["2","Posterior"],["3","Anterior"]]],
 ["RML","Right middle lobe","right-lung",4,[["4","Lateral"],["5","Medial"]]],
 ["RLL","Right lower lobe","right-lung",5,[["6","Superior"],["7","Medial basal"],["8","Anterior basal"],["9","Lateral basal"],["10","Posterior basal"]]],
 ["LUL","Left upper lobe","left-lung",1,[["1+2","Apicoposterior","May divide into separate apical and posterior segments/bronchi."],["3","Anterior"],["4","Superior lingular"],["5","Inferior lingular"]]],
 ["LLL","Left lower lobe","left-lung",2,[["6","Superior"],["7+8","Anteromedial basal","Alternative conventions include LB8 anteromedial or separate LB7 and LB8; do not assume a common trunk."],["9","Lateral basal"],["10","Posterior basal"]]]
];
const layers=Object.freeze(["LUL","LLL","RUL","RML","RLL","airway","artery","vein"]);
const SOURCE=Object.freeze({airway:"airway.nii.gz",artery:"atlas/artery-mask.nii.gz",vein:"atlas/vein-mask.nii.gz",lobes:"lung-model/lobes.nii.gz"});
const labels={RECONSTRUCTED:"Reconstructed candidate",REFERENCE:"Reference only",MODELED:"Modeled estimate",UNRESOLVED:"Unresolved"};
const taxonomy=[];
function add(id,name,parent,system,kind,ref="thorax",note="",layer=null,variant="",aliases=[]){
 taxonomy.push(Object.freeze({id,name,parent,system,kind,reference:ref,note,layer,variant,aliases:Object.freeze(aliases)}));
}
add("parenchyma","Pulmonary parenchyma",null,"Parenchyma","group");
add("right-lung","Right lung","parenchyma","Parenchyma","organ");add("left-lung","Left lung","parenchyma","Parenchyma","organ");
for(const [id,name,parent,label,segments] of lobes){
 add(id,name,parent,"Parenchyma","lobe","vascular","Provider lobe mask is a candidate; an interface is not a directly detected fissure.",id);
 for(const [no,seg,variant] of segments){const side=id[0],code=side+"S"+no;add(code,code+" · "+seg,id,"Parenchyma","segment","vascular","Conventional bronchopulmonary territory; no named segment mask is established by geometric terminal assignment.",null,variant||"",[side+"B"+no,...(no.includes("+")?no.split("+").flatMap(n=>[side+"B"+n,side+"S"+n]):[])]);}
}
add("terminal-territories","Estimated airway terminal territories","parenchyma","Parenchyma","estimate","vascular","Native voxel assignment to airway endpoints is a geometric estimate, not named bronchopulmonary segments, ventilation or perfusion.");
add("fissures","Lobar interfaces and fissures","parenchyma","Parenchyma","structure","thorax","Shared label interfaces may be estimated; directly observed fissures are not individually segmented.");
add("right-oblique","Right oblique fissure","fissures","Parenchyma","structure");add("right-horizontal","Right horizontal fissure","fissures","Parenchyma","structure");add("left-oblique","Left oblique fissure","fissures","Parenchyma","structure");
add("airway","Tracheobronchial network",null,"Airways","network","bronchial","Aggregate mask evidence does not establish named central, segmental or subsegmental branches.","airway");
add("trachea","Trachea","airway","Airways","central","bronchial");add("carina","Main carina","trachea","Airways","landmark","bronchial");
add("right-main","Right main bronchus","carina","Airways","central","bronchial");add("left-main","Left main bronchus","carina","Airways","central","bronchial");
add("intermedius","Bronchus intermedius","right-main","Airways","central","bronchial");
for(const [id,name,parent,label,segments] of lobes){
 const side=id[0],br=id+"-bronchus",p=id==="RUL"?"right-main":side==="R"?"intermedius":"left-main";
 add(br,name+" bronchus",p,"Airways","lobar bronchus","bronchial");
 if(id==="LUL"){add("upper-division","Upper division",br,"Airways","division","bronchial");add("lingula","Lingular division",br,"Airways","division","bronchial","The lingula belongs to the left upper lobe.");}
 if(id.endsWith("LL"))add(id+"-basal","Basal bronchial trunk",br,"Airways","division","basal","Reference branching; individual origin and common trunks vary.");
 for(const [no,seg,variant] of segments){
  const code=side+"B"+no,branchParent=id==="LUL"?(["4","5"].includes(no)?"lingula":"upper-division"):id.endsWith("LL")&&no!=="6"?id+"-basal":br;
  add(code,code+" · "+seg,branchParent,"Airways","segmental bronchus",no==="7+8"?"basal":"vascular","Named branch is reference only until individually identified. Parent-child relationships are conventional, not inferred observations.",null,variant||"",[side+"S"+no,...(no.includes("+")?no.split("+").flatMap(n=>[side+"B"+n,side+"S"+n]):[])]);
  add(code+"-subsegmental",code+" · subsegmental branches",code,"Airways","subsegmental","basal","Branch counts and a/b/c nomenclature depend on anatomy. No subsegment identity or completeness is asserted.");
 }
}
add("bronchioles","Conducting bronchioles","airway","Airways","microstructure","acinus");
add("terminal-bronchioles","Terminal bronchioles","bronchioles","Airways","microstructure","acinus");
add("airway-wall","Airway wall","airway","Airways","tissue","bronchial","Mucosa, epithelium, smooth muscle, cartilage where present and glands are reference tissue features, not CT-resolved histology.");
add("artery","Pulmonary arterial network",null,"Pulmonary circulation","network","vascular","Aggregate pulmonary artery mask; no branch-level identity or blood flow inferred.","artery");
add("pulmonary-trunk","Pulmonary trunk","artery","Pulmonary circulation","vessel","vascular");
add("right-pa","Right pulmonary artery","pulmonary-trunk","Pulmonary circulation","vessel","vascular");
add("left-pa","Left pulmonary artery","pulmonary-trunk","Pulmonary circulation","vessel","vascular");
for(const [id,name,parent,label,segments] of lobes){
 add(id+"-arterial",name+" arterial supply",id[0]==="R"?"right-pa":"left-pa","Pulmonary circulation","vascular territory","vascular","Lobar/segmental supply pattern is variable; this is a reference grouping, not a detected vessel.");
 for(const [no,seg,v] of segments)add(id[0]+"A"+no,id[0]+"A"+no+" · "+seg,id+"-arterial","Pulmonary circulation","segmental arterial supply","vascular","Arterial nomenclature follows the supplied segment; actual branch count and origin vary.",null,v||"");
}
add("vein","Pulmonary venous network",null,"Pulmonary circulation","network","vascular","Aggregate pulmonary vein mask; venous drainage is distinct from the bronchial and arterial tree.","vein");
for(const [id,name] of [["RSPV","Right superior pulmonary vein"],["RIPV","Right inferior pulmonary vein"],["LSPV","Left superior pulmonary vein"],["LIPV","Left inferior pulmonary vein"]])add(id,name,"vein","Pulmonary circulation","vessel","vascular","Usual reference drainage; accessory veins and common ostia occur.");
add("intersegmental-veins","Intersegmental venous tributaries","vein","Pulmonary circulation","vessel class","vascular","Venous tributaries must not be assigned one-to-one from bronchial labels.");
add("pulmonary-capillaries","Alveolar capillary bed",null,"Pulmonary circulation","microstructure","acinus","Microscopic gas exchange network; no CT-derived capillary geometry.");
add("bronchial-circulation","Bronchial systemic circulation",null,"Bronchial circulation","group","bronchial","Distinct systemic nutrient circulation; not part of the pulmonary artery mask.");
add("bronchial-arteries","Bronchial arteries","bronchial-circulation","Bronchial circulation","vessel","bronchial");add("bronchial-veins","Bronchial veins","bronchial-circulation","Bronchial circulation","vessel","bronchial");
add("acinus","Acinar architecture",null,"Microarchitecture","group","acinus","Reference microscopic structures beyond routinely resolved clinical CT.");
add("respiratory-bronchioles","Respiratory bronchioles","acinus","Microarchitecture","microstructure","acinus");
add("alveolar-ducts","Alveolar ducts","respiratory-bronchioles","Microarchitecture","microstructure","acinus");
add("alveolar-sacs","Alveolar sacs","alveolar-ducts","Microarchitecture","microstructure","acinus");
add("alveoli","Alveoli","alveolar-sacs","Microarchitecture","microstructure","acinus");
add("blood-gas-barrier","Alveolar–capillary interface","alveoli","Microarchitecture","microstructure","acinus");
add("interstitium","Pulmonary interstitium","acinus","Microarchitecture","tissue","thorax");
add("lymphatics","Pulmonary lymphatic system",null,"Lymphatic and neural","group","bronchial");
for(const [id,name,parent] of [["superficial-lymph","Superficial subpleural plexus","lymphatics"],["deep-lymph","Deep peribronchovascular plexus","lymphatics"],["intrapulmonary-nodes","Intrapulmonary nodes","lymphatics"],["hilar-nodes","Hilar (bronchopulmonary) nodes","lymphatics"],["mediastinal-nodes","Tracheobronchial / mediastinal nodes","lymphatics"]])add(id,name,parent,"Lymphatic and neural","structure","bronchial");
add("innervation","Pulmonary autonomic innervation",null,"Lymphatic and neural","group","thorax");
add("pulmonary-plexus","Pulmonary plexus","innervation","Lymphatic and neural","structure","thorax");add("vagal","Vagal parasympathetic branches","pulmonary-plexus","Lymphatic and neural","structure","thorax");add("sympathetic","Sympathetic branches","pulmonary-plexus","Lymphatic and neural","structure","thorax");
add("thorax","Thoracic context",null,"Thoracic context","group","thorax","Inspect the original CT for context. No unsupported segmented geometry is generated.");
for(const [id,name,parent,ref] of [["visceral-pleura","Visceral pleura","thorax","pleura"],["parietal-pleura","Parietal pleura","thorax","pleura"],["pleural-space","Pleural space","thorax","pleura"],["diaphragm","Diaphragm","thorax","pleura"],["right-diaphragm","Right hemidiaphragm","diaphragm","pleura"],["left-diaphragm","Left hemidiaphragm","diaphragm","pleura"],["rib-cage","Rib cage and sternum","thorax","pleura"],["intercostals","Intercostal muscles","thorax","pleura"],["phrenic","Phrenic nerves","thorax","thorax"],["heart","Heart","thorax","thorax"],["right-ventricle","Right ventricle","heart","thorax"],["left-atrium","Left atrium","heart","thorax"],["hilum","Pulmonary hila","thorax","vascular"],["mediastinum","Mediastinum","thorax","thorax"]])add(id,name,parent,"Thoracic context","structure",ref,"Anatomical reference; not separately reconstructed by the present atlas.");
Object.freeze(taxonomy);
const map=new Map(taxonomy.map(x=>[x.id,x]));
const hash=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
function unique(inv,name){const all=inv.filter(x=>x.group==="anatomy"&&x.name===name);return all.length===1&&hash(all[0].sha256)&&Number.isSafeInteger(all[0].bytes)&&all[0].bytes>0?all[0]:null;}
function same(a,b){return !!a&&!!b&&a.sha256===b.sha256&&a.bytes===b.bytes&&hash(a.sha256)&&Number.isSafeInteger(a.bytes)&&a.bytes>0;}
function requireThat(ok,msg){if(!ok)throw Error(msg);}
function inventoryKey(id,ct,inv){
 // Bind every consumed anatomy artifact, including optional territory/vascular and
 // display evidence, to its exact scoped identity. Order-only changes are harmless.
 const relevant=new Set(["atlas/quality.json","atlas/surfaces/quality.json","atlas/surfaces/atlas.glb","atlas/surfaces/atlas-display.glb",...Object.values(SOURCE),"atlas/terminal-territories.nii.gz","atlas/network-graph.json","atlas/territories.json","atlas/vascular.json","atlas/morphometry-quality.json"]);
 return JSON.stringify([id||"",ct||"",...inv.filter(a=>a.group==="anatomy"&&relevant.has(a.name)).map(a=>[a.name,a.asset_id??null,a.sha256??null,a.bytes??null]).map(a=>JSON.stringify(a)).sort()]);
}
function referenceOnly(caseId=null,ct=null,reason="Case-specific geometry evidence not loaded."){
 return {schema:VERSION,caseId,ct,atlasSha:null,clinical_validation:false,clinical_navigation_allowed:false,reason,rows:taxonomy.map(n=>({...n,status:n.layer||n.kind==="estimate"?UNRESOLVED:REFERENCE,geometry:false,caseEvidence:null,reason:n.layer||n.kind==="estimate"?reason:"Reference anatomy · not individually localized in this case."}))};
}
function assess({caseId,ct,inventory,atlas,quality,atlasMeta,qualityMeta,manifest=null}){
 const result=referenceOnly(caseId,ct);
 requireThat(hash(ct)&&atlas?.schema==="pulmo.computational-atlas/1"&&atlas.ct_sha256===ct&&atlas.clinical_navigation_allowed===false&&atlas.clinical_validation===false&&atlas.review==="PENDING","Atlas identity or research status mismatch");
 const a=unique(inventory,"atlas/quality.json");requireThat(same(a,atlasMeta)&&(!manifest||same(a,manifest["atlas/quality.json"])),"Atlas publication identity mismatch");
 result.atlasSha=a.sha256;
 if(atlas.state==="BLOCKED"){result.reason="Atlas reconstruction is blocked; reference anatomy only.";return {...referenceOnly(caseId,ct,result.reason),atlasSha:a.sha256};}
 requireThat(["REVIEW_PENDING","PARTIAL_REVIEW_PENDING"].includes(atlas.state),"Unexpected atlas state");
 const q=unique(inventory,"atlas/surfaces/quality.json"),native=unique(inventory,"atlas/surfaces/atlas.glb");
 const published=(name,meta)=>same(atlas.assets?.[name],meta)&&(!manifest||same(manifest[name],meta));
 if(quality){requireThat(quality.schema==="pulmo.atlas-surfaces/1"&&quality.ct_sha256===ct&&quality.clinical_navigation_allowed===false&&same(q,qualityMeta)&&published(q.name,q),"Surface quality identity mismatch");}
 for(const row of result.rows){
  if(row.kind==="estimate"){
   const t=unique(inventory,"atlas/terminal-territories.nii.gz"),r=atlas.stages?.["R4.3"];
   if(t&&published(t.name,t)&&r?.territory_state==="ESTIMATED_REVIEW_PENDING"&&Number.isSafeInteger(r.assigned_voxels)&&r.assigned_voxels>0){row.status=MODELED;row.reason="Published geometric terminal assignment; named segments remain unlocalized.";row.caseEvidence={artifact:t.name,sha256:t.sha256,assigned_voxels:r.assigned_voxels,unassigned_voxels:r.unassigned_voxels,review:"PENDING"};}
   continue;
  }
  if(!row.layer)continue;
  const name=row.layer,sourceKey=layers.slice(0,5).includes(name)?"lobes":name,source=atlas.sources?.[sourceKey],mask=unique(inventory,SOURCE[sourceKey]),layer=quality?.layers?.[name],stage=atlas.stages?.["R4.6"]?.layers?.[name];
  if(!source||source.state!=="AVAILABLE"||source.path!==SOURCE[sourceKey]||!mask||source.sha256!==mask.sha256||(manifest&&!same(mask,manifest[mask.name]))||(sourceKey==="artery"||sourceKey==="vein")&&!published(mask.name,mask)){row.reason="Source mask unavailable, blocked, or not bound to the current atlas.";continue;}
  if(!layer){row.reason="Source mask listed, but no verified layer-specific audit.";continue;}
  const expectedLabel=lobes.find(l=>l[0]===name)?.[3]??null;
  if(layer.source_mask_sha256!==mask.sha256||layer.source_label!==expectedLabel){row.reason="Layer source identity or label mismatch.";continue;}
  if(!Number.isSafeInteger(layer.source_voxels)||layer.source_voxels<=0){row.reason="No positive source voxels reported for this structure.";continue;}
  row.status=RECONSTRUCTED;row.geometry=!!(native&&published(native.name,native)&&quality.glb==="atlas.glb"&&quality.glb_units==="m"&&layer.state==="SURFACE_REVIEW_PENDING"&&stage?.state==="SURFACE_REVIEW_PENDING"&&Number.isSafeInteger(layer.faces)&&layer.faces>0);
  row.reason=row.geometry?"Source mask and native surface audit published; expert review pending.":"Source mask candidate present; native surface not available or not verified.";
  const spacing=atlas.voxel_to_ras_mm;let voxelMl=null;if(Array.isArray(spacing)&&spacing.length===4&&spacing.every(r=>Array.isArray(r)&&r.length===4&&r.every(Number.isFinite))){const [[x,y,z],[u,v,w],[p,b,c]]=spacing;const det=x*(v*c-w*b)-y*(u*c-w*p)+z*(u*b-v*p);if(Number.isFinite(det)&&Math.abs(det)>0)voxelMl=Math.abs(det)/1000;}
  row.caseEvidence={artifact:mask.name,sha256:mask.sha256,source_voxels:layer.source_voxels,mask_volume_ml:voxelMl===null?null:voxelMl*layer.source_voxels,native_triangles:row.geometry?layer.faces:null,surface_state:layer.state,review:"PENDING",native_surface_sha256:row.geometry?native.sha256:null};
  const graph=unique(inventory,"atlas/network-graph.json"),n=atlas.stages?.["R4.5"]?.networks?.[name];
  if(graph&&published(graph.name,graph)&&n){row.caseEvidence.graph_artifact=graph.name;row.caseEvidence.graph_sha256=graph.sha256;for(const k of ["nodes","edges","branches","graph_components","tile_count","total_branch_length_mm"])if(Number.isFinite(n[k])&&n[k]>=0)row.caseEvidence["reported_"+k]=n[k];row.caseEvidence.graph_state=n.state;row.caseEvidence.naming="Anonymous source graph; named branches not established";}

 }
 result.reason="Case-bound publication metadata verified; no named branches or microscopic structures inferred.";
 return result;
}
function coverage(report){const slots=report.rows.filter(r=>r.layer);return {total:layers.length,reconstructed:slots.filter(r=>r.status===RECONSTRUCTED).length,native:slots.filter(r=>r.geometry).length,unresolved:slots.filter(r=>r.status===UNRESOLVED).length,reference:report.rows.filter(r=>r.status===REFERENCE).length,modeled:report.rows.filter(r=>r.status===MODELED).length};}
function selectRows(report,{query="",system="",status=""}={}){
 const q=query.trim().toLowerCase(),selected=new Set();
 for(const r of report.rows){if(system&&r.system!==system||status&&r.status!==status)continue;if(q&&!([r.id,r.name,r.kind,r.variant,...r.aliases].join(" ").toLowerCase().includes(q)))continue;selected.add(r.id);}
 return report.rows.filter(r=>selected.has(r.id));
}
function path(id){const out=[];for(let n=map.get(id);n;n=map.get(n.parent))out.unshift(n.name);return out;}
function mount(host,report,{onFocus=null,onCT=null,onReload=null}={}){
 const e=(tag,txt,cls)=>{const a=document.createElement(tag);if(txt!==undefined)a.textContent=txt;if(cls)a.className=cls;return a;};
 const root=e("div",undefined,"ll-registry");
 const heading=e("div",undefined,"ll-header"),h=e("div");h.append(e("h2","Anatomy registry"),e("p",report.caseId?"Case "+report.caseId.slice(0,8)+" · research evidence":"Reference anatomy · select a case to audit its reconstruction"));heading.append(h);
 const reload=e("button","Refresh evidence");reload.type="button";reload.disabled=!onReload;reload.onclick=()=>onReload?.();heading.append(reload);
 const c=coverage(report),summary=e("div",undefined,"ll-summary");
 for(const [value,title,desc] of [[c.reconstructed+" / "+c.total,"Source mask candidates","Supported atlas layer slots, not anatomical completeness"],[c.native+" / "+c.total,"Native surfaces","Individually audited layer geometry"],[String(c.reference),"Reference entries","Not patient-localized"],[String(c.modeled),"Modeled entries","Explicit estimates, not measured anatomy"]]){const card=e("div",undefined,"ll-metric");card.append(e("strong",value),e("span",title),e("small",desc));summary.append(card);}
 const message=e("p",report.reason+" · "+ "Research review pending; clinical use is not established.","ll-evidence-note");message.setAttribute("role","status");
 const filters=e("div",undefined,"ll-filters"),search=e("input"),systems=e("select"),states=e("select");search.type="search";search.placeholder="Search RB6, lingula, diaphragm…";search.setAttribute("aria-label","Search anatomy");
 function options(sel,values){for(const [v,t] of values){const o=e("option",t);o.value=v;sel.append(o);}}
 options(systems,[["","All systems"],...[...new Set(report.rows.map(r=>r.system))].map(s=>[s,s])]);systems.setAttribute("aria-label","Anatomical system");
 options(states,[["","All evidence"],...Object.entries(labels).map(([v,t])=>[v,t])]);states.setAttribute("aria-label","Anatomy evidence classification");filters.append(search,systems,states);
 const split=e("div",undefined,"ll-split"),list=e("section",undefined,"ll-tree"),detail=e("section",undefined,"ll-detail");list.setAttribute("aria-label","Anatomical hierarchy");detail.setAttribute("aria-label","Selected structure");split.append(list,detail);
 let selected=report.rows.find(r=>r.geometry)?.id||"parenchyma",expanded=new Set(taxonomy.filter(r=>r.parent===null).map(r=>r.id));for(let n=map.get(selected);n;n=map.get(n.parent))expanded.add(n.id);
 function show(r){selected=r.id;detail.replaceChildren();const title=e("h3",r.name),p=e("p",path(r.id).join(" › "),"ll-path"),badge=e("span",labels[r.status],"ll-status");badge.dataset.evidence=r.status;detail.append(title,p,badge,e("p",r.reason),e("p",r.note||"Anatomical reference, subject to individual variation."));
  if(r.variant)detail.append(e("p",r.variant,"ll-variant"));
  if(r.caseEvidence){const dl=e("dl",undefined,"ll-evidence");for(const [k,v] of Object.entries(r.caseEvidence)){if(v===null||v===undefined)continue;const val=typeof v==="number"?v.toLocaleString(undefined,{maximumFractionDigits:2}):String(v);dl.append(e("dt",k.replaceAll("_"," ")),e("dd",val));}detail.append(dl);}
  const actions=e("div",undefined,"ll-actions");if(r.geometry&&onFocus){const b=e("button","Isolate native 3D layer");b.type="button";b.onclick=()=>onFocus(r);actions.append(b);}else actions.append(e("small","No individually verified native 3D layer for this entry."));
  if(onCT){const b=e("button","Inspect source CT");b.type="button";b.onclick=()=>onCT(r);actions.append(b);}detail.append(actions);
  const source=refs[r.reference];if(source){const a=e("a",source.label);a.href=source.url;a.target="_blank";a.rel="noopener noreferrer";detail.append(e("h4","Reference"),a);}
 }
 function draw(){list.replaceChildren();const rows=selectRows(report,{query:search.value,system:systems.value,status:states.value});const filtered=!!(search.value.trim()||systems.value||states.value),allowed=new Set(rows.map(r=>r.id));
  const resultCount=e("p",rows.length+" registry entries"+(filtered?" matching":"")+" · not a count of reconstructed structures","ll-result-count");list.append(resultCount);
  if(!rows.length){list.append(e("p","No entries match the current filters."));return;}
  function row(r,depth){const line=e("div",undefined,"ll-row");line.dataset.selected=String(selected===r.id);line.dataset.structure=r.id;line.style.setProperty("--ll-depth",String(Math.min(depth,6)));const children=report.rows.filter(x=>x.parent===r.id);const exp=e("button",expanded.has(r.id)?"−":"+","ll-expand");exp.type="button";exp.setAttribute("aria-label",(expanded.has(r.id)?"Collapse ":"Expand ")+r.name);exp.setAttribute("aria-expanded",String(expanded.has(r.id)));exp.disabled=!children.length||filtered;exp.onclick=()=>{expanded.has(r.id)?expanded.delete(r.id):expanded.add(r.id);draw();[...list.querySelectorAll(".ll-row")].find(x=>x.dataset.structure===r.id)?.querySelector(".ll-expand")?.focus();};const b=e("button",r.name,"ll-node");b.type="button";b.setAttribute("aria-pressed",String(selected===r.id));b.onclick=()=>{show(r);draw();[...list.querySelectorAll(".ll-row")].find(x=>x.dataset.structure===r.id)?.querySelector(".ll-node")?.focus();};const status=e("span",labels[r.status],"ll-status");status.dataset.evidence=r.status;line.append(exp,b,status);list.append(line);
   if(!filtered&&expanded.has(r.id))for(const child of children)row(child,depth+1);
  }
  if(filtered){for(const r of rows)row(r,0);}else{for(const r of rows.filter(x=>x.parent===null))row(r,0);}
 }
 search.oninput=systems.onchange=states.onchange=draw;
 const controls=e("div",undefined,"ll-tree-actions");const expand=e("button","Expand all"),collapse=e("button","Collapse all");expand.type=collapse.type="button";expand.onclick=()=>{expanded=new Set(taxonomy.map(r=>r.id));draw();};collapse.onclick=()=>{expanded.clear();draw();};controls.append(expand,collapse);
 root.append(heading,summary,message,filters,controls,split);host.replaceChildren(root);show(report.rows.find(r=>r.id===selected)||report.rows[0]);draw();return {report};
}
return Object.freeze({VERSION,labels,refs,taxonomy,layers,referenceOnly,assess,coverage,selectRows,path,inventoryKey,mount});
});
