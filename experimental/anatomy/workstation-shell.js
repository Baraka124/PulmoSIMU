/* UI16: presentation-only case workflow. Processing and research gates are
   retained in inspector-app and the source-bound worker. */
(function(){
'use strict';
const $=id=>document.getElementById(id),buttons=Array.from(document.querySelectorAll('.work-nav-item')),tasks=Array.from(document.querySelectorAll('.work-task'));
const shell=document.querySelector('.scientific-shell'),viewports=document.querySelector('.work-viewports'),layouts=Array.from(document.querySelectorAll('.work-view-controls [data-layout]'));
let activeTask='study',manualOpen=new URLSearchParams(location.search).get('referenceEmbed')==='1',lastMultiLayout='balanced';
const focusButtons=Array.from(document.querySelectorAll('.pane-focus'));
function setLayout(key,plane){
 if(key==='plane'&&!['axial','coronal','sagittal'].includes(plane))return;
 if(['balanced','ct'].includes(key))lastMultiLayout=key;
 viewports.dataset.layout=key;
 if(plane)viewports.dataset.plane=plane;else delete viewports.dataset.plane;
 for(const b of layouts)b.setAttribute('aria-pressed',String(b.dataset.layout===key));
 for(const b of focusButtons){const selected=key==='plane'&&b.dataset.plane===plane;b.setAttribute('aria-pressed',String(selected));b.textContent=selected?'⤡':'⤢';b.title=selected?'Restore multiplanar view':'Focus '+b.dataset.plane+' plane';}
}
layouts.forEach(b=>b.addEventListener('click',()=>setLayout(b.dataset.layout)));
focusButtons.forEach(b=>b.addEventListener('click',()=>viewports.dataset.layout==='plane'&&viewports.dataset.plane===b.dataset.plane?setLayout(lastMultiLayout):setLayout('plane',b.dataset.plane)));
function setTask(key){
 const b=buttons.find(n=>n.dataset.task===key);if(!b)return;activeTask=key;
 shell.classList.remove('inspector-collapsed');$('toggle-inspector')?.setAttribute('aria-pressed','true');
 refreshContext();for(const n of buttons)n.setAttribute('aria-pressed',String(n===b));for(const t of tasks)t.hidden=t.id!=='task-'+key;
 $('ui-task-title').textContent=b.firstElementChild.textContent;$('ui-visual-context').textContent=b.firstElementChild.textContent;document.querySelector('.work-task-scroll').scrollTop=0;
}
buttons.forEach((b,i)=>{b.addEventListener('click',()=>setTask(b.dataset.task));b.addEventListener('keydown',e=>{const d=e.key==='ArrowDown'||e.key==='ArrowRight'?1:e.key==='ArrowUp'||e.key==='ArrowLeft'?-1:0;if(d){e.preventDefault();const n=buttons[(i+d+buttons.length)%buttons.length];n.focus();setTask(n.dataset.task);}});});
for(const [id,name] of [['toggle-navigator','navigator'],['toggle-inspector','inspector']]){
 const b=$(id);if(!b)continue;b.addEventListener('click',()=>{const collapsed=shell.classList.toggle(name+'-collapsed');b.setAttribute('aria-pressed',String(!collapsed));});
}
const advanced=['ui-layer-route','ui-layer-shaft','ui-layer-rod','ui-layer-field'].map(id=>$(id)?.closest('label')).filter(Boolean);
advanced.forEach(n=>n.classList.add('advanced-layer'));
function refreshContext(){
 const routeActive=!$('route-step').disabled,show=['navigation','mechanics','optics','evidence','respiration'].includes(activeTask)||routeActive;
 document.querySelector('.route-context').classList.toggle('is-inactive',!routeActive&&!['navigation','mechanics','optics','evidence'].includes(activeTask));
 advanced.forEach(n=>n.classList.toggle('is-inactive',!show));
}
const caseInput=$('case-ct-file'),drop=$('case-dropzone');
function choose(){if(!caseInput.disabled)caseInput.click();}
$('welcome-choose').addEventListener('click',choose);
$('new-case-action').addEventListener('click',choose);
$('welcome-cancel').addEventListener('click',()=>$('case-cancel').click());
function openExisting(){if(caseInput.disabled)return;manualOpen=true;setTask('study');document.querySelector('.manual-source').open=true;refresh();}
$('welcome-manual').addEventListener('click',openExisting);
$('menu-import-existing').addEventListener('click',openExisting);
$('menu-new-case').addEventListener('click',choose);
$('menu-export-study').addEventListener('click',()=>$('study-export').click());
$('menu-reset-view').addEventListener('click',()=>$('reset-view').click());
$('menu-inspector').addEventListener('click',()=>$('toggle-inspector').click());
for(const b of document.querySelectorAll('[data-view-command]'))b.addEventListener('click',()=>setLayout(b.dataset.viewCommand));
const menus=[...document.querySelectorAll('.app-menu details')];
for(const menu of menus){
 menu.addEventListener('toggle',()=>{if(menu.open)for(const other of menus)if(other!==menu)other.open=false;});
 menu.addEventListener('click',e=>{if(e.target.closest('.menu-popup button,.menu-popup a'))menu.open=false;});
}
document.addEventListener('pointerdown',e=>{if(!e.target.closest('.app-menu'))for(const menu of menus)menu.open=false;});
document.addEventListener('keydown',e=>{
 if(e.key==='Escape')for(const menu of menus)menu.open=false;
 if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='o'&&!e.altKey&&!e.shiftKey){e.preventDefault();choose();}
});
caseInput.addEventListener('change',()=>{const name=caseInput.files?.[0]?.name;if(name)$('welcome-source-name').textContent=name;},true);
let displayedAssets=null;
let maskObjectControl=null,surfaceObjectControl=null,componentControls=[];
function syncObjectVisibility(){if(maskObjectControl)maskObjectControl.checked=$('ui-layer-mask').checked;if(surfaceObjectControl)surfaceObjectControl.checked=Boolean(window.PulmoCaseDisplay?.surfaceVisible);for(const [name,control] of componentControls)control.checked=Boolean(window.PulmoCaseDisplay?.componentVisible(name));}
$('ui-layer-mask').addEventListener('change',syncObjectVisibility);
$('seg-overlay').addEventListener('change',syncObjectVisibility);
$('structure-select').addEventListener('change',()=>queueMicrotask(syncObjectVisibility));
let flowSource=null,flowResult=null;
const flowFields=['local-flow-inlet','local-flow-outlet','local-flow-mu','local-flow-rho'];
function resetFlowResult(){flowResult=null;$('local-flow-export').disabled=true;$('local-flow-result').textContent='';$('local-flow-results').replaceChildren();}
function selectedFlowBranches(){return [...$('local-flow-branches').querySelectorAll('input:checked')].map(e=>Number(e.value));}
function showFlowPaths(){window.PulmoShowLocalBranchPaths?.(flowSource?.source_sha256,$('local-flow-paths').checked?selectedFlowBranches():[]);}
$('local-flow-paths').addEventListener('change',showFlowPaths);
function updateFlowSelection(){
 resetFlowResult();$('local-flow-attest').checked=false;
 const root=$('local-flow-root'),old=root.value,degree=new Map(),ids=selectedFlowBranches();
 for(const b of flowSource?.graph?.branches||[])if(ids.includes(b.id)){degree.set(b.start,(degree.get(b.start)||0)+1);degree.set(b.end,(degree.get(b.end)||0)+1);}
 root.replaceChildren();const none=document.createElement('option');none.value='';none.textContent='Choose terminal';root.append(none);
 for(const [id,n] of degree)if(n===1){const o=document.createElement('option');o.value=String(id);o.textContent='Node '+id;root.append(o);}
 root.value=[...root.options].some(o=>o.value===old)?old:'';root.disabled=!ids.length;
 showFlowPaths();updateFlowRun();
}
function updateFlowRun(){resetFlowResult();$('local-flow-run').disabled=!flowSource||!selectedFlowBranches().length||!$('local-flow-root').value||!$('local-flow-attest').checked||flowFields.some(id=>$(id).value.trim()===''||!Number.isFinite(Number($(id).value)));}
function refreshFlow(){
 flowSource=window.PulmoLocalAirwayData?.()||null;resetFlowResult();
 $('local-flow-attest').checked=false;for(const id of flowFields)$(id).value='';
 const list=$('local-flow-branches');list.replaceChildren();const g=flowSource?.graph;
 $('local-flow-status').textContent=!g?'Load a computational case':g.status!=='CANDIDATE'?'No measurable candidate branches':g.branches.filter(b=>b.eligible).length+' / '+g.branches.length+' branches eligible';
 for(const b of g?.branches||[]){
  const row=document.createElement('label');row.className='case-object-row';const check=document.createElement('input');check.type='checkbox';check.value=String(b.id);check.disabled=!b.eligible;check.setAttribute('aria-label','Select branch '+b.id);check.addEventListener('change',updateFlowSelection);
  const label=document.createElement('span');label.textContent='B'+b.id+' · '+b.start+' → '+b.end;label.title=b.eligible?'Measured sections cover branch':'Insufficient valid section coverage';
  const val=document.createElement('small');val.textContent=b.length_mm.toFixed(1)+' mm';row.append(check,label,val);list.append(row);
 }
 updateFlowSelection();
}
for(const id of flowFields)$(id).addEventListener('input',()=>{$('local-flow-attest').checked=false;updateFlowRun();});
$('local-flow-root').addEventListener('change',()=>{$('local-flow-attest').checked=false;updateFlowRun();});
$('local-flow-attest').addEventListener('change',updateFlowRun);
$('local-flow-run').addEventListener('click',()=>{
 try{
  if(!flowSource||window.PulmoLocalAirwayData()?.airway_sha256!==flowSource.airway_sha256)throw Error('Source case changed');
  const config={branch_ids:selectedFlowBranches(),root_id:Number($('local-flow-root').value),inlet_Pa:Number($('local-flow-inlet').value),outlet_Pa:Number($('local-flow-outlet').value),viscosity_Pa_s:Number($('local-flow-mu').value),density_kg_m3:Number($('local-flow-rho').value),attested:$('local-flow-attest').checked};
  const result=window.PulmoLocalAirwayPhysiology.solve(flowSource.graph,config);
  flowResult={...result,source_sha256:flowSource.source_sha256,airway_evidence_sha256:flowSource.airway_sha256};
  $('local-flow-result').textContent='Inlet flow: '+(result.quality.inlet_flow_m3_s*60000).toPrecision(4)+' L/min\nMass residual: '+result.quality.max_internal_mass_balance_m3_s.toExponential(2)+' m³/s\nPower residual: '+result.quality.power_residual_W.toExponential(2)+' W';
  const list=$('local-flow-results');list.replaceChildren();
  for(const b of result.branches){const row=document.createElement('div');row.className='case-object-row';const title=document.createElement('span'),detail=document.createElement('small');title.textContent='B'+b.id+' · '+(b.flow_m3_s*60000).toPrecision(3)+' L/min';title.title='Resistance '+b.resistance_Pa_s_m3.toExponential(3)+' Pa·s/m³; Reynolds proxy '+b.Reynolds_proxy.toFixed(0);detail.textContent=b.pressure_drop_Pa.toPrecision(3)+' Pa'+(b.laminar_review_required?' · Re!':'');row.append(document.createElement('i'),title,detail);list.append(row);}
  $('local-flow-export').disabled=false;
 }catch(e){resetFlowResult();$('local-flow-result').textContent='Experiment rejected: '+e.message;}
});
$('local-flow-export').addEventListener('click',()=>{if(!flowResult)return;const url=URL.createObjectURL(new Blob([JSON.stringify(flowResult,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='PulmoSIMU_airflow_'+flowResult.source_sha256.slice(0,12)+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
let physiologyView=null,physiologyLoad=0;
function clearPhysiology(){
 physiologyLoad++;physiologyView=null;$('physiology-files').value='';
 $('physiology-waveform').hidden=true;$('physiology-solid').hidden=true;$('physiology-surface').checked=false;$('physiology-clear').disabled=true;
 $('physiology-summary').replaceChildren();$('physiology-status').textContent='No source-bound experiment loaded';window.PulmoShowPhysiologySurface?.(null,0);
}
function drawPhysiology(){
 const v=physiologyView;if(!v||v.fields.kind!=='waveform')return;
 const f=v.fields,t=f.times_s,y=f[$('physiology-wave-select').value],svg=$('physiology-chart'),ns='http://www.w3.org/2000/svg';
 svg.replaceChildren();const lo=Math.min(...y),hi=Math.max(...y),range=hi-lo||1,dt=t.at(-1)-t[0];
 const add=(tag,attrs,txt)=>{const el=document.createElementNS(ns,tag);for(const [k,x] of Object.entries(attrs))el.setAttribute(k,String(x));if(txt!==undefined)el.textContent=txt;svg.append(el);};
 for(const yy of [20,65,110])add('line',{x1:49,x2:253,y1:yy,y2:yy,stroke:'#3c414a','stroke-width':.7});
 add('polyline',{points:t.map((x,i)=>(49+204*(x-t[0])/dt)+','+(110-90*(hi===lo?.5:(y[i]-lo)/range))).join(' '),fill:'none',stroke:'#96b8cf','stroke-width':1.6});
 add('text',{x:2,y:22,fill:'currentColor','font-size':9},hi.toExponential(2));add('text',{x:2,y:112,fill:'currentColor','font-size':9},lo.toExponential(2));
 add('text',{x:49,y:128,fill:'currentColor','font-size':10},'0 s');add('text',{x:253,y:128,fill:'currentColor','font-size':10,'text-anchor':'end'},t.at(-1).toPrecision(3)+' s');
}
function showPhysiology(){
 const v=physiologyView;window.PulmoShowPhysiologySurface?.(v&&$('physiology-surface').checked?v:null,Number($('physiology-deformation').value));
}
$('physiology-clear').addEventListener('click',clearPhysiology);
$('physiology-wave-select').addEventListener('change',drawPhysiology);
$('physiology-surface').addEventListener('change',showPhysiology);
$('physiology-deformation').addEventListener('input',showPhysiology);
async function importPhysiology(files){
 const record=window.PulmoLocalCaseStatus?.();
 clearPhysiology();const token=physiologyLoad;
 try{
  if(!record||files.length!==2)throw Error('Select the two result JSON files for the active case');
  const mf=files.find(f=>f.name==='case-physiology.json'),vf=files.find(f=>f.name==='case-physiology-view.json');
  if(!mf||!vf||mf.size>262144||vf.size>20*1024*1024)throw Error('Unexpected file names or size');
  const bytes=await vf.arrayBuffer(),manifest=JSON.parse(await mf.text()),view=JSON.parse(new TextDecoder().decode(bytes));
  const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('');
  if(token!==physiologyLoad)return;
  physiologyView=window.PulmoPhysiologyView.validate(view,manifest,window.PulmoLocalCaseStatus(),hash,bytes.byteLength);
  $('physiology-status').textContent='Imported '+view.mode+' · matching source and view digest';
  $('physiology-clear').disabled=false;
  const list=$('physiology-summary'),add=(name,value)=>{const row=document.createElement('div');row.className='case-object-row';const label=document.createElement('span'),val=document.createElement('small');label.textContent=name;val.textContent=value;row.append(document.createElement('i'),label,val);list.append(row);};
  if(view.mode==='haemodynamics'){
   add('Mean inlet pressure',view.quality.mean_inlet_pressure_Pa.toPrecision(4)+' Pa');
   add('Mean inlet flow',(view.quality.mean_inlet_flow_m3_s*60000).toPrecision(4)+' L/min');
   add('Volume residual',view.quality.max_step_global_volume_residual_m3.toExponential(2)+' m³');
   $('physiology-waveform').hidden=false;drawPhysiology();
  }else{
   const f=view.fields.summary;add('Peak displacement',f.peak_displacement_mm.toPrecision(4)+' mm');add('Peak von Mises',f.peak_von_mises_Pa.toPrecision(4)+' Pa');add('Minimum determinant J',f.minimum_J.toPrecision(4));add('Maximum determinant J',f.maximum_J.toPrecision(4));if(view.mode==='fsi'){add('Interface residual',f.interface_residual_mm.toExponential(2)+' mm');add('Minimum fluid volume ratio',f.minimum_fluid_element_volume_ratio.toPrecision(4));for(const [name,flux] of Object.entries(f.patch_fluxes_m3_s))add(name+' outward flux',(flux*60000).toPrecision(4)+' L/min');}
   if(view.fields.kind==='solid_surface'){$('physiology-solid').hidden=false;$('physiology-stress-range').textContent='Boundary stress: 0 – '+Math.max(...view.fields.face_von_mises_Pa).toPrecision(4)+' Pa (blue → red)';}
  }
 }catch(e){if(token===physiologyLoad){clearPhysiology();$('physiology-status').textContent='Result rejected: '+e.message;}}
 }
$('physiology-files').addEventListener('change',()=>importPhysiology([...$('physiology-files').files]));
let executionSession=null,sessionToken=0;
const hashFile=async f=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await f.arrayBuffer())),x=>x.toString(16).padStart(2,'0')).join('');
function clearExecutionSession(){
 sessionToken++;executionSession=null;$('session-folder').value='';$('session-experiment').replaceChildren();$('session-experiment').disabled=true;$('session-open-result').disabled=true;
 $('session-status').textContent='No execution session connected';
}
$('session-folder').addEventListener('change',async()=>{
 const files=[...$('session-folder').files];clearExecutionSession();clearPhysiology();const token=sessionToken;
 try{
  if(!files.length||files.length>20000)throw Error('Select one bounded case session directory');
  const map=new Map(),prefix=files[0].webkitRelativePath.split('/')[0]+'/';
  for(const f of files){if(!f.webkitRelativePath.startsWith(prefix))throw Error('Mixed directories');const path=f.webkitRelativePath.slice(prefix.length);if(map.has(path))throw Error('Duplicate session path');map.set(path,f);}
  const get=(path,max)=>{const f=map.get(path);if(!f||f.size>max)throw Error('Missing or oversized '+path);return f;};
  const rf=get('session-report.json',1048576),sf=get('session.json',8*1048576),report=JSON.parse(await rf.text()),meta=JSON.parse(await sf.text()),record=window.PulmoLocalCaseStatus();
  if(!record||report.schema!=='pulmo.case-session-report/1'||meta.schema!=='pulmo.case-execution-session/1'||report.source_sha256!==record.source_sha256||report.registry_sha256!==record.assets['integrated-case.json'].sha256||meta.source_sha256!==report.source_sha256||meta.registry_sha256!==report.registry_sha256||report.session_sha256!==await hashFile(sf)||report.clinical_navigation_allowed!==false||report.solver_ready!==false)throw Error('Session source or identity mismatch');
  if(!Array.isArray(report.experiments)||report.experiments.length>256)throw Error('Invalid experiment registry');
  const entries=[];
  for(const job of report.experiments){
   if(!/^[a-z][a-z0-9_-]{0,63}$/.test(job.id)||entries.some(e=>e.id===job.id)||job.state!=='COMPLETED')throw Error('Invalid experiment record');
   const base='experiments/'+job.id+'/',receipt=get(base+'receipt.json',4*1048576);
   if(await hashFile(receipt)!==job.receipt_sha256)throw Error('Experiment receipt mismatch');
   const r=JSON.parse(await receipt.text());
   if(r.schema!=='pulmo.case-session-experiment/1'||r.session_sha256!==report.session_sha256||r.execution_key!==job.execution_key||r.mode!==job.mode)throw Error('Experiment identity mismatch');
   let pair=null;
   if(job.view_available){
    pair=['case-physiology.json','case-physiology-view.json'].map(n=>get(base+'package/'+n,20*1048576));
    for(const f of pair)if(r.assets[f.name]?.bytes!==f.size||r.assets[f.name]?.sha256!==await hashFile(f))throw Error('Experiment view asset mismatch');
   }
   entries.push({...job,pair});
  }
  if(token!==sessionToken)return;
  executionSession={report,entries};$('session-status').textContent=report.protocol+' · '+report.state.toLowerCase().replaceAll('_',' ')+' · '+entries.length+' verified receipts';
  for(const e of entries){const o=document.createElement('option');o.value=e.id;o.textContent=e.id+' · '+e.mode+(e.pair?'':' (numerical package only)');$('session-experiment').append(o);}
  $('session-experiment').disabled=!entries.length;updateSessionOpen();
 }catch(e){if(token===sessionToken)$('session-status').textContent='Session rejected: '+e.message;}
});
function updateSessionOpen(){$('session-open-result').disabled=!executionSession?.entries.find(e=>e.id===$('session-experiment').value)?.pair;}
$('session-experiment').addEventListener('change',updateSessionOpen);
$('session-open-result').addEventListener('click',()=>{const entry=executionSession?.entries.find(e=>e.id===$('session-experiment').value);if(entry?.pair)importPhysiology(entry.pair);});
function refreshObjects(){
 const record=window.PulmoLocalCaseStatus?.();
 const assets=record?.assets||null;
 const key=assets?JSON.stringify(assets):null;
 if(key===displayedAssets){syncObjectVisibility();return;}
 displayedAssets=key;clearPhysiology();clearExecutionSession();$('session-folder').disabled=!assets;$('physiology-files').disabled=!assets;refreshFlow();maskObjectControl=null;surfaceObjectControl=null;componentControls=[];
 const tree=$('case-object-tree'),list=$('case-object-list');list.replaceChildren();tree.hidden=!assets;
 const q=record?.quality?.quantitative_ct,section=$('case-quantitative'),metrics=$('case-quantitative-metrics');section.hidden=!q;metrics.replaceChildren();
 if(q){const fmt=(v,unit='')=>v===null||!Number.isFinite(v)?'—':v.toFixed(1)+unit;const add=(name,value)=>{const row=document.createElement('div');row.className='case-object-row';const spacer=document.createElement('i'),label=document.createElement('span'),val=document.createElement('small');label.textContent=name;val.textContent=value;row.append(spacer,label,val);metrics.append(row);};
 add('Mean attenuation',fmt(q.global.mean_HU,' HU'));add('Attenuation SD',fmt(q.global.std_HU,' HU'));add('Below −950 HU',fmt(q.global.below_minus950_fraction===null?null:100*q.global.below_minus950_fraction,'%'));add('Composition coverage',fmt(q.global.model_valid_fraction===null?null:100*q.global.model_valid_fraction,'%'));add('Air equivalent',fmt(q.global.air_equivalent_ml,' mL'));add('Tissue equivalent',fmt(q.global.tissue_equivalent_ml,' mL'));for(const region of q.regions){add((record.quality.label_names?.[region.label]||'Region '+region.label).replaceAll('_',' '),fmt(region.mean_HU,' HU'));}}
 const registry=record?.registry,integrated=$('case-integrated'),objectList=$('case-integrated-objects');integrated.hidden=!registry;objectList.replaceChildren();
 if(registry)for(const object of registry.objects){const row=document.createElement('div');row.className='case-object-row';const icon=document.createElement('i'),label=document.createElement('span'),status=document.createElement('small');label.textContent=object.id.replaceAll('_',' ');label.title=object.kind+' · '+object.frame+' frame · '+object.assets.join(', ');status.textContent=object.status.toLowerCase().replaceAll('_',' ');row.append(icon,label,status);objectList.append(row);}
 const preflight=record?.quality?.domain_preflight,domain=$('case-domain-preflight'),domainObjects=$('case-domain-objects');domain.hidden=!preflight;domainObjects.replaceChildren();
 if(preflight)for(const object of preflight.objects){const group=document.createElement('div'),name=document.createElement('strong'),detail=document.createElement('div');group.className='case-object-row';name.textContent=object.region_label?(record.quality.label_names?.[object.region_label]||object.id).replaceAll('_',' '):object.id.replaceAll('_',' ');name.style.fontSize='11px';detail.className='muted';detail.style.fontSize='10px';detail.textContent=object.native_crop.shape.join(' × ')+' · '+object.foreground_voxels.toLocaleString()+' vox';const status=document.createElement('small');status.textContent=object.volume==='WITHIN_BUDGET'?'Volume budget fits':object.surface==='WITHIN_BUDGET'?'Surface budget fits':object.branch==='WITHIN_BUDGET'?'Branch budget fits':'Preparation required';status.title='Surface: '+object.surface+'; volume: '+object.volume+'; branches: '+object.branch;const info=document.createElement('div');info.append(name,detail);group.append(document.createElement('i'),info,status);domainObjects.append(group);}
 if(!assets)return;
 const labels={'source.nii':'CT source volume','airspace-candidate.glb':'Airspace surface','mask.raw':'Airspace binary mask','reconstruction.json':'Reconstruction manifest','mask.json':'Mask manifest','airspace-labels.raw':'Airspace labels','airspace-labels.json':'Laterality evidence','fissure-score.raw':'Fissure sheet response','fissure-regions.raw':'Coarse region proposals','fissure-evidence.json':'Fissure evidence record','airway-candidate.raw':'Airway candidate mask','airway-candidate.json':'Airway overlap graph & evidence','vascular-score.raw':'Tubular response','vascular-labels.raw':'Vascular candidate labels','vascular-scale.raw':'Response scale index','vascular-evidence.json':'Vascular evidence','quantitative-fields.f32':'Quantitative CT fields','quantitative-ct.json':'Regional densitometry','integrated-case.json':'Integrated case registry'};
 for(const [name,info] of Object.entries(assets)){
  const row=document.createElement('div');row.className='case-object-row';row.title=name+' · '+info.sha256;
  const icon=document.createElement('i');icon.setAttribute('aria-hidden','true');
  const label=document.createElement('span');label.textContent=labels[name]||name;
  const size=document.createElement('small');size.textContent=info.bytes>=1048576?(info.bytes/1048576).toFixed(1)+' MiB':(info.bytes/1024).toFixed(1)+' KiB';
  if(name==='airspace-candidate.glb'||name==='mask.raw'){
   const control=document.createElement('input');control.type='checkbox';control.setAttribute('aria-label','Show '+labels[name]);control.title='Toggle display; source data unchanged';
   if(name==='airspace-candidate.glb'){surfaceObjectControl=control;control.checked=Boolean(window.PulmoCaseDisplay?.surfaceVisible);control.addEventListener('change',()=>{control.checked=Boolean(window.PulmoCaseDisplay?.setSurfaceVisible(control.checked));});}
   else{maskObjectControl=control;control.checked=$('ui-layer-mask').checked;control.addEventListener('change',()=>{$('ui-layer-mask').checked=control.checked;$('ui-layer-mask').dispatchEvent(new Event('change',{bubbles:true}));});}
   row.append(control,label,size);
  }else row.append(icon,label,size);
  list.append(row);
  if(name==='airspace-candidate.glb')for(const component of [...(record.quality?.component_metrics||[]),...(record.quality?.airway_candidate?.status==='CANDIDATE'?[{name:'proximal_airway_candidate',triangles:record.quality.airway_candidate.surface_triangles,volume_ml:record.quality.airway_candidate.candidate_volume_ml}]:[]),...(record.quality?.vascular_candidate?.surface_components||[])]){
   if(!component.triangles)continue;
   const row=document.createElement('div');row.className='case-object-row case-component-row';
   const control=document.createElement('input');control.type='checkbox';control.checked=Boolean(window.PulmoCaseDisplay?.componentVisible(component.name));
   const title=component.name==='left_vascular_candidate'?'Left vascular candidate':component.name==='right_vascular_candidate'?'Right vascular candidate':component.name==='proximal_airway_candidate'?'Proximal airway candidate':component.name.startsWith('left_')?'Left airspace candidate':component.name.startsWith('right_')?'Right airspace candidate':component.name==='unresolved_medial_airspace'?'Unresolved medial airspace':'Unresolved component '+component.label;
   control.setAttribute('aria-label','Show '+title);control.addEventListener('change',()=>{control.checked=Boolean(window.PulmoCaseDisplay?.setComponentVisible(component.name,control.checked));});
   const label=document.createElement('span');label.textContent=title;label.title=component.name+' · unreviewed';
   const amount=document.createElement('small');amount.textContent=Number.isFinite(component.volume_ml)?component.volume_ml.toFixed(0)+' mL':component.triangles.toLocaleString()+' tri';
   componentControls.push([component.name,control]);row.append(control,label,amount);list.append(row);
  }
 }
}
for(const name of ['dragenter','dragover'])drop.addEventListener(name,e=>{e.preventDefault();if(!caseInput.disabled)drop.classList.add('is-dragging');});
drop.addEventListener('dragleave',e=>{if(!drop.contains(e.relatedTarget))drop.classList.remove('is-dragging');});
drop.addEventListener('drop',e=>{
 e.preventDefault();drop.classList.remove('is-dragging');if(caseInput.disabled)return;
 const files=e.dataTransfer.files;
 if(files.length!==1||!/\.nii$/i.test(files[0].name)){$('case-processing-status').textContent='Choose exactly one uncompressed NIfTI .nii file';return;}
 caseInput.files=files;caseInput.dispatchEvent(new Event('change',{bubbles:true}));
});
const statuses=Array.from(document.querySelectorAll('[data-status-source]'));
function refresh(){
 refreshContext();
 for(const n of statuses){const v=$(n.dataset.statusSource)?.textContent?.trim()||'Not available';if(n.textContent!==v)n.textContent=v;n.title=v;}
 const name=$('ct-file-name').textContent.trim(),ct=$('ct-state').textContent.trim(),study=$('study-status').textContent.trim(),reg=$('registration').textContent.trim();
 $('ui-study-name').textContent=name&&name!=='No file'?name:'No CT selected';$('ui-study-name').title=name;$('ui-study-sub').textContent=ct;
 $('ui-source-line').textContent=reg;$('ui-source-line').title=reg;$('ui-footer-study').textContent=study;
 const busy=caseInput.disabled,viewer=window.PulmoAnatomyInspector?.status;
 const open=manualOpen||(!busy&&Boolean(viewer?.hasCT||viewer?.hasGLB||viewer?.hasQA));
 const wasWelcome=shell.classList.contains('case-welcome-mode');
 shell.classList.toggle('case-welcome-mode',!open);
 const status=$('case-processing-status').textContent.trim();
 $('welcome-progress-text').textContent=status==='Ready for chest CT'?'Ready to create a local research case':status;
 $('welcome-progress-bar').hidden=!busy;$('welcome-cancel').hidden=$('case-cancel').hidden;
 $('welcome-choose').disabled=busy;$('welcome-manual').disabled=busy;$('new-case-action').disabled=busy;
 $('menu-new-case').disabled=busy;$('menu-import-existing').disabled=busy;
 $('menu-export-study').disabled=$('study-export').disabled;
 for(const b of document.querySelectorAll('[data-view-command],#menu-reset-view,#menu-inspector'))b.disabled=!open;
 refreshObjects();
 if(wasWelcome&&open){requestAnimationFrame(()=>requestAnimationFrame(()=>{if(window.PulmoAnatomyInspector?.status.hasGLB)$('reset-view').click();}));}
}
const watched=new Set([...statuses.map(n=>n.dataset.statusSource),'ct-file-name','ct-state','study-status','registration','case-processing-status']);
const observer=new MutationObserver(refresh);
for(const id of watched){const n=$(id);if(n)observer.observe(n,{childList:true,characterData:true,subtree:true});}
observer.observe($('route-step'),{attributes:true,attributeFilter:['disabled']});
observer.observe(caseInput,{attributes:true,attributeFilter:['disabled']});
observer.observe($('case-cancel'),{attributes:true,attributeFilter:['hidden']});
observer.observe($('study-export'),{attributes:true,attributeFilter:['disabled']});
refresh();setTask('study');
document.documentElement.dataset.workstationReady='true';
})();