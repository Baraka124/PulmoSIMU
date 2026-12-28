const $=id=>document.getElementById(id);
let worker=null,ready=false,busy=false,task=null;
const num=(n,places=2)=>Number.isFinite(n)?n.toFixed(places):'—';
function line(parent,tag,text){const e=document.createElement(tag);e.textContent=text;parent.append(e);return e}
function table(parent,heads,rows){
 const t=document.createElement('table'),h=t.createTHead().insertRow();
 for(const x of heads)line(h,'th',x);
 const b=t.createTBody();for(const row of rows){const r=b.insertRow();for(const x of row)line(r,'td',x)}
 parent.append(t);
}
function controls(){
 $('source-controls').disabled=busy;$('scenario-controls').disabled=busy||!ready;
}
function reset(message='No source verified.'){
 if(worker)worker.terminate();worker=null;ready=busy=false;task=null;
 $('evidence').replaceChildren();$('scenario').replaceChildren();$('status').textContent=message;controls();
}
function render(r){
 const root=$('evidence');root.replaceChildren();
 line(root,'p','Source SHA-256 matched · '+r.grid.shape.join(' × ')+' voxels · '+r.grid.spacing_mm.map(x=>num(x,3)).join(' × ')+' mm');
 line(root,'p','Acquisition phase: '+r.acquisition_phase.toLowerCase()+' · anatomical review pending');
 if(!r.lobar){line(root,'p','No source-matched five-lobe labels supplied. Anatomical measurement and profile allocation withheld.');return}
 line(root,'h3','Native segmented volumes');
 table(root,['Lobe','Voxels','Mask mL','Fraction'],r.lobar.lobes.map(l=>[l.lobe,String(l.voxel_count),num(l.volume_ml),Number.isFinite(l.fraction)?(100*l.fraction).toFixed(2)+'%':'—']));
 line(root,'p','Total labeled anatomy: '+num(r.lobar.total_labeled_volume_ml)+' mL · not a resting gas volume.');
 if(r.lobar.flags.length)line(root,'p','QA flags: '+r.lobar.flags.join(' · ')).className='flags';
 else line(root,'p','Native consistency checks passed. Expert anatomical review remains pending.');
}
function renderScenario(s){
 const root=$('scenario');root.replaceChildren();
 line(root,'h3','Conditional allocation · research only');
 line(root,'p','Independent assumed total: '+num(s.assumption.value)+' mL. CT fractions are a surrogate; all other model parameters remain synthetic.');
 table(root,['Lobe','CT mask mL','Assumed gas mL'],s.lobes.map(r=>[r.lobe,num(r.ct_mask_volume_ml),num(r.assumed_resting_gas_ml)]));
 if(s.prediction){
  line(root,'h3','Conditional forward simulation');
  table(root,['Lobe','Inspired L/min','Perfusion L/min'],s.prediction.lobes.map(r=>[r.lobe,num(r.inspired_L_min),num(r.perfusion_L_min)]));
  line(root,'p','Existing solver conservation checks passed on both step sizes. This is not a physiological measurement or clinical prediction.');
 }
}
$('historical').onclick=()=>{$('ct-hash').value='5b234ac92a9a5d58d15f3f43144d31612d10ff6e60777d8c273cd52b36b13087';$('phase').value='UNKNOWN';reset('Saved CT identity selected. Choose the matching local CT file.')};
$('source-form').oninput=()=>{if(!busy)reset('Source inputs changed. Verify again.')};
$('scenario-form').oninput=()=>{$('scenario').replaceChildren();if(ready&&!busy)$('status').textContent='Source verified. Specify a conditional allocation.'};
$('source-form').onsubmit=e=>{
 e.preventDefault();reset();
 const ct=$('ct').files[0],labels=$('labels').files[0]||null,maskHash=$('label-hash').value.trim().toLowerCase();
 if(!ct||ct.size>256*1024*1024||labels?.size>256*1024*1024){$('status').textContent='Choose a CT within the 256 MiB local file budget.';return}
 if((labels&&!maskHash)||(!labels&&maskHash)||(labels&&!$('attest').checked)){
  $('status').textContent='A matching label file, expected hash and source-receipt confirmation are required together.';return;
 }
 worker=new Worker(new URL('./dt08-worker.mjs',import.meta.url),{type:'module'});
 worker.onmessage=({data})=>{
  busy=false;
  if(data.kind==='inspection'){
   ready=data.report.state==='NATIVE_LOBES_REVIEW_PENDING';
   $('status').textContent=ready?'Native labels measured · review pending':data.report.state==='LOBE_QA_BLOCKED'?'Native label QA blocked allocation':'CT verified · labels missing';
   render(data.report);
  }else if(data.kind==='scenario'){
   $('status').textContent='Conditional scenario completed.';renderScenario(data.scenario);
  }else{$('status').textContent='Withheld: '+data.message;if(task==='inspect')ready=false}
  task=null;controls();
 };
 worker.onerror=()=>reset('Local worker failed. Recheck files and browser support.');
 busy=true;task='inspect';controls();$('status').textContent='Verifying local file identities and native geometry…';
 worker.postMessage({kind:'inspect',ct,labels,manifest:{schema:'pulmo.dt08-input/1',ct_sha256:$('ct-hash').value.trim().toLowerCase(),
  lobes_sha256:labels?maskHash:null,acquisition_phase:$('phase').value,
  label_convention:'PULMO_ATLAS_1_LUL_2_LLL_3_RUL_4_RML_5_RLL',same_source_attested:$('attest').checked}});
};
$('scenario-form').onsubmit=e=>{
 e.preventDefault();if(!worker||!ready||busy)return;
 $('scenario').replaceChildren();busy=true;task=e.submitter?.value==='run'?'run':'allocate';controls();
 $('status').textContent=task==='run'?'Running conditional solver scenario…':'Allocating conditional profile…';
 worker.postMessage({kind:task,assumption:{basis:'INDEPENDENT_ASSUMED_TOTAL_RESTING_GAS_VOLUME',unit:'mL',value:Number($('rest').value)}});
};
$('clear').onclick=()=>{$('source-form').reset();$('scenario-form').reset();reset()};
