import {selectProviderArtifacts,prepareProviderEvidence} from './dt08-hosted-source.mjs';
const element=(tag,text)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;return e};
function makeTable(headers,rows){
 const t=element('table'),h=t.createTHead().insertRow();for(const name of headers)h.append(element('th',name));
 const b=t.createTBody();for(const values of rows){const row=b.insertRow();for(const v of values)row.append(element('td',String(v)))}
 return t;
}
const fmt=(n,d=2)=>Number.isFinite(n)?n.toFixed(d):'—';
function workerCall(data,transfer=[]){
 return new Promise((resolve,reject)=>{
  const w=new Worker(new URL('./dt08-hosted-source-worker.mjs',import.meta.url),{type:'module'});
  const finish=(fn,value)=>{clearTimeout(timer);w.terminate();fn(value)};
  const timer=setTimeout(()=>finish(reject,Error('Local computation timeout')),120000);
  w.onmessage=({data:r})=>r.error?finish(reject,Error(r.error)):finish(resolve,r);
  w.onerror=()=>finish(reject,Error('Local source worker unavailable'));
  w.postMessage(data,transfer);
 });
}
function download(name,obj){
 const url=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)+'\n'],{type:'application/json'}));
 const a=element('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
export async function inspectHostedAnatomy({client,id,ct,inventory,guard,revalidate,retain,host}){
 guard();
 const meta=selectProviderArtifacts(inventory,ct),read=async m=>{
  if(m.bytes>8*1024*1024)throw Error('Provider metadata exceeds 8 MiB');
  const bytes=await client.asset(id,m);guard();return JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(bytes));
 };
 const [receipt,atlas,territories,morphometry]=await Promise.all([read(meta.receipt),read(meta.atlas),read(meta.territories),read(meta.morphometry)]);
 guard();
 const prepared=prepareProviderEvidence({inventory,ct,receipt,atlas,territories,morphometry});
 if(!await revalidate(prepared.required))throw Error('Anatomy source authorization changed');guard();
 const bytes=await client.asset(id,meta.lobes);guard();
 const {report}=await workerCall({kind:'verify',prepared,bytes},[bytes]);
 if(!await revalidate(prepared.required))throw Error('Anatomy source authorization changed');guard();retain(prepared.required);
 host.replaceChildren(element('h3','Digital twin source anatomy'));
 host.append(element('p','Normalized CT publication verified; native label bytes independently recounted. Anatomical review is pending. No new upload or storage.'));
 host.append(makeTable(['Lobe','Native voxels','Mask mL','Fraction'],report.lobar.lobes.map(r=>[
  r.lobe,r.voxel_count.toLocaleString('en-US'),fmt(r.volume_ml),Number.isFinite(r.fraction)?fmt(r.fraction*100)+'%':'—'])));
 host.append(element('p','Labeled anatomy: '+fmt(report.lobar.total_labeled_volume_ml)+' mL · not a functional resting gas volume.'));
 host.append(element('p',report.lobar.flags.length?'Profile withheld: '+report.lobar.flags.join(' · '):'Native count, grid, boundary, centroid and publication checks passed.'));
 host.append(makeTable(['Source network','Receipt status'],Object.entries(report.network_sources).map(([k,v])=>[k,v.state.replaceAll('_',' ').toLowerCase()])));
 host.append(element('p','Graph: '+(report.network_graph?'published, review pending':'not available')+'. Network masks are receipt-linked, not independently recounted here.'));
 const save=element('button','Save source evidence JSON');save.type='button';
 const saveReceipt=element('button','Save network receipt JSON');saveReceipt.type='button';saveReceipt.disabled=!report.network_graph;
 const message=element('p','Local exports contain source hashes and research measurements. Store appropriately.');
 const valid=async()=>{guard();if(!await revalidate(prepared.required))throw Error('Case evidence no longer authorized');guard()};
 const execute=async(fn,button)=>{button.disabled=true;try{await valid();await fn();await valid();}catch(e){try{guard();message.textContent='Withheld: '+e.message}catch{}}finally{if(button.isConnected)button.disabled=false}};
 save.onclick=()=>execute(async()=>download('dt08-source-anatomy.json',report),save);
 saveReceipt.onclick=()=>execute(async()=>download('dt08-network-receipt.json',{
  ct_sha256:report.ct_sha256,lobes_sha256:report.lobes_sha256,graph_sha256:report.network_graph.sha256,
  airway_sha256:report.network_sources.airway.sha256,artery_sha256:report.network_sources.artery.sha256,vein_sha256:report.network_sources.vein.sha256,same_source_attested:true,
  publication:report.publication
 }),saveReceipt);
 host.append(save,saveReceipt,message);
 if(report.state==='NATIVE_LOBES_REVIEW_PENDING'){
  const group=element('div'),form=element('form'),label=element('label','Independent assumed total resting gas volume (mL)'),input=element('input'),run=element('button','Run conditional profile');
  input.type='number';input.min='1';input.step='any';input.required=true;
  label.append(input);run.type='submit';form.append(label,run);group.append(element('h4','Conditional digital twin scenario'),element('p','CT lobe fractions distribute this assumption only. All other physiology remains synthetic; this is not a calibrated individual.'),form);
  const output=element('div');group.append(output);host.append(group);
  input.oninput=()=>output.replaceChildren();
  form.onsubmit=e=>{e.preventDefault();output.replaceChildren();message.textContent='Computing conditional scenario…';
   const assumed=Number(input.value);input.disabled=true;
   void execute(async()=>{
    const result=await workerCall({kind:'run',report,assumption:{basis:'INDEPENDENT_ASSUMED_TOTAL_RESTING_GAS_VOLUME',unit:'mL',value:assumed}});
    await valid();const s=result.scenario;
    output.replaceChildren(makeTable(['Lobe','Assumed gas mL','Inspired L/min','Perfusion L/min'],s.lobes.map(r=>{
     const p=s.prediction.lobes.find(x=>x.lobe===r.lobe);return [r.lobe,fmt(r.assumed_resting_gas_ml),fmt(p.inspired_L_min),fmt(p.perfusion_L_min)];
    })),element('p','Existing coarse/fine conservation checks passed for the conditional research scenario.'));
    message.textContent='Conditional scenario completed; not patient calibration.';
   },run).finally(()=>{if(input.isConnected)input.disabled=false});
  };
 }
 if(typeof client.jobs==='function'&&typeof client.capabilities==='function'){
  const review=await import('./dt08-refinement-review.mjs');guard();
  await review.mountRefinement({client,id,ct,inventory,receipt,sourceRequired:prepared.required,guard,revalidate,retain,host});
 }
 return report;
}

