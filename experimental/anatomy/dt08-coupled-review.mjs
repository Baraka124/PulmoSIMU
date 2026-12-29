/* Case-linked gate and independent manufactured reference instrument. No source
 * parameters or segmentation bytes are passed into the reference solver. */
import {LOBES,PROFILE} from './dt08-coupled-network.mjs';
import {mountLivingPlayback} from './dt08-living-playback.mjs';
const el=(tag,text)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=String(text);return e};
const btn=text=>{const b=el('button',text);b.type='button';return b};
const table=(heads,rows)=>{const t=el('table'),h=t.createTHead().insertRow();for(const x of heads)h.append(el('th',x));const b=t.createTBody();for(const vals of rows){const row=b.insertRow();for(const x of vals)row.append(el('td',x))}return t};
const num=(x,d=3)=>Number.isFinite(x)?x.toFixed(d):'—',sci=x=>Number.isFinite(x)?x.toExponential(2):'—';
const status=x=>{const p=el('p',x);p.setAttribute('role','status');return p};
const check=(x,m)=>{if(!x)throw Error(m)};
function select(label,values){const l=el('label',label+' '),s=el('select');s.setAttribute('aria-label',label);for(const [v,t] of values){const o=el('option',t);o.value=v;s.append(o)}l.append(s);return [l,s]}
export function mountCoupledReview({bound,read,valid,active,host}){
 const panel=el('section');panel.className='dt08-coupled-review';panel.append(el('h3','DT.08.5 · Coupled physiology'),el('p','Source-specific coupling: WITHHELD. Published refinement does not authorize hydraulic topology, roots, terminal matching or physiological parameters.'));host.append(panel);
 let working=false,currentWorker=null,cancelCall=null;
 const live=()=>active()&&panel.isConnected,ensure=()=>check(live(),'Case access ended');
 const observer=new MutationObserver(()=>{if(!live()){cancelCall?.('Case access ended');observer.disconnect()}});observer.observe(document.body,{childList:true,subtree:true});
 const audit=btn('Audit native graph readiness'),auditStatus=status('Independent native graph recount available on demand.'),auditResult=el('div');panel.append(audit,auditStatus,auditResult);
 const ref=el('section');ref.append(el('h4','Manufactured coupled-physiology reference'),el('p','Independent of this case. Exact tree pressure flow, conservative junction mixing, dynamic cardiopulmonary storage, gas exchange and feedback. No CT-derived values enter this run.'));
 const [scenarioLabel,scenario]=select('Reference perturbation',[['airway','Increase airway resistance'],['vascular','Increase microvascular resistance']]);const [lobeLabel,lobe]=select('Reference lobe',LOBES.map(x=>[x,x]));lobe.value='RLL';const [factorLabel,factor]=select('Resistance multiplier',[[1.5,'1.5×'],[2,'2×'],[3,'3×'],[4,'4×']]);factor.value='3';
 const run=btn('Run coupled reference'),cancel=btn('Cancel local calculation'),message=status('Ready. Baseline and perturbation use two time steps each.'),result=el('div');cancel.disabled=true;
 const controls=el('div');controls.append(scenarioLabel,lobeLabel,factorLabel,run,cancel);ref.append(controls,message,result);panel.append(ref);
 function busy(on){working=on;audit.disabled=on||bound.report.R1?.state!=='CANDIDATE_REVIEW_PENDING';run.disabled=on;scenario.disabled=lobe.disabled=factor.disabled=on;cancel.disabled=!currentWorker;}
 function call(data,onProgress){return new Promise((resolve,reject)=>{
  const w=new Worker(new URL('./dt08-coupled-worker.mjs',import.meta.url),{type:'module'});currentWorker=w;cancel.disabled=false;const finish=(fn,v)=>{if(currentWorker!==w)return;clearTimeout(timer);w.terminate();currentWorker=null;cancelCall=null;cancel.disabled=true;fn(v)};const timer=setTimeout(()=>finish(reject,Error('Local computation exceeded 120 s')),120000);cancelCall=m=>finish(reject,Error(m));w.onmessage=({data:r})=>{if(r.progress){if(live())onProgress?.(r.progress);return}r.error?finish(reject,Error(r.error)):finish(resolve,r.result)};w.onerror=()=>finish(reject,Error('Coupled physiology worker unavailable'));w.postMessage(data);
 });}
 cancel.onclick=()=>cancelCall?.('Local calculation canceled');
 // The audit obtains original verified graph bytes, not a graph derived from
 // mask-continuity paths. A topology pass would still not grant promotion.
 audit.onclick=async()=>{if(working)return;busy(true);auditResult.replaceChildren();auditStatus.textContent='Verifying source publication and independently recounting topology…';try{
  await valid(bound.required);ensure();const meta=bound.source.find(a=>a.name==='atlas/network-graph.json');check(meta,'Source graph unavailable');const graph=await read(meta,64*1024*1024);ensure();
  const x=await call({kind:'audit',graph,report:bound.report,source:bound.source});await valid(bound.required);ensure();check(x.graph_sha256===meta.sha256&&x.source_coupling_allowed===false&&x.source_paths_used_as_edges===false,'Unexpected admission state');
  auditResult.replaceChildren(table(['Network','Original components','Candidate components','Graph cycles','Seam nodes','Unassigned terminal candidates','Readiness'],x.rows.map(r=>[r.network,r.components,r.candidate_components,r.cycles,r.seams,r.unassigned_terminals,r.problems.length?r.problems.join(' · ').toLowerCase().replaceAll('_',' '):'Topology only passed'])),el('p','Still required: independent anatomical assessment, reviewed inlet/outlet roots, complete same-lobe distal pairing, physiological parameter provenance and held-out validation. No candidate path was admitted as a hydraulic edge.'));
  auditStatus.textContent=x.topology_ready?'Native topology checks passed; source-specific physiology still withheld.':'Native topology independently recounted; source-specific physiology withheld.';
 }catch(e){if(live())auditStatus.textContent='Source audit withheld: '+e.message}finally{if(live())busy(false)}};
 const reset=()=>{result.replaceChildren();message.textContent='Ready. Baseline and perturbation use two time steps each.'};scenario.onchange=lobe.onchange=factor.onchange=reset;
 run.onclick=async()=>{if(working)return;busy(true);result.replaceChildren();message.textContent='Preparing manufactured reference…';try{
  // Case access guard is retained; the numerical worker receives ONLY the
  // selected synthetic scenario, never source masks, graph, hashes or CT.
  await valid(bound.required);ensure();const config={scenario:scenario.value,lobe:lobe.value,factor:Number(factor.value)},r=await call({kind:'reference',config},p=>{message.textContent='Computing '+p+'…'});await valid(bound.required);ensure();check(r?.profile===PROFILE&&r.origin==='MANUFACTURED_REFERENCE_ONLY'&&r.source_graph_used===false&&r.clinical_validated===false&&JSON.stringify(r.config)===JSON.stringify(config),'Reference provenance mismatch');
  const a=r.baseline.fine.summary,b=r.perturbation.fine.summary,metrics=[['Tidal volume (L)','tidal_volume_L'],['Mean PA pressure (mmHg)','mean_PA_mmHg'],['Mean PaO₂ (mmHg)','mean_PaO2_mmHg'],['Mean PaCO₂ (mmHg)','mean_PaCO2_mmHg'],['Mean cardiac output (L/min)','mean_cardiac_output_L_min']];
  const checks=table(['Numerical check','Baseline','Perturbation'],[['Time-step sensitivity (.002 / .001 s)',r.baseline.step_converged?'PASS':'WITHHELD',r.perturbation.step_converged?'PASS':'WITHHELD'],['Last-cycle drift',r.baseline.cycle_stable?'PASS':'WITHHELD',r.perturbation.cycle_stable?'PASS':'WITHHELD'],['Blood volume residual (mL)',sci(r.baseline.fine.audit.max_blood_volume_residual_ml),sci(r.perturbation.fine.audit.max_blood_volume_residual_ml)],['Max species residual (mL STPD)',sci(Math.max(...r.baseline.fine.audit.max_species_residual_ml)),sci(Math.max(...r.perturbation.fine.audit.max_species_residual_ml))],['Air junction residual (L/s)',sci(r.baseline.fine.network_audit.max_air_junction_residual_L_s),sci(r.perturbation.fine.network_audit.max_air_junction_residual_L_s)],['Blood junction residual (mL/s)',sci(r.baseline.fine.network_audit.max_blood_junction_residual_ml_s),sci(r.perturbation.fine.network_audit.max_blood_junction_residual_ml_s)]]);
  result.append(el('h5',r.numerical_acceptance?'Reference numerical checks passed':'Reference did not meet numerical acceptance'),checks);
  if(r.numerical_acceptance){result.append(table(['Reference endpoint','Baseline','Perturbed','Δ'],metrics.map(([name,k])=>[name,num(a[k]),num(b[k]),num(r.delta[k])])),table(['Lobe','Fresh gas (L/min)','Δ fresh gas','Venous outflow (L/min)','Δ outflow'],LOBES.map((l,i)=>[l,num(b.regional_inspired_L_min[i]),num(r.delta.regional_inspired_L_min[i]),num(b.regional_perfusion_L_min[i]),num(r.delta.regional_perfusion_L_min[i])])),el('p','Reference feedback response only. Fresh gas is direct ambient-gas delivery in the zero-storage tree closure; it is not clinically measured alveolar ventilation. No clinical prediction or patient-specific V/Q.'));}
  else result.append(el('p','Endpoint differences are withheld when time-step sensitivity or cycle-drift limits fail.'));
  if(r.numerical_acceptance){try{mountLivingPlayback(result,r,live);}catch(e){result.append(el('p','Playback withheld: '+e.message));}}
  message.textContent=r.numerical_acceptance?'Manufactured coupled reference completed; source-specific coupling remains withheld.':'Manufactured calculation completed, but numerical gate withheld its endpoints.';
 }catch(e){if(live())message.textContent='Reference withheld: '+e.message}finally{if(live())busy(false)}};
 busy(false);
}
