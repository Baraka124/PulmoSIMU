import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {acceptedSeries,frameIndex} from './dt08-living-playback.mjs';
// Browser global for the UMD module when run in Node.
globalThis.PulmoMicrocirculation=createRequire(import.meta.url)('./hosted-microcirculation.js');
const {runReference}=await import('./dt08-coupled-reference.mjs');
for(const scenario of ['airway','vascular']){
 const result=runReference({scenario,lobe:'RLL',factor:3},p=>console.log(scenario,p));
 const data=acceptedSeries(result);
 assert.equal(data.baseline.length,201);
 assert.equal(data.perturbation.length,201);
 assert.equal(frameIndex(data.baseline,4),100);
 assert.equal(frameIndex(data.baseline,-1),0);
 assert.equal(frameIndex(data.baseline,999),200);
 assert.equal(frameIndex(data.baseline,.039),0);
 assert.equal(frameIndex(data.baseline,.04),1);
 assert.throws(()=>acceptedSeries({...result,source_graph_used:true}));
 assert.throws(()=>acceptedSeries({...result,numerical_acceptance:false}));
 const bad=structuredClone(result);bad.perturbation.fine.frames[50].lobes[0].airflow_L_s+=2;assert.throws(()=>acceptedSeries(bad));
 if(scenario==='airway')assert(result.delta.regional_inspired_L_min[4]<0);
 else assert(result.delta.regional_perfusion_L_min[4]<0);
 console.log('PASS',scenario,'exact shared clocks and regional closure; source and malformed frame rejection');
}
