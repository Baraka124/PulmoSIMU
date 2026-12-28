import {verifyProviderLabels} from './dt08-hosted-source.mjs';
import {runVolumeScenario} from './dt08-profile-bridge.mjs';
self.onmessage=async({data})=>{
 try{
  if(data.kind==='verify')postMessage({report:await verifyProviderLabels(data.prepared,data.bytes)});
  else if(data.kind==='run')postMessage({scenario:runVolumeScenario(data.report,data.assumption)});
  else throw Error('Unsupported source operation');
 }catch(e){postMessage({error:e.message||'Native label verification failed'})}
};
