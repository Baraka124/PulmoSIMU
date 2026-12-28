import {inspectSource} from './dt08-anatomy.mjs';
import {volumeScenario,runVolumeScenario} from './dt08-profile-bridge.mjs';
let report=null;
self.onmessage=async({data})=>{
 try{
  if(data.kind==='inspect'){
   report=null;
   const ct=await data.ct.arrayBuffer(),labels=data.labels?await data.labels.arrayBuffer():null;
   report=await inspectSource({ct,labels,manifest:data.manifest});
   postMessage({kind:'inspection',report});
  }else if(data.kind==='allocate'||data.kind==='run'){
   const fn=data.kind==='run'?runVolumeScenario:volumeScenario;
   postMessage({kind:'scenario',scenario:fn(report,data.assumption)});
  }
 }catch(e){postMessage({kind:'error',message:e.message||'Local computation failed'})}
};
