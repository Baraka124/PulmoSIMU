import {inspectNativeGraph} from './dt08-coupled-network.mjs';
self.onmessage=async({data})=>{try{
 if(data.kind==='audit'){self.postMessage({result:inspectNativeGraph(data.graph,data.report,data.source)});return;}
 if(data.kind==='reference'){const {runReference}=await import('./dt08-coupled-reference.mjs');const result=runReference(data.config,progress=>self.postMessage({progress}));self.postMessage({result});return;}
 throw Error('Unsupported DT.08.5 worker operation');
}catch(e){self.postMessage({error:String(e?.message||e)})}};
