'use strict';
importScripts('./segmentation-review.js?v=SEG05','./segmentation-advanced.js?v=SEG05B','./segmentation-mesh.js?v=SEG05B','./segmentation-graph.js?v=SEG06B2','./segmentation-topology.js?v=SEG06B2','./segmentation-network.js?v=SEG06B3');
self.onmessage=async ({data})=>{try{
 const fn={operate:PulmoSegAdvanced.operate,audit:PulmoSegAdvanced.audit,surface:PulmoSegAdvanced.surface,mesh:PulmoSegMesh.build,graph:PulmoSegGraph.bindGraph,topology:PulmoSegTopology.bindGraph,repair:PulmoSegTopology.bindRepair,network:PulmoSegNetwork.audit,caseReceipt:PulmoSegGraph.caseReceipt}[data.kind];
 if(!fn)throw Error('Unknown segmentation job');
 const result=await fn(data.input);if(data.kind==='mesh'){const digest=await crypto.subtle.digest('SHA-256',data.input.mask);result.report.packed_mask_sha256=Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,'0')).join('');}
 const transfer=[...new Set(Object.values(result).filter(v=>ArrayBuffer.isView(v)).map(v=>v.buffer))];
 self.postMessage({result},transfer);
}catch(e){self.postMessage({error:e.message});}};
