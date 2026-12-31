'use strict';
importScripts('./segmentation-review.js?v=SEG05','./segmentation-advanced.js?v=SEG05B','./segmentation-mesh.js?v=DT087A','./segmentation-graph.js?v=SEG06B2','./segmentation-topology.js?v=SEG06B2','./segmentation-network.js?v=SEG06B3','./respiratory-field.js?v=DT087A','./dt08-verification.js?v=DT087A54B3','./dt08-native-twin.js?v=DT087A54B3','./dt08-mesh-contact.js?v=DT087A54B3','./dt08-hydraulic-geometry.js?v=DT087A54B3','./dt08-native-tiled.js?v=DT087A54B3','./dt08-centerline-refinement.js?v=A55','./dt08-reviewed-centerline.js?v=A56R2');
self.onmessage=async ({data})=>{try{
 const fn={operate:PulmoSegAdvanced.operate,audit:PulmoSegAdvanced.audit,surface:PulmoSegAdvanced.surface,mesh:PulmoSegMesh.build,graph:PulmoSegGraph.bindGraph,topology:PulmoSegTopology.bindGraph,repair:PulmoSegTopology.bindRepair,network:PulmoSegNetwork.audit,caseReceipt:PulmoSegGraph.caseReceipt,nativeTwin:PulmoNativeTwin.build,meshContact:PulmoMeshContact.audit,hydraulic:PulmoHydraulicGeometry.audit,tilePlan:PulmoNativeTiled.plan,tilePage:PulmoNativeTiled.page,tileBatch:PulmoNativeTiled.batch,guide:PulmoCenterlineRefinement.propose,junction:PulmoCenterlineRefinement.junction,retainRoute:PulmoReviewedCenterline.retain,reopenRoute:PulmoReviewedCenterline.reopen,compareRoutes:PulmoReviewedCenterline.compare}[data.kind];
 if(!fn)throw Error('Unknown segmentation job');
 const result=await fn(data.input);if(data.kind==='mesh'){const digest=await crypto.subtle.digest('SHA-256',data.input.mask);result.report.packed_mask_sha256=Array.from(new Uint8Array(digest),x=>x.toString(16).padStart(2,'0')).join('');}
 const transfer=[...new Set(Object.values(result).filter(v=>ArrayBuffer.isView(v)).map(v=>v.buffer))];
 if(data.kind==='nativeTwin')for(const o of result.objects){for(const a of [o.vertices,o.triangles,o.delta,...o.paths.flatMap(p=>[p.points,p.delta])])if(a)transfer.push(a.buffer);}
 self.postMessage({result},[...new Set(transfer)]);
}catch(e){self.postMessage({error:e.message});}};
