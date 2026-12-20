/* PM.01–10: off-main-thread pressure/flow solve; no network or persistence. */
importScripts("./hosted-microcirculation.js?v=PM10");
self.onmessage=({data})=>{try{const result=self.PulmoMicrocirculation.solve(data.boundary,data.parameters,(n,total)=>self.postMessage({progress:{n,total}}));self.postMessage({result});}catch(e){self.postMessage({error:e.message||"Microvascular solve failed"});}};
