/* Off-main-thread deterministic research experiments. No network or persistence. */
importScripts("./hosted-microcirculation.js?v=PM10","./hosted-micro-fidelity.js?v=PM25");
self.onmessage=({data})=>{try{const F=self.PulmoMicroFidelity,progress=(n,total)=>self.postMessage({progress:{n,total}});let result;
 if(data.mode==="solve")result=F.solve(data.boundary,data.parameters,progress);
 else if(data.mode==="sensitivity")result=F.sensitivity(data.request,progress);
 else if(data.mode==="convergence")result=F.convergence(data.request,progress);
 else throw Error("Unknown research operation");
 self.postMessage({result});
 }catch(e){self.postMessage({error:e.message||"Consolidation experiment failed"});}};
