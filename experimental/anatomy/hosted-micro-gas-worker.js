/* Local worker; immutable source results in, research transport result out. */
importScripts("./hosted-microcirculation.js?v=PM10","./hosted-micro-fidelity.js?v=PM25","./hosted-micro-gas.js?v=PM35");
self.onmessage=({data})=>{try{const G=self.PulmoMicroGas,fn=data.mode==="solve"?G.solve:data.mode==="refine"?G.refinement:null;if(!fn)throw Error("Unknown gas operation");self.postMessage({result:fn(data.vascular,data.ventilation,data.parameters,(n,total)=>self.postMessage({progress:{n,total}}))});}catch(e){self.postMessage({error:e.message||"Gas transport failed"});}};
