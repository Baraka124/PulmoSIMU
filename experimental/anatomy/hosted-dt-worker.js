"use strict";
importScripts("./hosted-microcirculation.js","./hosted-micro-fidelity.js","./hosted-dt-anatomy.js?v=QA0204","./hosted-dt-physiology.js?v=QA0204");
self.onmessage=({data:d})=>{try{const a=PulmoDTAnatomy.build(d.anatomy);let result;if(d.type==="geometry")result=a;else if(d.type==="scenarios")result=PulmoDTAnatomy.uncertainty(d.anatomy);else if(d.type==="solve")result=PulmoDTPhysiology.compare(d.physiology,a);else if(d.type==="refine")result=PulmoDTPhysiology.refinement(d.physiology,a);else throw Error("Unknown DT operation");self.postMessage({id:d.id,result});}catch(e){self.postMessage({id:d.id,error:e.message});}};

