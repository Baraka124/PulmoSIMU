"use strict";
importScripts("./hosted-microcirculation.js","./hosted-micro-fidelity.js","./hosted-dt-anatomy.js?v=QA0204","./hosted-dt-physiology.js?v=QA0204","./hosted-dt-calibration.js?v=QA0204");
self.onmessage=async({data:d})=>{try{const C=PulmoDTCalibration;
let result;if(d.type==="generate"){result=C.synthetic(d.preset,d.noise,d.context,d.geometry);result.packet_sha256=await C.digest(result.packet);}
else if(d.type==="fit"){result=C.calibrate(d.packet,{progress:p=>self.postMessage({id:d.id,progress:p})});result.packet_sha256=await C.digest(result.packet);result.result_sha256=await C.digest(result);}
else throw Error("Unknown calibration operation");self.postMessage({id:d.id,result});}catch(e){self.postMessage({id:d.id,error:e.message});}};

