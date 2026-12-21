"use strict";
importScripts("./hosted-microcirculation.js","./hosted-micro-fidelity.js","./hosted-dt-anatomy.js?v=QA0204","./hosted-dt-physiology.js?v=QA0204","./hosted-dt-calibration.js?v=QA0204","./hosted-dt-longitudinal.js?v=QA0204","./hosted-dt-validation.js?v=QA0204");
self.onmessage=async({data:d})=>{try{const V=PulmoDTValidation,progress=p=>self.postMessage({id:d.id,progress:p});let result;
if(d.type==="forecast")result=await V.forecast(d.protocol,{progress});
else if(d.type==="evaluate"){const reference=await V.generateReference(d.protocol,d.predictions,{progress});result={reference,report:await V.compare(d.protocol,d.predictions,reference)};}
else if(d.type==="import"){const reference=await V.importReference(d.protocol,d.predictions,d.reference);result={reference,report:await V.compare(d.protocol,d.predictions,reference)};}
else throw Error("Unknown evaluation operation");self.postMessage({id:d.id,result});}catch(e){self.postMessage({id:d.id,error:e.message});}};

