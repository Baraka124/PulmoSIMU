"use strict";
importScripts("./hosted-microcirculation.js","./hosted-micro-fidelity.js","./hosted-dt-anatomy.js?v=QA0204","./hosted-dt-physiology.js?v=QA0204","./hosted-dt-calibration.js?v=QA0204","./hosted-dt-longitudinal.js?v=QA0204");
self.onmessage=async({data:d})=>{try{
 const D=PulmoDTLongitudinal,C=PulmoDTCalibration,progress=p=>self.postMessage({id:d.id,progress:p});
 let result;
 if(d.type==="demo")result=D.demo({noise:d.noise,progress});
 else if(d.type==="start")result=await D.start(d.packet,d.process,{progress});
 else if(d.type==="append")result=await D.append(d.journal,d.packet,d.day,{progress});
 else if(d.type==="replay")result=await D.replay(d.input,{progress});
 else if(d.type==="continue"){
  const input=D.validateReplay(d.input);let j=d.journal;await D.verify(j);
  const old=D.replayInput(j);if(C.canonical(old.process)!==C.canonical(input.process)||C.canonical(old.events)!==C.canonical(input.events.slice(0,old.events.length))||old.events.length>=input.events.length)throw Error("Pending events must extend the verified trajectory");
  for(let i=old.events.length;i<input.events.length;i++){const e=input.events[i];j=await D.append(j,e.packet,e.day,{progress:p=>progress({...p,event:i+1,total:input.events.length})});}
  result=j;
 }else throw Error("Unknown longitudinal operation");
 if(d.type!=="demo")await D.verify(result);
 self.postMessage({id:d.id,result});
}catch(e){self.postMessage({id:d.id,error:e.message});}};

