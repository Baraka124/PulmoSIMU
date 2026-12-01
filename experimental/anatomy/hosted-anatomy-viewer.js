/* INT03D: ephemeral same-origin anatomy viewer; no credentials or storage. */
(function(root){"use strict";
const protocol="pulmo.hosted-anatomy/1";
function open({container,load,active,status,fieldOnly=false,rodOnly=false,context=null,initialRoute=null,transition=null,onFailure=()=>{}}){
 const origin=location.origin,nonce=crypto.randomUUID();
 let frame=null,closed=false,listener=null,timer=null,rejectWait=null,evidence=null,switching=false,lastRequest=0;
 function routeMessage(payload,route,request=0){const base={protocol,nonce,type:route.kind,context,routeId:route.id,request};if(route.kind==='field')return [{...base,fieldBytes:payload.fieldBytes,publicationBytes:payload.publicationBytes,asset:payload.asset,inventory:payload.inventory,index:payload.index,timeIndex:payload.timeIndex},[payload.fieldBytes,payload.publicationBytes]];return [{...base,bytes:payload.bytes,evidence:payload.evidence,metadataBytes:payload.metadataBytes,metadataSha256:payload.metadataSha256,maskSha256:payload.maskSha256},[payload.bytes,payload.metadataBytes]];}
 const onSwitch=async e=>{if(closed||!context||!transition||e.origin!==origin||e.source!==frame?.contentWindow||e.data?.protocol!==protocol||e.data.nonce!==nonce||e.data.type!=='station-request'||switching||!Number.isSafeInteger(e.data.request)||e.data.request<=lastRequest)return;lastRequest=e.data.request;switching=true;try{guard();const route=root.PulmoHostedCampus.route(context,e.data.routeId);status('Verifying station '+route.label+'…');const payload=await transition(route);if(closed)throw Error('Viewer closed');evidence=payload.evidence;guard();const [message,transfers]=routeMessage(payload,route,lastRequest);await wait('loaded',()=>frame.contentWindow.postMessage(message,origin,transfers),lastRequest);guard();status('Case-linked '+route.label+' · research inspection');}catch{if(!closed)frame?.contentWindow?.postMessage({protocol,nonce,type:'station-error',request:lastRequest},origin);close();status('Station transfer rejected; reopen the authorized case.');onFailure();}finally{switching=false;}};
 const guard=()=>{if(closed||!active(evidence))throw Error("Case access ended");};
 function close(){
  if(closed)return;closed=true;clearTimeout(timer);
  window.removeEventListener('message',onSwitch);if(listener)window.removeEventListener("message",listener);
  if(rejectWait)rejectWait(Error("Viewer closed"));
  if(frame){try{frame.contentWindow?.postMessage({protocol,nonce,type:"close"},origin);}catch{}frame.remove();frame=null;}
 }
 function wait(type,send,request=0){return new Promise((resolve,reject)=>{
  const finish=err=>{clearTimeout(timer);window.removeEventListener("message",listener);listener=null;rejectWait=null;err?reject(err):resolve();};
  rejectWait=finish;
  listener=e=>{if(e.origin!==origin||e.source!==frame?.contentWindow||e.data?.protocol!==protocol||e.data?.nonce!==nonce)return;
   if(type==="loaded"&&(e.data.request??0)!==request)return;if(e.data.type==="rejected")finish(Error("Immersive geometry rejected"));else if(e.data.type===type)finish();};
  window.addEventListener("message",listener);
  timer=setTimeout(()=>finish(Error("Immersive viewer did not respond")),120000);
  try{send();}catch(e){finish(e);}
 });}
 async function run(){
  guard();status(rodOnly?"Verifying instrument research evidence…":fieldOnly?"Verifying experiment samples…":"Verifying case geometry…");const payload=await load();evidence=payload.evidence;guard();
  frame=document.createElement("iframe");frame.title=rodOnly?"Hosted instrument mechanics":fieldOnly?"Hosted numerical inspection":"Hosted immersive anatomy";frame.className="hosted-anatomy-frame";frame.referrerPolicy="no-referrer";frame.allow="xr-spatial-tracking 'self'";frame.src="../index.html?entry=desktop&hostedXR=1"+(rodOnly?"&hostedRod=1":fieldOnly?"&hostedField=1":"")+"#"+nonce;
  await wait("ready",()=>container.append(frame));guard();
  await wait("loaded",()=>{if(rodOnly){frame.contentWindow.postMessage({protocol,nonce,type:"rod",documents:payload.documents,inventory:payload.inventory,sourceSha:payload.sourceSha,settings:payload.settings},origin,Object.values(payload.documents));}else if(context){const route=root.PulmoHostedCampus.route(context,initialRoute);const [message,transfers]=routeMessage(payload,route);frame.contentWindow.postMessage(message,origin,transfers);}else if(fieldOnly)frame.contentWindow.postMessage({protocol,nonce,type:"field",fieldBytes:payload.fieldBytes,publicationBytes:payload.publicationBytes,asset:payload.asset,inventory:payload.inventory,index:payload.index,timeIndex:payload.timeIndex},origin,[payload.fieldBytes,payload.publicationBytes]);else frame.contentWindow.postMessage({protocol,nonce,type:"geometry",bytes:payload.bytes,evidence,metadataBytes:payload.metadataBytes,metadataSha256:payload.metadataSha256,maskSha256:payload.maskSha256},origin,[payload.bytes,payload.metadataBytes]);});guard();
  if(context)window.addEventListener("message",onSwitch);
  status(rodOnly?"Recomputed stationary centreline · independent instrument research":fieldOnly?"Verified computed samples · independent numerical inspection · no anatomical overlay":"Verified hosted anatomy loaded · research inspection only");
 }
 const promise=run().catch(e=>{close();throw e;});
 return Object.freeze({promise,close});
}
root.PulmoHostedAnatomyViewer=Object.freeze({open});
})(globalThis);
