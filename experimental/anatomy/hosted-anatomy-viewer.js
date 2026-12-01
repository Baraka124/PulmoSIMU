/* INT03D: ephemeral same-origin anatomy viewer; no credentials or storage. */
(function(root){"use strict";
const protocol="pulmo.hosted-anatomy/1";
function open({container,load,active,status,fieldOnly=false}){
 const origin=location.origin,nonce=crypto.randomUUID();
 let frame=null,closed=false,listener=null,timer=null,rejectWait=null,evidence=null;
 const guard=()=>{if(closed||!active(evidence))throw Error("Case access ended");};
 function close(){
  if(closed)return;closed=true;clearTimeout(timer);
  if(listener)window.removeEventListener("message",listener);
  if(rejectWait)rejectWait(Error("Viewer closed"));
  if(frame){try{frame.contentWindow?.postMessage({protocol,nonce,type:"close"},origin);}catch{}frame.remove();frame=null;}
 }
 function wait(type,send){return new Promise((resolve,reject)=>{
  const finish=err=>{clearTimeout(timer);window.removeEventListener("message",listener);listener=null;rejectWait=null;err?reject(err):resolve();};
  rejectWait=finish;
  listener=e=>{if(e.origin!==origin||e.source!==frame?.contentWindow||e.data?.protocol!==protocol||e.data?.nonce!==nonce)return;
   if(e.data.type==="rejected")finish(Error("Immersive geometry rejected"));else if(e.data.type===type)finish();};
  window.addEventListener("message",listener);
  timer=setTimeout(()=>finish(Error("Immersive viewer did not respond")),120000);
  try{send();}catch(e){finish(e);}
 });}
 async function run(){
  guard();status(fieldOnly?"Verifying experiment samples…":"Verifying case geometry…");const payload=await load();evidence=payload.evidence;guard();
  frame=document.createElement("iframe");frame.title=fieldOnly?"Hosted numerical inspection":"Hosted immersive anatomy";frame.className="hosted-anatomy-frame";frame.referrerPolicy="no-referrer";frame.allow="xr-spatial-tracking 'self'";frame.src="../index.html?entry=desktop&hostedXR=1"+(fieldOnly?"&hostedField=1":"")+"#"+nonce;
  await wait("ready",()=>container.append(frame));guard();
  await wait("loaded",()=>{if(fieldOnly)frame.contentWindow.postMessage({protocol,nonce,type:"field",fieldBytes:payload.fieldBytes,publicationBytes:payload.publicationBytes,asset:payload.asset,inventory:payload.inventory,index:payload.index,timeIndex:payload.timeIndex},origin,[payload.fieldBytes,payload.publicationBytes]);else frame.contentWindow.postMessage({protocol,nonce,type:"geometry",bytes:payload.bytes,evidence,metadataBytes:payload.metadataBytes,metadataSha256:payload.metadataSha256,maskSha256:payload.maskSha256},origin,[payload.bytes,payload.metadataBytes]);});guard();
  status(fieldOnly?"Verified computed samples · independent numerical inspection · no anatomical overlay":"Verified hosted anatomy loaded · research inspection only");
 }
 const promise=run().catch(e=>{close();throw e;});
 return Object.freeze({promise,close});
}
root.PulmoHostedAnatomyViewer=Object.freeze({open});
})(globalThis);
