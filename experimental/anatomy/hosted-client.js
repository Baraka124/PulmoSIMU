/* AUT-C10: isolated, in-memory authenticated hosted case transport. */
(function(root){
"use strict";
const origin="https://jcspwnszghckrsfguvcl.supabase.co",key="sb_publishable_XOL4Iegkrz0KqhQ4q6m36A_hsKU-QJM";
const uuid=/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const hash=/^[0-9a-f]{64}$/;
function create(fetcher=globalThis.fetch.bind(globalThis),clock=()=>Date.now(),config=root.PulmoHostedConfig){
 let session=null,epoch=0,controller=new AbortController();
 const backend=config?.backendOrigin;
 const configured=typeof backend==="string"&&/^https:\/\/[a-z0-9-]+\.up\.railway\.app$/.test(backend);
 const valid=()=>!!session&&session.until>clock();
 const cancelPending=()=>{epoch++;controller.abort();controller=new AbortController();};
 const clear=()=>{session=null;cancelPending();};
 const guard=()=>{if(!configured)throw Error("Hosted endpoint is not configured");};
 const path=id=>{if(!uuid.test(id))throw Error("Invalid case ID");return "/v1/cases/"+id;};
 async function call(base,route,{method="GET",body,headers={},token,limit=20000,authenticated=false}={},consume){
  guard();const generation=epoch;
  if(authenticated&&!valid()){clear();throw Error("Sign in required");}
  const local=new AbortController(),globalSignal=controller.signal;
  const abort=()=>local.abort();globalSignal.addEventListener("abort",abort,{once:true});
  const timer=setTimeout(abort,limit);
  try{
   const r=await fetcher(base+route,{method,body,headers:{...headers,...(token?{Authorization:"Bearer "+token}:{})},credentials:"omit",cache:"no-store",redirect:"error",referrerPolicy:"no-referrer",signal:local.signal});
   if(generation!==epoch||(authenticated&&!valid()))throw Error("Session changed");
   if(!r.ok){
    if(authenticated&&(r.status===401||r.status===403))clear();
    const e=Error("Service request rejected ("+r.status+")");e.status=r.status;
    // Structured error codes only: no arbitrary backend text or raw payloads.
    try{const length=Number(r.headers?.get("content-length"));if(length>0&&length<=4096){const payload=await r.json();const code=payload?.detail?.code??payload?.code;if(typeof code==="string"&&/^[A-Z_]{1,80}$/.test(code))e.code=code;}}catch{}
    throw e;
   }
   return await consume(r,generation);
  }finally{clearTimeout(timer);globalSignal.removeEventListener("abort",abort);}
 }
 async function json(base,route,opts){
  return call(base,route,opts,async(response,generation)=>{
  if(response.status===204)return null;
  const reader=response.body?.getReader();if(!reader)throw Error("Response unavailable");
  const parts=[];let total=0;
  try{while(true){const {done,value}=await reader.read();if(done)break;total+=value.byteLength;if(total>8*1024*1024||generation!==epoch)throw Error("Response budget or session mismatch");parts.push(value);}}finally{await reader.cancel().catch(()=>{});}
  const data=JSON.parse(await new Blob(parts).text());if(generation!==epoch)throw Error("Session changed");return data;
  });
 }
 async function signIn(email,password){
  clear();const run=epoch;
  const v=await json(origin,"/auth/v1/token?grant_type=password",{method:"POST",headers:{apikey:key,"Content-Type":"application/json"},body:JSON.stringify({email,password})});
  if(run!==epoch||typeof v?.access_token!=="string"||!Number.isFinite(v.expires_in)||v.expires_in<=0||!uuid.test(v.user?.id))throw Error("Invalid session");
  session={token:v.access_token,until:clock()+Math.min(3600,v.expires_in)*1000};
 }
 async function signOut(){
  const token=session?.token;clear();if(token)await json(origin,"/auth/v1/logout?scope=local",{method:"POST",headers:{apikey:key},token});
 }
 const api=(route,options={})=>json(backend,route,{...options,authenticated:true,token:session?.token});
 async function upload(file,attested,hu,max){
  if(!attested||!file||!Number.isSafeInteger(file.size)||file.size<=0||file.size>Math.min(max||0,256*1024*1024))throw Error("Approved input and size required");
  if(!/\.(nii(?:\.gz)?|zip)$/i.test(file.name)||(/\.nii(?:\.gz)?$/i.test(file.name)&&!hu))throw Error("CT NIfTI requires explicit HU declaration; ZIP must contain classic CT DICOM");
  return api("/v1/cases",{method:"POST",headers:{"Content-Type":"application/octet-stream","X-Pulmo-Research-Attestation":"deidentified-research-only",...(hu?{"X-Pulmo-CT-Quantity":"HU"}:{})},body:file,limit:140000});
 }
 async function asset(id,meta,atlasSha=null){
  if(atlasSha!==null&&!hash.test(atlasSha))throw Error("Invalid atlas identity");
  if(!hash.test(meta?.asset_id)||!hash.test(meta?.sha256)||!Number.isSafeInteger(meta.bytes)||meta.bytes<=0||meta.bytes>128*1024*1024)throw Error("Asset metadata rejected");
  return call(backend,path(id)+(atlasSha?"/network-context/":"/assets/")+meta.asset_id,{authenticated:true,token:session?.token,limit:120000,headers:atlasSha?{"X-Pulmo-Atlas-Sha256":atlasSha}:{}},async(response,generation)=>{
  const reader=response.body?.getReader();if(!reader)throw Error("Asset stream unavailable");
  const parts=[];let count=0;
  try{while(true){const {done,value}=await reader.read();if(done)break;count+=value.byteLength;if(count>meta.bytes||generation!==epoch||!valid())throw Error("Asset transfer rejected");parts.push(value);}}finally{await reader.cancel().catch(()=>{});}
  if(count!==meta.bytes)throw Error("Asset length mismatch");
  const bytes=await new Blob(parts).arrayBuffer(),actual=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),x=>x.toString(16).padStart(2,"0")).join("");
  if(actual!==meta.sha256||generation!==epoch||!valid())throw Error("Asset integrity mismatch");
  return bytes;
  });
 }
 return Object.freeze({configured,valid,clear,cancelPending,signIn,signOut,capabilities:()=>json(backend,"/v1/capabilities"),list:()=>api("/v1/cases"),case:id=>api(path(id)),upload,
  preview:(id,digest,indices=null,mask=null,window=[-600,1500])=>{if(!hash.test(digest))throw Error("Normalized hash required");if(indices!==null&&(!Array.isArray(indices)||indices.length!==3||!indices.every(v=>Number.isInteger(v)&&v>=0&&v<2048)))throw Error("Invalid slice indices");if(mask!==null&&!hash.test(mask))throw Error("Invalid mask identity");if(!Array.isArray(window)||window.length!==2||!window.every(Number.isInteger)||window[0]<-2000||window[0]>3000||window[1]<1||window[1]>6000)throw Error("Invalid CT window");const query=new URLSearchParams({wc:String(window[0]),ww:String(window[1])});if(indices)query.set("indices",indices.join(","));if(mask)query.set("mask",mask);return api(path(id)+"/preview"+(query.size?"?"+query:""),{headers:{"X-Pulmo-Normalized-Sha256":digest},limit:60000});},
  anatomy:(id,digest)=>{if(!hash.test(digest))throw Error("Normalized hash required");return api(path(id)+"/anatomy",{method:"POST",headers:{"X-Pulmo-Normalized-Sha256":digest}});},
  evidence:id=>api(path(id)+"/evidence",{limit:120000}),
  retryAnatomy:(id,digest)=>{if(!hash.test(digest))throw Error("Normalized hash required");return api(path(id)+"/anatomy/retry",{method:"POST",headers:{"X-Pulmo-Normalized-Sha256":digest}});},
  retryExperiment:(id,job)=>{if(!hash.test(job))throw Error("Invalid experiment ID");return api(path(id)+"/experiments/"+job+"/retry",{method:"POST"});},
  deleteCase:id=>api(path(id),{method:"DELETE",headers:{"X-Pulmo-Delete-Confirmation":"case:"+id},limit:120000}),
  deleteExperiment:(id,job)=>{if(!hash.test(job))throw Error("Invalid experiment ID");return api(path(id)+"/experiments/"+job,{method:"DELETE",headers:{"X-Pulmo-Delete-Confirmation":"experiment:"+job},limit:120000});},
  jobs:id=>api(path(id)+"/experiments"),assets:id=>api(path(id)+"/assets"),asset,contextAsset:(id,meta,atlasSha)=>asset(id,meta,atlasSha),
  experiment:(id,request)=>api(path(id)+"/experiments",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(request)})});
}
root.PulmoHostedClient=Object.freeze({create});
})(globalThis);

