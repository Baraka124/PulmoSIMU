const test=require("node:test");
const assert=require("node:assert/strict");
const {webcrypto}=require("node:crypto");
if(!globalThis.crypto)globalThis.crypto=webcrypto;
require("../../experimental/anatomy/hosted-client.js");
const {create}=globalThis.PulmoHostedClient;
const id="12345678-1234-1234-1234-123456789abc";
const config={backendOrigin:"https://example.up.railway.app"};
const response=x=>new Response(JSON.stringify(x),{status:200});
test("unconfigured or untrusted origin sends no requests",async()=>{
 for(const backendOrigin of [null,"https://example.com","https://example.up.railway.app.evil.com","http://example.up.railway.app"]){
  let sent=0;const c=create(async()=>{sent++;return response({});},Date.now,{backendOrigin});
  assert.equal(c.configured,false);await assert.rejects(c.signIn("a","b"));assert.equal(sent,0);
 }
});
test("fixed auth and backend, upload gates and verified asset",async()=>{
 const calls=[],bytes=new TextEncoder().encode("fixture");const hash=Buffer.from(await crypto.subtle.digest("SHA-256",bytes)).toString("hex");
 const c=create(async(url,opts)=>{calls.push({url,opts});if(url.includes("/auth/v1/token"))return response({access_token:"test-token",expires_in:100,user:{id}});
 if(url.includes("/assets/"))return new Response(bytes);
 return response({cases:[]});},Date.now,config);
 await assert.rejects(c.list());await c.signIn("test@example.invalid","fixture");
 assert.equal(c.valid(),true);await c.list();
 assert.match(calls[0].url,/supabase\.co\/auth\/v1\/token/);assert.equal(calls[1].url,config.backendOrigin+"/v1/cases");assert.equal(calls[1].opts.headers.Authorization,"Bearer test-token");assert.equal(calls[1].opts.redirect,"error");
 const file={name:"test.nii",size:10};await assert.rejects(c.upload(file,false,true,100));await assert.rejects(c.upload(file,true,false,100));await assert.rejects(c.upload(file,true,true,1));
 const meta={asset_id:"a".repeat(64),sha256:hash,bytes:bytes.length};
 assert.deepEqual(new Uint8Array(await c.asset(id,meta)),bytes);
 await assert.rejects(c.asset(id,{...meta,sha256:"f".repeat(64)}));
 c.clear();assert.equal(c.valid(),false);await assert.rejects(c.list());
});
test("session expiry blocks backend",async()=>{
 let t=0,calls=0;const c=create(async()=>{calls++;return response({access_token:"fixture",expires_in:1,user:{id}});},()=>t,config);
 await c.signIn("x","y");t=2000;await assert.rejects(c.list());assert.equal(calls,1);
});

test("owner-scoped deletion uses exact identifiers and explicit confirmation",async()=>{
 const calls=[],job="a".repeat(64),c=create(async(url,opts)=>{calls.push({url,opts});if(url.includes("/auth/v1/token"))return response({access_token:"test-token",expires_in:100,user:{id}});return response({deleted:true});},Date.now,config);
 await c.signIn("x","y");
 await c.deleteExperiment(id,job);await c.deleteCase(id);
 assert.equal(calls[1].url,config.backendOrigin+"/v1/cases/"+id+"/experiments/"+job);
 assert.equal(calls[1].opts.method,"DELETE");assert.equal(calls[1].opts.headers["X-Pulmo-Delete-Confirmation"],"experiment:"+job);
 assert.equal(calls[2].url,config.backendOrigin+"/v1/cases/"+id);assert.equal(calls[2].opts.headers["X-Pulmo-Delete-Confirmation"],"case:"+id);
 assert.throws(()=>c.deleteExperiment(id,"../bad"));assert.throws(()=>c.deleteCase("../bad"));c.clear();await assert.rejects(c.deleteCase(id));assert.equal(calls.length,3);
});

test("network context transfer is atlas-bound, owner-authenticated and byte-verified",async()=>{
 const calls=[],bytes=new TextEncoder().encode("verified network mesh"),sha=Buffer.from(await crypto.subtle.digest("SHA-256",bytes)).toString("hex"),atlas="b".repeat(64),meta={asset_id:"a".repeat(64),sha256:sha,bytes:bytes.length};
 const c=create(async(url,opts)=>{calls.push({url,opts});if(url.includes("/auth/v1/token"))return response({access_token:"test-token",expires_in:100,user:{id}});return new Response(bytes);},Date.now,config);
 await c.signIn("x","y");assert.deepEqual(new Uint8Array(await c.contextAsset(id,meta,atlas)),bytes);
 assert.equal(calls[1].url,config.backendOrigin+"/v1/cases/"+id+"/network-context/"+meta.asset_id);
 assert.equal(calls[1].opts.headers["X-Pulmo-Atlas-Sha256"],atlas);assert.equal(calls[1].opts.headers.Authorization,"Bearer test-token");
 await assert.rejects(c.contextAsset(id,{...meta,sha256:"c".repeat(64)},atlas),/integrity mismatch/);
 await assert.rejects(c.contextAsset(id,meta,"invalid"),/Invalid atlas identity/);
});
