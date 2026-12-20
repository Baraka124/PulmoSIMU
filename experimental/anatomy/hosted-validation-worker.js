/* Off-main-thread file intake and comparisons. No network or persistence. */
importScripts("./hosted-validation.js?v=C05","./hosted-physiology-import.js?v=R2-PHY01");
self.onmessage=async({data})=>{
 try{
  const V=self.PulmoValidation,p=V.protocol(data.protocol),mask=p.mode==="mask",read=async f=>V.readFile(f,mask?V.MAX_MASK_BYTES:V.MAX_JSON,mask);
  self.postMessage({progress:"Reading and hashing candidate…"});const candidate=await read(data.candidate);if(mask&&p.expected_candidate_sha256&&candidate.sha256!==p.expected_candidate_sha256)throw Error("Candidate mask SHA-256 differs from locked protocol");
  self.postMessage({progress:"Reading and hashing reference…"});const reference=await read(data.reference);
  const decode=b=>new TextDecoder("utf-8",{fatal:true}).decode(b);
  self.postMessage({progress:"Computing independent-reference comparison…"});
  let result,identity=null;
  if(mask){result=V.mask(V.nifti(candidate.bytes),V.nifti(reference.bytes),p);}
  else{
   const c=V.readCandidate(JSON.parse(decode(candidate.bytes)));
   if(c.provenance==="MANUFACTURED_TEST_ONLY"&&p.relationship!=="manufactured")throw Error("Manufactured model cannot serve as an independent external candidate");
   identity={...c.source,extraction_provenance:c.provenance};
   const ref=p.mode==="flow"?self.PulmoMeasuredPhysiology.parse(decode(reference.bytes)):JSON.parse(decode(reference.bytes));
   result=V[p.mode](c,ref,p);
  }
  self.postMessage({report:await V.report(p,{candidate_sha256:candidate.sha256,reference_sha256:reference.sha256},result,identity)});
 }catch(e){self.postMessage({error:e.message||"Validation comparison failed"});}
};
