/* Keep arterial generation and audit off the inspector rendering thread. */
importScripts("r3-reference-contract.js","r3-central-geometry.js","r3-lobar-domains.js","r3-peripheral-airways.js","r3-pulmonary-arteries.js");
self.onmessage=e=>{try{const {m,q}=e.data,a=self.PulmoR3Arteries,v=a.generate(m,q),audit=a.verify(v,m,q);if(!audit.ok)throw Error(audit.errors.join(";"));self.postMessage({v,audit});}catch(error){self.postMessage({error:String(error.message||error)});}};
