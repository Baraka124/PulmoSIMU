/* Venous routing is isolated from the arterial worker and renderer. */
importScripts("r3-reference-contract.js","r3-central-geometry.js","r3-lobar-domains.js","r3-peripheral-airways.js","r3-pulmonary-arteries.js?v=R3-03C","r3-pulmonary-veins.js?v=R3-04B");
self.onmessage=e=>{try{const {m,q,a}=e.data,api=self.PulmoR3Veins,baseline=api.generate(m,q,a),v=api.refine(m,q,a,baseline),audit=api.verifyRefined(v,m,q,a,baseline);if(!audit.ok)throw Error(audit.errors.join(";"));self.postMessage({v,audit,baseline});}catch(error){self.postMessage({error:String(error.message||error)});}};
