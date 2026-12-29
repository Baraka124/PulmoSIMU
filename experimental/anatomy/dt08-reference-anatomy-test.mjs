import assert from 'node:assert/strict';
import {referenceLobes,signedVolume,deformLobe} from './dt08-reference-anatomy.mjs';
assert.equal(referenceLobes.length,5);
for(const l of referenceLobes){
 assert(l.volume>0&&Number.isFinite(l.volume));
 const edges=new Map();
 for(const f of l.faces)for(let k=0;k<3;k++){
  const a=f[k],b=f[(k+1)%3],key=[Math.min(a,b),Math.max(a,b)].join(','),e=edges.get(key)||[0,0];e[0]++;e[1]+=a<b?1:-1;edges.set(key,e);
 }
 assert([...edges.values()].every(([n,s])=>n===2&&s===0));
 for(const ratio of [.65,1,1.15,1.8]){
  const v=deformLobe(l,ratio);assert(Math.abs(signedVolume(v,l.faces)/l.volume-ratio)<1e-10);
 }
}
assert.throws(()=>deformLobe(referenceLobes[0],0));
console.log('PASS: five closed oriented lobar meshes; exact anisotropic volume scaling at four ratios');
