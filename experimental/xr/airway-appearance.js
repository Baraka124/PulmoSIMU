/* Reference airway visual profile and source-route metric. Not measured histology. */
(function(root){"use strict";
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
function profile(gen,length,t){
 if(!Number.isFinite(gen)||!Number.isFinite(length)||length<=0||!Number.isFinite(t))throw Error("Invalid reference profile");
 const g=clamp(gen,0,4),x=clamp(t,0,1),edge=clamp(Math.min(x,1-x)*10,0,1);
 // Regular ring appearance restricted to trachea; progressively irregular
 // bronchial cartilage representation, tapered at segment joins.
 return [length*(g===0?20:17),[1,.46,.22,.08,0][Math.floor(g)]*edge,g];
}
function partial(curve,t){
 if(!curve||!Number.isFinite(t))return 0;
 const a=curve.getLengths(128),u=clamp(t,0,1)*(a.length-1),i=Math.floor(u),j=Math.min(i+1,a.length-1);
 return a[i]+(a[j]-a[i])*(u-i);
}
function depth(segments,curves,id,t,mmPerUnit){
 if(!Number.isFinite(mmPerUnit)||mmPerUnit<=0)throw Error("Invalid scale");
 let length=partial(curves[id],t),seen=new Set([id]),cur=id;
 for(let i=0;i<64;i++){const p=Object.values(segments).find(s=>s.children?.includes(cur));if(!p)break;if(seen.has(p.id))throw Error("Cyclic reference tree");seen.add(p.id);length+=partial(curves[p.id],1);cur=p.id;}
 return length*mmPerUnit;
}
root.PulmoXRAirwayAppearance={profile,depth};if(typeof module!=="undefined")module.exports=root.PulmoXRAirwayAppearance;
})(globalThis);