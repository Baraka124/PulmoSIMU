/* HMI03–04: display-space gesture policy. No tissue forces or anatomical deformation. */
(function(root){"use strict";
const finite3=v=>Array.isArray(v)&&v.length===3&&v.every(Number.isFinite),sub=(a,b)=>a.map((v,i)=>v-b[i]),add=(a,b)=>a.map((v,i)=>v+b[i]),mul=(a,k)=>a.map(v=>v*k),mid=(a,b)=>mul(add(a,b),.5),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],length=a=>Math.hypot(...a),unit=a=>mul(a,1/length(a)),clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const modes=Object.freeze(['free','translate','rotate','scale','anchor']),axes=Object.freeze(['free','x','y','z']);
function createGraspGate(){let openAt=null,armed=false,closedBefore=false;
 function reset(){openAt=null;armed=closedBefore=false;}
 function step({valid,closed,open,time}){if(!valid||!Number.isFinite(time)){reset();return false;}
 if(!closed&&open){if(openAt===null)openAt=time;if(time-openAt>=80)armed=true;}else openAt=null;
 const edge=closed&&!closedBefore&&armed;closedBefore=closed;if(closed)armed=false;return edge;}
 return {reset,step};}
function rotation(a,b,axis){
 if(axis!=='free'){const n={x:[1,0,0],y:[0,1,0],z:[0,0,1]}[axis],p=sub(a,mul(n,dot(a,n))),q=sub(b,mul(n,dot(b,n)));if(length(p)<.025||length(q)<.025)return null;const u=unit(p),v=unit(q),theta=Math.atan2(dot(n,cross(u,v)),clamp(dot(u,v),-1,1));return [...mul(n,Math.sin(theta/2)),Math.cos(theta/2)];}
 const u=unit(a),v=unit(b),d=clamp(dot(u,v),-1,1);if(d<-.9999)return null;const q=[...cross(u,v),1+d],norm=length(q);return q.map(x=>x/norm);}
function plan({left,right,currentLeft,currentRight,mode='free',axis='free'}){
 if(![left,right,currentLeft,currentRight].every(finite3)||!modes.includes(mode)||!axes.includes(axis))return null;
 const a=sub(right,left),b=sub(currentRight,currentLeft),d0=length(a),d1=length(b);
 if(d0<.08||d1<.08)return null;
 const rotate=['free','rotate','anchor'].includes(mode),scale=['free','scale'].includes(mode),translate=['free','translate','anchor'].includes(mode);
 const q=rotate?rotation(a,b,axis):[0,0,0,1];if(!q)return null;
 const pivot=mode==='anchor'?left:mid(left,right),target=translate?(mode==='anchor'?currentLeft:mid(currentLeft,currentRight)):pivot;
 return {pivot,target,quaternion:q,scaleRatio:scale?d1/d0:1};
}
root.PulmoXRHandManipulation=Object.freeze({modes,axes,createGraspGate,plan});if(typeof module!=='undefined')module.exports=root.PulmoXRHandManipulation;
})(globalThis);
