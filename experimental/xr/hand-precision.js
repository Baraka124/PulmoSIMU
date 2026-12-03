/* HMI05–06: reference-space gain and deliberate virtual instrument controls. */
(function(root){"use strict";
const finite3=p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite),dist=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i])),clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const gains=Object.freeze([1,.2,.05]);
function scalePlan(p,g){
 if(!p||!gains.includes(g)||!finite3(p.pivot)||!finite3(p.target)||!Array.isArray(p.quaternion)||p.quaternion.length!==4||!p.quaternion.every(Number.isFinite)||!Number.isFinite(p.scaleRatio)||p.scaleRatio<=0)return null;
 const n=Math.hypot(...p.quaternion);if(n<1e-8)return null;
 const q=p.quaternion.map(x=>x/n);if(q[3]<0)for(let i=0;i<4;i++)q[i]*=-1;
 const theta=Math.acos(clamp(q[3],-1,1)),s=Math.sin(theta);
 return {...p,target:p.pivot.map((v,i)=>v+(p.target[i]-v)*g),quaternion:s<1e-8?[0,0,0,1]:[...q.slice(0,3).map(v=>v*Math.sin(theta*g)/s),Math.cos(theta*g)],scaleRatio:Math.exp(g*Math.log(p.scaleRatio))};
}
function createLever(){let ready=false,held=false,origin=null,initial=0,last=null;let engagements=0,losses=0;
 function reset(){ready=held=false;origin=last=null;initial=0;}
 function step({valid,near,point,value,dt}={}){
  if(!valid||!finite3(point)||!Number.isFinite(value)||!Number.isFinite(dt)||dt<=0||dt>.08){if(held)losses++;reset();return {held:false,target:null};}
  if(!held){if(!near){ready=true;return {held:false,target:null};}if(!ready)return {held:false,target:null};held=true;ready=false;origin=last=point.slice();initial=clamp(value,-1,1);engagements++;return {held:true,target:initial};}
  if(!near||dist(point,last)>.035||Math.abs(point[0]-origin[0])>.035||Math.abs(point[2]-origin[2])>.045||Math.abs(point[1]-origin[1])>.065){losses++;reset();return {held:false,target:null};}
  last=point.slice();return {held:true,target:clamp(initial+(point[1]-origin[1])/.025,-1,1)};
 }
 return {step,reset,resetCounts(){reset();engagements=losses=0;},snapshot:()=>({held,engagements,losses,calibrated:false})};
}
root.PulmoXRHandPrecision=Object.freeze({gains,scalePlan,createLever});if(typeof module!=='undefined')module.exports=root.PulmoXRHandPrecision;
})(globalThis);
