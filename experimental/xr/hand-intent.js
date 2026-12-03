/* HMI01–02. Display-world metres; engineering defaults, not calibrated tracking.
 * Adaptive low-pass (One Euro principle), normalized pinch, explicit touch gate. */
(function(root){"use strict";
const finite3=x=>Array.isArray(x)&&x.length===3&&x.every(Number.isFinite),dist=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i])),clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const alpha=(hz,dt)=>1/(1+1/(2*Math.PI*hz*dt));
function createFilter(){let raw=null,value=null,velocity=[0,0,0],at=null;
 function reset(){raw=value=at=null;velocity=[0,0,0];}
 function step(point,time){if(!finite3(point)||!Number.isFinite(time)){reset();return null;}if(!raw){raw=value=point.slice();at=time;return value.slice();}
 const dt=(time-at)/1000;if(dt<=0||dt>.12||dist(point,raw)>.16){reset();return null;}
 const k=alpha(1,dt);velocity=velocity.map((v,i)=>v+k*((point[i]-raw[i])/dt-v));const f=alpha(2+8*Math.hypot(...velocity),dt);value=value.map((v,i)=>v+f*(point[i]-v));raw=point.slice();at=time;return value.slice();}
 return {reset,step};}
function createHand(){const filter=createFilter(),thumbFilter=createFilter(),palmFilter=createFilter();let source=null,ready=false,openSince=null,pinched=false;let stats={validFrames:0,lostFrames:0,discontinuities:0,pinchStarts:0};
 function reset(){source=null;ready=false;openSince=null;pinched=false;filter.reset();thumbFilter.reset();palmFilter.reset();}
 function step({id,time,index,thumb,wrist,palm,neutral}={}){if(!id||!Number.isFinite(time)||![index,thumb,wrist,palm].every(finite3)){stats.lostFrames++;reset();return {valid:false};}
 const sourceChanged=id!==source;if(sourceChanged){reset();source=id;}const palmLength=dist(wrist,palm);if(palmLength<.035||palmLength>.13){stats.lostFrames++;reset();return {valid:false};}
 const i=filter.step(index,time),b=thumbFilter.step(thumb,time),p=palmFilter.step(palm,time);if(!i||!b||!p){stats.discontinuities++;reset();return {valid:false};}
 const close=clamp(palmLength*.34,.018,.032),release=clamp(palmLength*.62,.034,.060),d=dist(index,thumb),was=pinched;
 if(!ready){if(neutral&&d>release){if(openSince===null)openSince=time;if(time-openSince>=80)ready=true;}else openSince=null;}
 pinched=ready&&(was?d<release:d<=close);if(pinched&&!was)stats.pinchStarts++;stats.validFrames++;
 return {valid:true,sourceChanged,ready,pinched,started:pinched&&!was,released:was&&!pinched,index:i,thumb:b,palm:p,center:i.map((v,k)=>(v+b[k])/2),pinchDistance:d,closeM:close,releaseM:release};}
 return {step,reset,resetCounts(){stats={validFrames:0,lostFrames:0,discontinuities:0,pinchStarts:0};reset();},snapshot:()=>({...stats,ready,pinched,headsetValidated:false})};}
function createTouch(){let armed=null,locked=false,needsClear=true,previous=null;let stats={presses:0,blocked:0};
 function reset(){armed=null;locked=false;needsClear=true;previous=null;}
 // Contact is a front-side candidate, signed depth from stable raised cap.
 // An open, extended finger must approach the same target from in front.
 // After activation or blank contact, retreat outside the whole near band.
 function step({contact=null,eligible=false,valid=true}={}){
  if(!valid){reset();return {capture:false,action:null};}
  if(!contact){armed=null;locked=false;needsClear=false;previous=null;return {capture:false,action:null};}
  const {key,action,depth}=contact;if(!Number.isFinite(depth)){reset();return {capture:false,action:null};}
  if(!eligible){if(depth<=.018){locked=true;armed=null;}previous=null;return {capture:true,action:null};}
  if(needsClear||locked)return {capture:true,action:null};
  if(depth>=.022&&depth<=.075){armed=action?key:null;previous=depth;return {capture:true,action:null,hover:action};}
  if(depth<=.006&&depth>=-.018){const fire=action&&armed===key&&previous!==null&&previous>=.006;armed=null;locked=true;previous=null;if(fire){stats.presses++;return {capture:true,action,hover:action};}stats.blocked++;return {capture:true,action:null};}
  if(armed!==key)armed=null;
  previous=depth;return {capture:true,action:null,hover:action};
 }
 return {step,reset,resetCounts(){stats={presses:0,blocked:0};reset();},snapshot:()=>({...stats,locked,needsClear,headsetValidated:false})};}
root.PulmoXRHandIntent=Object.freeze({createFilter,createHand,createTouch});if(typeof module!=='undefined')module.exports=root.PulmoXRHandIntent;
})(globalThis);
