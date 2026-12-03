/* PulmoSIMU XR-16 — procedure-station ergonomics and bounded instrument input.
 * Simulation-only, original SEGS and camScope remain the data source.
 * Pure numerical contracts are shared by Quest runtime and Node tests.
 */
(function(root){
'use strict';
const clamp=(value,min,max)=>Math.max(min,Math.min(max,value));
const finite=x=>typeof x==='number'&&Number.isFinite(x);
const stick=x=>finite(x)?(Math.abs(x)<.13?0:clamp(x,-1,1)):0;
const LAYOUTS=Object.freeze({
 stacked:Object.freeze({
  monitor:Object.freeze({depth:1.24,right:.72,y:.13,scale:1.06}),
  guide:Object.freeze({depth:1.24,right:.72,y:-.56,scale:.98}),
  label:'STACKED'}),
 side:Object.freeze({
  monitor:Object.freeze({depth:1.24,right:.23,y:.05,scale:1.03}),
  guide:Object.freeze({depth:1.25,right:1.18,y:.03,scale:.95}),
  label:'SIDE BY SIDE'}),
 focus:Object.freeze({
  monitor:Object.freeze({depth:1.19,right:.32,y:.04,scale:1.28}),
  guide:Object.freeze({depth:1.27,right:1.25,y:-.25,scale:.85}),
  label:'ENDOSCOPY FOCUS'})
});
const VIDEO=Object.freeze({
 balanced:Object.freeze({width:1280,height:720,intervalMs:1000/30,label:'HD'}),
 detail:Object.freeze({width:1920,height:1080,intervalMs:1000/30,label:'FULL HD'}),
 economy:Object.freeze({width:800,height:450,intervalMs:1000/24,label:'COMFORT'})
});
const OPTICS=Object.freeze({standard:100,wide:110,detail:88});
const keys=Object.freeze({layout:['stacked','side','focus'],
 video:['balanced','detail','economy'],optics:['standard','wide','detail'],
 control:['standard','fine']});
// Dedicated non-overlapping procedure slots, metres relative to a fixed viewer anchor.
function procedureSlots({layout="stacked",focus=false,reading=false}={}){
 // Fixed operator-anchor lanes. Screen size changes use certified presets,
 // never arbitrary dragging or unconstrained scaling inside a procedure.
 const monitor={depth:1.75,right:1.02,y:.30,scale:focus||layout==="focus"?1:.92};
 const guide={depth:1.75,right:1.02,y:-.74,scale:layout==="side"?.80:.76};
 const console={depth:1.65,right:-1.0,y:.04,scale:reading?1.06:.92};
 const rail={depth:1.65,right:-1.0,y:-.38,scale:.85};
 const ebus={depth:1.55,right:2.12,y:.20,scale:.75};
 return {monitor,guide,console,rail,ebus};
}
// Single-console clinical presentation. Hidden legacy lanes retain safe coordinates.
function clinicalSlots({focus=false,reading=false}={}){const slots=procedureSlots({focus,reading});slots.console={depth:.58,right:-.52,y:-.18,scale:reading?.896:.8};slots.rail={depth:.58,right:-.52,y:-.18,scale:.72};slots.monitor={depth:1.55,right:.91,y:.22,scale:focus?.98:.89};slots.ebus={depth:1.55,right:2.08,y:.19,scale:.75};return slots;}
// The original anatomical layout is not a procedure layout. A gamepad
// exposing xr-standard trigger[0] has one authoritative rising-edge path.
function selectionSource(gamepad){return gamepad?.buttons?.[0]?'GAMEPAD_EDGE':'WEBXR_EVENT';}
function uiFocusGate(){
 let held=false;
 return Object.freeze({capture(){held=true;},update(trigger,grip){if(!trigger&&!grip)held=false;return held;},reset(){held=false;},active(){return held;}});
}
function make(){
 const state={layout:'stacked',video:'balanced',optics:'standard',control:'standard'};
 function next(which){
  if(!keys[which])throw Error('Unknown station control');
  const choices=keys[which];
  state[which]=choices[(choices.indexOf(state[which])+1)%choices.length];
  return snapshot();
 }
 function snapshot(){return Object.freeze({
  ...state,pose:LAYOUTS[state.layout],capture:VIDEO[state.video],
  fovDegrees:OPTICS[state.optics],
  insertionMultiplier:state.control==='fine'?.42:1
 })}
 function set(which,value){
  if(!keys[which]||!keys[which].includes(value))throw Error('Unknown station selection');
  state[which]=value;return snapshot();
 }
 return Object.freeze({next,set,snapshot,reset(){
   Object.assign(state,{layout:'stacked',video:'balanced',optics:'standard',control:'standard'});
   return snapshot();
 }});
}
function tipStep(current,axis,dt){
 const step=finite(dt)?clamp(dt,0,.06):0;
 const demand=stick(axis);
 // Relative, bounded motor command. Releasing the stick holds the last tip
 // angle, unlike spring-to-centre camera controls; not a calibrated scope.
 return clamp((finite(current)?current:0)+demand*step*1.16,-1,1);
}
function rollStep(current,axis,dt){
 const step=finite(dt)?clamp(dt,0,.06):0;
 const demand=stick(axis);
 // Winding in radians; separate from insertion and distal tip steering.
 const next=(finite(current)?current:0)+demand*step*1.45;
 return Math.atan2(Math.sin(next),Math.cos(next));
}
function velocity(axis,scopeSpeed,multiplier=1){
 const demand=stick(axis);
 if(!demand)return 0;
 return -demand*clamp(finite(scopeSpeed)?scopeSpeed:0,0,60)/1500*
   clamp(finite(multiplier)?multiplier:1,.2,1);
}
function rateLimit(current,target,dt,rate=2.0){
 const from=finite(current)?current:0;
 const to=finite(target)?target:from;
 const s=clamp(finite(dt)?dt:0,0,.06)*clamp(finite(rate)?rate:0,0,20);
 return clamp(to,from-s,from+s);
}
// Monitor frame-cost governor monitors JavaScript CPU call time only.
// It NEVER claims to measure actual GPU time or frame latency. A manual
// video-quality selection remains available, but sustained expensive video
// passes can automatically step down to protect headset stability.
function videoCostGovernor(){
 const samples=[];let downgrades=0,lastMeanMs=null;
 return Object.freeze({
  note(ms,currentMode){
   if(!finite(ms)||ms<0||ms>500)return null;
   samples.push(ms);if(samples.length<16)return null;
   lastMeanMs=samples.reduce((a,b)=>a+b,0)/samples.length;samples.length=0;
   if(lastMeanMs<=17||currentMode==='economy')return null;
   downgrades++;
   return currentMode==='detail'?'balanced':'economy';
  },
  snapshot(){return Object.freeze({downgrades,meanVideoCpuMs:lastMeanMs,
    measurement:'CPU_SUBMISSION_TIME_ONLY_NO_GPU_TIMING'});}
 });
}
// A controller select can arrive through WebXR and the gamepad poll.
function triggerGate(){
 let last=-Infinity;
 return Object.freeze({accept(now){if(!finite(now)||now-last<150)return false;last=now;return true;},reset(){last=-Infinity;}});
}
// Keep the selected pixel dimensions; reduce only offscreen submissions.
function videoCadenceGovernor(){
 let samples=[],adjustments=0,lastMeanMs=null;
 return Object.freeze({note(ms,interval){
  if(!finite(ms)||ms<0||ms>500||!finite(interval)||interval<10)return null;
  samples.push(ms);if(samples.length<16)return null;
  lastMeanMs=samples.reduce((a,b)=>a+b,0)/samples.length;samples=[];
  if(lastMeanMs>17&&interval<80){adjustments++;return Math.min(80,Math.max(50,interval+10));}
  return null;
 },snapshot(){return {cadenceAdjustments:adjustments,meanVideoCpuMs:lastMeanMs,measurement:"CPU_SUBMISSION_TIME_ONLY_NO_GPU_TIMING",automaticResolutionChanges:0};}});
}
root.PulmoXRBronchoscopyStation=Object.freeze({
 create:make,procedureSlots,clinicalSlots,selectionSource,uiFocusGate,triggerGate,videoCadenceGovernor,LAYOUTS,VIDEO,OPTICS,tipStep,rollStep,velocity,rateLimit,videoCostGovernor,inputAxis:stick
});
})(typeof window!=='undefined'?window:globalThis);
