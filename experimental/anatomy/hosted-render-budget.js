/* C.04: display scheduling, not solver sampling or numerical resampling. */
(function(root,factory){const api=factory();if(typeof module==="object"&&module.exports)module.exports=api;else root.PulmoRenderBudget=api;})(globalThis,function(){
 "use strict";
 const profiles=Object.freeze({balanced:Object.freeze({fps:30,pixels:1100}),high:Object.freeze({fps:60,pixels:1440}),economy:Object.freeze({fps:24,pixels:720})});
 function dimensions(width,height,dpr,cap){if(![width,height,dpr,cap].every(Number.isFinite)||width<=0||height<=0||dpr<=0||cap<1)return null;const scale=Math.min(dpr,cap/width,cap/height);return {width:Math.max(1,Math.round(width*scale)),height:Math.max(1,Math.round(height*scale))};}
 function create(profile="balanced"){
  let current=profiles[profile]?profile:"balanced",next=null,draws=0,skips=0,samples=[];
  return {set(value){if(!profiles[value])throw Error("Unknown display profile");current=value;next=null;},reset(){next=null;draws=0;skips=0;samples=[];},get profile(){return current;},get settings(){return profiles[current];},
   due(now,force=false){if(!Number.isFinite(now))return false;const interval=1000/profiles[current].fps;if(!force&&next!==null&&now<next-.5){skips++;return false;}next=next===null||now-next>interval*2||force?now+interval:next+interval;draws++;return true;},
   sample(ms){if(Number.isFinite(ms)&&ms>=0){samples.push(ms);if(samples.length>120)samples.shift();}},
   snapshot(){const sorted=[...samples].sort((a,b)=>a-b);return {profile:current,target_fps:profiles[current].fps,max_dimension_px:profiles[current].pixels,rendered_ticks:draws,skipped_ticks:skips,cpu_submit_median_ms:sorted.length?sorted[Math.floor((sorted.length-1)/2)]:null,cpu_submit_p95_ms:sorted.length?sorted[Math.floor((sorted.length-1)*.95)]:null};}};
 }
 return {profiles,dimensions,create};
});
