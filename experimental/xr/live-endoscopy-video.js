/* Live source render timing, not camera acquisition or GPU presentation telemetry. */
(function(root){"use strict";
function create(){
 let due=null,last=null,frames=[];
 function reset(){due=null;last=null;frames=[];}
 function shouldRender(now,interval){if(!Number.isFinite(now)||!Number.isFinite(interval)||interval<10)return false;if(due===null||now<due-2*interval||now-due>3*interval)due=now;if(now+.25<due)return false;due=Math.max(now+interval*.25,due+interval);return true;}
 function record(now){if(!Number.isFinite(now))return;if(last!==null&&now<=last)reset();last=now;frames.push(now);while(frames.length>60||frames.length>1&&now-frames[0]>2000)frames.shift();}
 function snapshot(now){const age=last===null||!Number.isFinite(now)?null:Math.max(0,now-last);return {fresh:age!==null&&age<=250,ageMs:age,sourceFps:frames.length>=2&&age<=250?1000*(frames.length-1)/(frames.at(-1)-frames[0]):null,measurement:"SUCCESSFUL_OFFSCREEN_RENDER_SUBMISSIONS_ONLY"};}
 return {reset,shouldRender,record,snapshot};
}
root.PulmoXRLiveVideo={create};if(typeof module!=="undefined")module.exports=root.PulmoXRLiveVideo;
})(globalThis);