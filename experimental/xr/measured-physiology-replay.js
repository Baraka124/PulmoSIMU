/* PHY05: original-recording-only time replay. Never changes the anatomy, scope or solver. */
(function(root){"use strict";
const check=(v,m)=>{if(!v)throw Error(m);};
const finite=v=>typeof v==="number"&&Number.isFinite(v),keys=["pressure","flow","volume","chest","abd"];
function create(){
 let data=null,index=0,playing=false,elapsed=0,origin=null;
 function clear(){data=null;index=0;playing=false;elapsed=0;origin=null;}
 function load(record,sha){
  clear();check(record?.schema==="pulmo.measured-cpap/1"&&typeof sha==="string"&&/^[a-f0-9]{64}$/.test(sha),"Original CSV identity required");
  const t=record.values?.time;
  check(Array.isArray(t)&&t.length>=3&&t.length<=200000&&t.every((v,i)=>finite(v)&&(!i||v>t[i-1]))&&finite(record.medianIntervalS)&&record.medianIntervalS>0,"Invalid time grid");
  const v={};for(const k of keys){const a=record.values[k];check(Array.isArray(a)&&a.length===t.length&&a.every(x=>x===null||finite(x)),"Invalid channel "+k);v[k]=a.slice();}
  data={t:t.slice(),v,sha,gap:record.medianIntervalS*1.5};return snapshot();
 }
 function seek(s){if(!data||!finite(s))return snapshot();const {t}=data;elapsed=Math.max(0,Math.min(t.at(-1)-t[0],s));const target=t[0]+elapsed;let l=0,h=t.length-1;while(l<h){const mid=Math.ceil((l+h)/2);if(t[mid]<=target)l=mid;else h=mid-1;}index=l;playing=false;origin=null;return snapshot();}
 function play(now){if(!data||!finite(now))return false;if(elapsed>=data.t.at(-1)-data.t[0])seek(0);origin=now-elapsed*1000;playing=true;return true;}
 function tick(now){if(!data||!playing||!finite(now))return;const start=origin;seek((now-start)/1000);if(elapsed<data.t.at(-1)-data.t[0]){playing=true;origin=start;}}
 function pause(now){tick(now);playing=false;origin=null;return snapshot();}
 function step(s){return seek(elapsed+s);}
 function snapshot(){const stale=!!data&&index<data.t.length-1&&data.t[index+1]-data.t[index]>data.gap&&elapsed>data.t[index]-data.t[0]+data.gap;
 return {loaded:!!data,playing,elapsedS:elapsed,durationS:data?data.t.at(-1)-data.t[0]:0,index,total:data?.t.length||0,sha256:data?.sha||null,values:data&&!stale?Object.fromEntries(keys.map(k=>[k,data.v[k][index]])):null,gap:stale,anatomyLinked:false,solverDriven:false,clinicalValidated:false};}
 // Bounded recent flow history, gaps explicitly preserved, at most 240 vertices.
 function history(seconds=5){if(!data)return [];const {t,v,gap}=data,start=t[0]+elapsed-seconds;let l=0,h=index;while(l<h){const m=Math.floor((l+h)/2);if(t[m]<start)l=m+1;else h=m;}const first=l,stride=Math.max(1,Math.ceil((index-first+1)/240));const out=[];let invalid=false;for(let i=first;i<=index;i++){if(v.flow[i]===null||i>first&&t[i]-t[i-1]>gap)invalid=true;if((i-first)%stride===0||i===index){out.push({timeS:t[i]-t[0],flowLS:v.flow[i],breakBefore:invalid});invalid=false;}}return out;}
 return Object.freeze({load,clear,play,pause,tick,step,seek,snapshot,history});
}
root.PulmoMeasuredReplay=Object.freeze({create});
})(globalThis);
