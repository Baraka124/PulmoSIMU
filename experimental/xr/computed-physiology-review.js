/* PHY11: local retained solver samples only, no interpolation or actuation. */
(function(root){"use strict";
const finite=Number.isFinite,hash=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);
function create(){let data=null,channel=0,time=0;
 function clear(){data=null;channel=time=0;}
 function load(d){clear();const t=d?.times_s,cs=d?.channels;
 if(d?.schema!=='pulmo.computed-physiology-review/1'||d.classification!=='COMPUTED_NETWORK_SAMPLES'||d.anatomy_overlay_allowed!==false||d.clinical_validated!==false||!hash(d.manifest_sha256)||!hash(d.trace_sha256)||!Array.isArray(t)||t.length<2||t.length>402||t[0]!==0||!t.every((v,i)=>finite(v)&&(!i||v>t[i-1]))||t.at(-1)>300||!Number.isSafeInteger(d.solved_count)||d.solved_count<t.length||d.solved_count>10001||!Array.isArray(cs)||!cs.length||cs.length>16)throw Error('Expected bounded computed network review');
 const seen=new Set(),channels=cs.map(c=>{const key=c.quantity+':'+c.id,pressure=c.quantity==='pressure_Pa',flow=c.quantity==='flow_m3_s';if((!pressure&&!flow)||!Number.isSafeInteger(c.id)||c.id<0||seen.has(key)||c.unit!==(pressure?'Pa':'m³/s')||!Array.isArray(c.values)||c.values.length!==t.length||!c.values.every(v=>finite(v)&&Math.abs(v)<=(pressure?1e7:1)))throw Error('Invalid computed channel');seen.add(key);return {quantity:c.quantity,id:c.id,unit:c.unit,values:c.values.slice(),range:[Math.min(...c.values),Math.max(...c.values)]};});
 data={t:t.slice(),channels,solved:d.solved_count};return snapshot();}
 function snapshot(){if(!data)return {loaded:false};const c=data.channels[channel];return {loaded:true,quantity:c.quantity,id:c.id,unit:c.unit,value:c.values[time],range:c.range.slice(),timeS:data.t[time],timeIndex:time,retained:data.t.length,solved:data.solved,channelIndex:channel,channels:data.channels.length,packageAuthenticityVerified:false,anatomyLinked:false,clinicalValidated:false};}
 function stepTime(delta){if(data)time=Math.max(0,Math.min(data.t.length-1,time+Math.sign(delta)));return snapshot();}
 function stepChannel(){if(data)channel=(channel+1)%data.channels.length;return snapshot();}
 function series(){return data?{times:data.t.slice(),values:data.channels[channel].values.slice()}:null;}
 return Object.freeze({load,clear,snapshot,stepTime,stepChannel,series});}
root.PulmoComputedPhysiologyReview=Object.freeze({create});if(typeof module!=='undefined')module.exports=root.PulmoComputedPhysiologyReview;
})(globalThis);
