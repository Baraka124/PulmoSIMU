/* Physiological source intake. Processed PhysioNet CPAP recording only.
 * Original units and missing values retained; no inferred calibration or anatomy link. */
(function(root){"use strict";
const maxBytes=16000000,maxRows=200000;
const spec=Object.freeze([
 {key:"time",headers:["time","times"],label:"Time",unit:"s",factor:1,si:"s"},
 {key:"pressure",headers:["pressure","pressurecmh2o"],label:"Venturi throat gauge pressure",unit:"cmH₂O",factor:98.0665,si:"Pa"},
 {key:"flow",headers:["flow","flowls","flowlsec"],label:"Respiratory airflow",unit:"L/s",factor:.001,si:"m³/s"},
 {key:"volume",headers:["vtidal","vtidall","tidalvolume","tidalvolumel"],label:"Recorded tidal volume",unit:"L",factor:.001,si:"m³"},
 {key:"insp",headers:["inspind","inspiratoryindices","inspirationindices"],label:"Source inspiration indices",unit:"index",factor:1,si:"index"},
 {key:"chest",headers:["chest","chestmm","chestcircumference","chestcircumferencemm"],label:"Chest circumference",unit:"mm",factor:.001,si:"m"},
 {key:"abd",headers:["abd","abdmm","abdominalcircumference","abdominalcircumferencemm"],label:"Abdominal circumference",unit:"mm",factor:.001,si:"m"}
].map(Object.freeze));
const check=(v,m)=>{if(!v)throw Error(m)};
const norm=s=>s.trim().toLowerCase().replace(/₂/g,"2").replace(/[^a-z0-9]/g,"");
function row(line,sep){const a=[];let s="",quoted=false,closed=false;
 for(let i=0;i<line.length;i++){const c=line[i];if(quoted){if(c==='"'){if(line[i+1]==='"'){s+='"';i++;}else{quoted=false;closed=true;}}else s+=c;}
 else if(c===sep){a.push(s.trim());s="";closed=false;}else if(c==='"'&&!s.trim()&&!closed){s="";quoted=true;}else{check(!closed||/\s/.test(c),"Malformed CSV quote");check(c!=='"',"Unexpected CSV quote");s+=c;}}
 check(!quoted,"Unclosed CSV quote");a.push(s.trim());return a;}
function parse(csv){
 check(typeof csv==="string"&&csv.length<=maxBytes,"CSV exceeds input budget");
 const lines=csv.replace(/^\uFEFF/,"").split(/\r?\n/);while(lines.length&&lines.at(-1).trim()==="")lines.pop();
 check(lines.length>=4&&lines.length<=maxRows+1,"Expected 3 to 200000 samples");
 const sep=lines[0].includes(";")&&!lines[0].includes(",")?";":",";
 const header=row(lines[0],sep),keys=header.map(x=>norm(x));
 check(keys.length===7&&new Set(keys).size===7,"Expected seven unique processed CPAP columns; select a processed-data CSV, not raw or subject-info data");
 const indices=spec.map(s=>keys.findIndex(k=>s.headers.includes(k)));
 check(indices.every(i=>i>=0)&&new Set(indices).size===7,"Unrecognized processed CPAP header: expected Time, Pressure, Flow, V_tidal, InspInd, Chest, Abd (documented units)");
 const values=Object.fromEntries(spec.map(s=>[s.key,[]]));
 for(let i=1;i<lines.length;i++){const cells=row(lines[i],sep);check(cells.length===7,"Invalid column count at row "+(i+1));
  spec.forEach((s,j)=>{const v=cells[indices[j]],missing=v===""||/^nan$/i.test(v);let n=null;
   if(!missing){check(/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(v),"Non-numeric "+s.key+" at row "+(i+1));n=Number(v);check(Number.isFinite(n),"Nonfinite value at row "+(i+1));}
   if(s.key==="time")check(n!==null&&(i===1||n>values.time.at(-1)),"Time must be finite and strictly increasing at row "+(i+1));
   values[s.key].push(n);
  });
 }
 const t=values.time,n=t.length,dt=[];for(let i=1;i<n;i++)dt.push(t[i]-t[i-1]);dt.sort((a,b)=>a-b);
 const median=dt.length%2?dt[(dt.length-1)/2]:(dt[dt.length/2-1]+dt[dt.length/2])/2;
 const stats={};for(const s of spec.slice(1)){let lo=Infinity,hi=-Infinity,count=0;for(const x of values[s.key])if(x!==null){lo=Math.min(lo,x);hi=Math.max(hi,x);count++;}stats[s.key]={count,missing:n-count,min:count?lo:null,max:count?hi:null};}
 check(["pressure","flow","volume"].every(k=>stats[k].count>=3),"At least three observed pressure, flow and volume samples required");
 return {schema:"pulmo.measured-cpap/1",format:"PHYSIONET_CPAP_2023_PROCESSED_DECLARED",sourceDOI:"10.13026/25q9-y416",sourceAuthenticityVerified:false,clinicalValidated:false,anatomyLinked:false,sampleCount:n,durationS:t.at(-1)-t[0],medianIntervalS:median,estimatedSampleRateHz:1/median,maxGapS:dt.at(-1),channels:spec,header,values,stats};
}
function sensorCsv(record,key){const s=spec.find(x=>x.key===key);check(s&&["pressure","flow","volume"].includes(key),"Select a compatible physical quantity");check(record.stats[key].missing===0,"Missing values require explicit handling before sensor comparison export");return "time_s,raw_value\n"+record.values.time.map((t,i)=>t+","+record.values[key][i]).join("\n")+"\n";}
async function digest(bytes){check(bytes.byteLength<=maxBytes,"CSV exceeds byte budget");return Array.from(new Uint8Array(await root.crypto.subtle.digest("SHA-256",bytes)),x=>x.toString(16).padStart(2,"0")).join("");}
const api=Object.freeze({parse,sensorCsv,digest,spec,maxBytes});root.PulmoMeasuredPhysiology=api;if(typeof module!=="undefined")module.exports=api;
})(globalThis);
