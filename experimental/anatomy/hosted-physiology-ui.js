(function(){"use strict";
const $=id=>document.getElementById(id),P=window.PulmoMeasuredPhysiology;
let epoch=0,record=null,source=null;
const el=(tag,text)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n;};
const fmt=v=>v===null?"—":Number(v).toPrecision(5);
function clear(){epoch++;record=null;source=null;$("physio-plots").replaceChildren();$("physio-summary").textContent="Choose a processed PhysioNet recording (.csv).";$("physio-status").textContent="No recording imported."; $("physio-export").disabled=true;$("physio-sensor").disabled=true;}
function plot(s,r){const section=el("section"),title=el("h3",s.label+" · "+s.unit),stats=r.stats[s.key];section.append(title,el("p","Observed "+stats.count+" / "+r.sampleCount+" · range "+fmt(stats.min)+" to "+fmt(stats.max)+" "+s.unit+" · missing "+stats.missing));
 const canvas=el("canvas");canvas.width=960;canvas.height=170;canvas.setAttribute("aria-label",s.label+" over recorded time");canvas.className="physio-trace";section.append(canvas);
 const c=canvas.getContext("2d"),t=r.values.time,v=r.values[s.key],left=64,right=944,top=14,bottom=142;
 c.fillStyle="#10161d";c.fillRect(0,0,960,170);c.font="12px system-ui";c.fillStyle="#b7c4d2";c.strokeStyle="#334452";c.lineWidth=1;
 for(let j=0;j<=4;j++){const x=left+(right-left)*j/4;c.beginPath();c.moveTo(x,top);c.lineTo(x,bottom);c.stroke();c.fillText((t[0]+r.durationS*j/4).toFixed(2)+" s",Math.min(x-14,905),160);}
 if(!stats.count){c.fillText("No observed samples",left,80);return section;}
 const lo=stats.min,hi=stats.max,span=hi-lo,yy=x=>span===0?(top+bottom)/2:bottom-(x-lo)/span*(bottom-top);
 c.fillText(fmt(hi),4,top+9);c.fillText(fmt(lo),4,bottom);c.strokeStyle="#83b9df";c.lineWidth=1.5;c.beginPath();let drawing=false;
 for(let i=0;i<t.length;i++){if(v[i]===null){drawing=false;continue;}const x=left+(t[i]-t[0])/r.durationS*(right-left),y=yy(v[i]);if(!drawing||i&&t[i]-t[i-1]>1.5*r.medianIntervalS)c.moveTo(x,y);else c.lineTo(x,y);drawing=true;}c.stroke();
 return section;
}
$("physio-file").addEventListener("change",async()=>{clear();const token=epoch,file=$("physio-file").files[0];if(!file)return;$("physio-status").textContent="Reading original CSV locally…";
 try{if(file.size>P.maxBytes)throw Error("File exceeds 16 MB. Choose one subject recording, not the full ZIP.");const bytes=await file.arrayBuffer(),hash=await P.digest(bytes),data=P.parse(new TextDecoder("utf-8",{fatal:true}).decode(bytes));if(token!==epoch)return;
 record=data;source={filename:file.name,bytes:file.size,sha256:hash};$("physio-status").textContent="Recording imported locally. No upload or patient linkage.";
 $("physio-summary").textContent=record.sampleCount.toLocaleString()+" samples · "+fmt(record.durationS)+" s · estimated "+fmt(record.estimatedSampleRateHz)+" Hz · maximum gap "+fmt(record.maxGapS)+" s · source SHA-256 "+hash;
 const plots=$("physio-plots");for(const s of P.spec.filter(s=>!["time","insp"].includes(s.key)))plots.append(plot(s,record));
 const n=record.stats.insp;plots.append(el("p","Inspiration index column retained as supplied ("+n.count+" numeric entries, "+n.missing+" blank/NaN). Not interpreted as per-sample breath events."));
 $("physio-export").disabled=false;$("physio-sensor").disabled=false;
 }catch(e){if(token===epoch)$("physio-status").textContent="Import rejected: "+String(e.message).slice(0,240);}
});
function download(text,name,type){const url=URL.createObjectURL(new Blob([text],{type})),a=el("a");a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$("physio-export").onclick=()=>{if(record)download(JSON.stringify({source,record},null,2),"PulmoSIMU-measured-physiology.json","application/json");};
$("physio-sensor").onclick=()=>{if(!record)return;try{const key=$("physio-channel").value,s=P.spec.find(x=>x.key===key);download(P.sensorCsv(record,key),"PulmoSIMU-"+key+"-native-unit.csv","text/csv");$("physio-status").textContent="Exported "+s.label+" in "+s.unit+". Model comparison still requires independently specified calibration/alignment and channel selection.";}catch(e){$("physio-status").textContent=String(e.message);}};
$("physio-clear").onclick=()=>{$("physio-file").value="";clear();};window.addEventListener("pagehide",()=>{$("physio-file").value="";clear();});
clear();
})();
