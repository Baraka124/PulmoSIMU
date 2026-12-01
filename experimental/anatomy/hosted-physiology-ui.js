(function(){"use strict";
const $=id=>document.getElementById(id),P=window.PulmoMeasuredPhysiology;
let epoch=0,record=null,source=null,analysis=null,boundary=null;const A=window.PulmoMeasuredAnalysis,C=window.PulmoMeasuredComparison;let model=null,modelSource=null,comparison=null,modelEpoch=0;
const el=(tag,text)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n;};
const fmt=v=>v===null?"—":Number(v).toPrecision(5);
function clear(){epoch++;record=null;source=null;analysis=null;boundary=null;clearModel();$("physio-compare").hidden=true;$("physio-analysis").hidden=true;$("physio-metrics").replaceChildren();$("physio-cycles").replaceChildren();$("physio-cycle").replaceChildren();invalidateBoundary();$("physio-plots").replaceChildren();$("physio-summary").textContent="Choose a processed PhysioNet recording (.csv).";$("physio-status").textContent="No recording imported."; $("physio-export").disabled=true;$("physio-sensor").disabled=true;}
function invalidateBoundary(){boundary=null;$("physio-draft").disabled=true;$("physio-boundary-export").disabled=true;$("physio-boundary-status").textContent="No boundary prepared.";}
function analyze(){if(!record)return;invalidateBoundary();analysis=null;$("physio-metrics").replaceChildren();$("physio-cycles").replaceChildren();$("physio-cycle").replaceChildren();$("physio-prepare").disabled=true;
 try{analysis=A.analyze(record,{thresholdLS:Number($("physio-threshold").value),minPhaseS:Number($("physio-min-phase").value)});
 const a=analysis;$("physio-analysis-status").textContent="Candidate cycles from sustained flow thresholds; phase intervals include pauses. "+fmt(a.excludedDurationS)+" s excluded for gaps/missing samples.";
 for(const [label,value] of [["Complete cycles",a.completeCycles],["Cycle rate / min",a.cycleRatePerMin],["Mean inspired L",a.meanInspiredL],["Mean expired L",a.meanExpiredL],["Inspired volume rate L/min",a.inspiredVolumeRateLMin],["Observed flow duration s",a.observedDurationS]]){const card=el("div"),k=el("small",label),v=el("strong",fmt(value));card.append(k,v);$("physio-metrics").append(card);}
 a.cycles.forEach((c,i)=>{const tr=el("tr");for(const v of [i+1,fmt(c.startS),fmt(c.cycleDurationS),fmt(c.inspiredL)+" / "+fmt(c.expiredL),fmt(c.netL)])tr.append(el("td",String(v)));$("physio-cycles").append(tr);const o=el("option","Cycle "+(i+1)+" · "+fmt(c.startS)+" s");o.value=String(i);$("physio-cycle").append(o);});
 $("physio-prepare").disabled=!a.completeCycles;
 }catch(e){$("physio-analysis-status").textContent="Analysis rejected: "+String(e.message);}
}
$("physio-analyze").onclick=analyze;$("physio-cycle").onchange=invalidateBoundary;
$("physio-prepare").onclick=()=>{invalidateBoundary();try{const c=analysis?.cycles[Number($("physio-cycle").value)];if(!c)throw Error("Choose a complete cycle");boundary=A.prepare(record,{startIndex:c.startIndex,endIndex:c.endIndex,sourceSha256:source.sha256});$("physio-boundary-status").textContent=boundary.times_s.length+" SI samples · net source volume "+fmt(boundary.sourceNetVolumeM3*1000)+" L · discrete volume residual "+fmt(boundary.volumeResidualM3)+" m³. Not a solved model.";$("physio-draft").disabled=false;$("physio-boundary-export").disabled=false;}catch(e){$("physio-boundary-status").textContent=String(e.message);}};
$("physio-draft").onclick=()=>{try{if(!boundary||!$("physio-node").value.trim())throw Error("Enter an explicitly reviewed candidate node ID");const config=A.draft(boundary,Number($("physio-node").value));if($("parameters").value.trim()&&!window.confirm("Replace existing parameter draft with incomplete measured-flow draft?"))return;$("mode").value="transient_airway";$("mode").dispatchEvent(new Event("change",{bubbles:true}));$("parameters").value=JSON.stringify(config,null,2);$("experiment-review").checked=false;$("experiment-review").dispatchEvent(new Event("change",{bubbles:true}));$("physio-boundary-status").textContent="Draft prepared. Select verified steady-airway parent, confirm node and complete physical parameters in Inspector before review. No experiment submitted.";}catch(e){$("physio-boundary-status").textContent=String(e.message);}};
$("physio-boundary-export").onclick=()=>{if(boundary)download(JSON.stringify({source,analysisSettings:analysis.settings,boundary},null,2),"PulmoSIMU-measured-boundary.json","application/json");};
function invalidateComparison(){comparison=null;$("physio-compare-export").disabled=true;$("physio-compare-results").replaceChildren();$("physio-compare-status").textContent=model?"Review mapping and compare.":"No model trace imported.";}
function clearModel(){modelEpoch++;model=null;modelSource=null;$("physio-model-file").value="";$("physio-model-edge").replaceChildren();$("physio-model-attest").checked=false;$("physio-model-sign").value="";$("physio-model-gap").value="";$("physio-model-start").value="";$("physio-compare-run").disabled=true;invalidateComparison();}
$("physio-model-file").onchange=async()=>{const token=++modelEpoch,sourceToken=epoch,f=$("physio-model-file").files[0];model=null;modelSource=null;$("physio-model-edge").replaceChildren();$("physio-model-attest").checked=false;$("physio-compare-run").disabled=true;invalidateComparison();if(!f||!record)return;
 try{if(f.size>2*1024*1024)throw Error("Display trace exceeds 2 MiB");const bytes=await f.arrayBuffer(),sha=await P.digest(bytes),doc=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(bytes)),parsed=C.trace(doc);if(token!==modelEpoch||sourceToken!==epoch)return;
 model=doc;modelSource={filename:f.name,sha256:sha};for(const e of parsed.edges){const o=el("option","Edge "+e.id);o.value=String(e.id);$("physio-model-edge").append(o);}
 $("physio-model-start").value=String(record.values.time[0]);$("physio-model-gap").value="";$("physio-model-sign").value="";$("physio-compare-run").disabled=false;$("physio-compare-status").textContent=parsed.times.length+" retained solver samples · choose explicit alignment and gap.";
 }catch(e){if(token===modelEpoch&&sourceToken===epoch)$("physio-compare-status").textContent="Trace rejected: "+String(e.message);}
};
for(const id of ["physio-model-edge","physio-model-start","physio-model-sign","physio-model-gap"]){$(id).addEventListener("input",()=>{$("physio-model-attest").checked=false;invalidateComparison();});}
$("physio-model-attest").onchange=invalidateComparison;
$("physio-compare-run").onclick=()=>{invalidateComparison();try{if(!model||!record||!$("physio-model-start").value.trim()||!$("physio-model-gap").value.trim())throw Error("Choose model and explicit mapping");
 comparison=C.compare(record,model,{edgeId:Number($("physio-model-edge").value),sourceStartS:Number($("physio-model-start").value),flowSign:Number($("physio-model-sign").value),maxGapS:Number($("physio-model-gap").value),attested:$("physio-model-attest").checked,sourceSha256:source.sha256,modelSha256:modelSource.sha256});
 const m=comparison.metrics,host=$("physio-compare-results");host.append(el("p",m.samples+" compared samples · outside "+m.outside+" · missing "+m.missing+" · excessive model gap "+m.gap),el("p","RMSE "+fmt(m.rmseM3S*1000)+" L/s · MAE "+fmt(m.maeM3S*1000)+" L/s · bias (model − measurement) "+fmt(m.biasM3S*1000)+" L/s · max error "+fmt(m.maxAbsM3S*1000)+" L/s"));
 const cv=el("canvas");cv.width=960;cv.height=200;cv.className="physio-trace";cv.setAttribute("aria-label","Measured and predicted flow aligned on model time");host.append(cv,el("p","Cyan = measured · amber = model. Excluded intervals break the lines."));
 const c=cv.getContext("2d"),r=comparison.rows;let lo=Infinity,hi=-Infinity;for(const x of r){lo=Math.min(lo,x.observedM3S,x.predictedM3S);hi=Math.max(hi,x.observedM3S,x.predictedM3S);}const span=hi-lo||1e-12,t0=r[0].timeS,d=r.at(-1).timeS-t0||1;
 c.fillStyle="#10161d";c.fillRect(0,0,960,200);c.fillStyle="#b7c4d2";c.font="12px system-ui";c.fillText(fmt(hi*1000)+" L/s",4,15);c.fillText(fmt(lo*1000)+" L/s",4,178);c.fillText(fmt(t0)+" s",70,192);c.fillText(fmt(r.at(-1).timeS)+" s",880,192);
 for(const [k,col] of [["observedM3S","#83b9df"],["predictedM3S","#d6ae78"]]){c.strokeStyle=col;c.lineWidth=1.5;c.beginPath();for(let i=0;i<r.length;i++){const a=r[i],x=70+874*(a.timeS-t0)/d,y=175-155*(a[k]-lo)/span;if(!i||a.sourceIndex!==r[i-1].sourceIndex+1||a.timeS-r[i-1].timeS>1.5*record.medianIntervalS)c.moveTo(x,y);else c.lineTo(x,y);}c.stroke();}
 $("physio-compare-status").textContent="Local display-trace comparison completed. Not independent validation.";$("physio-compare-export").disabled=false;
 }catch(e){$("physio-compare-status").textContent="Comparison rejected: "+String(e.message);}};
$("physio-compare-export").onclick=()=>{if(comparison)download(JSON.stringify({source,modelSource,comparison},null,2),"PulmoSIMU-flow-comparison.json","application/json");};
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
 $("physio-export").disabled=false;$("physio-sensor").disabled=false;$("physio-analysis").hidden=false;$("physio-compare").hidden=false;analyze();
 }catch(e){if(token===epoch)$("physio-status").textContent="Import rejected: "+String(e.message).slice(0,240);}
});
function download(text,name,type){const url=URL.createObjectURL(new Blob([text],{type})),a=el("a");a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$("physio-export").onclick=()=>{if(record)download(JSON.stringify({source,record,analysis,boundary},null,2),"PulmoSIMU-measured-physiology.json","application/json");};
$("physio-sensor").onclick=()=>{if(!record)return;try{const key=$("physio-channel").value,s=P.spec.find(x=>x.key===key);download(P.sensorCsv(record,key),"PulmoSIMU-"+key+"-native-unit.csv","text/csv");$("physio-status").textContent="Exported "+s.label+" in "+s.unit+". Model comparison still requires independently specified calibration/alignment and channel selection.";}catch(e){$("physio-status").textContent=String(e.message);}};
$("physio-clear").onclick=()=>{$("physio-file").value="";clear();};window.addEventListener("pagehide",()=>{$("physio-file").value="";clear();});
clear();
})();
