/* PHY06. Shared native time cursor and bounded display window; no resampling. */
(function(root){"use strict";
const $=id=>document.getElementById(id),keys=["pressure","flow","volume","chest","abd"];
const finite=Number.isFinite,fmt=v=>finite(v)?v.toPrecision(5):"—";
function lower(t,x){let l=0,h=t.length;while(l<h){const m=(l+h)>>>1;if(t[m]<x)l=m+1;else h=m;}return l;}
function nearest(t,x){const i=lower(t,x);if(i===0)return 0;if(i===t.length)return i-1;return x-t[i-1]<=t[i]-x?i-1:i;}
function windowFor(t,index,mode,cycle){
 const first=t[0],last=t.at(-1),duration=last-first;
 if(mode==="cycle"&&cycle&&cycle.startIndex>=0&&cycle.endIndex<t.length&&cycle.endIndex>cycle.startIndex)return [t[cycle.startIndex],t[cycle.endIndex]];
 const width=Number(mode);if(!finite(width)||width<=0||width>=duration)return [first,last];
 const start=Math.min(last-width,Math.max(first,t[index]-width/2));return [start,start+width];
}
function create(){
 let record=null,index=0,mode="all",cycle=null,charts=[],frame=0;
 const host=$("physio-plots");
 function paint(){
  frame=0;if(!record)return;const t=record.values.time,[a,b]=windowFor(t,index,mode,cycle),span=b-a,cursor=t[index],left=67,right=944,top=12,bottom=118;
  $("phy-cursor").value=String(index);$("phy-time").textContent=cursor.toFixed(3)+" s · sample "+(index+1)+"/"+t.length;
  $("phy-view-status").textContent="VIEW "+a.toFixed(2)+"–"+b.toFixed(2)+" s";
  const l=Math.max(0,lower(t,a)-1),h=Math.min(t.length-1,lower(t,b));
  for(const z of charts){const {canvas,channel,out}=z,c=canvas.getContext("2d"),v=record.values[channel.key],stats=record.stats[channel.key];out.textContent=fmt(v[index])+" "+channel.unit;c.clearRect(0,0,960,145);c.fillStyle="#10161d";c.fillRect(0,0,960,145);c.font="12px system-ui";c.fillStyle="#a5b7c5";c.strokeStyle="#2b3945";c.lineWidth=1;
   for(let j=0;j<=4;j++){const x=left+(right-left)*j/4;c.beginPath();c.moveTo(x,top);c.lineTo(x,bottom);c.stroke();c.fillText((a+span*j/4).toFixed(2)+" s",Math.min(x-15,900),135);}
   if(!stats.count){c.fillText("No observed samples",left,65);continue;}
   const min=stats.min,max=stats.max,range=max-min;const xx=x=>left+(x-a)/span*(right-left),yy=y=>range?bottom-(y-min)/range*(bottom-top):(top+bottom)/2;
   c.fillText(fmt(max),3,top+10);c.fillText(fmt(min),3,bottom);
   c.save();c.beginPath();c.rect(left,top,right-left,bottom-top);c.clip();
   if(min<=0&&max>=0){c.strokeStyle="#536674";c.beginPath();c.moveTo(left,yy(0));c.lineTo(right,yy(0));c.stroke();}
   if(cycle){const x0=xx(t[cycle.startIndex]),x1=xx(t[cycle.endIndex]);c.fillStyle="#223b4c";c.fillRect(x0,top,x1-x0,bottom-top);}
   c.strokeStyle=channel.key==="flow"?"#83c8df":"#9db6cc";c.lineWidth=1.5;c.beginPath();let drawing=false;
   for(let i=l;i<=h;i++){if(v[i]===null){drawing=false;continue;}const x=xx(t[i]),y=yy(v[i]);if(!drawing||i&&t[i]-t[i-1]>1.5*record.medianIntervalS)c.moveTo(x,y);else c.lineTo(x,y);drawing=true;}c.stroke();
   if(cursor>=a&&cursor<=b){c.strokeStyle="#e1c28d";c.lineWidth=1;c.beginPath();c.moveTo(xx(cursor),top);c.lineTo(xx(cursor),bottom);c.stroke();if(v[index]!==null){c.fillStyle="#e1c28d";c.beginPath();c.arc(xx(cursor),yy(v[index]),3,0,2*Math.PI);c.fill();}}c.restore();
  }
 }
 function update(){if(!frame)frame=requestAnimationFrame(paint);}
 function select(i){if(!record)return;index=Math.max(0,Math.min(record.sampleCount-1,i));if(mode==="cycle"&&cycle&&(index<cycle.startIndex||index>cycle.endIndex)){mode="all";$("phy-window").value="all";}update();}
 function clear(){if(frame)cancelAnimationFrame(frame);frame=0;record=null;index=0;mode="all";cycle=null;charts=[];host.replaceChildren();$("phy-empty").hidden=false;$("phy-timeline").hidden=true;$("phy-record-card").hidden=true;$("phy-inspect-empty").hidden=false;$("phy-view-status").textContent="AWAITING SOURCE";$("phy-inspiration").textContent="";$("phy-filename").textContent="";$("phy-digest").textContent="";}
 function load(r,source){clear();record=r;$("phy-record-card").hidden=false;$("phy-empty").hidden=true;$("phy-timeline").hidden=false;$("phy-inspect-empty").hidden=true;$("phy-filename").textContent=source.filename;$("phy-count").textContent=r.sampleCount.toLocaleString();$("phy-duration").textContent=fmt(r.durationS)+" s";$("phy-rate").textContent=fmt(r.estimatedSampleRateHz)+" Hz";$("phy-gap").textContent=fmt(r.maxGapS)+" s";$("phy-digest").textContent=source.sha256;$("phy-cursor").max=String(r.sampleCount-1);$("phy-window").value="all";
  for(const channel of root.PulmoMeasuredPhysiology.spec.filter(s=>keys.includes(s.key))){const section=document.createElement("section");section.className="phy-channel";const head=document.createElement("div");head.className="phy-channel-head";const title=document.createElement("h3");title.textContent=channel.label+" · "+channel.unit;const out=document.createElement("output");out.dataset.channel=channel.key;head.append(title,out);const p=document.createElement("p");const stat=r.stats[channel.key];p.textContent=stat.count+"/"+r.sampleCount+" observed · "+stat.missing+" missing · range "+fmt(stat.min)+" to "+fmt(stat.max);const canvas=document.createElement("canvas");canvas.width=960;canvas.height=145;canvas.className="physio-trace";canvas.dataset.channel=channel.key;canvas.setAttribute("aria-label",channel.label+" waveform; click to select time");canvas.addEventListener("click",e=>{if(!record)return;const bounds=canvas.getBoundingClientRect(),fraction=Math.max(0,Math.min(1,((e.clientX-bounds.left)/bounds.width*960-67)/(944-67))),[a,b]=windowFor(record.values.time,index,mode,cycle);select(nearest(record.values.time,a+fraction*(b-a)));});section.append(head,p,canvas);host.append(section);charts.push({channel,canvas,out});}
  $("phy-inspiration").textContent="Source inspiration indices retained without interpretation · "+r.stats.insp.count+" numeric entries.";update();
 }
 function chooseCycle(c){cycle=c||null;if(cycle){index=cycle.startIndex;mode="cycle";$("phy-window").value=mode;}else if(mode==="cycle"){mode="all";$("phy-window").value=mode;}update();}
 $("phy-cursor").oninput=()=>select(Number($("phy-cursor").value));
 $("phy-window").onchange=()=>{mode=$("phy-window").value;if(mode==="cycle"){if(!cycle){mode="all";$("phy-window").value=mode;}else index=cycle.startIndex;}update();};
 $("phy-reset").onclick=()=>{mode="all";$("phy-window").value=mode;update();};
 for(const [id,d] of [["phy-prev",-1],["phy-next",1]])$(id).onclick=()=>{if(record)select(nearest(record.values.time,record.values.time[index]+d));};
 return {load,clear,chooseCycle};
}
root.PulmoPhysiologyTimeline=Object.freeze({create,nearest,windowFor});
})(globalThis);
