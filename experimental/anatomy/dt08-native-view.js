/* Native RAS candidate viewer. Render sampling is independent of geometry/motion audit. */
(function(root){
'use strict';
const colors={lung:[134,169,163],RUL:[113,167,157],RML:[145,186,164],RLL:[100,141,147],LUL:[162,179,128],LLL:[106,147,167],airway_lumen:[225,197,130],pulmonary_artery:[230,125,115],pulmonary_vein:[134,180,218]};
function draw(canvas,objects,{phase=0,yaw=0,pitch=0,opacity=.55,visible=null,graphs=true,stride=1}={}){
 const ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height,co=Math.cos(yaw),si=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),project=(x,y,z)=>[x*co+y*si,(y*co-x*si)*sp-z*cp,(y*co-x*si)*cp+z*sp];ctx.clearRect(0,0,w,h);ctx.fillStyle='#151b20';ctx.fillRect(0,0,w,h);ctx.font='12px system-ui';ctx.fillStyle='#c2ccd1';
 if(!objects.length){ctx.fillText('Build current native anatomy first',12,20);return {shown:0,total:0};}
 const lo=[Infinity,Infinity],hi=[-Infinity,-Infinity];for(const m of objects){for(let i=0;i<m.vertices.length;i+=3){for(const end of m.delta?[0,1]:[0]){const p=project(...[0,1,2].map(k=>m.vertices[i+k]+end*(m.delta?.[i+k]||0)));for(let k=0;k<2;k++){lo[k]=Math.min(lo[k],p[k]);hi[k]=Math.max(hi[k],p[k]);}}}}
 const scale=Math.min((w-42)/Math.max(1,hi[0]-lo[0]),(h-50)/Math.max(1,hi[1]-lo[1])),map=(v,d,i)=>{const a=project(...[0,1,2].map(k=>v[3*i+k]+phase*(d?.[3*i+k]||0)));return [w/2+(a[0]-(lo[0]+hi[0])/2)*scale,h/2+(a[1]-(lo[1]+hi[1])/2)*scale,a[2]];};
 const selected=objects.filter(o=>!visible||visible.has(o.structure)),total=selected.reduce((sum,o)=>sum+o.triangles.length/3,0),step=Math.max(1,Math.ceil(total/10000)),faces=[];
 for(const m of selected){const p=Array.from({length:m.vertices.length/3},(_,i)=>map(m.vertices,m.delta,i)),rgb=colors[m.structure]||colors.lung;for(let j=0;j<m.triangles.length;j+=3*step){const pts=[p[m.triangles[j]],p[m.triangles[j+1]],p[m.triangles[j+2]]],a=pts[0],b=pts[1],c=pts[2],u=b.map((x,k)=>x-a[k]),v=c.map((x,k)=>x-a[k]),n=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]],light=.52+.48*Math.abs(n[2])/Math.max(1e-10,Math.hypot(...n));faces.push({pts,z:(a[2]+b[2]+c[2])/3,color:'rgba('+rgb.map(x=>Math.round(x*light)).join(',')+','+opacity+')'});}}
 faces.sort((a,b)=>a.z-b.z);for(const f of faces){ctx.beginPath();f.pts.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.closePath();ctx.fillStyle=f.color;ctx.fill();}
 if(graphs)for(const m of selected){ctx.strokeStyle='rgb('+(colors[m.structure]||colors.lung).join(',')+')';ctx.lineWidth=1.6;for(const path of m.paths){ctx.beginPath();for(let i=0;i<path.points.length/3;i++){const p=map(path.points,path.delta,i);if(i)ctx.lineTo(p[0],p[1]);else ctx.moveTo(p[0],p[1]);}ctx.stroke();}}
 ctx.fillStyle='#c2ccd1';ctx.fillText((stride===1?'Native RAS · '+Math.round(phase*100)+'% phase':'Approximate '+stride+'× static · RAS')+' · '+faces.length.toLocaleString()+'/'+total.toLocaleString()+' triangles drawn',12,20);ctx.fillText('S ↑  ·  graph overlay is not depth-occluded',12,h-12);return {shown:faces.length,total};
}
root.PulmoNativeView=Object.freeze({draw,colors});
})(typeof window!=='undefined'?window:globalThis);
