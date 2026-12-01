/* INT04D: independent numerical point clouds, never anatomy overlays. */
(function(root){"use strict";
function color(v,lo,hi){const span=hi-lo,t=span===0?.5:Math.max(0,Math.min(1,Number.isFinite(span)?(v-lo)/span:(v*.5-lo*.5)/(hi*.5-lo*.5))),stops=[[.12,.28,.8],[.13,.77,.85],[.94,.83,.18],[.85,.16,.12]],a=Math.min(2,Math.floor(t*3)),u=t*3-a;return stops[a].map((x,k)=>x+(stops[a+1][k]-x)*u);}
function prepare(review){
 if(review?.schema!=="pulmo.validated-field-review/1"||review.lineageVerified!==true||review.spatialOverlayAllowed!==false||review.clinicalValidated!==false)throw Error("Verified numerical review required");
 const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
 for(const f of review.fields)for(const p of f.positions_RAS_mm)for(let k=0;k<3;k++){lo[k]=Math.min(lo[k],p[k]);hi[k]=Math.max(hi[k],p[k]);}
 const center=lo.map((x,k)=>(x+hi[k])/2);
 const fields=review.fields.map(f=>{const positions=new Float32Array(f.sample_count*3),colors=new Float32Array(f.sample_count*3);
 for(let i=0;i<f.sample_count;i++){const p=f.positions_RAS_mm[i],v=f.values[i];positions.set([(p[0]-center[0])/1000,(p[2]-center[2])/1000,(center[1]-p[1])/1000],3*i);
 // Piecewise blue–cyan–yellow–red; no extrapolated values.
 colors.set(color(v,...f.range),3*i);}
 return {positions,colors,quantity:f.quantity,unit:f.unit,range:f.range,time_s:f.time_s,sampleCount:f.sample_count};});
 return {centerRASmm:center,extentMM:hi.map((x,k)=>x-lo[k]),fields};
}
function create(THREE,review,index=0,initialTime){
 const data=prepare(review),f=data.fields[index];if(!f)throw Error("Invalid field selection");
 const timeCount=review.temporal?.times.length??1;if(initialTime!==undefined&&(!Number.isSafeInteger(initialTime)||initialTime<0||initialTime>=timeCount))throw Error('Invalid solved time selection');
 let fieldIndex=index,timeIndex=initialTime??timeCount-1,disposed=false,statistics=null;
 const group=new THREE.Group(),g=new THREE.BufferGeometry();g.setAttribute("position",new THREE.BufferAttribute(f.positions,3));g.setAttribute("color",new THREE.BufferAttribute(f.colors,3));
 g.computeBoundingSphere();const material=new THREE.PointsMaterial({size:.0025,vertexColors:true,sizeAttenuation:true});const points=new THREE.Points(g,material);group.add(points);group.name="independent-numerical-samples";
 function snapshot(){const field=data.fields[fieldIndex],history=review.temporal;return Object.freeze({quantity:field.quantity,unit:field.unit,range:history?history.series[fieldIndex].range:field.range,time_s:history?history.times[timeIndex]:field.time_s,sampleCount:field.sampleCount,sampleStatistics:statistics,index:fieldIndex,fieldCount:data.fields.length,timeIndex,timeCount:history?history.times.length:1,solvedCount:history?history.solvedCount:1});}
 function update(){if(disposed)throw Error("Numerical viewer closed");const field=data.fields[fieldIndex],history=review.temporal;let colors=field.colors;
  const values=history?history.series[fieldIndex].values[timeIndex]:review.fields[fieldIndex].values;
  const sorted=values.slice().sort((a,b)=>a-b),mid=Math.floor(sorted.length/2);
  statistics=Object.freeze({range:Object.freeze([sorted[0],sorted.at(-1)]),median:sorted.length%2?sorted[mid]:sorted[mid-1]/2+sorted[mid]/2,weighting:"UNWEIGHTED_RETAINED_SAMPLES"});
  if(history){const series=history.series[fieldIndex],values=series.values[timeIndex],[lo,hi]=series.range;colors=new Float32Array(values.length*3);for(let i=0;i<values.length;i++)colors.set(color(values[i],lo,hi),3*i);}
  g.dispose();g.setAttribute("position",new THREE.BufferAttribute(field.positions,3));g.setAttribute("color",new THREE.BufferAttribute(colors,3));g.computeBoundingBox();g.computeBoundingSphere();return snapshot();}
 function stepField(delta=1){fieldIndex=(fieldIndex+(delta<0?-1:1)+data.fields.length)%data.fields.length;return update();}
 function stepTime(delta=1){if(review.temporal){const count=review.temporal.times.length;timeIndex=Math.max(0,Math.min(count-1,timeIndex+(delta<0?-1:1)));}return update();}
 update();return {group,data,get field(){return snapshot();},snapshot,stepField,stepTime,dispose(){if(disposed)return;disposed=true;group.remove(points);g.dispose();material.dispose();}};
}
root.PulmoHostedPointCloud=Object.freeze({prepare,create});if(typeof module!=="undefined")module.exports=root.PulmoHostedPointCloud;
})(globalThis);
