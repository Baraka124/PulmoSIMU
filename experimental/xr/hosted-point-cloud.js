/* INT04D: independent numerical point clouds, never anatomy overlays. */
(function(root){"use strict";
function prepare(review){
 if(review?.schema!=="pulmo.validated-field-review/1"||review.lineageVerified!==true||review.spatialOverlayAllowed!==false||review.clinicalValidated!==false)throw Error("Verified numerical review required");
 const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
 for(const f of review.fields)for(const p of f.positions_RAS_mm)for(let k=0;k<3;k++){lo[k]=Math.min(lo[k],p[k]);hi[k]=Math.max(hi[k],p[k]);}
 const center=lo.map((x,k)=>(x+hi[k])/2);
 const fields=review.fields.map(f=>{const positions=new Float32Array(f.sample_count*3),colors=new Float32Array(f.sample_count*3);
 for(let i=0;i<f.sample_count;i++){const p=f.positions_RAS_mm[i],v=f.values[i],span=f.range[1]-f.range[0],t=span===0?.5:Math.max(0,Math.min(1,Number.isFinite(span)?(v-f.range[0])/span:(v*.5-f.range[0]*.5)/(f.range[1]*.5-f.range[0]*.5)));positions.set([(p[0]-center[0])/1000,(p[2]-center[2])/1000,(center[1]-p[1])/1000],3*i);
 // Piecewise blue–cyan–yellow–red; no extrapolated values.
 const stops=[[.12,.28,.8],[.13,.77,.85],[.94,.83,.18],[.85,.16,.12]],a=Math.min(2,Math.floor(t*3)),u=t*3-a;
 colors.set(stops[a].map((x,k)=>x+(stops[a+1][k]-x)*u),3*i);}
 return {positions,colors,quantity:f.quantity,unit:f.unit,range:f.range,time_s:f.time_s,sampleCount:f.sample_count};});
 return {centerRASmm:center,extentMM:hi.map((x,k)=>x-lo[k]),fields};
}
function create(THREE,review,index=0){
 const data=prepare(review),f=data.fields[index];if(!f)throw Error("Invalid field selection");
 const group=new THREE.Group(),g=new THREE.BufferGeometry();g.setAttribute("position",new THREE.BufferAttribute(f.positions,3));g.setAttribute("color",new THREE.BufferAttribute(f.colors,3));
 g.computeBoundingSphere();const material=new THREE.PointsMaterial({size:.0025,vertexColors:true,sizeAttenuation:true});const points=new THREE.Points(g,material);group.add(points);group.name="independent-numerical-samples";
 return {group,data,field:f,dispose(){group.remove(points);g.dispose();material.dispose();}};
}
root.PulmoHostedPointCloud=Object.freeze({prepare,create});if(typeof module!=="undefined")module.exports=root.PulmoHostedPointCloud;
})(globalThis);
