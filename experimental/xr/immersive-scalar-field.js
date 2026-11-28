/* Local research field import. Identity matching, not independent authenticity verification. */
(function(root){
'use strict';
const hash=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);
const finite=Number.isFinite;
const units={pressure:'Pa',speed:'m/s',displacement:'mm'};
function validate(data,meta,maskHashes){
 if(data?.schema!=='pulmo.immersive-scalar-field/1'||data.clinical_navigation_allowed!==false||
    !hash(data.ct_sha256)||data.ct_sha256!==meta?.source_sha256||!hash(data.mask_raw_sha256)||
    !Object.hasOwn(maskHashes||{},data.structure)||maskHashes[data.structure]!==data.mask_raw_sha256||
    !meta.combined_structure_names?.includes(data.structure)||!hash(data.experiment_sha256)||!hash(data.field_sha256)||
    !hash(data.mask_file_sha256)||!Object.hasOwn(units,data.quantity)||units[data.quantity]!==data.unit)
  throw Error('Field source, structure or quantity mismatch');
 const p=data.positions_RAS_mm,v=data.values,r=data.range;
 if(!Array.isArray(p)||!Array.isArray(v)||!p.length||p.length>20000||p.length!==v.length||
    !Array.isArray(r)||r.length!==2||!r.every(finite)||r[0]>r[1]||
    p.some(a=>!Array.isArray(a)||a.length!==3||a.some(x=>!finite(x)||Math.abs(x)>10000))||
    v.some(x=>!finite(x)||x<r[0]||x>r[1]))throw Error('Invalid finite scalar field');
 const m=meta.model_from_ras_mm;
 if(!Array.isArray(m)||m.length!==4||m.some(row=>!Array.isArray(row)||row.length!==4||!row.every(finite)))throw Error('Missing source transform');
 return p.map(a=>m.slice(0,3).map(row=>row[0]*a[0]+row[1]*a[1]+row[2]*a[2]+row[3]));
}
function attach(THREE,scene,data,meta,maskHashes){
 const p=validate(data,meta,maskHashes),meshes=[];
 scene.traverse(o=>{if(o.isMesh&&o.name===data.structure)meshes.push(o)});
 if(meshes.length!==1)throw Error('Unique anatomical mesh required');
 const mesh=meshes[0],position=[],color=[],range=data.range;
 scene.updateWorldMatrix(true,true);
 // Worker structure vertices are in the common scene-local frame. Import
 // before immersion/explosion, then parent the points to the original mesh.
 for(let i=0;i<p.length;i++){
  const pt=mesh.worldToLocal(scene.localToWorld(new THREE.Vector3(...p[i])));
  position.push(...pt.toArray());
  const u=range[1]===range[0]?.5:(data.values[i]-range[0])/(range[1]-range[0]);
  const c=new THREE.Color().setHSL((1-u)*.64,.85,.53);color.push(c.r,c.g,c.b);
 }
 const geometry=new THREE.BufferGeometry();
 geometry.setAttribute('position',new THREE.Float32BufferAttribute(position,3));
 geometry.setAttribute('color',new THREE.Float32BufferAttribute(color,3));
 const material=new THREE.PointsMaterial({size:.003,vertexColors:true,depthTest:false,depthWrite:false,transparent:true,opacity:.85});
 const points=new THREE.Points(geometry,material);points.name='research-scalar-field';points.renderOrder=99;mesh.add(points);
 return {quantity:data.quantity,unit:data.unit,range:[...range],structure:data.structure,
    toggle(){points.visible=!points.visible;return points.visible;},visible(){return points.visible;},
    dispose(){mesh.remove(points);geometry.dispose();material.dispose();}};
}
root.PulmoImmersiveScalarField=Object.freeze({validate,attach});
})(typeof window!=='undefined'?window:globalThis);
