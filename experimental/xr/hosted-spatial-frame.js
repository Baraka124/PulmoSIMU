/* INT03E: coordinate algebra only; no inferred registration.
 * Explicit producer metadata is required. A matching declaration is not
 * independent anatomical validation or authorization to perform a procedure.
 */
(function(root){"use strict";
const hash=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
function affine(m){
 if(!Array.isArray(m)||m.length!==4||m.some(r=>!Array.isArray(r)||r.length!==4||!r.every(Number.isFinite))||m[3].some((v,i)=>v!==[0,0,0,1][i]))throw Error("Invalid affine");
 return m.map(r=>r.slice());
}
function inverse(m){
 const a=affine(m).map((r,i)=>r.concat([0,1,2,3].map(j=>i===j?1:0)));
 for(let j=0;j<4;j++){let p=j;for(let i=j+1;i<4;i++)if(Math.abs(a[i][j])>Math.abs(a[p][j]))p=i;
 if(Math.abs(a[p][j])<1e-12)throw Error("Singular affine");
 [a[p],a[j]]=[a[j],a[p]];const d=a[j][j];a[j]=a[j].map(v=>v/d);
 for(let i=0;i<4;i++)if(i!==j){const f=a[i][j];a[i]=a[i].map((v,k)=>v-f*a[j][k]);}}
 const b=a.map(r=>r.slice(4));if(b.some(r=>!r.every(Number.isFinite)))throw Error("Unstable inverse");return b;
}
function point(m,p){if(!Array.isArray(p)||p.length!==3||!p.every(Number.isFinite))throw Error("Invalid coordinate");return m.slice(0,3).map(r=>r[0]*p[0]+r[1]*p[1]+r[2]*p[2]+r[3]);}
function assess(evidence,meta){
 if(!evidence||evidence.artifactBytesVerified!==true||!hash(evidence.normalizedSourceSha256)||!hash(evidence.assetSha256))throw Error("Verified artifact identity required");
 if(!meta||meta.schema!=="pulmo.hosted-spatial-frame/1"||meta.source_sha256!==evidence.normalizedSourceSha256||meta.mesh_sha256!==evidence.assetSha256||meta.ras_units!=="mm"||meta.model_units!=="m")throw Error("Explicit matching producer frame required");
 const a=affine(meta.model_from_ras_mm),b=inverse(a);
 // Require a proper rotation with uniform mm-to-m scale; reject shear/reflection.
 const v=a.slice(0,3).map(r=>r.slice(0,3).map(x=>x*1000));
 for(let i=0;i<3;i++)for(let j=0;j<3;j++){const d=v[i].reduce((s,x,k)=>s+x*v[j][k],0);if(Math.abs(d-(i===j?1:0))>1e-6)throw Error("Non-metric model frame");}
 const det=v[0][0]*(v[1][1]*v[2][2]-v[1][2]*v[2][1])-v[0][1]*(v[1][0]*v[2][2]-v[1][2]*v[2][0])+v[0][2]*(v[1][0]*v[2][1]-v[1][1]*v[2][0]);
 if(Math.abs(det-1)>1e-6)throw Error("Reflected model frame");
 for(const p of [[0,0,0],[100,0,0],[0,100,0],[0,0,100]])if(point(b,point(a,p)).some((x,i)=>Math.abs(x-p[i])>1e-6))throw Error("Frame roundtrip mismatch");
 const freeze=m=>Object.freeze(m.map(r=>Object.freeze(r)));
 return Object.freeze({sourceSha256:evidence.normalizedSourceSha256,meshSha256:evidence.assetSha256,modelFromRAS:freeze(a),rasFromModel:freeze(b),declaredFrameConsistent:true,sourceGeometryRegistrationVerified:false,fieldOverlayAllowed:false,clinicalValidated:false});
}
function assessReconstruction(evidence,meta,maskHash){
 if(meta?.validation!=="UNREVIEWED_SOURCE_MASK_SURFACE"||!hash(maskHash)||meta.mask_sha256!==maskHash||!Array.isArray(meta.source_shape_vox)||meta.source_shape_vox.length!==3||!meta.source_shape_vox.every(x=>Number.isSafeInteger(x)&&x>=2)||!Array.isArray(meta.spacing_mm)||meta.spacing_mm.length!==3||!meta.spacing_mm.every(x=>Number.isFinite(x)&&x>0))throw Error("Invalid source reconstruction manifest");
 const v=affine(meta.sform_RAS_mm),iv=inverse(v),a=affine(meta.model_from_ras_mm);
 const expected=[[.001,0,0],[0,0,.001],[0,-.001,0]];
 if(a.slice(0,3).some((r,i)=>r.slice(0,3).some((x,j)=>Math.abs(x-expected[i][j])>1e-12)))throw Error("Unexpected hosted producer axes");
 for(let j=0;j<3;j++)if(Math.abs(Math.hypot(v[0][j],v[1][j],v[2][j])-meta.spacing_mm[j])>1e-4)throw Error("Voxel spacing mismatch");
 const q=assess(evidence,{schema:"pulmo.hosted-spatial-frame/1",source_sha256:meta.source_sha256,mesh_sha256:meta.mesh_sha256,ras_units:"mm",model_units:"m",model_from_ras_mm:a});
 const freeze=m=>Object.freeze(m.map(r=>Object.freeze(r)));
 return Object.freeze({...q,maskSha256:maskHash,voxelToRAS:freeze(v),rasToVoxel:freeze(iv),sourceShape:Object.freeze(meta.source_shape_vox.slice())});
}
root.PulmoHostedSpatialFrame=Object.freeze({assess,assessReconstruction,point,inverse});
if(typeof module!=="undefined")module.exports=root.PulmoHostedSpatialFrame;
})(globalThis);
