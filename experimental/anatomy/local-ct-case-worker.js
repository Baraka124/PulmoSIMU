'use strict';
importScripts('./nifti-source.js?v=H03','./local-ct-case.js?v=GEO-C02','./refined-airspace.js?v=GEO-C02');
const hash=async b=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),x=>x.toString(16).padStart(2,'0')).join('');
const json=o=>new TextEncoder().encode(JSON.stringify(o,null,2)).buffer;
self.onmessage=async e=>{
 try{
  const file=e.data?.file;
  if(!(file instanceof Blob)||file.size>800*1024*1024)throw Error('Bounded local chest CT required');
  const stage=message=>self.postMessage({type:'progress',message});
  stage('Identifying CT and physical coordinate frame');
  const bytes=await file.arrayBuffer(),v=PulmoNiftiSource.readNifti(bytes),ct=await hash(bytes);
  const base=PulmoLocalCTCase.candidate(v,stage);
  const q=PulmoRefinedAirspace.refine(v,base,stage);
  const glb=PulmoRefinedAirspace.glb(q.parts),mesh=await hash(glb),mask=await hash(q.mask.buffer);
  const manifest={source_sha256:ct,mesh_sha256:mesh,mask_sha256:mask,source_shape_vox:v.dims,sform_RAS_mm:v.affine,
    spacing_mm:v.spacing,HU_stored_slope:v.slope,HU_stored_intercept:v.intercept,model_from_ras_mm:q.transform,
    validation:'UNREVIEWED_AIRSPACE_CANDIDATE',research_flags:q.quality.limitations,
    structures:Object.fromEntries(q.quality.component_metrics.map(m=>[m.name,{airspace_volume_l_approx:m.volume_ml/1000,centroid_RAS_mm:m.centroid_RAS_mm,mean_HU:m.mean_HU,triangles:m.triangles}])),clinical_navigation_allowed:false};
  const segmentation={schema:'pulmosimu.mask/1',ct_sha256:ct,mask_sha256:mask,dimensions:v.dims,voxel_to_ras_mm:v.affine,
    structure:'lung',encoding:'uint8-x-fast-binary',engine_claim:'PulmoSIMU local airspace candidate',engine_version_claim:'GEO-C02',review:'PENDING'};
  const manifestBytes=json(manifest),segBytes=json(segmentation);
  const report={schema:'pulmo.local-computational-case/1',case_id:'ct-'+ct,source_sha256:ct,processing_profile:'GEO-C02',
    quality:q.quality,clinical_navigation_allowed:false,assets:{
      'source.nii':{sha256:ct,bytes:file.size},
      'airspace-candidate.glb':{sha256:mesh,bytes:glb.byteLength},
      'mask.raw':{sha256:mask,bytes:q.mask.byteLength},
      'reconstruction.json':{sha256:await hash(manifestBytes),bytes:manifestBytes.byteLength},
      'mask.json':{sha256:await hash(segBytes),bytes:segBytes.byteLength}}};
  stage('Binding generated assets to source case');
  self.postMessage({type:'complete',glb,mask:q.mask.buffer,manifest:manifestBytes,segmentation:segBytes,report},
    [glb,q.mask.buffer,manifestBytes,segBytes]);
 }catch(error){self.postMessage({type:'error',message:String(error.message||error)});}
};
