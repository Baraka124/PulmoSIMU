'use strict';
importScripts('./nifti-source.js?v=H03','./local-ct-case.js?v=GEO-C02','./refined-airspace.js?v=GEO-C06','./bilateral-airspace.js?v=GEO-C03','./fissure-evidence.js?v=GEO-C06','./airway-candidate.js?v=GEO-C05','./vascular-candidate.js?v=GEO-C06','./local-quantitative-ct.js?v=GEO-C07','./integrated-case.js?v=PHY-C01','./domain-preflight.js?v=PHY-C01','./local-airway-physiology.js?v=PHY-C03');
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
  const q=PulmoRefinedAirspace.refine(v,base,stage,true);
  const fissure=PulmoFissureEvidence.evaluate(v,base.coarse.shape,base.coarse.stride,q.labelMap,stage);
  const airway=PulmoAirwayCandidate.run(v,stage);
  stage('Measuring candidate branch paths and orthogonal sections');
  const branches=PulmoLocalAirwayPhysiology.build(v,airway);
  const vascular=PulmoVascularCandidate.run(v,base.coarse.shape,base.coarse.stride,fissure.support,airway.mask,stage);
  const quant=PulmoLocalQuantitativeCT.run(v,base.coarse.shape,base.coarse.stride,q.labelMap,airway.mask,stage);
  stage('Checking native numerical geometry budgets');
  const preflight=PulmoDomainPreflight.run(v,q.labelMap,airway.mask);
  const glb=PulmoRefinedAirspace.glb([...q.parts,...(airway.part?[airway.part]:[]),...vascular.parts]),mesh=await hash(glb),mask=await hash(q.mask.buffer);
  const manifest={source_sha256:ct,mesh_sha256:mesh,mask_sha256:mask,source_shape_vox:v.dims,sform_RAS_mm:v.affine,
    spacing_mm:v.spacing,HU_stored_slope:v.slope,HU_stored_intercept:v.intercept,model_from_ras_mm:q.transform,
    validation:'UNREVIEWED_AIRSPACE_CANDIDATE',research_flags:q.quality.limitations,
    structures:Object.fromEntries(q.quality.component_metrics.map(m=>[m.name,{airspace_volume_l_approx:m.volume_ml/1000,centroid_RAS_mm:m.centroid_RAS_mm,mean_HU:m.mean_HU,triangles:m.triangles}])),clinical_navigation_allowed:false};
  if(airway.part)manifest.structures.proximal_airway_candidate={volume_ml:airway.quality.candidate_volume_ml,triangles:airway.quality.surface_triangles};
  for(const p of vascular.parts)manifest.structures[p.name]={triangles:p.indices.length/3,identity:'unclassified tubular candidate'};
  const segmentation={schema:'pulmosimu.mask/1',ct_sha256:ct,mask_sha256:mask,dimensions:v.dims,voxel_to_ras_mm:v.affine,
    structure:'lung',encoding:'uint8-x-fast-binary',engine_claim:'PulmoSIMU local airspace candidate',engine_version_claim:'GEO-C03',review:'PENDING'};
  const labelHash=await hash(q.labelMap.buffer);
  const labelMeta=json({schema:'pulmo.airspace-labelmap/1',ct_sha256:ct,mask_sha256:mask,labelmap_sha256:labelHash,dimensions:v.dims,voxel_to_ras_mm:v.affine,encoding:'uint8-x-fast',labels:q.quality.label_names,evidence:q.quality.bilateral_partition,review:'PENDING'});
  const fissureHash=await hash(fissure.score.buffer),regionHash=await hash(fissure.regions.buffer);
  const fissureMeta=json({...fissure.report,ct_sha256:ct,labelmap_sha256:labelHash,score_sha256:fissureHash,regions_sha256:regionHash});
  const airwayHash=await hash(airway.mask.buffer);
  const airwayMeta=json({...airway.quality,ct_sha256:ct,mask_sha256:airwayHash,dimensions:v.dims,voxel_to_ras_mm:v.affine,encoding:'uint8-x-fast-binary',nodes:airway.nodes,edges:airway.edges,local_branches:branches});
  const vascularScoreHash=await hash(vascular.score.buffer),vascularLabelsHash=await hash(vascular.labels.buffer),vascularScaleHash=await hash(vascular.scale.buffer);
  const vascularMeta=json({...vascular.quality,ct_sha256:ct,labelmap_sha256:labelHash,airway_mask_sha256:airwayHash,score_sha256:vascularScoreHash,labels_sha256:vascularLabelsHash,scale_sha256:vascularScaleHash});
  const quantHash=await hash(quant.fields.buffer);
  const quantMeta=json({...quant.quality,ct_sha256:ct,labelmap_sha256:labelHash,airway_mask_sha256:airwayHash,fields_sha256:quantHash});
  const manifestBytes=json(manifest),segBytes=json(segmentation);
  const report={schema:'pulmo.local-computational-case/1',case_id:'ct-'+ct,source_sha256:ct,processing_profile:'GEO-C08',
    quality:{...q.quality,fissure_evidence:fissure.report,airway_candidate:airway.quality,vascular_candidate:vascular.quality,quantitative_ct:quant.quality,domain_preflight:preflight,local_airway_branches:{status:branches.status,branch_count:branches.branches.length,eligible_count:branches.branches.filter(b=>b.eligible).length,terminal_count:branches.terminal_ids.length}},clinical_navigation_allowed:false,assets:{
      'source.nii':{sha256:ct,bytes:file.size},
      'airspace-candidate.glb':{sha256:mesh,bytes:glb.byteLength},
      'mask.raw':{sha256:mask,bytes:q.mask.byteLength},
      'reconstruction.json':{sha256:await hash(manifestBytes),bytes:manifestBytes.byteLength},
      'mask.json':{sha256:await hash(segBytes),bytes:segBytes.byteLength},
      'airspace-labels.raw':{sha256:labelHash,bytes:q.labelMap.byteLength},
      'airspace-labels.json':{sha256:await hash(labelMeta),bytes:labelMeta.byteLength},
      'fissure-score.raw':{sha256:fissureHash,bytes:fissure.score.byteLength},
      'fissure-regions.raw':{sha256:regionHash,bytes:fissure.regions.byteLength},
      'fissure-evidence.json':{sha256:await hash(fissureMeta),bytes:fissureMeta.byteLength},
      'airway-candidate.raw':{sha256:airwayHash,bytes:airway.mask.byteLength},
      'airway-candidate.json':{sha256:await hash(airwayMeta),bytes:airwayMeta.byteLength},
      'vascular-score.raw':{sha256:vascularScoreHash,bytes:vascular.score.byteLength},
      'vascular-labels.raw':{sha256:vascularLabelsHash,bytes:vascular.labels.byteLength},
      'vascular-scale.raw':{sha256:vascularScaleHash,bytes:vascular.scale.byteLength},
      'vascular-evidence.json':{sha256:await hash(vascularMeta),bytes:vascularMeta.byteLength},
      'quantitative-fields.f32':{sha256:quantHash,bytes:quant.fields.byteLength},
      'quantitative-ct.json':{sha256:await hash(quantMeta),bytes:quantMeta.byteLength}}};
  stage('Integrating anatomical and quantitative objects');
  const registry=PulmoIntegratedCase.build(report,v,q.transform),registryBytes=json(registry);
  report.assets['integrated-case.json']={sha256:await hash(registryBytes),bytes:registryBytes.byteLength};
  stage('Binding generated assets to source case');
  self.postMessage({type:'complete',glb,mask:q.mask.buffer,manifest:manifestBytes,segmentation:segBytes,labels:q.labelMap.buffer,labelMeta,fissureScore:fissure.score.buffer,fissureRegions:fissure.regions.buffer,fissureMeta,airwayMask:airway.mask.buffer,airwayMeta,vascularScore:vascular.score.buffer,vascularLabels:vascular.labels.buffer,vascularScale:vascular.scale.buffer,vascularMeta,quantFields:quant.fields.buffer,quantMeta,registryBytes,report},
    [glb,q.mask.buffer,manifestBytes,segBytes,q.labelMap.buffer,labelMeta,fissure.score.buffer,fissure.regions.buffer,fissureMeta,airway.mask.buffer,airwayMeta,vascular.score.buffer,vascular.labels.buffer,vascular.scale.buffer,vascularMeta,quant.fields.buffer,quantMeta,registryBytes]);
 }catch(error){self.postMessage({type:'error',message:String(error.message||error)});}
};
