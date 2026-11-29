import test from 'node:test';
import assert from 'node:assert/strict';
import '../anatomy/physiology-view.js';
const V=globalThis.PulmoPhysiologyView;
function fixture(mode){
 const s=n=>n.toString(16).repeat(64),candidate=mode==='haemodynamics'?'vascular-labels.raw':'airspace-labels.raw',field=mode==='haemodynamics'?'haemodynamic-fields.npz':'elastic-fields.npz',result=mode==='haemodynamics'?'haemodynamic-experiment.json':'elastic-experiment.json';
 const common={mode,source_sha256:s(1),registry_sha256:s(2),geometry_manifest_sha256:s(3),review:'PENDING',clinical_navigation_allowed:false};
 const report={source_sha256:s(1),assets:{'integrated-case.json':{sha256:s(2)},[candidate]:{sha256:s(4)}}};
 const view={schema:'pulmo.case-physiology-view/1',...common,candidate_asset:candidate,candidate_sha256:s(4),fields_sha256:s(5),result_manifest_sha256:s(6),
 quality:{mean_inlet_pressure_Pa:20,mean_inlet_flow_m3_s:1e-6,max_step_global_volume_residual_m3:1e-16}};
 view.fields=mode==='haemodynamics'?{kind:'waveform',times_s:[0,.1,.2],inlet_pressure_Pa:[1,2,3],inlet_flow_m3_s:[1e-6,2e-6,1e-6],distal_total_flow_m3_s:[0,1e-6,1e-6],storage_volume_m3:[0,1e-7,1e-7]}:{kind:'solid_surface',summary:{peak_displacement_mm:.01,peak_von_mises_Pa:10,minimum_J:1,maximum_J:1.01},nodes_RAS_mm:[[0,0,0],[1,0,0],[0,1,0]],displacement_RAS_mm:[[0,0,0],[.01,0,0],[0,.01,0]],triangles:[[0,1,2]],face_von_mises_Pa:[10],face_J:[1.01]};
 const manifest={schema:'pulmo.case-physiology-experiment/1',...common,assets:{[field]:{sha256:s(5)},[result]:{sha256:s(6)},'case-physiology-view.json':{sha256:s(7),bytes:100}}};
 return {view,manifest,report,hash:s(7)};
}
test('accept source-linked waveform and reject stale source or changed view digest',()=>{
 const f=fixture('haemodynamics');assert.equal(V.validate(f.view,f.manifest,f.report,f.hash,100),f.view);
 assert.throws(()=>V.validate(f.view,f.manifest,{...f.report,source_sha256:'a'.repeat(64)},f.hash,100),/different/);
 assert.throws(()=>V.validate(f.view,f.manifest,f.report,'b'.repeat(64),100),/digest/);
 f.view.fields.times_s=[0,.2,.1];assert.throws(()=>V.validate(f.view,f.manifest,f.report,f.hash,100),/grid/);
});
test('accept actual FEM surface and reject invalid boundary topology or scalar sizes',()=>{
 const f=fixture('linear');assert.equal(V.validate(f.view,f.manifest,f.report,f.hash,100),f.view);
 f.view.fields.triangles=[[0,1,3]];assert.throws(()=>V.validate(f.view,f.manifest,f.report,f.hash,100),/connectivity/);
 f.view.fields.triangles=[[0,1,2]];f.view.fields.face_J=[];assert.throws(()=>V.validate(f.view,f.manifest,f.report,f.hash,100),/scalar/);
});

test('coupled interface summary is accepted only with finite positive fluid geometry and matched source mask',()=>{
 const f=fixture('linear'),v=f.view,m=f.manifest;
 v.mode=m.mode='fsi';v.candidate_asset='airway-candidate.raw';
 f.report.assets['airway-candidate.raw']={sha256:v.candidate_sha256};
 m.assets['coupled-fields.npz']=m.assets['elastic-fields.npz'];m.assets['fsi-experiment.json']=m.assets['elastic-experiment.json'];
 Object.assign(v.fields.summary,{interface_residual_mm:1e-8,minimum_fluid_element_volume_ratio:.99,patch_fluxes_m3_s:{in:-1e-6,out:1e-6}});
 assert.equal(V.validate(v,m,f.report,f.hash,100),v);
 v.fields.summary.minimum_fluid_element_volume_ratio=.1;
 assert.throws(()=>V.validate(v,m,f.report,f.hash,100),/coupled summary/);
});
