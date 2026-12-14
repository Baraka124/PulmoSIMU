const {test}=require("node:test");
const assert=require("node:assert/strict");
const m=require(process.env.COUPLED_MODULE||"../../experimental/anatomy/hosted-coupled-respiration.js");
const base=require(process.env.DYNAMIC_MODULE||"../../experimental/anatomy/hosted-dynamic.js");
const lobes=["LUL","LLL","RUL","RML","RLL"];
const assets=[["atlas/territories.json","t"],["atlas/quality.json","q"],["lung-model/lobes.nii.gz","m"],["atlas/surfaces/atlas.glb","g"],["atlas/surfaces/quality.json","s"]].map(([name,sha256])=>({group:"anatomy",name,sha256}));
function fixture(){
 const frame=i=>({time_s:i/10,total_flow_L_s:0,pressure_trachea_Pa:0,pressure_balance_residual_Pa:0,flow_L_s:Array(5).fill(0),volume_ml:Array(5).fill(800),pleural_pressure_Pa:Array(5).fill(0),alveolar_pressure_Pa:Array(5).fill(0),resistance_ratio:Array(5).fill(1),effective_resistance_Pa_s_m3:Array(5).fill(1000),coupling_iterations:1,deformation:{max_abs_residual_fraction:0,axial_displacement_mm:Array.from({length:13},(_,j)=>(j-12)*.1),axial_strain:Array(12).fill(.1),jacobian_min:1.1,jacobian_max:1.331,target_volume_fraction:Array(5).fill(.1),achieved_voxel_center_volume_fraction:Array(5).fill(.1),residual_fraction:Array(5).fill(0),transverse_R_amplitude:.1,transverse_A_amplitude:.1}});
 return {schema:"pulmo.coupled-respiration-experiment/1",ct_sha256:"ct",territories_sha256:"t",atlas_quality_sha256:"q",lobes_mask_sha256:"m",native_surface_sha256:"g",surface_quality_sha256:"s",review:"PENDING",clinical_navigation_allowed:false,lobes,parameters:{boundary:{max_radial_wall_displacement_mm:5,max_diaphragm_displacement_mm:5}},source_geometry:{frame:"RAS_MM",knots_superior_mm:Array.from({length:13},(_,j)=>j),source_mask_samples_ras_mm:Object.fromEntries(lobes.map(l=>[l,[[0,0,2]]])),transverse_pivot_RA_mm:[0,0],acquisition_half_extent_RA_mm:[10,10],model_from_ras_mm:[[.001,0,0,0],[0,0,.001,0],[0,-.001,0,0],[0,0,0,1]],ras_from_model:[[1000,0,0,0],[0,0,-1000,0],[0,1000,0,0],[0,0,0,1]]},last_cycle:{frames:Array.from({length:41},(_,i)=>frame(i)),total_inspired_ml:0,total_expired_ml:0,net_volume_drift_ml:0,limited_frame_count:0,summary:Object.fromEntries(lobes.map(l=>[l,{inspired_ml:0}]))}};
}
test("native surface identity and 3D boundary validation",()=>assert.equal(m.validate(fixture(),assets,"ct",base),true));
test("missing surface, invalid radial amplitude, wrong coordinate frame rejected",()=>{
 assert.throws(()=>m.validate(fixture(),assets.slice(0,4),"ct",base));
 let x=fixture();x.last_cycle.frames[0].deformation.transverse_R_amplitude=.8;assert.throws(()=>m.validate(x,assets,"ct",base));
 x=fixture();x.source_geometry.ras_from_model[0][0]=2000;assert.throws(()=>m.validate(x,assets,"ct",base));
});
test("shared map fixes apex and moves all spatial axes at base",()=>{
 assert.deepEqual(m.mapPoint([10,20,12],[0,6,12],[-2,-1,0],[0,0],.1,.2),[10,20,12]);
 assert.deepEqual(m.mapPoint([10,20,0],[0,6,12],[-2,-1,0],[0,0],.1,.2),[11,24,-2]);
 const p=m.mapPoint([10,20,6],[0,6,12],[-2,-1,0],[0,0],.1,.2);
 assert.deepEqual(p,[10.5,22,5]);
});
