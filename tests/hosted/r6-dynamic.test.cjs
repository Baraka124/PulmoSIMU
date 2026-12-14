const {test}=require("node:test");
const assert=require("node:assert/strict");
const {validate,displacement}=require(process.env.DYNAMIC_MODULE||"../../experimental/anatomy/hosted-dynamic.js");
const lobes=["LUL","LLL","RUL","RML","RLL"];
const assets=[["atlas/territories.json","t"],["atlas/quality.json","q"],["lung-model/lobes.nii.gz","m"]].map(([name,sha256])=>({group:"anatomy",name,sha256}));
function fixture(){
 const frame=i=>({time_s:i/10,total_flow_L_s:0,pressure_trachea_Pa:0,pressure_balance_residual_Pa:0,flow_L_s:Array(5).fill(0),volume_ml:Array(5).fill(800),pleural_pressure_Pa:Array(5).fill(0),alveolar_pressure_Pa:Array(5).fill(0),deformation:{max_abs_residual_fraction:0,axial_displacement_mm:Array.from({length:13},(_,j)=>(j-12)*.1),axial_strain:Array(12).fill(.1),jacobian_min:1.1,jacobian_max:1.1,target_volume_fraction:Array(5).fill(.1),achieved_voxel_center_volume_fraction:Array(5).fill(.1),residual_fraction:Array(5).fill(0)}});
 return {schema:"pulmo.dynamic-respiration-experiment/1",ct_sha256:"ct",territories_sha256:"t",atlas_quality_sha256:"q",lobes_mask_sha256:"m",review:"PENDING",clinical_navigation_allowed:false,lobes,source_geometry:{frame:"RAS_MM",knots_superior_mm:Array.from({length:13},(_,j)=>j),source_mask_samples_ras_mm:Object.fromEntries(lobes.map(l=>[l,[[0,0,2]]]))},last_cycle:{frames:Array.from({length:41},(_,i)=>frame(i)),total_inspired_ml:0,total_expired_ml:0,net_volume_drift_ml:0,limited_frame_count:0,summary:Object.fromEntries(lobes.map(l=>[l,{inspired_ml:0}]))}};
}
test("source lineage and bounded map accepted",()=>assert.equal(validate(fixture(),assets,"ct"),true));
test("wrong case, missing mask, invalid fold and inconsistent displacement rejected",()=>{
 assert.throws(()=>validate(fixture(),assets,"other"));assert.throws(()=>validate(fixture(),assets.slice(0,2),"ct"));
 const d=fixture();d.last_cycle.frames[0].deformation.axial_strain[0]=-1;assert.throws(()=>validate(d,assets,"ct"));
 const x=fixture();x.last_cycle.frames[0].deformation.axial_displacement_mm[0]=100;assert.throws(()=>validate(x,assets,"ct"));
});
test("shared map interpolates and fixes superior anchor",()=>{assert.equal(displacement(12,[0,6,12],[-2,-1,0]),0);assert.equal(displacement(3,[0,6,12],[-2,-1,0]),-1.5);assert.equal(displacement(6,[0,6,12],[-2,-1,0]),-1);});
