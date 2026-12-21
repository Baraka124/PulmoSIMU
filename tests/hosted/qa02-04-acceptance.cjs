/* Engineering acceptance batch. Manufactured data only. No clinical validation. */
const assert=require('node:assert/strict'),fs=require('node:fs');
const {fixture}=require('./ll-functional-fixture.cjs');
const modules=['microcirculation','micro-fidelity','dt-anatomy','dt-physiology','dt-calibration','dt-longitudinal','dt-validation','functional-physiology','acinar-model','pathophysiology'];
const near=(a,b,t=1e-8)=>Math.abs(a-b)<=t*Math.max(1,Math.abs(b));
const maxAudit=a=>Math.max(...Object.values(a).map(Math.abs));
const report={schema:'pulmo.qa02-04-acceptance/1',scope:'MANUFACTURED_RESEARCH_ENGINEERING_ONLY',baseline:'4b79e4c88c09bccab644e66ccd397f4097a92c31',clinical_validated:false,stages:{}};
const output=process.argv[2]||'/tmp/pulmo-qa02-04.json';
function save(){fs.writeFileSync(output,JSON.stringify(report,null,2)+'\n');}
(async()=>{
 for(const x of modules)await import('../../experimental/anatomy/hosted-'+x+'.js');
 const A=PulmoDTAnatomy,P=PulmoDTPhysiology,F=PulmoFunctionalPhysiology,H=PulmoPathophysiology,C=PulmoDTCalibration,D=PulmoDTLongitudinal,V=PulmoDTValidation;
 const {b,c}=fixture(),f=F.build(b,c),source={ct_sha256:b.ct_sha256,cardiopulmonary_sha256:'b'.repeat(64),respiration_sha256:'c'.repeat(64)};
 assert.equal(f.cardioError,null);assert.ok(f.gas);
 const anatomy=A.build(),config={...P.defaults(),warmup_breaths:4},neutral=P.simulate(config,anatomy),runs=[];
 function audit(z){assert.equal(z.clinical_validated,false);assert.ok(z.audit.max_blood_volume_residual_ml<1e-7);assert.ok(Math.max(...z.audit.max_species_residual_ml)<1e-7);assert.ok(z.audit.min_blood_volume_ml>0&&z.audit.min_air_species_ml>0);assert.ok(z.frames.every((f,k)=>Number.isFinite(f.PaO2_mmHg)&&Number.isFinite(f.PaCO2_mmHg)&&f.lobes.length===5&&near(f.airflow_L_s,f.lobes.reduce((s,l)=>s+l.airflow_L_s,0))&&(!k||f.time_s>z.frames[k-1].time_s)));assert.ok(near(z.frames.at(-1).time_s,2*z.parameters.period_s));return {blood_volume_residual_ml:z.audit.max_blood_volume_residual_ml,species_residual_ml:Math.max(...z.audit.max_species_residual_ml),cycle_drift:z.cycle_drift};}
 const baselineAudit=audit(neutral);
 for(const [i,lobe] of A.L.entries())for(const [kind,key,metric] of [['airway','regional_airway_factor','regional_inspired_L_min'],['vascular','regional_vascular_factor','regional_perfusion_L_min']]){
  const r=P.simulate({...config,target:lobe,[key]:4},anatomy),before=neutral.summary[metric][i],after=r.summary[metric][i];assert.ok(after<before,`${kind} ${lobe} directional failure`);runs.push({lobe,kind,metric,before,after,relative_change:(after-before)/before,...audit(r)});
 }
 const ablation=P.compare({...config,target:'RLL',regional_airway_factor:6,inspired_O2:.15,warmup_breaths:10},anatomy);assert.ok(ablation.primary.frames.some(x=>Math.abs(x.drive-1)>.05));assert.ok(ablation.control.frames.every(x=>x.drive===1));assert.ok(ablation.primary.frames.some(x=>x.lobes.some(l=>l.hpv_multiplier>1)));audit(ablation.primary);audit(ablation.control);
 const refinement=P.refinement({...config,target:'LUL',regional_airway_factor:4,regional_vascular_factor:3},anatomy);assert.ok(Math.max(...refinement.fine_audit.max_species_residual_ml)<1e-7);
 report.stages.QA02={status:'PASS_ENGINEERING',baseline_audit:baselineAudit,directional_trials:runs,feedback_ablation_delta:ablation.delta,combined_perturbation_half_step_delta:refinement.delta,r6_checks:f.gas.checks};save();console.log('QA02: 10 directional tests + feedback + mixed refinement passed');
 const bases=[H.baseline(f.gas,source),H.baseline()],regional=[];
 for(const base of bases){const baseSnapshot=JSON.stringify(base);
 for(const [i,lobe] of H.L.entries())for(const mode of ['fixed-head','fixed-total'])for(const kind of ['obstruction','occlusion','vascular','loss','barrier','mixed']){
  const impaired=H.scenario(kind,[lobe]),stamp=JSON.stringify(impaired),r=H.compare(base,H.allNeutral(),mode,impaired),identical=H.compare(base,impaired,mode,impaired);assert.equal(r.reference_kind,'PINNED_ASSUMED_SCENARIO');assert.equal(r.clinical_validation,false);assert.equal(JSON.stringify(impaired),stamp);assert.ok(Object.values(identical.delta).every(x=>x===0));const a=r.control.rows[i],z=r.experiment.rows[i];if(['obstruction','occlusion','mixed'].includes(kind))assert.ok(z.V===0?a.V===0:z.V>a.V);if(kind==='vascular')assert.ok(z.Q===0?a.Q===0:z.Q>a.Q);if(['loss','barrier'].includes(kind))assert.ok(z.O2===0?a.O2===0:z.O2>a.O2);if(mode==='fixed-total'){assert.ok(near(r.control.totals.V,r.experiment.totals.V));assert.ok(near(r.control.totals.Q,r.experiment.totals.Q));}if(mode==='fixed-head')for(let j=0;j<5;j++)if(j!==i)assert.deepEqual(r.control.rows[j],r.experiment.rows[j]);assert.ok(maxAudit(r.control.audit)<1e-8&&maxAudit(r.experiment.audit)<1e-8);regional.push({origin:base.origin,lobe,mode,kind,target_delta_V:z.V-a.V,target_delta_Q:z.Q-a.Q,target_delta_O2:z.O2-a.O2,whole_delta:r.delta,max_residual:Math.max(maxAudit(r.control.audit),maxAudit(r.experiment.audit))});
 }
 assert.equal(JSON.stringify(base),baseSnapshot);}report.stages.QA03={status:'PASS_ENGINEERING',source_origins:bases.map(b=>b.origin),fixture_only:true,paired_trials:regional,no_change_controls:regional.length};save();console.log('QA03: 120 paired trials + 120 no-change controls passed');
 const calibration=[];
 for(const preset of ['reference','diffusion','sparse']){
  const packet=C.synthetic(preset,true).packet,r=C.calibrate(packet);assert.equal(r.patient_specific,false);assert.equal(r.clinical_validated,false);assert.ok(r.fit.weighted_SSE_after<=r.fit.weighted_SSE_before+1e-9);if(preset==='sparse'){assert.equal(r.estimate_status,'WITHHELD_UNIDENTIFIABLE');assert.ok(r.parameters.every(p=>p.candidate===null));}calibration.push({preset,noise:true,status:r.estimate_status,rank:r.identifiability.rank,practical_rank:r.identifiability.practical_rank,fit_before:r.fit.weighted_SSE_before,fit_after:r.fit.weighted_SSE_after,holdout_weighted_RMSE:r.holdout.weighted_RMSE,parameters:r.parameters.map(p=>({key:p.key,candidate:p.candidate,at_bound:p.at_bound}))});console.log('QA04 calibration '+preset+': '+r.estimate_status);
 }
 const journal=await D.replay(D.demo().input);assert.equal(await D.verify(journal),true);assert.deepEqual(journal.entries.map(e=>e.status),['BASELINE','UPDATED','UPDATED_PARTIAL_INFORMATION','REJECTED_INNOVATION','UPDATED']);const visits=journal.entries.map(e=>({day:e.day,status:e.status,rank:e.information.observation_rank,fit_count:e.information.fit_count,holdout_count:e.information.holdout_count,innovation_RMS:e.information.normalized_innovation_RMS??null}));
 report.stages.QA04={status:'RUNNING_VALIDATION',calibration,visits,verified_chain:true};save();console.log('QA04 longitudinal: five visits, chain verified');
 const q=await V.lock(V.makePlan()),forecast=await V.forecast(q),reference=await V.generateReference(q,forecast),r=await V.compare(q,forecast,reference);
 assert.equal(r.evaluation_status,'RESEARCH_CRITERIA_MET');assert.equal(r.structural_status,'RESEARCH_CRITERIA_NOT_MET');assert.equal(r.clinical_validated,false);assert.equal(r.rows.length,30);assert.ok(r.endpoints.every(e=>e.paired===6&&e.case_count===3));assert.ok(r.numerical_diagnostics.every(e=>e.display_grid_RMS===0&&e.time_step_RMS<e.coarse_time_step_RMS));
 Object.assign(report.stages.QA04,{status:'PASS_ENGINEERING_WITH_STRUCTURAL_LIMITATION',fixed_bed:r.evaluation_status,structural:r.structural_status,endpoints:r.endpoints,structural_endpoints:r.structural_endpoints,numerical_diagnostics:r.numerical_diagnostics,protocol_sha256:q.protocol_sha256,report_sha256:r.report_sha256,limitations:r.limitations});save();console.log('QA04: fixed bed criteria met; structural comparator failed as explicitly expected');
})().catch(e=>{report.error=e.stack;save();console.error(e);process.exitCode=1;});
