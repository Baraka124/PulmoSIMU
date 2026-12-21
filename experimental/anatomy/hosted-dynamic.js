/* R6 dynamic model review. Source mask voxels, not a medical surface renderer. */
(function(root,factory){const api=factory();if(typeof module==="object"&&module.exports)module.exports=api;else root.PulmoHostedDynamic=api;})(typeof globalThis!=="undefined"?globalThis:this,function(){
 const lobes=["LUL","LLL","RUL","RML","RLL"],colors=["#63c7e5","#497cbb","#e3bb6a","#cf806a","#bb8ecf"];
 const finite=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(Number.isFinite);
 function displacement(z,knots,u){
  if(z<=knots[0])return u[0];if(z>=knots.at(-1))return u.at(-1);
  let i=0;while(z>knots[i+1])i++;
  return u[i]+(u[i+1]-u[i])*(z-knots[i])/(knots[i+1]-knots[i]);
 }
 function validate(d,assets,ct){
  const match=(name,sha)=>typeof sha==="string"&&assets.some(a=>a.group==="anatomy"&&a.name===name&&a.sha256===sha);
  if(d.schema!=="pulmo.dynamic-respiration-experiment/1"||!ct||ct!==d.ct_sha256||d.review!=="PENDING"||d.clinical_navigation_allowed!==false||!match("atlas/territories.json",d.territories_sha256)||!match("atlas/quality.json",d.atlas_quality_sha256)||!match("lung-model/lobes.nii.gz",d.lobes_mask_sha256)||JSON.stringify(d.lobes)!==JSON.stringify(lobes))throw Error("Dynamic model source identity mismatch");
  const g=d.source_geometry,k=g?.knots_superior_mm,f=d.last_cycle?.frames;
  if(g?.frame!=="RAS_MM"||!finite(k,13)||k.some((x,i)=>i&&x<=k[i-1])||!Array.isArray(f)||f.length<41||f.length>201)throw Error("Invalid motion geometry/time grid");
  for(const l of lobes){const s=g.source_mask_samples_ras_mm?.[l];if(!Array.isArray(s)||!s.length||s.length>600||s.some(p=>!finite(p,3)||p[2]<k[0]||p[2]>k.at(-1)))throw Error("Invalid source mask samples");}
  const last=d.last_cycle;if(!Number.isFinite(last.total_inspired_ml)||!Number.isFinite(last.total_expired_ml)||!Number.isFinite(last.net_volume_drift_ml)||!Number.isInteger(last.limited_frame_count)||last.limited_frame_count<0||last.limited_frame_count>f.length||lobes.some(l=>!Number.isFinite(last.summary?.[l]?.inspired_ml)))throw Error("Invalid cycle summary");
  for(let i=0;i<f.length;i++){const x=f[i],m=x.deformation;if(!Number.isFinite(x.time_s)||(i&&x.time_s<=f[i-1].time_s)||!Number.isFinite(x.total_flow_L_s)||!Number.isFinite(x.pressure_trachea_Pa)||!finite(x.flow_L_s,5)||!finite(x.volume_ml,5)||x.volume_ml.some(v=>v<=0)||!Number.isFinite(x.pressure_balance_residual_Pa)||!Number.isFinite(m?.max_abs_residual_fraction)||!finite(x.pleural_pressure_Pa,5)||!finite(x.alveolar_pressure_Pa,5)||!finite(m?.axial_displacement_mm,13)||!finite(m?.axial_strain,12)||!finite(m?.target_volume_fraction,5)||!finite(m?.achieved_voxel_center_volume_fraction,5)||!finite(m?.residual_fraction,5)||m.axial_displacement_mm.at(-1)!==0||m.axial_strain.some(s=>Math.abs(s)>.3500001)||!Number.isFinite(m.jacobian_min)||!Number.isFinite(m.jacobian_max)||m.jacobian_min<=0)throw Error("Invalid deformation frame");for(let j=0;j<12;j++){if(Math.abs((m.axial_displacement_mm[j+1]-m.axial_displacement_mm[j])/(k[j+1]-k[j])-m.axial_strain[j])>1e-6)throw Error("Inconsistent continuous displacement");}}
  return true;
 }
 function periodicity(d){
  const frames=d.last_cycle.frames,a=frames[0],b=frames.at(-1),v=Math.max(...a.volume_ml.map((x,i)=>Math.abs(x-b.volume_ml[i]))),q=Math.max(...a.flow_L_s.map((x,i)=>Math.abs(x-b.flow_L_s[i])));
  return {periodic:v<=.1&&q<=.0001,volumeDrift:v,flowDifference:q};
 }
 function resolveContextScene(next,contextNames){return next==="lungs"?"lungs":contextNames?.length&&(["cutaway","networks"].includes(next)||contextNames.includes(next))?next:next==="cutaway"?"lungs":"unavailable";}
 function mount(host,d,valid,{surfaceFactory=null,cardiopulmonary=null,acinarSource=null,revalidateSource=null,displayQuality=null,loadContext=null,validationSource=null,validateExport=null,loadMicroSource=null}={}){
  const e=(tag,text)=>{const a=document.createElement(tag);if(text!==undefined)a.textContent=text;return a;};
  const wrap=e("section");wrap.className="dynamic-respiration";host.append(wrap);
  const renderBudget=globalThis.PulmoRenderBudget?.create("balanced")||null;
  const isDisplay=d.surface_representation==="MASK_DERIVED_DISPLAY",living=surfaceFactory?globalThis.PulmoLivingMechanics:null;
  const functionalApi=surfaceFactory?globalThis.PulmoFunctionalPhysiology:null;let functional=null,functionalError="";
  if(functionalApi)try{functional=functionalApi.build(d,cardiopulmonary);}catch(e){functionalError=e.message;}
  if(functionalApi&&cardiopulmonary&&!functional?.gas)cardiopulmonary=null;
  const title=e("h3",cardiopulmonary?"Cardiopulmonary motion · research candidate":surfaceFactory?"Coupled 3D respiratory model · research candidate":"Dynamic respiratory model · research candidate"),note=e("p",surfaceFactory?(isDisplay?"Smoothed source-mask display surfaces follow the native-voxel-derived 3D motion map. Motion, tissue color and physiology are modeled or illustrative, not measured. Animation interpolates only the display deformation between published frames; numerical values remain exact published samples. Network surfaces may follow the same kinematic map or remain in source shape for comparison; they are not independently solved vessel/airway mechanics. The acquisition-envelope guide is not a segmented chest wall or diaphragm.":"Native lobar surfaces under a continuous 3D kinematic map. Motion and resistance are modeled, not measured."):"Native lobar mask samples under a continuous axial map. Not a registered breathing scan or deformed surface.");
  const controls=e("div");controls.className="dynamic-controls";
  const play=e("button","Play cycle"),reset=e("button","Reset view"),slider=e("input"),choice=e("select"),time=e("span");play.type=reset.type="button";slider.type="range";slider.min=0;slider.max=d.last_cycle.frames.length-1;slider.value=0;slider.setAttribute("aria-label","Cycle time frame");choice.setAttribute("aria-label","Selected lobe");for(const [i,l] of ["All lobes",...lobes].entries()){const o=e("option",l);o.value=i-1;choice.append(o);}const material=e("select"),zoomIn=e("button","Zoom +"),zoomOut=e("button","Zoom −");zoomIn.type=zoomOut.type="button";material.setAttribute("aria-label","Surface appearance");
  for(const [v,t] of [["tissue","Illustrative tissue"],["native-tissue","Tissue · native normals"],["lobes","Lobar colors"],["clay","Neutral surface"],...(living?[["displacement","Displacement (mm)"],["expansion","Local volume change (%)"]]:[]),...Object.values(functional?.fields||{}).map(v=>["ll-"+v.id,v.label+(v.mean?" · mean":"")+(v.unit?" ("+v.unit+")":"")])]){const o=e("option",t);o.value=v;material.append(o);}
  const cycle=periodicity(d),seam=living?.seam(d),loopEligible=cycle.periodic&&(!seam||seam.periodic),speed=e("select"),loop=e("input"),loopLabel=e("label"),cycleInfo=e("p");speed.setAttribute("aria-label","Playback speed");for(const v of [.25,.5,1,2]){const opt=e("option",v+"×");opt.value=v;speed.append(opt);}speed.value="1";loop.type="checkbox";loop.setAttribute("aria-label","Continuous loop");loop.disabled=!loopEligible;loop.checked=loopEligible;loopLabel.append(loop,document.createTextNode(" Loop stabilized cycle"));const transport=e("div"),timeline=e("div"),viewTools=e("div");transport.className="dynamic-transport";timeline.className="dynamic-timeline";viewTools.className="dynamic-view-tools";play.className="dynamic-play";play.setAttribute("aria-keyshortcuts","K Space");reset.setAttribute("aria-keyshortcuts","R");zoomIn.setAttribute("aria-keyshortcuts","+");zoomOut.setAttribute("aria-keyshortcuts","-");transport.append(play,speed,loopLabel);time.className="dynamic-time-status";timeline.append(slider,time);controls.append(transport,timeline);if(surfaceFactory)viewTools.append(material);viewTools.append(zoomIn,zoomOut,reset);const baselineButton=e("button","Show source shape");baselineButton.type="button";baselineButton.setAttribute("aria-pressed","false");if(surfaceFactory)viewTools.append(baselineButton);const compareButton=e("button","Compare source");compareButton.type="button";compareButton.setAttribute("aria-pressed","false");if(living)viewTools.append(compareButton);
  const camera=e("select"),scene=e("select"),networkMotion=e("select"),guide=e("button","Motion guide"),sceneStatus=e("small"),sceneMessage=e("span"),contextRetry=e("button","Retry network load"),cameraOptions=[["anterior","Anterior"],["posterior","Posterior"],["right","Right"],["left","Left"],["superior","Superior"],["inferior","Inferior"],["custom","Custom view"]];
  networkMotion.setAttribute("aria-label","Network motion");networkMotion.title="Couple network geometry to lung motion, or compare the fixed native source";for(const [v,t] of [["coupled","Coupled network"],["source","Fixed network reference"]]){const opt=e("option",t);opt.value=v;networkMotion.append(opt);}networkMotion.hidden=true;camera.setAttribute("aria-label","Anatomical camera");scene.setAttribute("aria-label","Anatomical context");guide.type="button";guide.setAttribute("aria-pressed","false");
  for(const [v,t] of cameraOptions){const o=e("option",t);o.value=v;camera.append(o);}
  for(const [v,t] of [["lungs","Lungs"],["cutaway","Cutaway + networks"],["networks","Networks only"],["airway","Airways only"],["artery","Arteries only"],["vein","Veins only"]]){const o=e("option",t);o.value=v;scene.append(o);}
  scene.disabled=!surfaceFactory;scene.title=loadContext?"Load verified source atlas context on demand":"No source atlas context available for this result";sceneStatus.className="dynamic-context-status";sceneStatus.setAttribute("role","status");sceneStatus.hidden=true;contextRetry.type="button";contextRetry.hidden=true;sceneStatus.append(sceneMessage,contextRetry);
  if(surfaceFactory)viewTools.prepend(camera,scene,networkMotion);
  const grid=e("div");grid.className="dynamic-grid";grid.dataset.view="compare";
  const view=e("select");view.setAttribute("aria-label","Simulation view");
  for(const [value,text] of [["compare","Compare"],["anatomy","3D only"],["signals","Signals only"]]){const opt=e("option",text);opt.value=value;view.append(opt);}transport.append(view,choice);const seek=e("select");seek.setAttribute("aria-label","Cycle landmarks");for(const [v,t] of [["","Jump to…"],["min","Minimum gas volume"],["max","Maximum gas volume"],["start","Cycle start"],["end","Cycle end"]]){const opt=e("option",t);opt.value=v;seek.append(opt);}if(living)transport.append(seek);view.title="Choose synchronized viewing mode";choice.title="Select lobe for both motion and signals";
  const split=e("div");split.className="dynamic-splitter";split.tabIndex=0;split.setAttribute("role","separator");split.setAttribute("aria-orientation","vertical");split.setAttribute("aria-label","Resize anatomy and physiological signals");split.setAttribute("aria-valuemin","30");split.setAttribute("aria-valuemax","70");split.title="Drag to resize · double-click to reset";
  let share=58;try{const saved=Number(localStorage.getItem("pulmo.ui16.motionShare"));if(saved>=30&&saved<=70)share=saved;}catch{}
  const anatomy=e("canvas"),trace=e("canvas");anatomy.width=720;anatomy.height=500;trace.width=720;trace.height=cardiopulmonary?650:500;
  const modelPane=e("div"),tracePane=e("div"),modelHead=e("div"),traceHead=e("div");modelPane.className="dynamic-model-pane";tracePane.className="dynamic-trace-pane";modelHead.className=traceHead.className="dynamic-pane-heading";const modelTitle=e("strong","3D respiratory motion");modelHead.append(modelTitle);if(surfaceFactory)modelHead.append(guide);traceHead.append(e("strong","Synchronized signals"));
  const signalMode=e("select"),rate=e("input");signalMode.setAttribute("aria-label","Signal instrument");for(const [v,t] of [["physiology","Physiology"],["mechanics","Mechanics"],["networks","Network deformation"],["cardiac","Cardiac timing reference"],...(functional?[["airflow","Airway flow & pressure"],["pressure-volume","Pressure–volume path"],...(functional.gas?[["haemodynamics","Pulmonary haemodynamics"],["vq-distribution","V/Q distribution · mean"],["gas-exchange","Gas exchange · mean"]]:[])]:[])]){const o=e("option",t);o.value=v;signalMode.append(o);}rate.type="number";rate.min="30";rate.max="200";rate.step="1";rate.value="72";rate.setAttribute("aria-label","Assumed cardiac rate (bpm)");const rateLabel=e("label","Assumed bpm ");rateLabel.append(rate);rateLabel.hidden=true;
  const signalNote=e("p");signalNote.className="ll-signal-note";signalNote.hidden=true;
  if(living)traceHead.append(signalMode,rateLabel);else traceHead.append(e("span","Model output"));
  for(const [cv,label] of [[anatomy,"Orbitable source lobar samples; selected frame"],[trace,"Last-cycle flow, pressure and volume traces"]]){cv.className="dynamic-canvas";cv.setAttribute("aria-label",label);}
  modelPane.append(modelHead,viewTools,sceneStatus,anatomy);tracePane.append(traceHead,trace);if(living)tracePane.append(signalNote);grid.append(modelPane,split,tracePane);
  anatomy.classList.add("dynamic-orbit");anatomy.tabIndex=0;trace.tabIndex=0;if(surfaceFactory)anatomy.setAttribute("aria-label","Modeled lobar surface; drag to orbit, Shift-drag to pan, wheel or pinch to zoom");anatomy.title="Drag to orbit · Shift-drag to pan · wheel or pinch to zoom";
  const legend=e("p");for(const [i,l] of lobes.entries()){const item=e("span","● "+l+"  ");item.className="dynamic-lobe-"+i;legend.append(item);}
  const metrics=e("div"),details=e("details"),metricDetails=e("details");metrics.className="dynamic-metrics";metricDetails.className="dynamic-metric-details";metricDetails.append(e("summary","Regional values & numerical checks"),metrics);details.append(e("summary","Model inputs, conservation and limitations"));
  const pre=e("pre",JSON.stringify(d.parameters,null,2));pre.className="dynamic-inputs";
  details.append(note,pre,...d.limitations.map(x=>e("p",x)));const mechanics=d.parameters.mechanics||d.parameters;cycleInfo.className="cycle-status";cycleInfo.textContent=(loopEligible?"Periodic within technical tolerance":"Transient or map seam · looping disabled")+" · "+mechanics.cycles+" simulated breaths / "+(mechanics.cycles*mechanics.period_s).toFixed(1)+" s · final cycle shown · max lobar drift "+cycle.volumeDrift.toFixed(3)+" mL"+(seam?" · map seam ≤ "+seam.maxMapDifferenceBoundMm.toFixed(3)+" mm":"");const resultHeader=e("div"),safety=e("span","Research model · not measured");resultHeader.className="dynamic-result-heading";safety.className="dynamic-safety";resultHeader.append(title,safety);const fieldLegend=e("p");fieldLegend.className="ll-field-legend";fieldLegend.hidden=true;
  const fieldReadout=e("div");fieldReadout.className="ll-physiology-readout";fieldReadout.hidden=true;
  const fieldCells=lobes.map(name=>{const cell=e("div"),value=e("strong","—"),swatch=e("i");cell.append(swatch,e("span",name),value);fieldReadout.append(cell);return {cell,value,swatch};});
  modelPane.append(legend,fieldLegend,fieldReadout);legend.className="dynamic-legend";wrap.append(resultHeader,cycleInfo,controls,grid,metricDetails,details);
  if(isDisplay&&surfaceFactory){
   const review=e("details");review.className="dynamic-anatomy-review";const r=displayQuality?.refinement,p=r?.partition;
   review.append(e("summary",r?"Anatomy display review · "+(r.profile==="AR07/1"?"AR.07":"AR.01–03")+" · "+(p.state==="SHARED_PARTITION"?"shared partition":"legacy fallback"):"Anatomy display review · legacy"));
   if(!r)review.append(e("p","This published experiment predates AR.01–03. Queue a new coupled experiment to generate refined display geometry."));
   else{
    review.append(e("p","Source spacing: "+r.native_spacing_mm.map(v=>v.toFixed(2)).join(" × ")+" mm · display only; original masks and numerical solver unchanged."));
    if(p.state==="SHARED_PARTITION")review.append(e("p","Common-grid checks: "+p.overlap_samples+" overlapping / "+p.unassigned_inside_samples+" unassigned / "+p.outside_samples+" outside samples. New contact pairs: "+p.new_contact_pairs.length+". Lost sampled source contacts: "+(p.lost_source_contact_pairs?.length||0)+"."));
    else review.append(e("p","Shared geometry did not pass the candidate guards. Prior bounded display used; no shared partition guarantee. "+(p.candidate_failures||[]).map(x=>x.reason).join("; ")));
    for(const name of lobes){const a=r.source_lobes[name],l=displayQuality.layers[name],f=l.fairing;review.append(e("p",name+" · source components "+a.component_count_6+" · acquisition boundary "+(a.source_boundary_contact?"contact":"none")+" · volume difference "+(100*l.volume_difference_fraction).toFixed(2)+"%"+(f?" · fairing "+f.max_shift_mm.toFixed(2)+" mm max · boundary-center p95 "+l.display_to_source_boundary_center_p95_mm.toFixed(2)+" mm":"")));}
    if(r.profile==="AR07/1"){
     review.append(e("p","CT-derived label-face fidelity · sampled nearest-point distances, not exact Hausdorff or measured anatomy."));
     const table=e("table"),row=e("tr");for(const h of ["Lobe","Mesh → mask P95 (mm)","Mask → mesh P95 (mm)","Mesh → mask RMS (mm)","Mask → mesh RMS (mm)","Guard"])row.append(e("th",h));table.append(row);
     for(const name of lobes){const f=displayQuality.layers[name].fidelity,tr=e("tr");for(const v of [name,f.display_to_source.p95_mm.toFixed(2),f.source_to_display.p95_mm.toFixed(2),f.display_to_source.rms_mm.toFixed(2),f.source_to_display.rms_mm.toFixed(2),f.state==="WITHIN_DESCRIPTIVE_GUARD"?"Within proxy limit":"Review required"])tr.append(e("td",v));table.append(tr);}
     const scroller=e("div");scroller.className="dynamic-metrics";scroller.append(table);review.append(scroller,e("p","24,000 physical-area samples per direction per lobe. Fairing rejected if either P95 or RMS worsens by more than 0.15 mm versus the unfaired candidate."));
    }
    review.append(e("p","Sampled occupancy is not an exact triangle-intersection test. Surface smoothness and sampled boundary distances do not establish anatomical accuracy."));
   }
   wrap.insertBefore(review,metricDetails);
  }
  if(d.boundary_evidence){
   const b=d.parameters.boundary,q=d.boundary_evidence,review=e("details");review.className="dynamic-boundary-review";
   review.append(e("summary","Anatomical motion limits · AR.08"),e("p","Assumed envelope only · no measured chest wall, diaphragm or collision test. Superior motion anchored; axial mobility tapers toward the apex."));
   const table=e("table"),head=e("tr");for(const h of ["Constraint","Observed bound","Assumed limit"])head.append(e("th",h));table.append(head);
   for(const [name,v,limit,unit] of [["Right–left",q.observed_max_lateral_displacement_bound_mm,b.max_lateral_displacement_mm," mm"],["Anterior–posterior",q.observed_max_AP_displacement_bound_mm,b.max_AP_displacement_mm," mm"],["Inferior excursion",q.observed_max_abs_inferior_displacement_mm,b.max_diaphragm_displacement_mm," mm"],["Apical slab strain",100*q.observed_max_abs_strain_by_slab.at(-1),100*q.axial_strain_limits_by_slab.at(-1)," %"]]){const tr=e("tr");for(const value of [name,v.toFixed(2)+unit,limit.toFixed(2)+unit])tr.append(e("td",value));table.append(tr);}
   const scroller=e("div");scroller.className="dynamic-metrics";scroller.append(table);review.append(scroller);wrap.insertBefore(review,metricDetails);
  }
  let networkReview=null,networkMetrics=null;
  if(surfaceFactory){
   networkReview=e("details");networkReview.className="dynamic-network-review";networkReview.append(e("summary","Network deformation evidence · AR.09–10"));
   networkReview.append(e("p",d.network_motion?"Published centerline metrics follow the common respiratory map. Same-lobe, non-seam edges only; source-length weighted, geometric ratios relative to native source, not flow, lumen calibre or resistance.":"This result predates published network-motion evidence. Coupled network surface preview can use its existing respiratory field; run a new coupled experiment for a source-graph audit."));
   if(d.network_motion){const source=e("p",d.network_motion.source_graph_sha256?"Source graph · "+d.network_motion.source_graph_sha256.slice(0,12)+" · "+d.network_motion.state.replaceAll("_"," ").toLowerCase():"Source graph unavailable; no numerical network metrics.");networkReview.append(source,e("p","Metrics describe the modeled frame, even when the fixed source is displayed."));networkMetrics=e("div");networkMetrics.className="dynamic-metrics";networkReview.append(networkMetrics);}
   wrap.insertBefore(networkReview,metricDetails);
  }
  let interfaceReview=null,interfaceMetrics=null;
  if(surfaceFactory){
   interfaceReview=e("details");interfaceReview.className="dynamic-interface-review";
   interfaceReview.append(e("summary","Lobar interfaces & deformation verification · AR.11–12"));
   if(d.interface_motion){
    interfaceReview.append(e("p","Native label contacts, not verified fissures. Area follows the common map; paired markers explore hypothetical differential isotropic expansion about sampled lobar centroids, projected tangentially and bounded to 90% of each native face. No independent sliding/contact solve or change in lung geometry."),e("p","Numerical checks: 56 map probes (48 inside the knot range), inverse round-trip and nested voxel-center sample means. "+d.interface_motion.state.replaceAll("_"," ").toLowerCase()+"."));
    interfaceMetrics=e("div");interfaceMetrics.className="dynamic-metrics";interfaceReview.append(interfaceMetrics);
   }else interfaceReview.append(e("p","This result predates AR.11–12. Run a new coupled experiment to publish the label-contact and independent deformation audit."));
   wrap.insertBefore(interfaceReview,metricDetails);
  }
  // AR.14: keep detailed research instruments in one dock below the stable playback stage.
  const temporal=d.temporal_audit;
  if(surfaceFactory){
   const review=e("details");review.className="dynamic-temporal-review";
   review.append(e("summary","Temporal sensitivity & conservation · AR.13–14"));
   if(!temporal)review.append(e("p","This result predates AR.13–14. Run a new coupled experiment to publish the two-grid audit."));
   else{
    const status=temporal.state==="WITHIN_DESCRIPTIVE_TOLERANCE"?"Within descriptive tolerance":temporal.state==="TIME_GRID_REVIEW_REQUIRED"?"Time-grid review required":"Alternate run unavailable";
    review.append(e("p",status+" · "+temporal.primary_steps_per_cycle+" primary / "+temporal.alternate_steps_per_cycle+" alternate steps per breath · "+temporal.simulated_cycles+" breaths × "+temporal.period_s+" s"));
    const balance=e("table"),bh=e("tr");for(const h of ["Numerical balance","Primary","Alternate"])bh.append(e("th",h));balance.append(bh);
    for(const [label,key] of [["Discrete volume (mL)","max_discrete_volume_error_ml"],["Flow sum (L/s)","max_flow_sum_error_L_s"],["Pressure (Pa)","max_pressure_balance_error_Pa"],["Cycle volume (mL)","max_cycle_balance_error_ml"]]){
     const tr=e("tr");for(const v of [label,temporal.primary_balance[key].toExponential(3),temporal.alternate_balance?.[key]?.toExponential(3)??"Unavailable"])tr.append(e("td",v));balance.append(tr);
    }
    const bs=e("div");bs.className="dynamic-metrics";bs.append(balance);review.append(bs);
    if(temporal.comparison){
     const c=temporal.comparison,table=e("table"),head=e("tr");for(const h of ["Lobe","Gas Δ (mL)","Reference (%)","Flow Δ (L/s)","Peak (%)","Mapped Δ (pp)"])head.append(e("th",h));table.append(head);
     for(const l of lobes){const x=c.lobes[l],tr=e("tr");for(const v of [l,x.max_volume_difference_ml.toFixed(3),(100*x.volume_reference_fraction).toFixed(3),x.max_flow_difference_L_s.toFixed(5),(100*x.flow_peak_fraction).toFixed(3),(100*x.mapped_volume_fraction).toFixed(3)])tr.append(e("td",v));table.append(tr);}
     const scroller=e("div");scroller.className="dynamic-metrics";scroller.append(table);review.append(scroller,e("p","Max tracheal pressure difference: "+c.max_tracheal_pressure_difference_Pa.toFixed(3)+" Pa ("+(100*c.tracheal_pressure_scale_fraction).toFixed(3)+"% of pressure scale). Compared "+c.sample_count+" time samples."),e("p","Descriptive comparison limits: gas 1% of reference, flow 10% of peak scale, mapped volume 1 percentage point, tracheal pressure 5% of pressure scale."));
    }else review.append(e("p","The alternate solver rejected its configuration or numerical result. Primary balance remains available; no two-grid agreement can be inferred."));
    review.append(...temporal.limitations.map(x=>e("p",x)),e("p","The primary published solution is unchanged. Clinical validation is not established."));
   }
   wrap.insertBefore(review,metricDetails);
  }
  let scenarioField=null;const scenarioOption=e("option","Scenario Δ · lobar modeled change");scenarioOption.value="scenario-delta";scenarioOption.disabled=true;scenarioOption.hidden=true;if(functional?.gas&&acinarSource)material.append(scenarioOption);
  if(functional||functionalError){const review=e("details");review.className="ll-functional-evidence";if(functional)functionalApi.mountEvidence(review,functional,{acinarSource,valid,revalidateSource,onScenarioMap:showScenarioMap,loadMicroSource,revalidateMicroSource:validateExport});else review.append(e("summary","Functional physiology · unavailable"),e("p",functionalError));wrap.insertBefore(review,metricDetails);}
  let performanceText=null;const performanceReview=e("details");if(renderBudget){performanceReview.className="dynamic-performance-review";const profile=e("select");profile.setAttribute("aria-label","Rendering quality");for(const [v,t] of [["balanced","Balanced · 30 FPS target"],["high","High · 60 FPS target"],["economy","Economy · 24 FPS target"]]){const o=e("option",t);o.value=v;profile.append(o);}performanceText=e("p","No playback samples yet.");performanceText.setAttribute("role","status");performanceReview.append(e("summary","Rendering performance"),e("p","Changes only display cadence and backing pixel resolution. All source triangles, numerical samples, model time and verified results remain unchanged. FPS is a target, not a guarantee."),profile,performanceText);profile.onchange=()=>{renderBudget.set(profile.value);renderBudget.reset();refreshLayout();reportPerformance();};performanceReview.ontoggle=()=>{if(performanceReview.open)reportPerformance();};wrap.insertBefore(performanceReview,metricDetails);}
  if(globalThis.PulmoValidation&&functional&&validationSource&&validateExport){
   const validation=e("details");validation.className="dynamic-validation-review";
   const save=e("button","Download validation candidate"),link=e("a","Open validation laboratory"),msg=e("p");save.type="button";link.href="./validation-laboratory.html";link.target="_blank";link.rel="noopener noreferrer";msg.setAttribute("role","status");
   validation.append(e("summary","Independent reference validation · C.05"),e("p","Export exact final-cycle model fields, analytic motion map and publication identifiers after source authorization is rechecked. This local extract is not signed or independently clinically validated."),save,e("p"),link,msg);
   save.onclick=async()=>{if(!valid()||save.disabled)return;save.disabled=true;msg.textContent="Rechecking authorized publication…";try{
    if(!await validateExport()||!valid())throw Error("Source authorization changed; no export");
    const c=PulmoValidation.makeCandidate(d,functional,validationSource),url=URL.createObjectURL(new Blob([JSON.stringify(c,null,2)],{type:"application/json"})),a=e("a");a.href=url;a.download="pulmosimu-validation-"+c.source.respiration_sha256.slice(0,12)+".json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);msg.textContent="Candidate exported. Compare only with independently prepared compatible references.";
   }catch(error){if(valid())msg.textContent=error.message;}finally{if(valid())save.disabled=false;}};
   wrap.insertBefore(validation,metricDetails);
  }
  const panels=[...wrap.querySelectorAll(":scope > details")],evidence=e("details"),overview=e("dl"),panelGroup=e("div");
  evidence.className="dynamic-evidence";overview.className="dynamic-evidence-overview";panelGroup.className="dynamic-evidence-panels";
  const statusText=s=>s?String(s).replaceAll("_"," ").toLowerCase():"Not published";
  const evidenceRows=[["Cycle",cycle.periodic?"Periodic within tolerance":"Transient"]];
  if(surfaceFactory)evidenceRows.push(["Anatomy display",statusText(displayQuality?.refinement?.partition?.state)],["Motion limits",d.boundary_evidence?"Assumed envelope checked":"Not published"],["Source network",statusText(d.network_motion?.state)],["Lobar interfaces",d.interface_motion?"Geometric audit published":"Not published"],["Time grid",temporal?statusText(temporal.state):"Legacy — not published"]);
  evidenceRows.push(["Clinical validation","Not established"]);
  for(const [k,v] of evidenceRows){const cell=e("div");cell.append(e("dt",k),e("dd",v));overview.append(cell);}
  evidence.append(e("summary","Scientific evidence & numerical verification"),overview,panelGroup);
  wrap.insertBefore(evidence,panels[0]);for(const panel of panels){panelGroup.append(panel);panel.addEventListener("toggle",()=>{if(panel.open)for(const other of panels)if(other!==panel)other.open=false;});}
  evidence.addEventListener("toggle",()=>{if(!evidence.open)for(const panel of panels)panel.open=false;});
  const frames=d.last_cycle.frames,knots=d.source_geometry.knots_superior_mm,samples=d.source_geometry.source_mask_samples_ras_mm;
  const points=lobes.flatMap((l,i)=>samples[l].map(p=>({p,i}))),center=[0,1,2].map(j=>(Math.min(...points.map(q=>q.p[j]))+Math.max(...points.map(q=>q.p[j])))/2);
  const radius=Math.max(1,...points.map(q=>Math.hypot(...q.p.map((x,j)=>x-center[j]))))+Math.max(...frames.flatMap(f=>f.deformation.axial_displacement_mm.map(Math.abs)));
  let yaw=0,pitch=0,zoom=1,baseline=false,compare=false,playing=false,raf=0,start=null,repeat=0,elapsedBase=0,absoluteTime=0,drag=null,pan=[0,0],guideOn=false,activeScene="lungs",contextNames=null,contextLoading=false,contextError="",contextProgress="Checking published source atlas…";let surface=null;try{surface=surfaceFactory?surfaceFactory(anatomy):null;}catch(e){wrap.remove();throw e;}
  function setSceneStatus(message,retry=false){sceneMessage.textContent=message;sceneStatus.hidden=!message;contextRetry.hidden=!retry;refreshLayout();}
  function contextCaption(){
   const fallback=activeScene==="lungs"&&scene.value==="cutaway",lungVisible=["lungs","cutaway"].includes(activeScene),showNetwork=!["lungs","unavailable"].includes(activeScene);
   guide.disabled=material.disabled=!lungVisible;compareButton.disabled=baseline||activeScene==="unavailable"||!lungVisible&&networkMotion.value==="source";if(compareButton.disabled&&!baseline&&compare){compare=false;compareButton.setAttribute("aria-pressed","false");updateFieldLegend();}networkMotion.hidden=!showNetwork;networkMotion.disabled=baseline;
   if(fallback){setSceneStatus("Cutaway + networks · "+(contextLoading?contextProgress:contextError||"No verified network geometry.")+" · Showing lungs only",!!contextError&&!contextLoading&&!!loadContext);updateFieldLegend();return;}
   if(activeScene==="unavailable"){
    const label=scene.selectedOptions[0].textContent;
    setSceneStatus(label+" · "+(contextLoading?contextProgress:contextError||"No verified source structure published for this view."),!!contextError&&!contextLoading&&!!loadContext);updateFieldLegend();return;
   }
   const names={airway:"airways (ivory)",artery:"arteries (blue)",vein:"veins (red)"};
   const visible=(contextNames||[]).filter(n=>activeScene==="cutaway"||activeScene==="networks"||activeScene===n);
   const missing=showNetwork&&["cutaway","networks"].includes(activeScene)?Object.keys(names).filter(n=>!visible.includes(n)):[];
   const context=showNetwork?(baseline||networkMotion.value==="source"?"Source context fixed · ":"Coupled network geometry · ")+visible.map(n=>names[n]).join(", ")+(activeScene==="cutaway"?" · translucent anterior cutaway, uncapped":"")+(missing.length?" · missing: "+missing.map(n=>names[n]).join(", "):"")+" · global geometry, not modeled flow":"";
   const g=guideOn&&lungVisible?"Acquisition envelope: gray source, cyan modeled; not segmented chest wall or diaphragm":"";
   setSceneStatus([context,g].filter(Boolean).join(" · "));updateFieldLegend();
  }
  function cameraReset(name="anterior"){const v=PulmoHostedCoupledRespiration.cameraViews[name]||[0,0];yaw=v[0];pitch=v[1];pan=[0,0];zoom=1;camera.value=name;}
  networkMotion.onchange=()=>{if(playing&&networkMotion.value==="source"&&!["lungs","cutaway"].includes(activeScene))stop();contextCaption();paint();};
  camera.onchange=()=>{if(camera.value!=="custom"){cameraReset(camera.value);paint();}};
  guide.onclick=()=>{guideOn=!guideOn;guide.setAttribute("aria-pressed",String(guideOn));contextCaption();paint();};
  function applyScene(){
   const next=scene.value;
   activeScene=resolveContextScene(next,contextNames);
   play.disabled=activeScene==="unavailable";if(activeScene==="unavailable"||playing&&networkMotion.value==="source"&&!["lungs","cutaway"].includes(activeScene))stop();
   pan=[0,0];zoom=1;contextCaption();paint();
  }
  async function selectScene(){
   if(scene.value==="lungs"||contextNames||contextLoading){applyScene();return;}
   if(!loadContext){contextError="No verified native network mesh published for this result.";applyScene();return;}
   contextLoading=true;contextError="";contextProgress="Checking published source atlas…";applyScene();
   const stillOpen=()=>valid()&&wrap.isConnected;
   try{
    const layers=await loadContext(message=>{if(stillOpen()){contextProgress=message;if(scene.value!=="lungs")contextCaption();}});
    if(!stillOpen())return;
    contextNames=surface.setContext(layers);
   }catch(e){if(stillOpen())contextError=e.name==="AbortError"?"Network transfer timed out. Retry or return to Lungs.":"Network context unavailable: "+e.message;}
   finally{contextLoading=false;if(stillOpen())applyScene();}
  }
  scene.onchange=selectScene;contextRetry.onclick=selectScene;anatomy.addEventListener("webglcontextlost",event=>{event.preventDefault();stop();play.disabled=true;setSceneStatus("Graphics context lost. Reopen this verified result to restore rendering.");});
  const fmt=v=>Number.isFinite(v)?v.toFixed(3):"—";const perfusionSummary=e("div");perfusionSummary.className="dynamic-perfusion-summary";
  const perfusionValues=["Instantaneous perfusion","Cycle-mean V/Q","Cycle-mean O₂ uptake","CO₂ release"].map(label=>{const cell=e("div"),value=e("strong","—");cell.append(e("span",label),value);perfusionSummary.append(cell);return value;});
  if(cardiopulmonary)tracePane.append(perfusionSummary);
  let traceSize=null,lastMotion=null,lastPerfReport=0;
  function reportPerformance(){if(!renderBudget||!performanceText||!performanceReview.open)return;const x=renderBudget.snapshot();const next=x.profile+" · target "+x.target_fps+" FPS · "+x.rendered_ticks+" rendered playback ticks / "+x.skipped_ticks+" skipped scheduler ticks · CPU submit median "+(x.cpu_submit_median_ms===null?"—":x.cpu_submit_median_ms.toFixed(2)+" ms")+" · P95 "+(x.cpu_submit_p95_ms===null?"—":x.cpu_submit_p95_ms.toFixed(2)+" ms")+" · anatomy "+anatomy.width+" × "+anatomy.height+" px. CPU timing is not GPU completion time.";if(performanceText.textContent!==next)performanceText.textContent=next;}
  const traceCache=new Map();
  function traces(l){if(traceCache.has(l))return traceCache.get(l);const specs=[["Bulk flow (L/s)",frames.map(x=>l<0?x.total_flow_L_s:x.flow_L_s[l]),"#57bddc",true],[l<0?"Tracheal pressure (Pa)":"Alveolar pressure (Pa)",frames.map(x=>l<0?x.pressure_trachea_Pa:x.alveolar_pressure_Pa[l]),"#ba9fea",true],["Model gas volume (mL)",frames.map(x=>l<0?x.volume_ml.reduce((a,b)=>a+b,0):x.volume_ml[l]),"#e4b56d",false]];if(cardiopulmonary)specs.push(["Pulmonary perfusion (L/min)",cardiopulmonary.results.frames.map(x=>l<0?x.pulmonary_flow_L_min:x.regional_perfusion_L_min[l]),"#8ac3ba",false]);const series=specs.map(([label,values,ink,zero])=>({label,values,ink,zero,lo:Math.min(...values,...(zero?[0]:[])),hi:Math.max(...values,...(zero?[0]:[]))}));traceCache.set(l,series);return series;}
  // Patch existing evidence cells, preserving DOM and scroll geometry on every sample.
  function patchEvidence(host,...nodes){const patch=(a,b)=>{if(a.nodeName!==b.nodeName){a.replaceWith(b);return;}if(a.childElementCount===0&&b.childElementCount===0){if(a.textContent!==b.textContent)a.textContent=b.textContent;return;}if(a.children.length!==b.children.length){a.replaceChildren(...b.childNodes);return;}const children=[...b.children];children.forEach((v,i)=>patch(a.children[i],v));};if(host.children.length!==nodes.length||nodes.some((n,i)=>host.children[i]?.nodeName!==n.nodeName)){host.replaceChildren(...nodes);return;}nodes.forEach((n,i)=>patch(host.children[i],n));}

  function resizeTargets(){
   fitCanvases();
   if(surface&&!modelPane.hidden)surface.resize?.(renderBudget?.settings.pixels||1440);
   if(!tracePane.hidden){const W=trace.clientWidth,H=trace.clientHeight,dpr=Math.min(2,globalThis.devicePixelRatio||1);if(W>0&&H>0){const px=Math.max(1,Math.min(2400,Math.round(W*dpr))),py=Math.max(1,Math.min(1600,Math.round(H*dpr)));if(trace.width!==px||trace.height!==py){trace.width=px;trace.height=py;}traceSize={W,H,px,py};}}
  }
  function fitCanvases(){
   const results=wrap.closest(".results"),r=grid.getBoundingClientRect();
   if(!results||r.width<760||window.innerWidth<1000||!r.height){grid.style.removeProperty("--ar-canvas-height");return;}
   const b=results.getBoundingClientRect(),chrome=Math.max(modelPane.hidden?0:modelHead.offsetHeight+viewTools.offsetHeight+sceneStatus.offsetHeight+legend.offsetHeight+fieldLegend.offsetHeight+fieldReadout.offsetHeight,tracePane.hidden?0:traceHead.offsetHeight+perfusionSummary.offsetHeight+signalNote.offsetHeight);
   const h=Math.floor(Math.max(200,Math.min(800,results.clientHeight-(r.top-b.top+results.scrollTop)-chrome-10)));
   const value=h+"px";if(grid.style.getPropertyValue("--ar-canvas-height")!==value)grid.style.setProperty("--ar-canvas-height",value);
  }
  const fieldBounds=living?.motionBounds(d);
  let cachedField=null,cachedFieldKey="";const physiologyField=()=>{if(material.value==="scenario-delta")return scenarioField;const id=material.value.startsWith("ll-")?material.value.slice(3):"",def=functional?.fields[id];if(!def)return null;const key=id+":"+(def.mean?"mean":slider.value);if(cachedFieldKey!==key){cachedFieldKey=key;cachedField=functionalApi.field(functional,id,Number(slider.value));}return cachedField;};
  function showScenarioMap(report,key){
   if(!valid()||!functional?.gas)return;
   if(!report){scenarioField=null;scenarioOption.disabled=true;scenarioOption.hidden=true;if(material.value==="scenario-delta"){material.value="tissue";updateFieldLegend();paint(lastMotion);refreshLayout();}return;}
   if(!["V","Q","O2","CO2"].includes(key)||report.schema!=="pulmo.regional-perturbation/1"||report.baseline?.source?.cardiopulmonary_sha256!==acinarSource?.cardiopulmonary_sha256)return;
   const values=report.experiment.rows.map((r,j)=>r[key]-report.control.rows[j][key]),max=Math.max(.000001,...values.map(Math.abs)),name={V:"Fresh dry V (L/min)",Q:"Perfusion (L/min)",O2:"O₂ uptake (mL/min)",CO2:"CO₂ release (mL/min)"}[key],neutral=[.76,.80,.83],colors=values.map(v=>neutral.map((n,j)=>n+((v<0?[.94,.48,.21]:[.20,.69,.83])[j]-n)*Math.abs(v)/max));
   scenarioField={values,states:values.map(()=>"finite"),colors,caption:"Scenario Δ "+name+" · −"+fmt(max)+" orange · 0 neutral · +"+fmt(max)+" teal · cycle-mean model estimate; original published R6 motion and signal traces remain unchanged."};
   stop();if(baseline)setBaseline(false);scene.value="lungs";applyScene();material.value="scenario-delta";scenarioOption.hidden=false;scenarioOption.disabled=false;view.value="compare";view.onchange?.();material.onchange?.();modelPane.scrollIntoView({block:"start",behavior:"auto"});
  }
  function updateFieldLegend(){if(!living)return;const field=material.value,phys=physiologyField();const fieldText=phys?phys.caption:field==="tissue"?"Soft lobar normal shading only; source geometry unchanged":field==="native-tissue"?"Original surface normals; same tissue colors":field==="displacement"?"Interpolated displacement from CT source · 0 to "+fieldBounds.displacement.toFixed(1)+" mm · dark to amber":field==="expansion"?"Interpolated local volume Δ · −"+(100*fieldBounds.expansion).toFixed(1)+"% blue · 0 neutral · +"+(100*fieldBounds.expansion).toFixed(1)+"% orange":"";const message=[compare&&!baseline?(phys?"Left: neutral source · Right: modeled field":"Left: source · Right: modeled (same view)"):baseline?(phys?"Neutral source shape; values describe modeled frame":"Source shape displayed"):"",fieldText].filter(Boolean).join(" · ");fieldLegend.textContent=message;fieldLegend.hidden=!message;fieldReadout.hidden=!phys||!["lungs","cutaway"].includes(activeScene);}
  function paint(motion=null,visualOnly=false){
   if(!motion?.axial_displacement_mm)motion=null;lastMotion=motion;
   const i=Number(slider.value),f=frames[i],m=f.deformation,u=m.axial_displacement_mm,l=Number(choice.value);if(!visualOnly){time.dataset.repeat=String(repeat+1);const nextTime=fmt(f.time_s)+" / "+fmt(frames.at(-1).time_s)+" s · "+(f.total_flow_L_s>1e-5?"Inspiration":f.total_flow_L_s< -1e-5?"Expiration":"Zero flow")+(m.fit_state==="LIMITED"?" · fit limited":"");if(time.textContent!==nextTime)time.textContent=nextTime;}
   const phys=physiologyField();
   if(surface){if(!modelPane.hidden)surface.paint(f,l,yaw,pitch,zoom,baseline,material.value,{motion,pan,scene:activeScene,guide:guideOn,networkMotion:networkMotion.value,compare,physiologyColors:phys?.colors});if(visualOnly)return;}else{const c=anatomy.getContext("2d");c.fillStyle="#101821";c.fillRect(0,0,720,500);c.font="15px system-ui";c.fillStyle="#c1d9e7";c.fillText("RAS source samples · drag to orbit",18,26);
   const scale=210*zoom/radius,projected=[];
   for(const q of points){if(l>=0&&q.i!==l)continue;const [x,y,z]=q.p.map((p,j)=>p-center[j]);const zz=z+displacement(q.p[2],knots,u),xx=x*Math.cos(yaw)-y*Math.sin(yaw),yy=x*Math.sin(yaw)+y*Math.cos(yaw);projected.push([360+xx*scale,255-(zz*Math.cos(pitch)-yy*Math.sin(pitch))*scale,yy*Math.cos(pitch)+zz*Math.sin(pitch),q.i]);}
   projected.sort((a,b)=>a[2]-b[2]);for(const p of projected){c.fillStyle=colors[p[3]];c.globalAlpha=.72;c.fillRect(p[0]-1.5,p[1]-1.5,3,3);}c.globalAlpha=1;c.fillStyle="#a5becd";c.fillText("S superior · axial displacement only",18,478);}
   if(phys){for(let j=0;j<5;j++){const cell=fieldCells[j],value=functionalApi.textValue(phys.values[j],phys.states[j]);if(cell.value.textContent!==value)cell.value.textContent=value;cell.swatch.style.backgroundColor="rgb("+phys.colors[j].map(v=>Math.round(v*255)).join(",")+")";cell.cell.classList.toggle("ll-dim",l>=0&&l!==j);}}
   // Draw at the available display size, rather than stretching a fixed bitmap.
   if(!tracePane.hidden&&traceSize){
    const {W,H,px,py}=traceSize;
    const t=trace.getContext("2d"),duration=frames.at(-1).time_s,count=cardiopulmonary?4:3,rowH=(H-20)/count,x0=Math.max(46,Math.min(82,W*.14)),x1=Math.max(x0+10,W-14);
    t.setTransform(px/W,0,0,py/H,0,0);
    if(functional&&["airflow","pressure-volume","haemodynamics","vq-distribution","gas-exchange"].includes(signalMode.value)){functionalApi.paint(t,functional,{W,H,index:i,l,mode:signalMode.value});}
    else if(living&&signalMode.value!=="physiology"){living.paint(t,d,{W,H,index:i,l,mode:signalMode.value,absolute:Math.max(f.time_s,absoluteTime),bpm:Math.max(30,Math.min(200,Number(rate.value)||72)),cardiopulmonary});}
    else {t.fillStyle="#101821";t.fillRect(0,0,W,H);t.font="12px system-ui";t.textBaseline="alphabetic";
    function plot(index,{label,values:v,ink,zero,lo,hi}){const span=Math.max(1e-12,hi-lo),top=6+index*rowH,y0=top+22,y1=top+rowH-8,Y=x=>y1-(x-lo)/span*(y1-y0);
     t.fillStyle="#c1ccda";t.fillText(label+" · "+fmt(v[i]),12,top+12,Math.max(1,W-24));t.fillStyle="#98aabd";t.font="11px system-ui";t.fillText(fmt(hi),12,y0+5,x0-16);t.fillText(fmt(lo),12,y1,x0-16);t.font="12px system-ui";
     if(zero){t.strokeStyle="#304755";t.lineWidth=1;t.beginPath();t.moveTo(x0,Y(0));t.lineTo(x1,Y(0));t.stroke();}
     t.strokeStyle=ink;t.lineWidth=1.8;t.beginPath();v.forEach((value,j)=>{const X=x0+(x1-x0)*frames[j].time_s/duration;j?t.lineTo(X,Y(value)):t.moveTo(X,Y(value));});t.stroke();
     t.strokeStyle="#e4e9f1";t.lineWidth=1;t.beginPath();const X=x0+(x1-x0)*f.time_s/duration;t.moveTo(X,y0);t.lineTo(X,y1);t.stroke();
    }
    traces(l).forEach((row,j)=>plot(j,row));
    t.font="11px system-ui";t.fillStyle="#a5becd";t.fillText("0 s",x0,H-5);t.textAlign="right";t.fillText(fmt(duration)+" s",x1,H-5);t.textAlign="left";}
   }
   if(metricDetails.open){const table=e("table"),tr=e("tr");for(const h of ["Lobe","Flow L/s","Gas mL","Target Δ%","Mapped Δ%","Residual pp","Inspired mL",...(surface?["Resistance ratio"]:[])])tr.append(e("th",h));table.append(tr);
   for(const [j,name] of lobes.entries()){if(l>=0&&l!==j)continue;const row=e("tr");for(const v of [name,fmt(f.flow_L_s[j]),fmt(f.volume_ml[j]),fmt(100*m.target_volume_fraction[j]),fmt(100*m.achieved_voxel_center_volume_fraction[j]),fmt(100*m.residual_fraction[j]),fmt(d.last_cycle.summary[name].inspired_ml),...(surface?[fmt(f.resistance_ratio[j])]:[])])row.append(e("td",v));table.append(row);}
   patchEvidence(metrics,...(surface?[e("p","Coupling iterations "+f.coupling_iterations+" · radial displacement bound "+fmt(m.radial_wall_bound_mm)+" mm · inferior displacement "+fmt(m.inferior_displacement_mm)+" mm"+(baseline?" · source shape displayed; numerical values still selected modeled frame":""))]:[]),e("p","Jacobian "+fmt(m.jacobian_min)+"–"+fmt(m.jacobian_max)+" · max fit residual "+fmt(100*m.max_abs_residual_fraction)+" pp · pressure residual "+fmt(f.pressure_balance_residual_Pa)+" Pa"),table,e("p","Last cycle: inspired "+fmt(d.last_cycle.total_inspired_ml)+" mL · expired "+fmt(d.last_cycle.total_expired_ml)+" mL · net drift "+fmt(d.last_cycle.net_volume_drift_ml)+" mL · limited frames "+d.last_cycle.limited_frame_count+"/"+frames.length));
}
   if(networkReview?.open&&networkMetrics){const table=e("table"),head=e("tr");for(const h of ["Network","Sampled / eligible edges","Length Δ %","Effective area Δ %","RMS midpoint Δ (mm)","Sample max Δ (mm)","Evidence"])head.append(e("th",h));table.append(head);
    for(const [name,q] of Object.entries(d.network_motion.networks)){const region=l<0?null:lobes[l],m=q.frames?.[i],v=region?m?.lobes[region]:m?.total,c=region?q.lobes?.[region]:q,counts=c&&Number.isInteger(c.sampled_edges)?c.sampled_edges+" / "+c.eligible_edges:"—",tr=e("tr");for(const val of [{airway:"Airway",artery:"Pulmonary arteries",vein:"Pulmonary veins"}[name],counts,v?fmt(100*(v.length_ratio-1)):"—",v?fmt(100*(v.effective_area_ratio-1)):"—",v?fmt(v.rms_midpoint_displacement_mm):"—",v?fmt(v.max_sample_midpoint_displacement_mm):"—",v?q.state.replaceAll("_"," ").toLowerCase():q.reason?.replaceAll("_"," ").toLowerCase()||"No eligible regional edges"])tr.append(e("td",val));table.append(tr);}
    patchEvidence(networkMetrics,table);
   }
   if(interfaceReview?.open&&interfaceMetrics){const a=d.interface_motion,row=a.frames[i],v=row.verification,table=e("table"),head=e("tr");for(const h of ["Native contact","Source area (mm²)","Mapped area Δ %","Marker RMS / max (mm)","Sampled faces","Patch-limited","Evidence"])head.append(e("th",h));table.append(head);
    for(const [name,c] of Object.entries(a.contacts)){if(l>=0&&!name.split(":").includes(lobes[l]))continue;const q=row.interfaces[name],tr=e("tr");for(const x of [name.replace(":"," / "),fmt(c.source_area_mm2),q?fmt(100*(q.mapped_area_ratio-1)):"—",q?fmt(q.rms_marker_slip_mm)+" / "+fmt(q.max_sample_marker_slip_mm):"—",c.sampled_faces+" / "+c.source_faces_by_axis.reduce((x,y)=>x+y,0),q?q.clipped_samples:"—",c.state.replaceAll("_"," ").toLowerCase()])tr.append(e("td",x));table.append(tr);}
    const check=e("table"),heading=e("tr");for(const h of ["Lobe","Fine sample Δ %","Coarse sample Δ %","Fine–coarse (pp)","Fine–published (pp)"])heading.append(e("th",h));check.append(heading);for(const [j,name] of lobes.entries()){if(l>=0&&l!==j)continue;const q=v.lobes[name],tr=e("tr");for(const x of [name,fmt(100*q.fine_fraction),fmt(100*q.coarse_fraction),fmt(100*q.sampling_delta_fraction),fmt(100*q.published_delta_fraction)])tr.append(e("td",x));check.append(tr);}
    patchEvidence(interfaceMetrics,table,e("p","Interior probe Jacobian "+fmt(v.minimum_probe_jacobian)+"–"+fmt(v.maximum_probe_jacobian)+" · determinant error "+v.max_determinant_error.toExponential(2)+" · inverse error "+v.max_inverse_error_mm.toExponential(2)+" mm"),check);
   }
   if(cardiopulmonary){const row=cardiopulmonary.results.frames[i],mean=l<0?cardiopulmonary.results.totals:cardiopulmonary.results.lobes[lobes[l]];const values=[fmt(l<0?row.pulmonary_flow_L_min:row.regional_perfusion_L_min[l])+" L/min",fmt(mean.V_Q_source),fmt(mean.O2_uptake_ml_min)+" mL/min",fmt(mean.CO2_release_ml_min)+" mL/min"];perfusionValues.forEach((v,j)=>{if(v.textContent!==values[j])v.textContent=values[j];});}
  }
  let layoutFrame=0;
  function refreshLayout(){cancelAnimationFrame(layoutFrame);layoutFrame=requestAnimationFrame(()=>{if(wrap.isConnected&&valid()){legend.hidden=!!surface&&(material.value!=="lobes"||!["lungs","cutaway"].includes(activeScene));resizeTargets();paint(lastMotion);}});}
  function setShare(value,save=true){share=Math.round(Math.max(30,Math.min(70,value)));grid.style.setProperty("--motion-left",share+"fr");grid.style.setProperty("--motion-right",(100-share)+"fr");split.setAttribute("aria-valuenow",String(share));split.setAttribute("aria-valuetext",share+"% anatomy, "+(100-share)+"% signals");if(save)try{localStorage.setItem("pulmo.ui16.motionShare",String(share));}catch{}refreshLayout();}
  view.onchange=()=>{grid.dataset.view=view.value;modelPane.hidden=view.value==="signals";tracePane.hidden=view.value==="anatomy";split.hidden=view.value!=="compare";refreshLayout();};
  let splitDrag=null;
  split.onpointerdown=x=>{if(x.button!==0)return;x.preventDefault();splitDrag=x.pointerId;split.setPointerCapture(x.pointerId);grid.classList.add("dynamic-resizing");};
  split.onpointermove=x=>{if(splitDrag!==x.pointerId)return;const r=grid.getBoundingClientRect();setShare((x.clientX-r.left)/r.width*100,false);};
  const finishSplit=()=>{if(splitDrag===null)return;splitDrag=null;grid.classList.remove("dynamic-resizing");setShare(share);};
  split.onpointerup=split.onpointercancel=split.onlostpointercapture=finishSplit;
  split.ondblclick=()=>setShare(58);
  split.onkeydown=x=>{const values={ArrowLeft:share-3,ArrowRight:share+3,Home:30,End:70};if(!(x.key in values))return;x.preventDefault();setShare(values[x.key]);};
  setShare(share,false);const resetMotionLayout=()=>{setShare(58);view.value="compare";view.onchange();};document.addEventListener("pulmo-reset-motion-layout",resetMotionLayout);
  function setBaseline(value){baseline=value;compareButton.disabled=value;updateFieldLegend();baselineButton.setAttribute("aria-pressed",String(baseline));baselineButton.textContent=baseline?"Show modeled shape":"Show source shape";modelTitle.textContent=baseline?"Source anatomy · static reference":"3D respiratory motion";contextCaption();}
  function stop(){playing=false;cancelAnimationFrame(raf);play.textContent="Play cycle";start=null;reportPerformance();}
  function tick(now){if(!playing||!wrap.isConnected||!valid()){stop();return;}if(start===null)start=now;const elapsed=elapsedBase+(now-start)/1000*Number(speed.value);const duration=frames.at(-1).time_s;
   if(renderBudget&&!renderBudget.due(now,!loop.checked&&elapsed>=duration)){raf=requestAnimationFrame(tick);return;}const cpuStart=performance.now();
   const state=living?living.playback(frames,elapsed,loop.checked):(()=>{const repeat=loop.checked?Math.floor(elapsed/duration):0,local=Math.min(duration,loop.checked?elapsed%duration:elapsed);let i=0;while(i<frames.length-1&&frames[i+1].time_s<=local)i++;const after=Math.min(i+1,frames.length-1);return {index:i,after,fraction:after===i?0:(local-frames[i].time_s)/(frames[after].time_s-frames[i].time_s),absolute:loop.checked?elapsed:Math.min(duration,elapsed),repeat,ended:!loop.checked&&elapsed>=duration};})();const changed=Number(slider.value)!==state.index||repeat!==state.repeat;absoluteTime=state.absolute;repeat=state.repeat;if(Number(slider.value)!==state.index)slider.value=state.index;
   if(surface&&!modelPane.hidden){const motion=PulmoHostedCoupledRespiration.interpolateMotion(frames[state.index].deformation,frames[state.after].deformation,state.fraction);paint(motion,!changed);}else if(changed)paint();
   renderBudget?.sample(performance.now()-cpuStart);if(now-lastPerfReport>=1000){lastPerfReport=now;reportPerformance();}if(state.ended){stop();paint();return;}raf=requestAnimationFrame(tick);}
  play.onclick=()=>{if(activeScene==="unavailable")return;if(playing){stop();absoluteTime=frames[Number(slider.value)].time_s+repeat*frames.at(-1).time_s;paint();return;}if(baseline)setBaseline(false);if(!["lungs","cutaway"].includes(activeScene)&&networkMotion.value==="source"){networkMotion.value="coupled";contextCaption();}if(Number(slider.value)===frames.length-1){slider.value=0;absoluteTime=0;repeat=0;}elapsedBase=loop.checked?Math.max(frames[Number(slider.value)].time_s,absoluteTime):frames[Number(slider.value)].time_s;playing=true;start=null;renderBudget?.reset();play.textContent="Pause";raf=requestAnimationFrame(tick);};
  speed.onchange=()=>{if(playing){elapsedBase=absoluteTime;start=null;}paint(lastMotion);};loop.onchange=()=>{repeat=0;absoluteTime=frames[Number(slider.value)].time_s;if(playing){elapsedBase=absoluteTime;start=null;}paint();};slider.oninput=()=>{stop();repeat=0;absoluteTime=frames[Number(slider.value)].time_s;paint();};
  seek.onchange=()=>{if(!living||!seek.value)return;const x=living.extrema(d,Number(choice.value));slider.value=String(seek.value==="min"?x.min:seek.value==="max"?x.max:seek.value==="end"?frames.length-1:0);seek.value="";slider.oninput();};
  signalMode.onchange=()=>{trace.setAttribute("aria-label",signalMode.selectedOptions[0].textContent+" signals at selected respiratory frame");rateLabel.hidden=signalMode.value!=="cardiac";signalNote.hidden=signalMode.value==="physiology";signalNote.textContent=signalMode.value==="mechanics"?"Common kinematic map · bounds and mapped geometry, not observed thoracic motion.":signalMode.value==="networks"?"Audited geometric changes only · not measured lumen or flow.":signalMode.value==="cardiac"?"Independent assumed cardiac phase clock · no ECG, heart motion, pulsatile flow or cardiac feedback.":signalMode.value==="airflow"?"Exact published regional bulk flow, alveolar/pleural pressure and effective airway resistance; not individual bronchial flow.":signalMode.value==="pressure-volume"?"Exact model lobar gas volume versus tracheal minus regional pleural pressure. Path may remain open in a transient cycle; not measured clinical compliance.":signalMode.value==="haemodynamics"?"Quasi-steady pulmonary lobar circulation on the respiratory clock; no pulsatile or systemic bronchial flow.":signalMode.value==="vq-distribution"?"Cycle-mean source fresh ventilation and perfusion shares; no instantaneous V/Q.":signalMode.value==="gas-exchange"?"Cycle-mean alveolar pressure and gas transfer estimates; not time-varying gas concentrations.":"";perfusionSummary.hidden=signalMode.value!=="physiology";refreshLayout();};
  rate.onchange=()=>{rate.value=String(Math.max(30,Math.min(200,Number(rate.value)||72)));paint(lastMotion);};
  choice.onchange=()=>paint(lastMotion);material.onchange=()=>{updateFieldLegend();paint(lastMotion);refreshLayout();};compareButton.onclick=()=>{compare=!compare;compareButton.setAttribute("aria-pressed",String(compare));updateFieldLegend();paint(lastMotion);refreshLayout();};zoomIn.onclick=()=>{zoom=Math.min(3,zoom*1.25);paint(lastMotion);};zoomOut.onclick=()=>{zoom=Math.max(.4,zoom/1.25);paint(lastMotion);};reset.onclick=()=>{if(surface)cameraReset();else{yaw=pitch=0;zoom=1;}paint(lastMotion);};baselineButton.onclick=()=>{if(!baseline&&playing)stop();setBaseline(!baseline);paint();refreshLayout();};anatomy.onwheel=x=>{x.preventDefault();zoom=Math.max(.4,Math.min(3,zoom*Math.exp(-x.deltaY*.001)));paint();};
  // Playback controls are scoped to this published result. Never intercept form entry or native controls.
  const hotkey=x=>{
   if(x.defaultPrevented||x.altKey||x.ctrlKey||x.metaKey||x.isComposing||!wrap.isConnected||!valid()||document.body.dataset.uiWorkspace!=="result"||document.body.classList.contains("ui-compact-panel")||document.querySelector("dialog[open]"))return;
   const target=x.target;if(!(target instanceof Element)||target.closest("input,textarea,select,[contenteditable], [role=separator]")||target.closest("aside,header,.ui-case-strip,.ui-workspaces"))return;
   if(x.key===" "&&target.closest("button,summary,a"))return;
   const key=x.key.toLowerCase();
   if(key==="k"||key===" "){if(x.repeat)return;play.click();}
   else if(key==="j"||key==="l"){slider.value=Math.max(0,Math.min(frames.length-1,Number(slider.value)+(key==="j"?-1:1)));slider.dispatchEvent(new Event("input",{bubbles:true}));}
   else if(!modelPane.hidden&&(key==="r"||key==="+"||key==="="||key==="-")){(key==="r"?reset:key==="-"?zoomOut:zoomIn).click();}
   else return;x.preventDefault();
  };
  document.addEventListener("keydown",hotkey);
  const pointers=new Map();let gesture=null,cameraFrame=0;function cameraPaint(){if(cameraFrame)return;cameraFrame=requestAnimationFrame(()=>{cameraFrame=0;if(wrap.isConnected&&valid())paint(lastMotion,!!surface);});}anatomy.style.touchAction="none";
  anatomy.onpointerdown=x=>{if(x.button!==0&&x.button!==1&&x.button!==2)return;anatomy.setPointerCapture(x.pointerId);pointers.set(x.pointerId,[x.clientX,x.clientY]);drag=x.shiftKey||x.button!==0?"pan":"orbit";gesture=null;};
  anatomy.oncontextmenu=x=>x.preventDefault();
  anatomy.onpointermove=x=>{if(!pointers.has(x.pointerId))return;const old=pointers.get(x.pointerId);pointers.set(x.pointerId,[x.clientX,x.clientY]);const dx=x.clientX-old[0],dy=x.clientY-old[1],rect=anatomy.getBoundingClientRect();const movePan=(a,b)=>{pan=[Math.max(-1.5,Math.min(1.5,pan[0]+2*a/rect.width)),Math.max(-1.5,Math.min(1.5,pan[1]-2*b/rect.height))];};
   if(surface&&pointers.size===2){const [a,b]=[...pointers.values()],mid=[(a[0]+b[0])/2,(a[1]+b[1])/2],dist=Math.max(1,Math.hypot(a[0]-b[0],a[1]-b[1]));if(gesture){zoom=Math.max(.4,Math.min(3,zoom*dist/gesture.dist));movePan(mid[0]-gesture.mid[0],mid[1]-gesture.mid[1]);}gesture={mid,dist};}
   else if(pointers.size===1){if(surface&&(drag==="pan"||x.shiftKey))movePan(dx,dy);else{yaw=(yaw+dx*.009)%(2*Math.PI);pitch=Math.max(-Math.PI/2,Math.min(Math.PI/2,pitch+dy*.009));if(surface)camera.value="custom";}}cameraPaint();};
  anatomy.onpointerup=anatomy.onpointercancel=anatomy.onlostpointercapture=x=>{pointers.delete(x.pointerId);gesture=null;if(!pointers.size)drag=null;};const resized=()=>{if(wrap.isConnected&&valid())refreshLayout();};const workspaceChanged=e=>{if(e.detail!=="result")stop();else if(wrap.isConnected&&valid())refreshLayout();};const visibility=()=>{if(document.hidden&&playing){stop();absoluteTime=frames[Number(slider.value)].time_s+repeat*frames.at(-1).time_s;paint();}};document.addEventListener("visibilitychange",visibility);document.addEventListener("pulmo-workspace-change",workspaceChanged);window.addEventListener("resize",resized);const observer=new MutationObserver(()=>{if(!wrap.isConnected){stop();cancelAnimationFrame(layoutFrame);cancelAnimationFrame(cameraFrame);surface?.clear();document.removeEventListener("visibilitychange",visibility);window.removeEventListener("resize",resized);document.removeEventListener("pulmo-workspace-change",workspaceChanged);document.removeEventListener("keydown",hotkey);document.removeEventListener("pulmo-reset-motion-layout",resetMotionLayout);observer.disconnect();sizeObserver?.disconnect();}});observer.observe(host,{childList:true});const sizeObserver=typeof ResizeObserver==="function"?new ResizeObserver(resized):null;for(const target of [controls,viewTools,modelHead,traceHead,sceneStatus,legend,fieldLegend,fieldReadout,signalNote,perfusionSummary,wrap.closest(".results")||host])sizeObserver?.observe(target);metricDetails.ontoggle=()=>{if(metricDetails.open)paint(lastMotion);};if(networkReview)networkReview.ontoggle=()=>{if(networkReview.open)paint(lastMotion);};if(interfaceReview)interfaceReview.ontoggle=()=>{if(interfaceReview.open)paint(lastMotion);};legend.hidden=!!surface&&material.value!=="lobes";updateFieldLegend();resizeTargets();paint();refreshLayout();
 }
 return {displacement,validate,periodicity,resolveContextScene,mount};
});

