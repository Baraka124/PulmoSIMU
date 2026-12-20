/* LL.11–15 real Chromium WebGL and physiology integration. Manufactured inputs only. */
const {chromium}=require("playwright"),assert=require("node:assert/strict"),path=require("node:path"),{fixture}=require("./ll-functional-fixture.cjs");
(async()=>{
 const browser=await chromium.launch({headless:true,...(process.env.PULMO_CHROMIUM?{executablePath:process.env.PULMO_CHROMIUM}:{}),args:["--no-sandbox","--enable-unsafe-swiftshader","--use-gl=angle","--use-angle=swiftshader"]});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:920}}),errors=[];page.on("pageerror",e=>errors.push(e.message));
  await page.setContent('<!doctype html><body class="shell-cases ui-workspace-v2" data-ui-workspace="result"><header></header><main style="display:block;width:100%;min-width:0;overflow:hidden"><section class="viewport" style="height:100%;display:block;min-width:0"><section class="results" style="height:100%;max-height:none;overflow:auto;min-width:0"><div id="fixture"></div></section></section></main><footer></footer></body>');
  for(const name of ["hosted-dynamic.css","hosted-workstation.css","hosted-workspace-v2.css"])await page.addStyleTag({path:path.resolve("assets",name)});
  for(const name of ["hosted-living-mechanics.js","hosted-functional-physiology.js","hosted-coupled-respiration.js","hosted-dynamic.js"])await page.addScriptTag({path:path.resolve("experimental/anatomy",name)});
  await page.evaluate(({b,c})=>{
   const names=["LUL","LLL","RUL","RML","RLL"],knots=Array.from({length:13},(_,i)=>10*i),g={frame:"RAS_MM",knots_superior_mm:knots,transverse_pivot_RA_mm:[0,0],acquisition_half_extent_RA_mm:[75,55],model_from_ras_mm:[[.001,0,0,0],[0,0,.001,0],[0,-.001,0,0],[0,0,0,1]],ras_from_model:[[1000,0,0,0],[0,0,-1000,0],[0,1000,0,0],[0,0,0,1]],source_mask_samples_ras_mm:{}};
   // Five independent tetrahedra deliberately not realistic anatomy: known WebGL test primitives.
   const layers=names.map((name,i)=>{const x=i<2?-.032:.032,y=[.074,.020,.078,.050,.016][i];g.source_mask_samples_ras_mm[name]=[[1000*x,0,1000*y]];return {name,pos:new Float32Array([x-.018,y,0,x+.018,y,0,x,y+.027,0,x,y+.012,.018]),nor:new Float32Array([0,0,1,0,0,1,0,0,1,0,0,1]),idx:new Uint32Array([0,2,1,0,1,3,1,2,3,2,0,3])};});
   const frames=Array.from({length:41},(_,i)=>{const q=(1-Math.cos(2*Math.PI*i/40))/2,flow=Math.sin(2*Math.PI*i/40)*.2,m={axial_displacement_mm:knots.map(z=>-(120-z)*q*.085),axial_strain:Array(12).fill(.085*q),transverse_R_amplitude:.12*q,transverse_A_amplitude:.08*q,jacobian_min:1,jacobian_max:(1+.12*q)*(1+.08*q)*(1+.085*q),target_volume_fraction:Array(5).fill(.1*q),achieved_voxel_center_volume_fraction:Array(5).fill(.1*q),residual_fraction:Array(5).fill(0),max_abs_residual_fraction:0,fit_state:"WITHIN_DESCRIPTIVE_TOLERANCE",radial_wall_bound_mm:10*q,inferior_displacement_mm:-10.2*q};return {time_s:i/10,deformation:m,volume_ml:Array(5).fill(500+50*q),flow_L_s:Array(5).fill(flow/5),total_flow_L_s:flow,pressure_trachea_Pa:flow*10,pleural_pressure_Pa:Array(5).fill(0),alveolar_pressure_Pa:Array(5).fill(0),pressure_balance_residual_Pa:0,volume_balance_residual_m3:0,resistance_ratio:Array(5).fill(1),coupling_iterations:1};});
   const d={schema:"pulmo.coupled-respiration-experiment/1",lobes:names,source_geometry:g,parameters:{boundary:{max_radial_wall_displacement_mm:20,max_diaphragm_displacement_mm:20},mechanics:{cycles:8,period_s:4}},last_cycle:{frames,summary:Object.fromEntries(names.map(n=>[n,{inspired_ml:50}])),net_volume_drift_ml:0,total_inspired_ml:250,total_expired_ml:250,limited_frame_count:0},limitations:[]};
   Object.assign(d,{ct_sha256:b.ct_sha256});d.last_cycle.frames=frames.map((x,i)=>({...x,...b.last_cycle.frames[i]}));
   const parsed={layers,center:[0,.06,0],extent:.12};PulmoHostedDynamic.mount(document.querySelector("#fixture"),d,()=>true,{surfaceFactory:canvas=>PulmoHostedCoupledRespiration.create(canvas,parsed,d),cardiopulmonary:c});
  },fixture());

  const canvas=page.locator(".dynamic-model-pane canvas"),time=page.getByLabel("Cycle time frame"),material=page.getByLabel("Surface appearance"),signal=page.getByLabel("Signal instrument"),readout=page.locator(".ll-physiology-readout"),legend=page.locator(".ll-field-legend");
  await canvas.waitFor();await material.selectOption("ll-flow");await time.fill("10");assert.equal(await canvas.getAttribute("data-render-material"),"ll-flow");assert.match(await readout.textContent(),/0.120/);const a=await canvas.screenshot(),scale=await legend.textContent();
  await time.fill("30");assert.match(await readout.textContent(),/-0.120/);assert.notDeepEqual(await canvas.screenshot(),a);assert.equal(await legend.textContent(),scale);
  await material.selectOption("ll-vq");assert.match(await readout.textContent(),/Unbounded/);assert.match(await readout.textContent(),/Undefined/);const mean=await readout.textContent();await time.fill("10");assert.equal(await readout.textContent(),mean);
  await page.getByRole("button",{name:"Compare source",exact:true}).click();assert.match(await legend.textContent(),/neutral source/);assert.equal(await canvas.getAttribute("data-source-comparison"),"split");await page.getByRole("button",{name:"Compare source",exact:true}).click();
  await material.selectOption("ll-perfusion");await signal.selectOption("haemodynamics");assert.match(await page.locator(".ll-signal-note").textContent(),/Quasi-steady/);
  await signal.selectOption("vq-distribution");assert.match(await page.locator(".ll-signal-note").textContent(),/no instantaneous V\/Q/);
  await signal.selectOption("gas-exchange");assert.match(await page.locator(".ll-signal-note").textContent(),/Cycle-mean/);
  await signal.selectOption("airflow");assert.match(await page.locator(".ll-signal-note").textContent(),/Exact published/);
  await page.getByLabel("Selected lobe").selectOption("2");assert.equal(await canvas.getAttribute("data-render-layers"),"RUL");
  await page.getByLabel("Selected lobe").selectOption("-1");const position=async()=>canvas.evaluate(x=>({y:x.getBoundingClientRect().y+scrollY,h:x.getBoundingClientRect().height}));const before=await position();
  await page.getByRole("button",{name:"Play cycle"}).click();await page.waitForTimeout(500);await page.getByRole("button",{name:"Pause",exact:true}).click();const after=await position();assert.ok(Math.abs(before.y-after.y)<=1&&Math.abs(before.h-after.h)<=1,"Play must not move or resize the anatomy viewport");
  await page.locator(".dynamic-evidence>summary").click();await page.locator(".ll-functional-evidence>summary").click();assert.ok(await page.getByText("V − Q share pp",{exact:true}).isVisible());
  await page.setViewportSize({width:390,height:844});await page.waitForTimeout(250);assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),true);
  assert.deepEqual(errors,[]);console.log("LL.11–15 functional physiology Chromium smoke: PASS");
 }finally{await browser.close();}
})().catch(err=>{console.error(err);process.exit(1);});
