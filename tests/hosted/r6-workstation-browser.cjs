const {chromium}=require('playwright');
const fs=require('fs'),path=require('path'),assert=require('assert/strict');
(async()=>{
 const binary=process.env.PULMO_CHROMIUM;
 const browser=await chromium.launch({...(binary?{executablePath:binary}:{}),headless:true,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
 const fixture=JSON.parse(fs.readFileSync(process.env.PULMO_FIXTURE||'/tmp/pulmo-fixture.json')),page=await browser.newPage({viewport:{width:1920,height:1000}});
 const errors=[];page.on('pageerror',e=>{errors.push(e.message);console.log('PAGE ERROR',e.message)});page.on('console',e=>{if(e.type()==='error')console.log('CONSOLE',e.text().slice(0,200))});
 const mock=`globalThis.PulmoHostedClient={create(){const f=${JSON.stringify(fixture)};let signed=false,done=[],contextAttempts=0;return {configured:true,valid:()=>signed,clear:()=>{signed=false},signIn:async()=>{signed=true},signOut:async()=>{signed=false},capabilities:async()=>({ready:true,research_intake_configured:true,physiology_configured:true,anatomy_configured:true,release_features:["network_context_fastpath"],storage:{ready:true},model:{ready:true}}),list:async()=>({cases:[f.record]}),case:async()=>f.record,assets:async()=>({assets:f.assets.filter(a=>a.group==="anatomy"||done.includes(a.group))}),jobs:async()=>({experiments:f.jobs.filter(j=>done.includes(j.experiment_id))}),asset:async(id,a)=>Uint8Array.from(atob(f.bytes[a.asset_id]),c=>c.charCodeAt(0)).buffer,contextAsset:async(id,a,sha)=>{if(a.name==="atlas/quality.json"&&document.body.dataset.uiWorkspace!=="anatomy-registry"){contextAttempts++;await new Promise(r=>setTimeout(r,700));if(contextAttempts===1)throw Error("Synthetic transfer failure");}if(a.name==="atlas/surfaces/atlas.glb")await new Promise(r=>setTimeout(r,350));return Uint8Array.from(atob(f.bytes[a.asset_id]),c=>c.charCodeAt(0)).buffer;},experiment:async(id,r)=>{const j=f.jobs.find(j=>j.mode===r.mode);if(!j||!r.review_attested)throw Error("Invalid mocked submission");done.push(j.experiment_id);return j;}};}};`;
 await page.route('http://pulmo-test.local/**',async route=>{
  const u=new URL(route.request().url()),p=u.pathname.slice(1);
  if(p.endsWith('hosted-client.js'))return route.fulfill({contentType:'application/javascript',body:mock});
  // The manufactured fixture has no LIMITED frames. Stress the display status transition
  // after validation, without changing fixture files, evidence hashes, motion or results.
  if(p.endsWith('hosted-dynamic.js'))return route.fulfill({contentType:'application/javascript',body:fs.readFileSync(p,'utf8')+
   '\n;{const original=PulmoHostedDynamic.mount;PulmoHostedDynamic.mount=(host,d,...args)=>{const copy=structuredClone(d);copy.last_cycle.frames.forEach((f,i)=>{if(i%7<3)f.deformation.fit_state="LIMITED";});return original(host,copy,...args);};}'});

  if(!fs.existsSync(p)||fs.statSync(p).isDirectory())return route.fulfill({status:404,body:''});
  const mime=p.endsWith('.html')?'text/html':p.endsWith('.js')?'application/javascript':p.endsWith('.css')?'text/css':p.endsWith('.svg')?'image/svg+xml':'application/octet-stream';
  return route.fulfill({contentType:mime,body:fs.readFileSync(p)});
 });
 await page.goto('http://pulmo-test.local/experimental/hosted-workstation.html');await page.locator('#login').waitFor();
 await page.locator('#email').fill('qa@example.invalid');await page.locator('#password').fill('synthetic');await page.locator('#login').click();
 await page.getByRole('button',{name:/Case 12345678/}).click();
 // LL.01–05: verify case-linked anatomy registry, search variants and isolate only reconstructed native layers.
 await page.locator(".ui-workspaces").getByRole("button",{name:"Anatomy registry",exact:true}).click();
 await page.locator(".ll-registry").waitFor();
 await page.waitForFunction(()=>document.querySelector(".ll-metric strong")?.textContent==="3 / 8");
 await page.getByLabel("Search anatomy").fill("LB8");
 await page.locator(".ll-node").filter({hasText:"LB7+8 · Anteromedial basal"}).click();
 assert.ok(await page.locator(".ll-detail").getByText("Reference only",{exact:true}).isVisible());
 assert.equal(await page.getByRole("button",{name:"Isolate native 3D layer"}).count(),0);
 await page.getByLabel("Search anatomy").fill("Tracheobronchial network");
 await page.locator(".ll-node").filter({hasText:"Tracheobronchial network"}).click();
 assert.ok(await page.locator(".ll-detail").getByText("Reconstructed candidate",{exact:true}).isVisible());
 await page.setViewportSize({width:390,height:844});await page.waitForTimeout(100);
 assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+2),"registry must not overflow the phone viewport");
 await page.screenshot({path:"/tmp/pulmo-ll05-registry-phone.png"});
 await page.setViewportSize({width:1920,height:1000});await page.screenshot({path:"/tmp/pulmo-ll05-registry.png"});
 await page.getByRole("button",{name:"Isolate native 3D layer"}).click();
 await page.waitForFunction(()=>document.querySelector(".atlas-canvas")?.dataset.visibleLayers==="airway");
 assert.equal(await page.locator("body").getAttribute("data-ui-workspace"),"anatomy");
 await page.getByRole("button",{name:"Close scientific inspection"}).click();
 await page.getByRole('button',{name:'Experiments',exact:true}).first().click();
 assert.ok(await page.locator('.ui-experiment-task').isVisible());
 assert.equal(await page.locator('.inspector').isVisible(),false);
 assert.equal(await page.locator('.navigator').isVisible(),false);
 assert.equal(await page.locator('.ui-advanced').first().getAttribute('open'),null);
 await page.locator('#mode').selectOption('coupled_respiration');await page.waitForFunction(()=>!!document.querySelector('#parent').value);
 await page.locator('#research-example').click();
 assert.equal(await page.locator('#timing-cycles').inputValue(),'8');await page.screenshot({path:'/tmp/pulmo-ui14-setup.png'});
 await page.locator("#coupled-boundary summary").click();await page.locator("#boundary-lateral").fill("11");await page.locator("#boundary-lateral").press("Tab");assert.equal(JSON.parse(await page.locator("#parameters").inputValue()).boundary.max_lateral_displacement_mm,11);
 await page.locator("#boundary-lateral").fill("12");await page.locator("#boundary-lateral").press("Tab");await page.locator("#coupled-boundary summary").click();
 await page.locator('#experiment-review').check();await page.locator('#timing-period').fill('5');await page.locator('#timing-period').press('Tab');
 assert.equal(JSON.parse(await page.locator('#parameters').inputValue()).mechanics.period_s,5);
 assert.equal(await page.locator('#experiment-review').isChecked(),false);
 await page.locator('#timing-period').fill('4');await page.locator('#timing-period').press('Tab');
 await page.locator('#experiment-review').check();await page.locator('#run').click();
 await page.locator('.dynamic-respiration').waitFor({timeout:15000});
 assert.equal(await page.locator('body').evaluate(b=>b.classList.contains('experiment-open')),true);
 assert.equal(await page.locator('body').getAttribute('data-ui-workspace'),'result');
 assert.equal(await page.locator('.navigator').isVisible(),false);assert.equal(await page.locator('.inspector').isVisible(),false);
 await page.locator('#toggle-cases').click();assert.ok(await page.locator('.navigator').isVisible());await page.locator('#toggle-cases').click();
 await page.locator('#toggle-inspector').click();assert.ok(await page.locator('.inspector').isVisible());await page.locator('#toggle-inspector').click();
 // UI.15 — dock controls remain reachable and panels must not collide or shrink the stage below its budget.
 const disjoint=async()=>{const stage=await page.locator('.viewport').boundingBox();for(const name of ['.navigator','.inspector']){const panel=await page.locator(name).boundingBox();if(panel&&stage)assert.ok(panel.x+panel.width<=stage.x+1||stage.x+stage.width<=panel.x+1,'dock intersects active workspace');}};
 await page.locator('#toggle-cases').click();await page.locator('#toggle-inspector').click();await disjoint();await page.screenshot({path:"/tmp/pulmo-ui15-docked.png"});
 const before=await page.locator('.navigator').boundingBox();
 const grip=page.locator('#resize-cases');await grip.focus();await grip.press('ArrowRight');await page.waitForTimeout(100);
 assert.ok((await page.locator('.navigator').boundingBox()).width>before.width);
 const g=await grip.boundingBox();await page.mouse.move(g.x+g.width/2,g.y+40);await page.mouse.down();await page.mouse.move(g.x+g.width/2+35,g.y+40);await page.mouse.up();
 assert.ok((await page.locator('.navigator').boundingBox()).width>before.width+20);await disjoint();
 await page.getByRole('button',{name:'Close case list'}).click();await page.getByRole('button',{name:'Close case details'}).click();
 assert.ok(await page.locator('#toggle-inspector').evaluate(e=>e===document.activeElement));
 await page.setViewportSize({width:1100,height:768});await page.waitForFunction(()=>matchMedia("(max-width:1279px)").matches);await page.locator('#toggle-cases').click();await page.locator('#toggle-inspector').click();
 await page.waitForFunction(()=>document.body.classList.contains("layout-cases"),null,{timeout:3000});assert.equal(await page.locator('.navigator').isVisible(),false);assert.ok(await page.locator('.inspector').isVisible());await disjoint();
 await page.setViewportSize({width:390,height:844});await page.waitForFunction(()=>matchMedia("(max-width:839px)").matches);
 assert.equal(await page.locator('.viewport').isVisible(),false);assert.ok(await page.locator('.inspector').isVisible());
 const stripBox=await page.locator(".ui-case-strip").boundingBox(),panelBox=await page.locator(".inspector").boundingBox();assert.ok(stripBox.width>=380&&panelBox.width>=380,"compact dock and command strip must occupy full width");assert.ok(stripBox.y+stripBox.height<=panelBox.y+1,"compact dock must not intersect commands");await page.screenshot({path:"/tmp/pulmo-ui15-phone-panel.png"});assert.ok(await page.locator('#toggle-cases').isVisible());await page.locator('#toggle-cases').click();assert.ok(await page.locator('.navigator').isVisible());assert.equal(await page.locator('.inspector').isVisible(),false);
 await page.keyboard.press('Escape');assert.equal(await page.locator('.navigator').isVisible(),false);assert.ok(await page.locator('.viewport').isVisible());
 assert.equal(await page.locator('body').getAttribute('data-ui-workspace'),'result');
 for(const width of [320,768,840,1280]){
  await page.setViewportSize({width,height:800});await page.waitForTimeout(100);
  await page.locator('#toggle-inspector').click();await page.waitForTimeout(100);
  const c=await page.locator(".ui-case-strip").boundingBox(),d=await page.locator(".inspector").boundingBox();
  assert.ok(c.width>=width-2&&d.y>=c.y+c.height-1,"command row and dock must not intersect at "+width);
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+2),"horizontal page overflow at "+width);
  if(width<840)assert.ok(d.width>=width-2&&!(await page.locator(".viewport").isVisible()));else await disjoint();
  await page.getByRole("button",{name:"Close case details"}).click();assert.ok(await page.locator(".viewport").isVisible());
 }
 await page.setViewportSize({width:1920,height:1000});await page.waitForTimeout(200);
 const bb=await page.locator('.results').boundingBox(),stage=await page.locator('.ui-stage').boundingBox();assert.ok(bb.height>stage.height*.95);
 // UI.16: focus modes and accessible split preserve one synchronized result.
 const view=page.getByLabel("Simulation view");const frame=page.getByLabel("Cycle time frame");
 await frame.fill("20");const modelCanvas=await page.locator(".dynamic-model-pane canvas").elementHandle();
 await view.selectOption("signals");await page.waitForTimeout(100);assert.ok(await page.locator(".dynamic-trace-pane canvas").evaluate(c=>c.width>=c.clientWidth-1));assert.equal(await page.locator(".dynamic-model-pane").isVisible(),false);assert.ok(await page.locator(".dynamic-trace-pane").isVisible());assert.ok(await page.getByLabel("Selected lobe").isVisible());assert.equal(await frame.inputValue(),"20");
 await view.selectOption("anatomy");assert.equal(await page.locator(".dynamic-trace-pane").isVisible(),false);assert.ok(await page.locator(".dynamic-model-pane").isVisible());assert.equal(await frame.inputValue(),"20");
 await view.selectOption("compare");assert.ok(await modelCanvas.evaluate(c=>c===document.querySelector(".dynamic-model-pane canvas")));
 const split=page.getByRole("separator",{name:"Resize anatomy and physiological signals"});const old=await page.locator(".dynamic-model-pane").boundingBox();await split.focus();await split.press("ArrowRight");assert.ok((await page.locator(".dynamic-model-pane").boundingBox()).width>old.width);
 const sb=await split.boundingBox();await page.mouse.move(sb.x+4,sb.y+40);await page.mouse.down();await page.mouse.move(sb.x-60,sb.y+40);await page.mouse.up();assert.ok(Number(await split.getAttribute("aria-valuenow"))<61);
 await split.dblclick();assert.equal(await split.getAttribute("aria-valuenow"),"58");
 // UI.17: context-sensitive commands, keyboard reference and guarded shortcuts.
 assert.equal(await page.locator(".ui-action-menu").isVisible(),false);
 await page.locator(".dynamic-model-pane canvas").focus();
 await page.keyboard.press("j");assert.equal(await frame.inputValue(),"19");await page.keyboard.press("l");assert.equal(await frame.inputValue(),"20");
 await frame.focus();await page.keyboard.press("k");assert.ok(await page.getByRole("button",{name:"Play cycle"}).isVisible());
 await page.locator(".dynamic-model-pane canvas").focus();await page.keyboard.press("k");assert.ok(await page.getByRole("button",{name:"Pause"}).isVisible());await page.keyboard.press("k");assert.ok(await page.getByRole("button",{name:"Play cycle"}).isVisible());
 await page.keyboard.press("?");assert.ok(await page.getByRole("dialog",{name:"Keyboard shortcuts"}).isVisible());assert.ok(await page.getByText("Previous / next frame").isVisible());await page.keyboard.press("Escape");assert.equal(await page.getByRole("dialog",{name:"Keyboard shortcuts"}).isVisible(),false);
 await page.keyboard.press("[");assert.ok(await page.locator(".navigator").isVisible());await page.keyboard.press("[");assert.equal(await page.locator(".navigator").isVisible(),false);
 await page.keyboard.press("f");assert.ok(await page.getByRole("button",{name:"Restore workspace"}).isVisible());await page.keyboard.press("f");assert.equal(await page.getByRole("button",{name:"Restore workspace"}).isVisible(),false);

 // Selecting the static source must pause playback; pressing Play restores modeled motion.
 await page.getByRole("button",{name:"Show source shape"}).click();
 assert.ok(await page.getByText("Source anatomy · static reference").isVisible());
 await page.getByRole("button",{name:"Play cycle"}).click();
 assert.ok(await page.getByRole("button",{name:"Show source shape"}).isVisible());
 assert.ok(await page.getByText("3D respiratory motion",{exact:true}).isVisible());
 await page.getByRole("button",{name:"Show source shape"}).click();
 assert.ok(await page.getByRole("button",{name:"Play cycle"}).isVisible());
 await page.getByRole("button",{name:"Show modeled shape"}).click();
 // AR.06 playback QA: sample real animation frames, not just endpoint screenshots.
 const stablePlayback=async(width,height,mode,duration)=>{
  await page.setViewportSize({width,height});await view.selectOption(mode);await frame.fill("0");
  await page.getByLabel("Playback speed").selectOption("2");await page.waitForTimeout(300);
  const stats=await page.evaluate(async duration=>{
   const selectors=[".dynamic-controls",".dynamic-transport",".dynamic-timeline",".dynamic-time-status",".dynamic-timeline input",".dynamic-grid",".dynamic-model-pane",".dynamic-model-pane canvas",".dynamic-trace-pane",".dynamic-trace-pane canvas",".dynamic-anatomy-review",".dynamic-metric-details"];
   const take=()=>{const v=[];for(const selector of selectors){const el=document.querySelector(selector);if(!el)continue;const r=el.getBoundingClientRect();v.push(r.x,r.y,r.width,r.height);if(el.tagName==="CANVAS")v.push(el.width,el.height);}v.push(document.querySelector(".results").scrollTop);return v;};
   const base=take(),slider=document.querySelector(".dynamic-timeline input"),seen=new Set(),texts=new Set(),repeats=new Set();let max=0,frames=0;
   document.querySelector(".dynamic-play").click();
   await new Promise(resolve=>{const end=performance.now()+duration;function sample(){const now=take();max=Math.max(max,...now.map((x,i)=>Math.abs(x-base[i])));seen.add(slider.value);texts.add(document.querySelector(".dynamic-time-status").textContent);repeats.add(Number(document.querySelector(".dynamic-time-status").dataset.repeat));frames++;if(performance.now()<end)requestAnimationFrame(sample);else resolve();}requestAnimationFrame(sample);});
   document.querySelector(".dynamic-play").click();return {max,frames,distinct:seen.size,statuses:texts.size,repeated:[...repeats].some(t=>t>=2),limited:[...texts].some(t=>t.includes("fit limited")),unlimited:[...texts].some(t=>!t.includes("fit limited"))};
  },duration);
  console.log("PLAYBACK STABILITY",width,height,mode,stats);assert.ok(stats.distinct>5&&stats.statuses>5&&stats.repeated&&stats.limited&&stats.unlimited,"real repeated breathing animation must advance");assert.ok(stats.max<=1,"playback must not move any layout or resize any framebuffer: "+JSON.stringify(stats));
 };
 await page.getByRole("button",{name:"Maximize canvas"}).click();await stablePlayback(1920,928,"anatomy",4600);await page.getByRole("button",{name:"Restore workspace"}).click();
 await stablePlayback(1366,768,"compare",2800);
 await stablePlayback(390,844,"compare",2800);
 await page.setViewportSize({width:1920,height:1000});await view.selectOption("compare");await frame.fill("20");await page.getByLabel("Playback speed").selectOption("1");await page.waitForTimeout(300);
 await page.getByRole('button',{name:'Play cycle'}).click();await page.waitForTimeout(1000);assert.ok(Number(await page.getByLabel('Cycle time frame').inputValue())>0);
 assert.ok(await page.getByLabel('Continuous loop').isChecked());
 await page.getByLabel('Playback speed').selectOption('2');
 await page.waitForTimeout(2500);assert.equal(await page.getByRole('button',{name:'Pause'}).count(),1);
 await page.getByRole('button',{name:'Pause'}).click();await page.getByLabel('Selected lobe').selectOption('2');await page.getByLabel('Surface appearance').selectOption('lobes');
 await page.getByRole('button',{name:'Zoom +'}).click();await page.getByRole('button',{name:'Reset view'}).click();
 await page.getByLabel('Selected lobe').selectOption('-1');await page.getByLabel('Surface appearance').selectOption('tissue');
 // AR.04–06: exact-frame controls, alternative materials, lazy context and inferior-plane guide.
 const camera=page.getByLabel("Anatomical camera"),context=page.getByLabel("Anatomical context"),surface=page.locator(".dynamic-model-pane canvas");await frame.fill("20");
 await page.getByLabel("Surface appearance").selectOption("displacement");assert.equal(await surface.getAttribute("data-render-material"),"displacement");
 await page.getByRole("button",{name:"Compare source",exact:true}).click();assert.equal(await surface.getAttribute("data-source-comparison"),"split");
 await page.getByRole("button",{name:"Compare source",exact:true}).click();assert.equal(await surface.getAttribute("data-source-comparison"),"off");
 await page.getByLabel("Surface appearance").selectOption("expansion");assert.equal(await surface.getAttribute("data-render-material"),"expansion");
 await page.getByLabel("Signal instrument").selectOption("mechanics");assert.ok(await page.getByText(/Common kinematic map · bounds/).isVisible());
 await page.getByLabel("Signal instrument").selectOption("cardiac");await page.getByLabel("Assumed cardiac rate (bpm)").fill("80");assert.ok(await page.getByText(/Independent assumed cardiac phase clock/).isVisible());
 await page.getByLabel("Signal instrument").selectOption("physiology");await page.getByLabel("Cycle landmarks").selectOption("max");assert.ok(Number(await frame.inputValue())>0);await frame.fill("20");await page.getByLabel("Surface appearance").selectOption("tissue");
 await camera.selectOption("posterior");assert.equal(await frame.inputValue(),"20");await camera.selectOption("superior");await camera.selectOption("anterior");
 await page.getByLabel("Surface appearance").selectOption("clay");assert.equal(await surface.getAttribute("data-render-material"),"clay");await page.getByLabel("Surface appearance").selectOption("tissue");
 await page.getByRole("button",{name:"Motion guide"}).click();assert.ok(await page.getByText(/not segmented chest wall or diaphragm/).first().isVisible());await page.getByRole("button",{name:"Motion guide"}).click();
 if(fixture.assets.some(a=>a.name==="atlas/surfaces/atlas.glb")){
  await context.selectOption("cutaway");assert.equal(await surface.getAttribute("data-render-scene"),"lungs");assert.equal(await surface.getAttribute("data-render-layers"),"LUL,LLL,RUL,RML,RLL");assert.ok(await page.getByText(/Cutaway \+ networks · Checking published source atlas/).isVisible());
  await page.getByRole("button",{name:"Retry network load"}).waitFor();assert.equal(await context.inputValue(),"cutaway");assert.equal(await surface.getAttribute("data-render-layers"),"LUL,LLL,RUL,RML,RLL");assert.ok(await page.getByText(/Synthetic transfer failure.*Showing lungs only/).isVisible());
  await page.getByRole("button",{name:"Retry network load"}).click();await context.selectOption("airway");assert.equal(await context.inputValue(),"airway");assert.equal(await surface.getAttribute("data-render-scene"),"unavailable");assert.equal(await surface.getAttribute("data-render-layers"),"");
  await context.selectOption("lungs");assert.equal(await surface.getAttribute("data-render-scene"),"lungs");
  await context.selectOption("networks");assert.equal(await surface.getAttribute("data-render-scene"),"unavailable");await context.selectOption("cutaway");
  await page.waitForFunction(()=>document.querySelector(".dynamic-model-pane canvas").dataset.renderScene==="cutaway");assert.ok(await page.getByText(/Coupled network geometry.*airways.*arteries.*veins/).isVisible());
  assert.equal(await surface.getAttribute("data-render-layers"),"LUL,LLL,RUL,RML,RLL,airway,artery,vein");await surface.screenshot({path:"/tmp/pulmo-ui19-cutaway.png"});
  await context.selectOption("networks");assert.equal(await surface.getAttribute("data-render-layers"),"airway,artery,vein");await surface.screenshot({path:"/tmp/pulmo-ui19-networks.png"});
  const network=page.getByLabel("Network motion");assert.equal(await surface.getAttribute("data-render-network-motion"),"coupled");
  for(const name of ["airway","artery","vein"]){
   await context.selectOption(name);assert.equal(await surface.getAttribute("data-render-scene"),name);assert.equal(await surface.getAttribute("data-render-layers"),name);await surface.screenshot({path:"/tmp/pulmo-ui19-"+name+".png"});
   await network.selectOption("source");assert.equal(await surface.getAttribute("data-render-network-motion"),"source");
   await frame.fill("0");await page.waitForTimeout(100);const fixedA=await surface.screenshot();
   await frame.fill("50");await page.waitForTimeout(100);const fixedB=await surface.screenshot();assert.ok(fixedA.equals(fixedB),name+" fixed geometry must not move");
   await network.selectOption("coupled");await frame.fill("0");await page.waitForTimeout(100);const coupledA=await surface.screenshot();
   await frame.fill("50");await page.waitForTimeout(100);const coupledB=await surface.screenshot();assert.ok(!coupledA.equals(coupledB),name+" modeled geometry must move");
  }
  await network.selectOption("source");await page.getByRole("button",{name:"Play cycle"}).click();assert.equal(await network.inputValue(),"coupled");await network.selectOption("source");assert.ok(await page.getByRole("button",{name:"Play cycle"}).isVisible());await network.selectOption("coupled");
  await stablePlayback(1366,768,"anatomy",2800);
  await page.setViewportSize({width:1920,height:1000});await view.selectOption("compare");await page.getByLabel("Playback speed").selectOption("1");await frame.fill("20");await context.selectOption("lungs");assert.equal(await surface.getAttribute("data-render-scene"),"lungs");assert.ok(!(await network.isVisible()));
  const evidence=page.locator(".dynamic-evidence");await evidence.locator(":scope > summary").click();
  const networkReview=page.locator(".dynamic-network-review");await networkReview.locator("summary").click();
  if(fixture.assets.some(a=>a.name==="coupled-respiration-experiment.json"&&JSON.parse(Buffer.from(fixture.bytes[a.asset_id],"base64")).network_motion)){
   assert.ok(await networkReview.getByText(/Source graph ·/).isVisible());assert.ok(await networkReview.getByText("Effective area Δ %",{exact:true}).isVisible());
  }else assert.ok(await networkReview.getByText(/predates published network-motion evidence/).isVisible());
  await networkReview.locator("summary").click();
  const iReview=page.locator(".dynamic-interface-review");await iReview.locator("summary").click();
  if(fixture.assets.some(a=>a.name==="coupled-respiration-experiment.json"&&JSON.parse(Buffer.from(fixture.bytes[a.asset_id],"base64")).interface_motion)){
   assert.ok(await iReview.getByText("Native contact",{exact:true}).isVisible());assert.ok(await iReview.getByText("Fine–published (pp)",{exact:true}).isVisible());
   assert.ok(await iReview.getByText(/Interior probe Jacobian/).isVisible());
   const before=await iReview.locator("table").last().innerText();await frame.fill("50");assert.notEqual(await iReview.locator("table").last().innerText(),before);
   await frame.fill("20");await page.getByLabel("Selected lobe").selectOption("0");assert.equal(await iReview.locator("table").last().locator("tr").count(),2);await page.getByLabel("Selected lobe").selectOption("-1");
  }else assert.ok(await iReview.getByText(/predates AR.11–12/).isVisible());
  const temporalReview=page.locator(".dynamic-temporal-review");await temporalReview.locator("summary").click();
  await page.waitForFunction(()=>!document.querySelector(".dynamic-interface-review").open);
  if(fixture.assets.some(a=>a.name==="coupled-respiration-experiment.json"&&JSON.parse(Buffer.from(fixture.bytes[a.asset_id],"base64")).temporal_audit)){
   assert.ok(await temporalReview.getByText("Discrete volume (mL)",{exact:true}).isVisible());
   assert.ok(await temporalReview.getByText(/primary \/ .*alternate steps per breath/).isVisible());
  }else assert.ok(await temporalReview.getByText(/predates AR.13–14/).isVisible());
  await evidence.locator(":scope > summary").click();
  await page.waitForFunction(()=>!document.querySelector(".dynamic-temporal-review").open);
 }else assert.ok(await context.isDisabled());
 assert.equal(await frame.inputValue(),"20");await page.getByRole("button",{name:"Reset view"}).click();
 await page.screenshot({path:'/tmp/pulmo-qa-coupled.png'});
 const fit=async()=>{const r=await page.locator('.results').boundingBox();for(const canvas of await page.locator('.dynamic-grid canvas').all()){const a=await canvas.boundingBox();assert.ok(a.y+a.height<=r.y+r.height+2,'primary canvas must fit desktop stage');}};
 await fit();await page.setViewportSize({width:1366,height:768});await page.waitForTimeout(300);await fit();await page.screenshot({path:'/tmp/pulmo-ui14-compact.png'});
 await page.setViewportSize({width:390,height:844});await page.waitForTimeout(300);assert.ok(await page.locator('.dynamic-respiration').isVisible());assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+2));assert.ok(await page.locator('.ui-workspaces').evaluate(nav=>{const boxes=[...nav.querySelectorAll('button:not([hidden])')].map(b=>b.getBoundingClientRect());return boxes.every((r,i)=>!i||r.left>=boxes[i-1].right-1)}));assert.ok((await page.locator(".ui-case-strip>.pane-head").boundingBox()).width>350);assert.ok((await page.locator("#case-state").boundingBox()).height<60);await page.screenshot({path:'/tmp/pulmo-ui14-mobile.png'});
 await page.setViewportSize({width:1920,height:1000});await page.waitForTimeout(300);
 const evidenceGroup=page.locator(".dynamic-evidence");await evidenceGroup.locator(":scope > summary").click();
 const anatomyReview=page.locator(".dynamic-anatomy-review");await anatomyReview.locator("summary").click();assert.ok(await anatomyReview.getByText(/Source spacing:/).isVisible());assert.ok(await anatomyReview.getByText(/0 overlapping \/ 0 unassigned \/ 0 outside samples/).isVisible());assert.ok(await anatomyReview.getByText(/LUL · source components 1/).isVisible());await anatomyReview.locator("summary").click();
 if(fixture.assets.some(a=>a.name==="motion-display-quality.json"&&JSON.parse(Buffer.from(fixture.bytes[a.asset_id],"base64")).refinement.profile==="AR07/1")){
  await anatomyReview.locator("summary").click();assert.ok(await anatomyReview.getByText("Mesh → mask P95 (mm)",{exact:true}).isVisible());await anatomyReview.locator("summary").click();
  const boundaryReview=page.locator(".dynamic-boundary-review");await boundaryReview.locator("summary").click();assert.ok(await boundaryReview.getByText("Apical slab strain",{exact:true}).isVisible());await boundaryReview.locator("summary").click();
 }

 await evidenceGroup.locator(':scope > summary').click();
 await page.getByRole('button',{name:'Maximize canvas'}).click();await page.getByRole('button',{name:'Restore workspace'}).click();
 await page.locator(".ui-layout-menu>summary").click();await page.getByRole("button",{name:"Collapse top"}).click();assert.ok(await page.locator(".ui-workspaces").isVisible());await page.locator(".ui-layout-menu>summary").click();await page.getByRole("button",{name:"Reset layout"}).click();
 await page.getByRole('button',{name:'Set up perfusion and gas exchange'}).click();
 await page.waitForFunction(()=>!!document.querySelector('#parent').value);
 await page.locator('#research-example').click();await page.locator('#experiment-review').check();await page.locator('#run').click();
 await page.getByText('Cardiopulmonary motion · research candidate',{exact:true}).waitFor({timeout:15000});
 assert.ok(await page.getByText(/Instantaneous perfusion/).isVisible());
 await stablePlayback(1366,768,"compare",2800);
 await page.setViewportSize({width:1920,height:1000});await page.getByLabel('Cycle time frame').fill('20');
 await page.screenshot({path:'/tmp/pulmo-qa-cardio.png'});
 await page.getByRole('button',{name:'Close result'}).click();
 await page.getByRole('button',{name:'Experiments',exact:true}).first().click();
 assert.equal(await page.getByRole('button',{name:'Open result',exact:true}).count(),2);
 await page.getByRole('button',{name:'Evidence',exact:true}).click();assert.ok(await page.locator('.ui-evidence-task').isVisible());assert.ok(await page.locator('#assets').isVisible());assert.ok(await page.locator('#export-evidence').isVisible());
 await page.getByRole('button',{name:'Workflow',exact:true}).click();assert.ok(await page.locator('#stages').isVisible());
 await page.getByRole('navigation',{name:'Case workspaces'}).getByRole('button',{name:'Physiology',exact:true}).click();assert.ok(await page.locator('#measured-physiology').isVisible());assert.equal(await page.locator(".ui-action-menu").isVisible(),false);
 await page.getByRole("button",{name:"3D anatomy",exact:true}).click();assert.ok(await page.locator(".ui-action-menu").isVisible());
 await page.locator(".ui-layout-menu>summary").click();await page.getByRole("button",{name:"Keyboard shortcuts"}).click();assert.ok(await page.getByRole("dialog",{name:"Keyboard shortcuts"}).isVisible());assert.equal(await page.getByText("Previous / next frame").isVisible(),false);await page.getByRole("dialog").getByRole("button",{name:"Close"}).click();
 assert.deepEqual(errors,[]);console.log('PASS: full synthetic workstation workflow, auto-open, WebGL animation, controls, maximize, linked perfusion and reopening');
 await browser.close();
})().catch(e=>{console.error(e);process.exit(1)});
