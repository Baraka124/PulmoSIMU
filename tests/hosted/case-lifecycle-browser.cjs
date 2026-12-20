const {chromium}=require('playwright');
const fs=require('fs'),assert=require('node:assert/strict');
(async()=>{
 const f=JSON.parse(fs.readFileSync(process.env.PULMO_FIXTURE||'/tmp/ar14-fixture.json'));
 const browser=await chromium.launch({...(process.env.PULMO_CHROMIUM?{executablePath:process.env.PULMO_CHROMIUM}:{}),headless:true,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
 try{
 const page=await browser.newPage({viewport:{width:1440,height:900}}),errors=[];page.on('pageerror',e=>errors.push(e.message));
 const parent=f.jobs.find(j=>j.mode==="coupled_respiration"),child=f.jobs.find(j=>j.mode==="cardiopulmonary");
 Object.assign(parent,{created_at:"2026-01-01T10:00:00Z",created_at_source:"REQUEST_FILE_MTIME",parent_experiment_id:null});
 Object.assign(child,{created_at:"2026-01-02T10:00:00Z",created_at_source:"RECORDED",parent_experiment_id:parent.experiment_id});
 f.record.received_at="2026-01-02T10:00:00Z";
 const old={case_id:"87654321-0000-4000-8000-000000000002",received_at:"2025-01-01T10:00:00Z",workflow:{state:"ANATOMY_FAILED"}};
 const mock=`globalThis.PulmoHostedClient={create(){const f=${JSON.stringify(f)},old=${JSON.stringify(old)};let signed=false,cases=[old,f.record],runs=f.jobs;globalThis.deleteCalls=[];return {configured:true,valid:()=>signed,clear:()=>{signed=false},signIn:async()=>{signed=true},signOut:async()=>{signed=false},capabilities:async()=>({ready:true,research_intake_configured:true,physiology_configured:true,anatomy_configured:true,release_features:["case_experiment_lifecycle"],storage:{ready:true},model:{ready:true}}),list:async()=>({cases}),case:async id=>cases.find(c=>c.case_id===id),assets:async()=>({assets:f.assets.filter(a=>a.group==="anatomy"||runs.some(j=>j.experiment_id===a.group))}),jobs:async()=>({experiments:runs.map(j=>({...j,dependent_experiment_ids:runs.filter(x=>x.parent_experiment_id===j.experiment_id).map(x=>x.experiment_id)}))}),asset:async(id,a)=>Uint8Array.from(atob(f.bytes[a.asset_id]),c=>c.charCodeAt(0)).buffer,deleteExperiment:async(id,j)=>{deleteCalls.push(j);if(runs.some(x=>x.parent_experiment_id===j))throw Error("dependent");runs=runs.filter(x=>x.experiment_id!==j);return {experiment_id:j,deleted:true,cleanup_pending:false}},deleteCase:async id=>{deleteCalls.push(id);cases=cases.filter(x=>x.case_id!==id);return {case_id:id,deleted:true,cleanup_pending:false}}};}};`;
 await page.route('http://pulmo-test.local/**',async route=>{
  const p=new URL(route.request().url()).pathname.slice(1);if(p.endsWith('hosted-client.js'))return route.fulfill({contentType:'application/javascript',body:mock});
  if(!fs.existsSync(p)||fs.statSync(p).isDirectory())return route.fulfill({status:404,body:''});
  const mime=p.endsWith('.html')?'text/html':p.endsWith('.js')?'application/javascript':p.endsWith('.css')?'text/css':p.endsWith('.svg')?'image/svg+xml':'application/octet-stream';return route.fulfill({contentType:mime,body:fs.readFileSync(p)});
 });
 await page.goto('http://pulmo-test.local/experimental/hosted-workstation.html');
 await page.locator('#email').fill('qa@example.invalid');await page.locator('#password').fill('synthetic');await page.locator('#login').click();
 await page.locator('.case-history-row').first().waitFor();
 assert.match(await page.locator('.case-history-row').first().innerText(),/Case 12345678/);
 assert.match(await page.locator('.case-history-row').last().innerText(),/2025/);
 await page.getByRole('button',{name:/Case 12345678/}).click();await page.getByRole('button',{name:'Experiments',exact:true}).first().click();
 await page.locator('#jobs .job').first().waitFor();
 assert.match(await page.locator('#jobs .job').first().innerText(),/Perfusion and gas exchange/);
 assert.match(await page.locator('#jobs .job').last().innerText(),/file date \(legacy\)/);
 const pdel=page.getByRole('button',{name:'Delete experiment '+parent.experiment_id.slice(0,8)}),cdel=page.getByRole('button',{name:'Delete experiment '+child.experiment_id.slice(0,8)});
 assert.ok(await pdel.isDisabled());assert.ok(await page.getByText(/Required by 1 dependent run/).isVisible());
 page.once('dialog',d=>d.dismiss());await cdel.click();assert.deepEqual(await page.evaluate(()=>deleteCalls),[]);
 page.once('dialog',d=>d.accept());await cdel.click();await page.waitForFunction(()=>document.querySelectorAll('#jobs .job').length===1);await pdel.waitFor();assert.ok(await pdel.isEnabled());
 page.once('dialog',d=>d.accept());await pdel.click();await page.waitForFunction(()=>document.querySelectorAll('#jobs .job').length===0);
 await page.locator('#toggle-cases').click();await page.getByRole('button',{name:'Delete case 87654321'}).waitFor();
 await page.setViewportSize({width:390,height:844});await page.waitForFunction(()=>matchMedia("(max-width:839px)").matches);
 assert.ok(await page.locator('.navigator').isVisible());assert.ok(!(await page.locator('.viewport').isVisible()));
 assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+2));
 page.once('dialog',d=>d.dismiss());await page.getByRole('button',{name:'Delete case 87654321'}).click();assert.equal(await page.locator('.case-history-row').count(),2);
 page.once('dialog',d=>d.accept());await page.getByRole('button',{name:'Delete case 87654321'}).click();await page.waitForFunction(()=>document.querySelectorAll('.case-history-row').length===1);
 assert.match(await page.locator('.case-history-row').first().innerText(),/Case 12345678/);
 page.once('dialog',d=>d.accept());await page.getByRole('button',{name:'Delete case 12345678'}).click();await page.waitForFunction(()=>document.querySelectorAll('.case-history-row').length===0);
 assert.equal(await page.locator('#case-title').innerText(),'No active case');assert.equal(errors.length,0,errors.join('\n'));
 console.log("PASS lifecycle browser: newest first, legacy dates, confirmation cancellation, protected parent, leaf deletion, compact dock, selected case cleared");
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});
