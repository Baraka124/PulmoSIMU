/* C.05 browser acceptance including CSP worker, manufactured references and local exports. */
const {chromium}=require("playwright"),assert=require("node:assert/strict"),http=require("node:http"),fs=require("node:fs"),path=require("node:path"),{gzipSync}=require("node:zlib");
(async()=>{
 const root=path.resolve(__dirname,"../.."),server=http.createServer((req,res)=>{const pathname=new URL(req.url,"http://127.0.0.1").pathname,p=path.resolve(root,"."+pathname);if(!p.startsWith(root+path.sep)||!fs.existsSync(p)||!fs.statSync(p).isFile()){res.writeHead(404);res.end();return;}const contentType={".html":"text/html",".css":"text/css",".js":"text/javascript",".svg":"image/svg+xml"}[path.extname(p)]||"application/octet-stream";res.setHeader("Content-Type",contentType);fs.createReadStream(p).pipe(res);});
 await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));const browser=await chromium.launch({headless:true,args:["--no-sandbox"]});
 try{
  const page=await browser.newPage({viewport:{width:1366,height:900},acceptDownloads:true}),errors=[],external=[];page.on("pageerror",e=>errors.push(e.message));page.on("request",r=>{if(!r.url().startsWith("http://127.0.0.1")&&!r.url().startsWith("blob:"))external.push(r.url());});
  await page.goto("http://127.0.0.1:"+server.address().port+"/experimental/validation-laboratory.html");
  const modeNames=["Lobar segmentation","Respiratory motion","Airflow waveform","Cycle-mean physiology"],modeIds=["mask","landmarks","flow","scalar"];
  for(const name of modeNames){await page.getByRole("button",{name,exact:true}).click();assert.equal(await page.getByRole("button",{name,exact:true}).getAttribute("aria-pressed"),"true");assert.ok(await page.locator("#run").isDisabled());
   await page.getByRole("button",{name:"Load manufactured example"}).click();await page.getByRole("button",{name:"Lock protocol",exact:true}).click();await page.waitForFunction(()=>document.querySelector("#protocol-status").textContent.startsWith("Locked"));assert.ok(await page.locator("#dataset").isDisabled());assert.ok(await page.locator("#run").isEnabled());
   if(name==="Lobar segmentation"){ // Exercise gzip worker intake with the same manufactured mask.
    const raw=await page.locator("#reference").evaluate(async e=>Array.from(new Uint8Array(await e.files[0].arrayBuffer())));await page.locator("#reference").setInputFiles({name:"reference.nii.gz",mimeType:"application/gzip",buffer:gzipSync(Buffer.from(raw))});
   }
   await page.getByRole("button",{name:"Run comparison",exact:true}).click();await page.waitForFunction(()=>document.querySelector("#run-status").textContent.startsWith("Comparison completed"),null,{timeout:15000});
   assert.match(await page.locator("#results").textContent(),/Within declared research tolerance/);assert.match(await page.locator("#results").textContent(),/not clinical acceptance/);
   const dp=page.waitForEvent("download");await page.getByRole("button",{name:"Export research report",exact:true}).click();const dl=await dp,doc=JSON.parse(fs.readFileSync(await dl.path(),"utf8"));assert.equal(doc.protocol.mode,modeIds[modeNames.indexOf(name)]);assert.equal(doc.protocol.relationship,"manufactured");assert.equal(doc.clinical_validated,false);assert.equal(doc.reference_independence_verified,false);assert.match(doc.inputs.candidate_sha256,/^[a-f0-9]{64}$/);assert.match(doc.protocol_sha256,/^[a-f0-9]{64}$/);
   if(name==="Lobar segmentation")assert.ok(Math.abs(doc.results.rows[0].dice-6/7)<1e-10);
   if(name==="Respiratory motion")assert.ok(Math.abs(doc.results.metrics.rmse-1/Math.sqrt(3))<1e-10);
   if(name==="Airflow waveform")assert.ok(Math.abs(doc.results.metrics.rmse-.01)<1e-10);
   if(name==="Cycle-mean physiology")assert.ok(Math.abs(doc.results.residual+.1)<1e-10);
   // File changes clear the report, not only the UI status.
   await page.locator("#reference").setInputFiles([]);assert.ok(await page.locator("#export").isDisabled());assert.equal(await page.locator("#results").textContent(),"");await page.getByRole("button",{name:"Reset comparison",exact:true}).click();
  }
  await page.setViewportSize({width:390,height:844});assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),true);
  assert.deepEqual(errors,[]);assert.deepEqual(external,[]);console.log("C.05 independent-reference laboratory browser acceptance: PASS");
 }finally{await browser.close();await new Promise(r=>server.close(r));}
})().catch(e=>{console.error(e);process.exit(1);});
