const {chromium}=require('playwright'),assert=require('node:assert/strict'),http=require('node:http'),path=require('node:path'),fs=require('node:fs/promises');
const {fixture}=require('./dt08-hosted-source-fixture.cjs');
const root=path.resolve(__dirname,'../..');
(async()=>{
 const server=http.createServer(async(req,res)=>{
  try{
   if(req.url==='/fixture'){
    res.setHeader('content-type','text/html');res.end('<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\';script-src \'self\';worker-src \'self\';connect-src \'none\';form-action \'none\'"><main id="evidence"></main>');return;
   }
   const p=path.resolve(root,'.'+new URL(req.url,'http://localhost').pathname);if(!p.startsWith(root+path.sep))throw Error();
   res.setHeader('content-type',{'.mjs':'text/javascript','.js':'text/javascript'}[path.extname(p)]||'application/octet-stream');res.end(await fs.readFile(p));
  }catch{res.statusCode=404;res.end()}
 });
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 let browser;
 try{
  browser=await chromium.launch({headless:true,...(process.env.PULMO_CHROMIUM_PATH?{executablePath:process.env.PULMO_CHROMIUM_PATH}:{})});
  const page=await browser.newPage(),error=[],requests=[];const origin='http://127.0.0.1:'+server.address().port;
  page.on('pageerror',e=>error.push(e.message));page.on('request',r=>requests.push([r.url(),r.method()]));
  await page.goto(origin+'/fixture');const f=fixture();
  const result=await page.evaluate(async({inventory,ct,files})=>{
   const M=await import('/experimental/anatomy/dt08-hosted-source-ui.mjs');
   window.authorized=true;window.reads=[];window.revalidations=0;
   const guard=()=>{if(!window.authorized)throw Error('Case selection changed')};
   const client={asset:async(id,meta)=>{guard();window.reads.push(meta.name);const b=Uint8Array.from(files[meta.name]).buffer;
    const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),v=>v.toString(16).padStart(2,'0')).join('');
    if(hash!==meta.sha256||b.byteLength!==meta.bytes)throw Error('Mock transport integrity mismatch');return b}};
   const report=await M.inspectHostedAnatomy({client,id:'manufactured-case',ct,inventory,guard,host:document.querySelector('#evidence'),
    revalidate:async required=>{window.revalidations++;return window.authorized&&required.every(a=>inventory.some(x=>x.asset_id===a.asset_id&&x.sha256===a.sha256))},retain:r=>{window.retained=r.map(a=>a.name)}});
   return {count:report.lobar.lobes.length,reads:window.reads,retained:window.retained};
  },{inventory:f.inventory,ct:f.ct,files:Object.fromEntries(Object.entries(f.files).map(([k,b])=>[k,[...b]]))});
  assert.equal(result.count,5);assert.equal(result.reads.length,5);assert.ok(result.reads.includes('lung-model/lobes.nii.gz'));
  assert.ok(!result.reads.includes('atlas/network-graph.json'));assert.ok(result.retained.includes('atlas/network-graph.json'));
  await page.getByText('Digital twin source anatomy').waitFor();
  assert.equal(await page.locator('table').nth(0).locator('tbody tr').count(),5);
  await page.locator('input[type=number]').fill('3500');await page.getByText('Run conditional profile').click();
  await page.getByText('Conditional scenario completed; not patient calibration.').waitFor({timeout:30000});
  assert.equal(await page.locator('table').nth(2).locator('tbody tr').count(),5);
  await page.locator('input[type=number]').fill('3400');
  // Simulate server authorization revoked while current case UI is still mounted.
  await page.evaluate(()=>{window.authorized=false});
  await page.getByText('Run conditional profile').click();
  await page.waitForTimeout(100);
  assert.equal(await page.locator('table').count(),2);
  assert.ok(requests.every(([url,method])=>url.startsWith(origin)&&method==='GET'));assert.deepEqual(error,[]);
  console.log('DT.08 hosted source browser PASS: receipt-bound recount, conditional scenario, stale authorization withheld, no raw CT transfer.');
 }finally{if(browser)await browser.close();await new Promise(r=>server.close(r))}
})().catch(e=>{console.error(e);process.exitCode=1});
