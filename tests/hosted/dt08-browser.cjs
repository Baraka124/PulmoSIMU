const {chromium}=require('playwright'),assert=require('node:assert/strict'),http=require('node:http'),path=require('node:path'),fs=require('node:fs/promises'),crypto=require('node:crypto');
const root=path.resolve(__dirname,'../..');
function fixture(mask){
 const b=Buffer.alloc(352+12*10*8*(mask?1:2));b.writeInt32LE(348);[3,12,10,8,1,1,1,1].forEach((n,j)=>b.writeInt16LE(n,40+2*j));
 b.writeInt16LE(mask?2:512,70);b.writeInt16LE(mask?8:16,72);[1,2,3,4,1,1,1,1].forEach((n,j)=>b.writeFloatLE(n,76+4*j));
 b.writeFloatLE(352,108);b.writeFloatLE(1,112);b.writeFloatLE(mask?0:-1024,116);b[123]=2;b.writeInt16LE(1,254);
 [2,0,0,-12,0,3,0,-15,0,0,4,-16].forEach((n,j)=>b.writeFloatLE(n,280+4*j));b.set([110,43,49,0],344);
 if(mask)for(const [l,x,y,z,n] of [[1,2,2,2,2],[2,2,4,2,3],[3,8,2,2,4],[4,8,4,2,5],[5,8,6,2,6]])
  for(let j=0;j<n;j++)b[352+x+j%2+12*(y+10*(z+Math.floor(j/2)))]=l;
 return b;
}
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
(async()=>{
 const server=http.createServer(async(req,res)=>{
  try{const p=path.resolve(root,'.'+new URL(req.url,'http://localhost').pathname);if(!p.startsWith(root+path.sep))throw Error();
   const mime={'.html':'text/html','.css':'text/css','.mjs':'text/javascript','.js':'text/javascript'}[path.extname(p)];
   res.setHeader('content-type',mime||'application/octet-stream');res.end(await fs.readFile(p));
  }catch{res.statusCode=404;res.end()}
 });
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 let browser;
 try{
  browser=await chromium.launch({headless:true,...(process.env.PULMO_CHROMIUM_PATH?{executablePath:process.env.PULMO_CHROMIUM_PATH}:{})});
  const page=await browser.newPage({viewport:{width:1366,height:850}}),errors=[],requests=[];
  page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>requests.push([r.url(),r.method()]));
  const origin='http://127.0.0.1:'+server.address().port;
  await page.goto(origin+'/experimental/digital-twin-source-anatomy.html');
  const ct=fixture(false),mask=fixture(true);
  await page.locator('#ct').setInputFiles({name:'manufactured-ct.nii',mimeType:'application/octet-stream',buffer:ct});
  await page.locator('#ct-hash').fill('0'.repeat(64));
  await page.getByText('Verify source & measure').click();
  await page.getByText('Withheld: CT SHA-256 mismatch').waitFor();
  await page.locator('#ct-hash').fill(sha(ct));
  await page.getByText('Verify source & measure').click();await page.getByText('CT verified · labels missing').waitFor();
  assert.ok(await page.locator('#rest').isDisabled());
  await page.locator('#labels').setInputFiles({name:'manufactured-labels.nii',mimeType:'application/octet-stream',buffer:mask});
  await page.locator('#label-hash').fill(sha(mask));await page.locator('#attest').check();
  await page.getByText('Verify source & measure').click();await page.getByText('Native labels measured · review pending').waitFor();
  assert.equal(await page.locator('#evidence tbody tr').count(),5);
  await page.locator('#rest').fill('3500');await page.getByText('Allocate volume').click();await page.getByText('Conditional scenario completed.').waitFor();
  assert.equal(await page.locator('#scenario tbody tr').count(),5);
  await page.getByText('Run scenario').click();await page.getByText('Conditional forward simulation').waitFor({timeout:30000});
  assert.equal(await page.locator('#scenario tbody tr').count(),10);
  await page.setViewportSize({width:390,height:844});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'mobile horizontal overflow');
  await page.getByText('Clear session').click();await page.getByText('No source verified.').waitFor();
  assert.ok(await page.locator('#rest').isDisabled());assert.equal(await page.locator('#ct').inputValue(),'');
  assert.ok(requests.every(([url,method])=>url.startsWith(origin)&&method==='GET'),'unexpected network transfer');
  assert.deepEqual(errors,[]);console.log('DT.08 browser PASS: local-only identity, withheld missing labels, five native measurements, conditional solver, mobile layout and clear-session.');
 }finally{if(browser)await browser.close();await new Promise(r=>server.close(r))}
})().catch(e=>{console.error(e);process.exitCode=1});
