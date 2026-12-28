const {chromium}=require('playwright'),assert=require('node:assert/strict'),http=require('node:http'),fs=require('node:fs'),path=require('node:path');
const server=http.createServer((req,res)=>{
 const file=path.resolve('.'+new URL(req.url,'http://localhost').pathname);
 if(!file.startsWith(path.resolve('experimental')+path.sep)||!fs.existsSync(file)||!fs.statSync(file).isFile()){res.writeHead(404);res.end();return}
 res.setHeader('Content-Type',file.endsWith('.html')?'text/html':file.endsWith('.css')?'text/css':'text/javascript');
 fs.createReadStream(file).pipe(res);
});
(async()=>{
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const b=await chromium.launch();
 try{
 const p=await b.newPage();
 await p.goto('http://127.0.0.1:'+server.address().port+'/experimental/digital-twin-profiles.html');
 await p.fill('[aria-label="RML airway"]','3');
 await p.click('[value=compare]');
 await p.waitForSelector('meter',{timeout:90000});
 assert.match(await p.innerText('#results'),/0\.629/);
 await p.click('#reset');await p.click('[value=fit]');await p.click('#cancel');
 await p.setViewportSize({width:390,height:844});
 await p.click('[value=fit]');
 await p.waitForSelector('meter',{timeout:180000});
 assert.match(await p.innerText('#results'),/Airway 2\.000/);
 assert.equal(await p.locator('meter').count(),20);
 assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>server.close());
