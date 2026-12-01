import assert from "node:assert/strict";
import {chromium} from "playwright";
const browser=await chromium.launch({headless:true,args:["--no-sandbox"]});
try{
 const page=await browser.newPage({viewport:{width:1440,height:900}}),errors=[];page.on("pageerror",e=>errors.push(String(e)));
 await page.goto("http://127.0.0.1:8765/experimental/physiology-workstation.html");
 const rows=["Time,Pressure,Flow,V_tidal,InspInd,Chest,Abd"];
 const seq=[.2,.2,.2,.2,0,-.2,-.2,-.2,-.2,0];
 for(let i=0;i<34;i++)rows.push([i*.1,-.1,seq[i%10],.2,i%10===0?i:"",900+i,800+i].join(","));
 await page.locator("#physio-file").setInputFiles({name:"manufactured.csv",mimeType:"text/csv",buffer:Buffer.from(rows.join("\n"))});
 await page.locator("#phy-record-card").waitFor({state:"visible"});await page.locator("#phy-timeline").waitFor({state:"visible"});
 assert.equal(await page.locator("#physio-plots canvas").count(),5);
 await page.locator("#phy-cursor").evaluate(x=>{x.value="5";x.dispatchEvent(new Event("input",{bubbles:true}));});
 await page.waitForFunction(()=>document.querySelector('output[data-channel="flow"]').textContent.includes("-0.20000"));
 assert.match(await page.locator("#phy-time").innerText(),/0.500 s/);
 await page.locator("#physio-cycles tr").first().click();assert.equal(await page.locator("#phy-window").inputValue(),"cycle");
 await page.locator("#physio-prepare").click();assert.equal(await page.locator("#physio-draft").isEnabled(),true);
 await page.locator("#physio-node").fill("7");const dl=page.waitForEvent("download");await page.locator("#physio-draft").click();assert.match((await dl).suggestedFilename(),/transient-parameter-draft/);
 await page.locator("#physio-clear").click();assert.equal(await page.locator("#phy-record-card").isVisible(),false);assert.equal(await page.locator("#physio-plots canvas").count(),0);assert.equal(await page.locator("#physio-compare").isVisible(),false);
 await page.setViewportSize({width:390,height:844});assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),true);
 assert.deepEqual(errors,[]);console.log("PASS PHY06: original CSV import, five synchronized plots, native cursor, cycle selection, draft export, clear, responsive width");
}finally{await browser.close();}
