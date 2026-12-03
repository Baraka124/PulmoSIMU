'use strict';
// Pure protocol fixtures and static wiring assertions; not browser/headset tests.
function run(source){
 let count=0;function check(v,label){count++;if(!v)throw Error('FAIL '+label);}
 new Function(source);check(true,'integrated XR script syntax');
 function extract(start,end){const i=source.indexOf(start),j=source.indexOf(end,i+start.length);if(i<0||j<=i)throw Error('Missing helper '+start);return source.slice(i,j);}
 const header=new Function(extract('function handHeaderCandidate(','function handPanelClear(')+';return handHeaderCandidate')();
 for(const [p,want] of [[[-.2,.19,.02],true],[[.2,.19,.02],false],[[-.2,.1,.02],false],[[-.2,.19,-.03],false],[[-.2,.19,.08],false],[[NaN,.19,.02],false]])check(header(...p)===want,'header contact');
 const sel=new Function(extract('function createSelectionBenchmark()','const benchmark=createSelectionBenchmark()')+';return createSelectionBenchmark')()();
 check(!sel.start(null,0,0),'invalid selection input');
 check(sel.start('hand-touch',0,10,{reachProfile:'near',readingMode:false,consoleDistanceM:.6,consoleScale:.82}),'selection start');
 check(!sel.start('hand-touch',0,11),'duplicate start');
 check(!sel.select('A','hand-ray',0,15),'cross modality');
 check(!sel.select('A','hand-touch',1,15),'cross owner');
 check(!sel.select('D','hand-touch',0,20),'wrong target');
 sel.observe(false);sel.observe(false);sel.observe(true);sel.observe(false);
 for(const [i,t] of ['A','D','B','C','D','A','C','B'].entries())check(sel.select(t,'hand-touch',0,30+i*10),'selection sequence '+i);
 const sr=sel.snapshot().results[0];check(sr.completed&&sr.correct===8&&sr.wrongTarget===1&&sr.otherInput===2&&sr.trackingInterruptions===2&&sr.elapsedMs===90&&sr.reachProfile==='near'&&sr.consoleScale===.82,'selection report');
 check(sel.start('controller-ray',1,150)&&sel.finish(200,'cancelled')&&!sel.snapshot().results[1].completed,'selection cancellation');
 const [error,makeAlign]=new Function(extract('function alignmentError(','const alignment=createAlignmentEvidence()')+';return [alignmentError,createAlignmentEvidence]')();
 const q=[0,0,0,1],p=[0,0,0],target=[.08,0,0],tq=[0,Math.sin(Math.PI/18),0,Math.cos(Math.PI/18)],e=error(p,q,target,tq);
 check(Math.abs(e.positionMm-80)<1e-8,'alignment position');check(Math.abs(e.orientationDeg-20)<1e-8,'alignment angle');check(error(p,q,p,[0,0,0,-1]).orientationDeg===0,'quaternion sign');check(error(p,[0,0,0,0],p,q)===null,'zero quaternion');check(error([NaN,0,0],q,p,q)===null,'invalid position');
 const al=makeAlign();check(!al.start('controller',0,.2,0),'controller gain');check(al.start('hand',1,.05,10),'alignment start');al.grip();al.grip();al.observe(false);al.observe(false);al.observe(true);al.observe(false);al.movement(.02,5);check(al.finish(1010,'submitted',{positionMm:4,orientationDeg:4}),'alignment submit');const ar=al.snapshot().results[0];check(ar.completed&&ar.engineeringTargetMet&&ar.gripEngagements===2&&ar.trackingInterruptions===2&&ar.elapsedMs===1000&&ar.virtualTravelMm===20,'alignment report');check(al.start('controller',0,1,2000)&&al.finish(2100,'cancelled',e)&&!al.snapshot().results[1].engineeringTargetMet,'alignment cancel');
 const [makeProc,summary]=new Function(extract('function createProcedureTrial()','const procedureTrial=createProcedureTrial()')+';return [createProcedureTrial,comparativeSummary]')();
 const t=makeProc(),config={source:'hand',gain:.2,steering:'lever',insertionProfile:'fine',diameterMm:3.8,startArcMm:1};
 check(!t.start({...config,diameterMm:0},0),'invalid scope');check(t.start(config,0),'procedure start');check(!t.start(config,1),'duplicate procedure');check(!t.mark({segmentId:4,positionErrorMm:1,headingErrorDeg:2,arcErrorMm:1},2),'wrong target segment');
 t.observe({valid:true,now:0,segmentId:0,arcMm:1,state:'NO_SAMPLED_INTERFERENCE',marginMm:2});t.observe({valid:true,now:20,segmentId:0,arcMm:2,state:'UNAVAILABLE'});t.observe({valid:true,now:60,segmentId:0,arcMm:4,state:'UNAVAILABLE',marginMm:-8});t.observe({valid:false});t.observe({valid:false});t.observe({valid:true,now:120,segmentId:1,arcMm:0,state:'NO_SAMPLED_INTERFERENCE',marginMm:1});t.branch(4,true);t.branch(1,true);t.blocked();
 check(t.mark({segmentId:1,positionErrorMm:3,headingErrorDeg:4,arcErrorMm:5},150),'target mark');check(!t.mark({segmentId:1,positionErrorMm:0,headingErrorDeg:0,arcErrorMm:0},151),'duplicate target mark');check(t.finish(300,'submitted',2),'return submission');const pr=t.snapshot().results[0];
 check(pr.completed&&pr.sampledWithinSegmentTravelMm===3&&pr.minReportedMarginMm===1&&pr.shaftSamples.total===3&&pr.shaftSamples.unavailable===1&&pr.wrongAcceptedBranches===1&&pr.trackingInterruptions===1&&pr.blockedAdvanceCalls===1&&pr.returnErrorMm===2,'procedure evidence');
 check(!t.rate(pr.id,11)&&!t.rate(pr.id,-1)&&t.rate(pr.id,6),'rating limits');check(t.start({...config,gain:.05},400)&&t.finish(500,'cancelled'),'procedure cancel');check(!t.snapshot().results[1].completed&&!t.rate(t.snapshot().results[1].id,4),'incomplete excluded from effort');
 const groups=summary([sr,{...sr,elapsedMs:110},{...sr,reachProfile:'seated'}],al.snapshot().results,t.snapshot().results);
 check(groups.length===6,'condition stratification');check(groups[0].medianElapsedMs===100,'median');check(groups[1].condition[1]==='seated','reach condition separated');check(groups.find(g=>g.protocol==='bronchoscopy'&&g.completed===1).medianSelfReportedEffort===6,'effort summary');check(groups.find(g=>g.protocol==='bronchoscopy'&&g.incomplete===1).medianElapsedMs===null,'incomplete not in timing median');
 check(source.includes('observeProcedureTrial(time)')&&source.includes('comparativeInteractionResearch:researchSummary()'),'runtime/report wiring present');
 check(source.includes('queuedProcedureAction=null;drainingProcedureAction=true')&&source.includes("if(procedureTrial.running()&&!trialInputValid())"),'frame-coherent and modality guards present');
 check(source.includes("!referenceVideoReady()")&&source.includes("scope.segId!==0"),'reference video and entry guards present');
 const video=new Function(extract('function trialVideoReady(','function referenceVideoReady(')+';return trialVideoReady')();
 check(video('live',true),'fresh source video');check(!video('live',false),'stale source video');check(!video('unavailable',true),'unavailable source video');check(!video('live',null),'unknown source freshness');
 const quality=new Function(extract('function createXRQualityEvidence()','const xrQualityEvidence=createXRQualityEvidence()')+';return createXRQualityEvidence')()();
 quality.observe({console:{estimatedGlyphArcmin:18,state:'ENLARGE_OR_MOVE_CLOSER',truncatedLabels:1}});quality.observe({console:{estimatedGlyphArcmin:26,state:'TARGET_GEOMETRY_MET',truncatedLabels:0},rail:{estimatedGlyphArcmin:NaN}});
 const qr=quality.snapshot();check(qr.observationTicks===2,'quality cadence');check(qr.panels.console.samples===2&&qr.panels.console.belowTarget===1&&qr.panels.console.minGlyphArcmin===18&&qr.panels.console.truncatedObservations===1,'quality aggregation');check(!qr.panels.rail,'invalid geometry excluded');check(!qr.physicalReadabilityVerified&&!qr.physicalOcclusionVerified,'physical evidence limitations');quality.reset();check(!quality.snapshot().observationTicks,'quality reset');
 const end=source.slice(source.indexOf("rBro.xr.addEventListener('sessionend'"));check(end.indexOf("finishAlignment('session-ended')")<end.indexOf('mGrp.visible=originalModelVisibility')&&end.includes("stopProcedureTrial('session-ended')"),'task cleanup precedes desktop restoration');
 check(source.includes("if(edit?.source==='controller')return true;")&&source.includes("if(object===worldMenu&&!handPanelClear(object,p))return;"),'exclusive panel ownership and overlap guard');
 t.reset();sel.reset();al.reset();check(!t.snapshot().results.length&&!sel.snapshot().results.length&&!al.snapshot().results.length,'session resets');return count;
}
const fs=require('node:fs');const path=require('node:path');const source=fs.readFileSync(path.join(__dirname,'..','experimental','xr','procedural-immersive.js'),'utf8');console.log('PASS HMI09–10: '+run(source)+' checks');
