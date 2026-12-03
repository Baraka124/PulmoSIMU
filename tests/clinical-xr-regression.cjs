'use strict';
// Pure helpers and static wiring; not a physical headset or clinical validation.
function run(source,root){
 let count=0;function ck(x,label){count++;if(!x)throw Error('FAIL '+label);}
 new Function(source);ck(true,'XR script syntax');
 function helper(start,end,name){const i=source.indexOf(start),j=source.indexOf(end,i+start.length);if(i<0||j<=i)throw Error('Missing helper '+name);return new Function(source.slice(i,j)+';return '+name)();}
 const choose=helper('function chooseProcedureInput(','function procedureInputFacts(','chooseProcedureInput');
 for(const [args,want] of [[['auto',false,true,true,true],true],[['auto',false,true,true,false],true],[['auto',true,false,true,true],true],[['auto',true,false,false,false],true],[['auto',true,false,false,true],false],[['auto',false,false,false,true],false],[['auto',false,false,true,false],true],[['auto',false,false,true,true],false],[['hands',false,false,false,false],true],[['controllers',true,true,true,true],false]])ck(choose(...args)===want,'input arbitration '+JSON.stringify(args));
 const grip=helper('function instrumentGripRegion(','function nearInstrumentIntent(','instrumentGripRegion');
 ck(grip('right',[.02,0,.03],false),'right capture');ck(!grip('right',[.08,0,0],false),'right outside');ck(!grip('right',[0,.12,0],false),'right outside vertical');ck(grip('left',[.01,-.20,0],true),'left capture');ck(!grip('left',[.01,-.20,0],false),'left requires handle ownership');ck(!grip('left',[0,-.28,0],true),'left outside');ck(!grip('right',[NaN,0,0],true),'invalid joint');
 const branch=helper('function clinicalBranchActions(','function paint(){','clinicalBranchActions');
 const rows=[{label:'Left main',available:true},{label:'Right main',available:false}];
 const b=branch(rows,true);ck(b.length===3&&b[0].branchAvailable&&b[1].branchAvailable===false&&b[2].id==='proc-cancel','trial branch console and cancel');
 const b2=branch(rows,false);ck(b2.length===5&&b2.some(x=>x.id==='scope-back')&&b2.some(x=>x.id==='exit')&&b2.some(x=>x.id==='branch-settings'),'normal branch console with recovery');
 const view=helper('function nextPatientView(','function branchPageVisible(','nextPatientView');ck(view('external')==='transparent','patient transparent');ck(view('transparent')==='external','patient external');ck(view(undefined)==='external','invalid view recovery');
 const branchVisible=helper('function branchPageVisible(','function clinicalBranchActions(','branchPageVisible');ck(branchVisible(true,false,false),'default junction page');ck(!branchVisible(true,true,false),'manual input recovery page');ck(branchVisible(true,true,true),'trial protects branch page');ck(!branchVisible(false,true,false),'outside junction');
 const video=helper('function trialVideoReady(','function referenceVideoReady(','monitorPresentation');
 ck(video('live',true,1,false).imageVisible&&video('live',true,1,false).insertionAllowed,'fresh video');
 const stale=video('live',false,300,false);ck(stale.imageVisible&&stale.stale&&!stale.insertionAllowed,'stale successful frame explicitly paused');
 ck(!video('unavailable',false,300,false).imageVisible&&!video('unavailable',false,300,false).insertionAllowed,'failed render no valid frame claim');
 ck(!video('not-started',false,null,false).imageVisible,'no image before first render');ck(!video('live',true,1,true).imageVisible,'native image exclusivity');
 const ins=root.PulmoXRBronchoscopyStation,sp=root.PulmoXRSpatialExperience,patient=root.PulmoXRPatient,tower=root.PulmoXRProcedureTower;
 for(const focus of [false,true])for(const reading of [false,true])for(const ebus of [false,true])for(const console of [true,false]){
 const slots=ins.clinicalSlots({focus,reading});const q=sp.procedureAudit(slots,['monitor',console?'console':'rail',...(ebus?['ebus']:[])]);ck(q.layoutClear&&q.conflicts.length===0,'clinical lane '+[focus,reading,ebus,console]);}
 for(const f of [[0,0,-1],[1,0,0],[0,0,1],[-1,0,0]])for(const height of [1.20,1.65]){
 const h=[0,height,0],p=patient.placement({head:h,forward:f,floor:0}),q=patient.toLocal(p,h),w=patient.toWorld(p,q);
 ck(patient.operatorZone(p,h).allowed&&Math.abs(q[0])<1e-8&&q[1]>.6,'head-end zone');
 ck(Math.hypot(...w.map((x,i)=>x-h[i]))<1e-8,'bed transform round trip');
 const m=patient.toWorld(p,patient.dimensions.mouthLocal);ck(Math.hypot(m[0],m[2])<.6,'mouth near operator');
 const slot=ins.clinicalSlots().monitor,R=[-f[2],0,f[0]],screen=h.map((x,i)=>x+f[i]*slot.depth+R[i]*slot.right+(i===1?slot.y:0)),normal=h.map((x,i)=>x-screen[i]);ck(Boolean(tower.supportPose({screen,normal,scale:slot.scale,floor:0,room:[0,0,0],head:h,patient:p})),'cart support at authored anchor');
 }
 ck(source.includes("handRayFresh[i]=true;const h=handRayObjects[i]")&&source.includes("rayFrom(i,'controller')"),'separate hand and controller rays');
 ck(source.includes("const toolNear=nearInstrumentIntent")&&source.includes("||toolNear||"),'local instrument priority');
 ck(source.includes("if(mode==='procedure'&&xrPresentation==='vr')guidePlane.visible=false;"),'legacy lower guide suppressed');
 ck(source.includes("procedureAnchor?.head||head"),'fixed equipment support anchor');
 ck(source.includes("handProcedure||!referenceVideoReady()||!procedureInputFacts().controllersReady"),'controller commands blocked during hand mode or loss');
 ck(source.includes("if(mode==='procedure'&&handProcedure&&source==='controller')return false"),'exclusive scope ownership');
 ck(source.includes("procedureInputPreference='auto'")&&source.includes("handSteeringMode='wrist'"),'auto and pinch default');
 ck(source.includes("if(previousMode!==next&&xrPresentation==='vr'&&active&&viewerValid&&!patientReturn){enterPatientStation()"),'patient station requested on entry');
 return count;
}
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const root=vm.createContext({});
for(const f of ["spatial-experience.js","bronchoscopy-station.js","reference-patient.js","procedure-tower.js","live-endoscopy-video.js","session-health.js"]){vm.runInContext(fs.readFileSync(path.join(__dirname,'..','experimental','xr',f),'utf8'),root,{filename:f});}
const source=fs.readFileSync(path.join(__dirname,'..','experimental','xr','procedural-immersive.js'),'utf8');console.log('PASS clinical XR: '+run(source,root)+' checks');
