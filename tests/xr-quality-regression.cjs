'use strict';
// Executes authored helpers, not a stereo compositor or physical headset.
function run(root){let n=0;function ck(x,label){n++;if(!x)throw Error('FAIL '+label);}
for(const layout of ['stacked','side','focus'])for(const focus of [false,true])for(const reading of [false,true]){const slots=root.PulmoXRBronchoscopyStation.procedureSlots({layout,focus,reading});const a=root.PulmoXRSpatialExperience.procedureAudit(slots);ck(a.layoutClear&&a.conflicts.length===0,'procedure angular layout '+layout+'/'+focus+'/'+reading);}
const v=root.PulmoXRLiveVideo.create();ck(!v.snapshot(0).fresh,'no frame');v.record(100);ck(v.snapshot(350).fresh,'freshness boundary');ck(!v.snapshot(351).fresh,'stale frame');v.reset();ck(!v.snapshot(352).fresh,'reset video');v.record(400);v.record(450);ck(v.snapshot(450).sourceFps===20,'offscreen rate');
let now=0;const h=root.PulmoXRSessionHealth.createSessionHealth({clock:()=>now,capacity:10});h.begin(72);h.startFrame(0);now=6;h.endFrame({renderMs:3,monitorMs:2});h.startFrame(30);now=12;h.endFrame({poseAvailable:false});h.event('handTrackingLost');const s=h.end();ck(s.framesObserved===2&&s.viewerPoseMissingFrames===1,'session tracking observations');ck(s.intervalsOver1Point5Budgets===1&&s.callbackCpu.samples===2,'CPU timing observations');ck(s.trackingAndMonitorEvents.handTrackingLost===1&&!s.active,'end session evidence');return n;}
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const root=vm.createContext({});
for(const f of ["spatial-experience.js","bronchoscopy-station.js","live-endoscopy-video.js","session-health.js"]){vm.runInContext(fs.readFileSync(path.join(__dirname,'..','experimental','xr',f),'utf8'),root,{filename:f});}
console.log('PASS XR layout/video/session quality: '+run(root)+' checks');
