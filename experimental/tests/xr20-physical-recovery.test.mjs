import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
const html=readFileSync(new URL('../../index.html',import.meta.url),'utf8');
const xr=readFileSync(new URL('../xr/procedural-immersive.js',import.meta.url),'utf8');
test('actual original advance and branch clearance evaluate the declared diameter',()=>{
 // Manufactured continuous reference curves. Use the actual clearance, swept
 // envelope certificate, motion and junction engines, not permissive stubs.
 const root={},context={window:root};context.globalThis=root;
 for(const n of ['registered-geometry','reference-envelope','reference-motion','junction-navigation'])runInNewContext(readFileSync(new URL('../xr/'+n+'.js',import.meta.url),'utf8'),context);
 const start=html.indexOf('function junctionChoices(){'),end=html.indexOf('for(const [i,id] of ["bsl-l","bsl-r","bsl-third"].entries())document',start);
 assert.ok(start>=0&&end>start,'Original motion and junction functions must be found');
 const code=html.slice(start,end);
 const point=x=>({x,y:0,z:0,distanceTo(p){return Math.hypot(x-p.x,p.y,p.z);}});
 const curve=x=>({getLength:()=>1,getLengths:n=>Array.from({length:n+1},(_,i)=>i/n),getPoint:t=>point(x+t)});
 const scope={segId:0,t:.1,velocity:1,history:[],atBranch:false};
 const ctx={scope,SEG_MAP:{0:{id:0,name:'Parent fixture',r0:.098,r1:.09,children:[1]},1:{id:1,name:'Child fixture',r0:.08,r1:.06,children:[]}},pathCurves:{0:curve(0),1:curve(1)},scopeDiamMm:3.8,mmPerUnit:100,meshMode:'reference',window:root,referenceEnvelope:()=>p=>Math.hypot(p[0]-Math.max(0,Math.min(2,p[0])),p[1],p[2])-.1,referenceOpticalBasis:()=>({direction:{toArray:()=>[1,0,0]}}),transportTo(id,t){scope.segId=id;scope.t=t;},updateScope(){},showToast(){},document:{getElementById:()=>null},console};
 runInNewContext(code+';advance(.1);',ctx);
 assert.ok(scope.t>.1,'Actual certified reference advancement must occur');
 assert.equal(scope.motionEvidence.blocked,false);
 const t=scope.t;ctx.scopeDiamMm=30;
 runInNewContext(code+';advance(.1);',ctx);
 assert.equal(scope.t,t);assert.equal(scope.motionEvidence.reason,'NOMINAL_DIAMETER_LIMIT');
 scope.t=.98;ctx.scopeDiamMm=3.8;runInNewContext(code+';advance(.1);',ctx);
 assert.equal(scope.t,1);assert.equal(scope.atBranch,true);
 ctx.scopeDiamMm=17;runInNewContext(code+';enterBranch(0);',ctx);
 assert.equal(scope.segId,0);assert.equal(scope.history.length,0);
 ctx.scopeDiamMm=3.8;runInNewContext(code+';enterBranch(0);',ctx);
 assert.equal(scope.segId,1);assert.equal(scope.t,0);assert.equal(scope.history.length,1);assert.equal(scope.atBranch,false);
});
test('XR20 retains reachable interaction and explicit fallback routes',()=>{
 for(const s of ["function frameGroup(distance=.76,width=.52)","confirmOrManualMR()","scope-forward","scope-back","nativeLayersOptIn=false","instrument.inputAxis","floorGranted","if(!directHandCapture[i]&&pressed&&!handPinched[i]&&handNeutral[i])","updateHandVisual(i,source,frame,space)","ctx.getMRHiddenObjects?.()"])assert.ok(xr.includes(s),s);
});
