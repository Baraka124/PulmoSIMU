import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const read=file=>readFileSync(new URL('../../'+file,import.meta.url),'utf8');
const studio=read('studio.html');
const main=read('index.html');
const gateway=read('quest-short/index.html');
const routing=JSON.parse(read('vercel.json'));
const originalXR=read('experimental/xr/procedural-immersive.js');
const legacy=read('experimental/vr.html');

test('one canonical root launcher reaches the original procedural engine',()=>{
 assert.ok(studio.includes("src:'./index.html?entry=vr'"));
 assert.ok(studio.includes("new URL('./index.html?entry=vr'"));
 assert.ok(!studio.includes("src:'./experimental/vr.html'"));
 assert.ok(gateway.includes('Computational respiratory medicine')&&gateway.includes('Respiratory laboratory')&&gateway.includes('Immersive VR')&&gateway.includes('href="/experimental/anatomy-reference.html"'));
 assert.ok(gateway.includes('hold trigger or grip'));
 assert.ok(gateway.includes('href="../index.html?entry=vr'));
 assert.ok(gateway.includes('href="../index.html?entry=mr'));
 assert.ok(!gateway.includes('XR09-UNIFIED'));
 assert.ok(!gateway.includes('interaction=XR14'));
 assert.ok(!gateway.includes('experimental/vr.html'));
 assert.ok(routing.routes.some(x=>x.src==='^/$'&&x.dest==='/quest-short/index.html'));
 assert.ok(routing.routes.some(x=>x.src==='^/quest-short/?$'&&x.headers?.Location==='/'));
 assert.ok(routing.routes.some(x=>x.src==='^/(quest|quest4)\\.html$'&&x.headers?.Location==='/'));
 assert.ok(legacy.includes('XR-06'),'Historical archived experiment remains source-preserved');
});
test('procedural origin owns one scene plus shared R3 reduced-order solver',()=>{
 assert.ok(main.includes('window.PulmoImmersiveXR?.install('));
 assert.ok(main.includes('loadXRReferencePhysics()'));
 assert.ok(main.includes("reference-physics.js"));
 assert.ok(originalXR.includes('global.PulmoXRReferencePhysics.step(dt)'));
 assert.ok(originalXR.includes("getMeshMode()==='reference'"));
 assert.ok(!originalXR.includes("new THREE.CatmullRomCurve3("));
});
test('XR source context cannot quietly redefine real procedure or patient state',()=>{
 assert.ok(main.includes('window.pulmoActiveReferenceRegion'));
 assert.ok(main.includes("value.channel!=='pulmosimu.reference-focus.v1'"));
 assert.ok(main.includes("getReferenceFocus:()=>meshMode==='reference'"));
 assert.ok(!main.includes('const PATIENT_F='));
 assert.ok(main.includes('if(!child.material)child.material=neutralFallback'));
});

test('immersive XR never uses decorative desktop breathing as physical deformation',()=>{
 assert.ok(main.includes('const illustrativeTime=0;'));
 assert.ok(main.includes('lungMats.forEach(m=>{m.uniforms.uT.value=illustrativeTime;m.uniforms.uBreath.value=illustrativeTime;});'));
 assert.ok(main.includes('// Stable source geometry: no invented pulsation/deformation in XR.'));
 assert.ok(main.includes('rUpperL.scale.setScalar(1);rMidL.scale.setScalar(1);'));
});
