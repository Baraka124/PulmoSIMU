import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const launcher=readFileSync(new URL('../../quest-short/index.html',import.meta.url),'utf8');
const active=launcher.split('<dialog')[0];
const commandHref=id=>[...active.matchAll(/<a\b[^>]*class="launch-command"[^>]*>/g)].map(m=>m[0]).find(tag=>tag.includes(`id="${id}"`))?.match(/\bhref="([^"]+)"/)?.[1];
test('workstation launcher exposes two immersive choices and separate research destinations',()=>{
 assert.match(active,/<nav class="navigator" aria-label="Workspaces">/);
 assert.equal((active.match(/class="launch-command"/g)||[]).length,11);
 assert.match(active,/Respiratory laboratory/);
 assert.match(active,/experimental\/physiology-workstation\.html/);
 assert.match(active,/Immersive VR/);
 assert.match(active,/experimental\/hosted-workstation\.html/);
 assert.match(active,/Mixed reality/);
 assert.equal(commandHref('r3-anatomy-launch'),'/experimental/anatomy-reference.html');
 assert.match(active,/id="library-launch"/);assert.match(active,/id="hosted-launch"/);assert.match(active,/id="vr-launch"/);
 assert.ok(!active.includes('not verified tabletop anchoring'));
 assert.match(launcher,/<dialog id="help-dialog" aria-labelledby="help-title">/);
 assert.match(launcher,/help\.showModal\(\)/);
});
test('Quest launch URLs stay on canonical original-engine VR and feature-gated MR entry',()=>{
 const links=['vr-launch','mr-launch'].map(commandHref);
 assert.equal(links.length,2);
 const urls=links.map(x=>new URL(x,'https://current-deployment.example/quest-short/'));
 assert.ok(links.every(x=>x.startsWith('../index.html?entry=')));
 for(const u of urls){assert.equal(u.hostname,'current-deployment.example');assert.equal(u.pathname,'/index.html');assert.equal(u.searchParams.get('release'),null);assert.equal(u.searchParams.get('interaction'),null);}
 assert.equal(urls[0].searchParams.get('entry'),'vr');
 assert.equal(urls[1].searchParams.get('entry'),'mr');
 assert.match(launcher,/grayscale/i);
 assert.match(launcher,/Quest hardware anchoring and drift are not yet tested/);
 assert.match(launcher,/MR PLACEMENT provides REPOSITION/);
 assert.ok(!launcher.includes('experimental/vr.html'));
});
test('Quest entry remains responsive, accessible and restrained',()=>{
 assert.match(launcher,/<meta name="viewport"/);
 assert.match(launcher,/@media\(max-width:720px\)/);
 assert.match(launcher,/@media\(prefers-reduced-motion:reduce\)/);
 assert.match(launcher,/focus-visible/);
 assert.match(launcher,/aria-label="Workspaces"/);
 assert.match(launcher,/aria-describedby="vr-capability"/);
 assert.match(launcher,/aria-describedby="mr-capability"/);
 assert.match(launcher,/registration unverified/);
 assert.match(launcher,/id="desktop-launch"/);
 assert.doesNotMatch(launcher,/XR09-UNIFIED|interaction=XR14/);
});
test('Desktop entry never depends on Quest or camera permissions',()=>{
 assert.equal(commandHref('desktop-launch'),'../index.html?entry=desktop');
 const main=readFileSync(new URL('../../index.html',import.meta.url),'utf8');
 assert.match(main,/function openDesktopWorkstation\(\{requestCamera=true\}=\{\}\)/);
 assert.match(main,/if\(!requestCamera\)/);
 assert.match(main,/const entryMode=new URLSearchParams\(location.search\).get\('entry'\)/);
 assert.ok(main.includes("['desktop','vr','mr'].includes(entryMode)"));
 assert.ok(main.includes("openDesktopWorkstation({requestCamera:false})"));
});
