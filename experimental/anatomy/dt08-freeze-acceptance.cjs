#!/usr/bin/env node
'use strict';
// Local acceptance: all engine fixtures listed explicitly, including the dense offline case.
const {spawnSync}=require('node:child_process'),path=require('node:path');
const cases=['draft-test.cjs','segmentation-advanced-test.cjs','segmentation-mesh-test.cjs','segmentation-graph-test.cjs','segmentation-topology-test.cjs','segmentation-network-test.cjs','segmentation-revisions-test.cjs','dt08-reference-anatomy-test.mjs','dt08-living-test.mjs','dt08-native-twin-test.cjs','dt08-verification-test.cjs','dt08-mesh-contact-test.cjs','dt08-a52-b1-test.cjs','dt08-a53-b2-test.cjs','dt08-a54-b3-test.cjs','dt08-a55-b4-test.cjs','dt08-a55-dense-tile-test.cjs','dt08-a56-b41-test.cjs','dt08-a56b-b42-test.cjs','dt08-a57-integration-test.cjs','dt08-b43-playback-test.cjs'];
const start=Date.now(),rows=[];
for(const name of cases){const t=Date.now(),p=spawnSync(process.execPath,[path.join(__dirname,name)],{stdio:'inherit',timeout:240000});const pass=p.status===0;rows.push({name,pass,elapsed_s:(Date.now()-t)/1000,status:p.status,signal:p.signal,error:p.error?.message??null});console.log('FREEZE_TEST',JSON.stringify(rows.at(-1)));}
const passed=rows.filter(r=>r.pass).length;console.log('FREEZE_ACCEPTANCE',JSON.stringify({passed,total:rows.length,elapsed_s:(Date.now()-start)/1000,results:rows}));if(passed!==rows.length)process.exitCode=1;
