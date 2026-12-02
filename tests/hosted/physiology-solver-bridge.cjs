/* Engineering fixture bridge. Does not publish patient or public subject data. */
const fs=require('node:fs'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const P=require('../../experimental/anatomy/hosted-physiology-import.js');
const A=require('../../experimental/anatomy/hosted-physiology-analysis.js');
require('../../experimental/anatomy/hosted-physiology-comparison.js');
const C=globalThis.PulmoMeasuredComparison;
const hash=x=>crypto.createHash('sha256').update(x).digest('hex');
const [mode,dir]=process.argv.slice(2);
if(mode==='prepare'){
  // Manufactured periodic triangular flow, no real respiratory data.
  const rows=['Time,Pressure,Flow,V_tidal,InspInd,Chest,Abd'];
  for(let i=0;i<=400;i++){const j=i%100,q=j<25?j*.008:j<75?.2-(j-25)*.008:-.2+(j-75)*.008;rows.push([10+i*.01,0,q,0,'',900,800].join(','));}
  const csv=rows.join('\n'),r=P.parse(csv),a=A.analyze(r,{thresholdLS:.02,minPhaseS:.1});
  assert.ok(a.cycles.length>=2);
  const c=a.cycles[1],b=A.prepare(r,{startIndex:c.startIndex,endIndex:c.endIndex,maxSamples:51,sourceSha256:hash(csv)});
  const draft=A.draft(b,0);assert.equal(draft.operator_parameters_attested,false);
  assert.deepEqual(draft.pressure_waveforms_Pa,{});assert.ok(Math.abs(b.volumeResidualM3)<1e-14);
  fs.writeFileSync(dir+'/fixture.csv',csv);fs.writeFileSync(dir+'/boundary.json',JSON.stringify(b));fs.writeFileSync(dir+'/draft.json',JSON.stringify(draft));
  console.log('PASS CSV → native analysis → volume-conserving SI boundary → unattested draft');
}else if(mode==='review'){
  const csv=fs.readFileSync(dir+'/fixture.csv','utf8'),raw=fs.readFileSync(dir+'/result/transient-trace.json','utf8'),b=JSON.parse(fs.readFileSync(dir+'/boundary.json')),model=JSON.parse(raw);
  const source=P.parse(csv),parsed=C.trace(model);assert.equal(parsed.edges[0].id,0);assert.equal(parsed.stride,1);
  // An edge with all input flow forced through it verifies transport and
  // signs, not independent predictive accuracy. Compare to the real trace
  // at original native timestamps; interval means are not point samples.
  const result=C.compare(source,model,{edgeId:0,sourceStartS:b.sourceTimeS[0],flowSign:1,maxGapS:.05,sourceSha256:hash(csv),modelSha256:hash(raw),attested:true});
  assert.ok(result.metrics.samples>=90);assert.ok(result.metrics.rmseM3S<1e-5);assert.equal(result.independentValidation,false);assert.equal(result.modelPublicationVerified,false);
  assert.ok(result.metrics.outside>0);assert.ok(result.rows.every(x=>Number.isFinite(x.residualM3S)));
  console.log(JSON.stringify({classification:'MANUFACTURED_DEPENDENT_TRANSPORT_TEST_NOT_VALIDATION',nativeSamples:source.sampleCount,solverSamples:model.times_s.length,comparison:result.metrics,sourceSha256:result.sourceSha256,traceSha256:result.modelSha256},null,2));
}else throw Error('Expected prepare or review');
