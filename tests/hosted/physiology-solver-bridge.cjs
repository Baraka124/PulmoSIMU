/* Engineering fixture bridge. Does not publish patient or public subject data. */
const fs=require('node:fs'),crypto=require('node:crypto'),assert=require('node:assert/strict');
async function main(){
await import('../../experimental/anatomy/hosted-physiology-import.js');
await import('../../experimental/anatomy/hosted-physiology-analysis.js');
await import('../../experimental/anatomy/hosted-physiology-comparison.js');
const P=globalThis.PulmoMeasuredPhysiology,A=globalThis.PulmoMeasuredAnalysis,C=globalThis.PulmoMeasuredComparison;
const hash=x=>crypto.createHash('sha256').update(x).digest('hex');
const [mode,dir,original]=process.argv.slice(2);
if(mode==='prepare'){
  // Manufactured periodic triangular flow, no real respiratory data.
  const rows=['Time,Pressure,Flow,V_tidal,InspInd,Chest,Abd'];
  for(let i=0;i<=400;i++){const j=i%100,q=j<25?j*.008:j<75?.2-(j-25)*.008:-.2+(j-75)*.008;rows.push([10+i*.01,0,q,0,'',900,800].join(','));}
  const bytes=original?fs.readFileSync(original):Buffer.from(rows.join('\n'));
  assert.ok(bytes.length<=P.maxBytes,'Source exceeds importer byte budget');
  const csv=new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(bytes),r=P.parse(csv),a=A.analyze(r,original?{}:{thresholdLS:.02,minPhaseS:.1});
  // Select a later threshold candidate to avoid a recording-edge partial phase.
  assert.ok(a.cycles.length>=2,'Need at least two continuous candidate cycles');
  const c=a.cycles[1],b=A.prepare(r,{startIndex:c.startIndex,endIndex:c.endIndex,maxSamples:original?201:51,sourceSha256:hash(bytes)});
  const draft=A.draft(b,0);assert.equal(draft.operator_parameters_attested,false);
  assert.deepEqual(draft.pressure_waveforms_Pa,{});assert.ok(Math.abs(b.volumeResidualM3)<1e-14);
  if(!original)fs.writeFileSync(dir+'/fixture.csv',bytes);
  fs.writeFileSync(dir+'/boundary.json',JSON.stringify(b));fs.writeFileSync(dir+'/draft.json',JSON.stringify(draft));
  fs.writeFileSync(dir+'/source-summary.json',JSON.stringify({classification:original?'OPERATOR_SUPPLIED_PROCESSED_RECORDING_UNVERIFIED':'MANUFACTURED_TEST',sourceSha256:hash(bytes),nativeSamples:r.sampleCount,durationS:r.durationS,estimatedSampleRateHz:r.estimatedSampleRateHz,analysisSettings:a.settings,candidateCycles:a.completeCycles,selectedCycle:c},null,2));
  console.log('PASS CSV → native analysis → volume-conserving SI boundary → unattested draft');
}else if(mode==='review'){
  const bytes=fs.readFileSync(original||dir+'/fixture.csv'),raw=fs.readFileSync(dir+'/result/transient-trace.json','utf8'),b=JSON.parse(fs.readFileSync(dir+'/boundary.json')),model=JSON.parse(raw);
  assert.equal(hash(bytes),b.sourceSha256,'Source changed between stages');
  const source=P.parse(new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(bytes)),parsed=C.trace(model);assert.equal(parsed.edges[0].id,0);assert.equal(parsed.stride,1);
  // An edge with all input flow forced through it verifies transport and
  // signs, not independent predictive accuracy. Compare to the real trace
  // at original native timestamps; interval means are not point samples.
  const maxGapS=original?Math.max(...model.times_s.slice(1).map((t,i)=>t-model.times_s[i]))+1e-9:.05;
  const result=C.compare(source,model,{edgeId:0,sourceStartS:b.sourceTimeS[0],flowSign:1,maxGapS,sourceSha256:hash(bytes),modelSha256:hash(raw),attested:true});
  assert.ok(result.metrics.samples>=3);if(!original){assert.ok(result.metrics.samples>=90);assert.ok(result.metrics.rmseM3S<1e-5);}assert.equal(result.independentValidation,false);assert.equal(result.modelPublicationVerified,false);
  assert.ok(result.metrics.outside>0);assert.ok(result.rows.every(x=>Number.isFinite(x.residualM3S)));
  const summary={classification:original?'ORIGINAL_RECORDING_ASSUMED_BENCHMARK_DEPENDENT_COMPARISON_NOT_VALIDATION':'MANUFACTURED_DEPENDENT_TRANSPORT_TEST_NOT_VALIDATION',nativeSamples:source.sampleCount,solverSamples:model.times_s.length,comparison:result.metrics,sourceSha256:result.sourceSha256,traceSha256:result.modelSha256,clinicalValidated:false};
  fs.writeFileSync(dir+'/comparison-summary.json',JSON.stringify(summary,null,2));console.log(JSON.stringify(summary,null,2));
}else throw Error('Expected prepare or review');
}
main().catch(e=>{console.error(e.message);process.exitCode=1;});
