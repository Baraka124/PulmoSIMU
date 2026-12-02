/* Verify an original workstation export against the original local CSV.
 * No inferred source authenticity, subject relationship, or upload. */
const fs=require('node:fs'),crypto=require('node:crypto'),assert=require('node:assert/strict');
async function main(){
 await import('./hosted-physiology-import.js');await import('./hosted-physiology-analysis.js');
 const P=globalThis.PulmoMeasuredPhysiology,A=globalThis.PulmoMeasuredAnalysis;
 const [csvPath,exportPath]=process.argv.slice(2);
 if(!csvPath||!exportPath)throw Error('Original CSV and exported measured boundary required');
 if(fs.statSync(csvPath).size>P.maxBytes||fs.statSync(exportPath).size>2000000)throw Error('Input exceeds byte budget');
 const bytes=fs.readFileSync(csvPath),exportBytes=fs.readFileSync(exportPath),hash=x=>crypto.createHash('sha256').update(x).digest('hex');
 if(bytes.length>P.maxBytes||exportBytes.length>2000000)throw Error('Input exceeds byte budget');
 const doc=JSON.parse(exportBytes.toString('utf8')),sha=hash(bytes),b=doc.boundary;
 assert.equal(doc.source?.sha256,sha,'Original CSV identity mismatch');
 assert.equal(b?.sourceSha256,sha,'Boundary source identity mismatch');
 const record=P.parse(new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(bytes));
 const [startIndex,endIndex]=b.sourceIndices;
 // Standard workstation export uses prepare()'s default 201 sample budget.
 const rebuilt=A.prepare(record,{startIndex,endIndex,sourceSha256:sha});
 assert.deepEqual(b,rebuilt,'Boundary differs from canonical workstation calculation');
 process.stdout.write(JSON.stringify({boundary:rebuilt,sourceSha256:sha,exportSha256:hash(exportBytes),nativeSamples:record.sampleCount,sourceAuthenticityVerified:false}));
}
main().catch(e=>{console.error(e.message);process.exitCode=1;});
