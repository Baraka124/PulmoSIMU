// Private command-line equivalent of the local browser inspector.
// Usage: node dt08-extract.mjs receipt.json ct.nii[.gz] [lobes.nii[.gz]] > anatomy.json
import {stat,readFile} from 'node:fs/promises';
import {inspectSource} from './dt08-anatomy.mjs';
async function bounded(path,limit){
 const m=await stat(path);if(!m.isFile()||m.size>limit)throw Error('Local input exceeds file budget');
 return readFile(path);
}
try{
 const [receipt,ct,labels]=process.argv.slice(2);
 if(!receipt||!ct||process.argv.length>5)throw Error('Usage: dt08-extract.mjs receipt.json ct.nii[.gz] [lobes.nii[.gz]]');
 const manifest=JSON.parse(await bounded(receipt,64*1024));
 const buffer=async path=>Uint8Array.from(await bounded(path,256*1024*1024)).buffer;
 const report=await inspectSource({manifest,ct:await buffer(ct),labels:labels?await buffer(labels):null});
 console.log(JSON.stringify(report,null,2));
}catch(e){console.error('Withheld: '+e.message);process.exitCode=1}
