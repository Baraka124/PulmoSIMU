/* Local verification of an authorized historical source. Never upload the volume. */
const assert=require('node:assert/strict'),fs=require('node:fs'),crypto=require('node:crypto'),{performance}=require('node:perf_hooks'),path=require('node:path');
(async()=>{
 const file=process.argv[2];if(!file)throw Error('Provide authorized local uncompressed CT path');
 const manifest=JSON.parse(fs.readFileSync(path.join(__dirname,'../../experimental/data/nlst-a1/a31-study-manifest.json'),'utf8'));
 await import('../../experimental/anatomy/nifti-source.js');
 const t=performance.now(),b=fs.readFileSync(file),sha=crypto.createHash('sha256').update(b).digest('hex'),hash_ms=performance.now()-t;
 assert.equal(sha,manifest.source_sha256,'Source bytes differ from recorded historical source');
 const ab=b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),reader=globalThis.PulmoNiftiSource;
 const t0=performance.now(),v=reader.readNifti(ab),header_ms=performance.now()-t0;
 assert.equal(reader.matchQA(v,manifest).valid,true);assert.deepEqual(v.dims,manifest.source_shape_vox);
 assert.deepEqual(v.spacing,manifest.spacing_mm);assert.equal(v.spatialUnit,2);assert.equal(v.slope,manifest.HU_stored_slope);assert.equal(v.intercept,manifest.HU_stored_intercept);
 const d=new DataView(ab),off=d.getFloat32(108,v.littleEndian),raw=v.datatype===4?'getInt16':v.datatype===512?'getUint16':null;assert.ok(raw,'Independent check only supports 16-bit CT');
 const [nx,ny,nz]=v.dims;let sampled=0;const t1=performance.now();
 // Every slice; five by five distinct I/J positions. Independent flat byte address.
 for(let k=0;k<nz;k++)for(const j of [0,127,255,383,ny-1])for(const i of [0,127,255,383,nx-1]){
   const expect=d[raw](off+2*(i+nx*j+nx*ny*k),v.littleEndian)*manifest.HU_stored_slope+manifest.HU_stored_intercept;
   assert.equal(v.voxel(i,j,k),expect);assert.ok(Number.isFinite(expect));sampled++;
 }
 const sample_ms=performance.now()-t1;const check=reader.matchQA(v,{...manifest,source_shape_vox:[nx,ny,nz+1]});assert.equal(check.valid,false);assert.throws(()=>reader.readNifti(ab.slice(0,352)),/truncated/);
 console.log(JSON.stringify({schema:'pulmo.qa05.real-source/1',scope:'LOCAL_HISTORICAL_CT_HEADER_AND_BYTE_SAMPLING_ONLY',source_sha256:sha,source_bytes:b.byteLength,shape:v.dims,spacing_mm:v.spacing,sform_matches_manifest:true,scalar_calibration_matches_manifest:true,hash_and_file_read_ms:hash_ms,header_parse_ms:header_ms,independently_checked_voxel_values:sampled,sample_check_ms:sample_ms,negative_controls:['mismatching manifest geometry rejected','truncated voxel payload rejected'],clinical_validated:false,segmentation_validated:false,live_case_authenticated:false,status:'PASS_SOURCE_INTEGRITY_ONLY'},null,2));
})().catch(e=>{console.error(e.message);process.exitCode=1;});
