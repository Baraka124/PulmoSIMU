const {test,before}=require('node:test'),assert=require('node:assert/strict');
const {fixture}=require('./dt08-hosted-source-fixture.cjs');
let D;
before(async()=>{D=await import('../../experimental/anatomy/dt08-hosted-source.mjs')});
const bytes=x=>Uint8Array.from(x).buffer;
test('published provider labels independently replay exact native metrics and distinguish unavailable network',async()=>{
 const f=fixture(),p=D.prepareProviderEvidence(f),r=await D.verifyProviderLabels(p,bytes(f.files[f.label.name]));
 assert.equal(r.state,'NATIVE_LOBES_REVIEW_PENDING');
 assert.equal(r.source_verification,'HOSTED_NORMALIZED_GRID_RECEIPT_MATCH_LABEL_BYTES_RECOUNTED');
 assert.deepEqual(r.lobar.lobes.map(r=>r.voxel_count),[2,3,4,5,6]);
 assert.ok(Math.abs(r.lobar.total_labeled_volume_ml-.48)<1e-10);
 assert.equal(r.network_sources.vein.state,'SOURCE_UNAVAILABLE');assert.equal(r.network_sources.artery.state,'PUBLISHED_SOURCE_AVAILABLE');
 assert.equal(r.network_graph.sha256,f.graph.sha256);assert.equal(r.publication.atlas_quality_sha256,f.atlasMeta.sha256);
 assert.equal(r.clinical_validated,false);assert.equal(r.published_lobar_geometry_replayed,true);
 assert.equal(p.required.length,8);
});
test('withhold wrong normalized CT, stale receipt, atlas, source report, duplicate or absent provider masks',()=>{
 for(const edit of [
  f=>f.ct='c'.repeat(64),f=>f.receipt.request.normalized_sha256='c'.repeat(64),
  f=>f.receipt.assets[f.label.name].sha256='c'.repeat(64),
  f=>f.atlas.sources.lobes.sha256='c'.repeat(64),
  f=>f.atlas.assets['atlas/territories.json'].bytes++,f=>f.morphometry.source_hashes.lobes='c'.repeat(64),
  f=>f.atlas.model_manifest_sha256='c'.repeat(64),f=>f.inventory.push(f.label),
  f=>f.inventory=f.inventory.filter(a=>a.name!==f.label.name),
  f=>f.inventory=f.inventory.filter(a=>a.name!==f.graph.name),
 ]){
  const f=fixture();edit(f);
  assert.throws(()=>D.prepareProviderEvidence(f));
 }
 const f=fixture();f.atlas.assets[f.graph.name].sha256='c'.repeat(64);assert.throws(()=>D.prepareProviderEvidence(f),/Graph publication/);
});
test('withhold tampered raw bytes, changed native grid, or inconsistent published metrics',async()=>{
 for(const edit of [
  f=>f.atlas.voxel_to_ras_mm=f.atlas.voxel_to_ras_mm.map((r,j)=>r.map((v,i)=>j===0&&i===3?v+1:v)),
  f=>f.morphometry.lobar.lobes.LUL.voxel_count++,
  f=>f.territories.lobar_geometry.lobes.LUL.volume_ml=.123,
  f=>f.morphometry.lobar.lobes.RLL.centroid_ras_mm[0]+=1,
  f=>f.territories.lobar_geometry.cross_bilateral_contacts=1,
  f=>f.morphometry.lobar.lobes.RML.components_6=0,
 ]){
  const f=fixture();edit(f);const p=D.prepareProviderEvidence(f);await assert.rejects(D.verifyProviderLabels(p,bytes(f.files[f.label.name])));
 }
 const f=fixture(),p=D.prepareProviderEvidence(f),wrong=bytes(f.files[f.label.name]);new Uint8Array(wrong)[12]^=1;
 await assert.rejects(D.verifyProviderLabels(p,wrong),/byte identity/);
});
test('no receipt membership or same-source mask metadata without unique published artifacts',()=>{
 for(const edit of [
  f=>delete f.receipt.assets['atlas/artery-mask.nii.gz'],f=>f.morphometry.source_hashes.airway='c'.repeat(64),
  f=>f.atlas.sources.artery.path='unrelated.nii.gz',f=>f.inventory=f.inventory.filter(x=>x.name!=='airway.nii.gz')
 ]){
  const f=fixture();edit(f);assert.throws(()=>D.prepareProviderEvidence(f));
 }
});
