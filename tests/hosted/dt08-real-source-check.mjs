// Authorized local file only; print no voxel values or private paths.
import {readFile} from 'node:fs/promises';
import {inspectSource} from '../../experimental/anatomy/dt08-anatomy.mjs';
import assert from 'node:assert/strict';
const raw=await readFile(process.argv[2]);
const r=await inspectSource({ct:Uint8Array.from(raw).buffer,manifest:{
 schema:'pulmo.dt08-input/1',ct_sha256:'5b234ac92a9a5d58d15f3f43144d31612d10ff6e60777d8c273cd52b36b13087',
 lobes_sha256:null,acquisition_phase:'UNKNOWN'}});
assert.equal(r.state,'SOURCE_VERIFIED_MASK_MISSING');
assert.deepEqual(r.grid.shape,[512,512,150]);assert.equal(r.lobar,null);
console.log(JSON.stringify({state:r.state,source_hash_match:true,shape:r.grid.shape,spacing_mm:r.grid.spacing_mm,voxel_volume_ml:r.grid.voxel_volume_ml,acquisition_phase:r.acquisition_phase},null,2));
