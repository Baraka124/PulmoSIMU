import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import '../xr/immersive-scalar-field.js';
const sha='a'.repeat(64),mh='b'.repeat(64);
const meta={source_sha256:sha,combined_structure_names:['RUL'],model_from_ras_mm:[[.001,0,0,-.02],[0,0,.001,0],[0,-.001,0,0],[0,0,0,1]]};
const data={schema:'pulmo.immersive-scalar-field/1',ct_sha256:sha,mask_raw_sha256:mh,mask_file_sha256:mh,experiment_sha256:sha,field_sha256:sha,structure:'RUL',quantity:'displacement',unit:'mm',positions_RAS_mm:[[20,30,40],[30,40,50]],values:[1,2],range:[0,2],clinical_navigation_allowed:false};
test('binds scalar coordinates to same CT and exact raw binary mask',()=>{
 const p=globalThis.PulmoImmersiveScalarField.validate(data,meta,{RUL:mh});
 assert.deepEqual(p[0],[0,.04,-.03]);assert.ok(Math.abs(p[1][0]-.01)<1e-12);
 assert.throws(()=>globalThis.PulmoImmersiveScalarField.validate(data,meta,{RUL:sha}));
 assert.throws(()=>globalThis.PulmoImmersiveScalarField.validate({...data,unit:'Pa'},meta,{RUL:mh}));
 assert.throws(()=>globalThis.PulmoImmersiveScalarField.validate({...data,values:[1,3]},meta,{RUL:mh}));
});
test('source XR dissection and field controls share existing scene and restore CT configuration',()=>{
 const js=readFileSync(new URL('../xr/procedural-immersive.js',import.meta.url),'utf8');
 const html=readFileSync(new URL('../../index.html',import.meta.url),'utf8');
 assert.match(js,/sourceInspectionParts\(\)/);
 assert.match(js,/mesh\.parent\.matrixWorld\)\.invert\(\)/);
 assert.match(js,/if\(inspectMode\)setInspection\(false\);\s*try\{\s*if\(!ctSpatial\)/);
 assert.match(html,/PulmoImmersiveScalarField\.attach/);
 assert.match(js,/patientData\.fieldOverlay\.toggle\(\)/);
});
