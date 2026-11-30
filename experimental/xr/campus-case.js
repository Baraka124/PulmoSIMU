/* INT01: read-only campus projection of the existing study-package contract.
 * No authentication, storage, patient data, or procedure activation.
 */
(function(root){"use strict";
function describe(study,assets,manifest){
 const api=root.PulmoReferencePackage;
 if(!api)throw Error("Study package validator unavailable");
 const inventory=api.plan(study,assets);
 api.manifest(study,inventory,manifest);
 const multi=api.isMulti(inventory);
 const paths=api.pathsFor(inventory,"immersive");
 const present=k=>Object.hasOwn(inventory,k);
 const graph=present(multi?"structures/airway_lumen/mask/airway-skeleton.json":"airway-mask/airway-skeleton.json");
 const structures=multi?manifest.available_structures.slice():["airway_lumen"];
 return Object.freeze({
  schema:"pulmo.campus-case-view/1",studyId:study.id,version:1,
  sourceSha256:inventory["source.nii"].sha256,
  packageSchema:manifest.schema,sourceKind:"public_reference",
  inventoryMatched:true,artifactBytesVerified:false,authorizationVerified:false,
  clinicalValidated:false,structures:Object.freeze(structures),
  anatomy:Object.freeze({status:"INVENTORY_AVAILABLE",paths:Object.freeze(paths.slice()),usable:false}),
  physiology:Object.freeze({status:"CASE_MODEL_NOT_CONNECTED",usable:false}),
  engineering:Object.freeze({status:"CASE_MECHANICS_NOT_CONNECTED",usable:false}),
  intervention:Object.freeze({status:"CT_PROCEDURE_BLOCKED",graphListed:graph,usable:false}),
  referenceProcedureSeparate:true
 });
}
root.PulmoCampusCase=Object.freeze({describe});
if(typeof module!=="undefined")module.exports=root.PulmoCampusCase;
})(globalThis);
