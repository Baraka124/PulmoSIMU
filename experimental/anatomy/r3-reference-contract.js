/* R3-01: semantic anatomy and synthetic case contracts. No geometry or clinical authorization. */
(function(root){"use strict";
const VERSION="R3-01.0";
const freeze=x=>{if(x&&typeof x==="object"&&!Object.isFrozen(x)){Object.values(x).forEach(freeze);Object.freeze(x);}return x;};
const lobes={RUL:"Right upper lobe",RML:"Right middle lobe",RLL:"Right lower lobe",LUL:"Left upper lobe",LLL:"Left lower lobe"};
const rows=[
["TR","Trachea",null,null,"root"],["RMB","Right main bronchus","TR",null,"main"],["LMB","Left main bronchus","TR",null,"main"],
["RUL","Right upper lobar bronchus","RMB","RUL","lobar"],["BI","Bronchus intermedius","RMB",null,"intermediate"],
["RML","Right middle lobar bronchus","BI","RML","lobar"],["RLL","Right lower lobar bronchus","BI","RLL","lobar"],["RBASE","Right basal trunk","RLL","RLL","division"],
["LUL","Left upper lobar bronchus","LMB","LUL","lobar"],["LUD","Left upper division","LUL","LUL","division"],["LING","Lingula","LUL","LUL","division"],["LLL","Left lower lobar bronchus","LMB","LLL","lobar"],["LBASE","Left basal trunk","LLL","LLL","division"],
["RB1","Apical","RUL","RUL","segmental"],["RB2","Posterior","RUL","RUL","segmental"],["RB3","Anterior","RUL","RUL","segmental"],["RB4","Lateral","RML","RML","segmental"],["RB5","Medial","RML","RML","segmental"],["RB6","Superior","RLL","RLL","segmental"],["RB7","Medial basal","RBASE","RLL","segmental"],["RB8","Anterior basal","RBASE","RLL","segmental"],["RB9","Lateral basal","RBASE","RLL","segmental"],["RB10","Posterior basal","RBASE","RLL","segmental"],
["LB1+2","Apicoposterior","LUD","LUL","segmental"],["LB3","Anterior","LUD","LUL","segmental"],["LB4","Superior lingular","LING","LUL","segmental"],["LB5","Inferior lingular","LING","LUL","segmental"],["LB6","Superior","LLL","LLL","segmental"],["LB7+8","Anteromedial basal","LBASE","LLL","segmental"],["LB9","Lateral basal","LBASE","LLL","segmental"],["LB10","Posterior basal","LBASE","LLL","segmental"]];
const branches=rows.map(([id,name,parent,lobe,kind])=>({id,name,parent,lobe,kind,geometry:null}));
const expected=branches.filter(x=>x.kind==="segmental").map(x=>x.id);
const stations=[["2R","Right upper paratracheal"],["2L","Left upper paratracheal"],["4R","Right lower paratracheal"],["4L","Left lower paratracheal"],["7","Subcarinal"],["10R","Right hilar"],["10L","Left hilar"],["11R","Right interlobar"],["11L","Left interlobar"]].map(([id,name])=>({id,name,geometry:null,stationBoundaryVerified:false}));
const sources=[
{id:"ANAT",title:"Bronchoscopic anatomy and branching variants",url:"https://litfl.com/bronchoscopic-anatomy/"},
{id:"LOB",title:"Pulmonary lobectomy — bronchial anatomy",url:"https://www.ncbi.nlm.nih.gov/sites/books/NBK553123/"},
{id:"MORPH",title:"ATS/ERS standards for quantitative assessment of lung structure",url:"https://pubmed.ncbi.nlm.nih.gov/20130146/"},
{id:"GEN",title:"Tawhai et al. CT-based geometry and finite element models",url:"https://pubmed.ncbi.nlm.nih.gov/15322064/"},
{id:"NODES",title:"IASLC lymph node map: radiologic atlas and review",url:"https://pmc.ncbi.nlm.nih.gov/articles/PMC4499584/"}];
const cases=[
{id:"CASE-001",title:"Endobronchial lesion",presentation:"Synthetic persistent cough and suspected endobronchial abnormality.",targets:[{id:"T001",kind:"airway-lesion",anchor:"RB3",geometry:null}],objectives:["Inspect airway","Acquire representative material","Reconcile specimens"],researchTruth:{T001:"synthetic lesion; composition not assigned"}},
{id:"CASE-002",title:"Mediastinal lymphadenopathy",presentation:"Synthetic mediastinal abnormalities on imaging.",targets:[{id:"T002A",kind:"node",anchor:"4R",geometry:null},{id:"T002B",kind:"node",anchor:"7",geometry:null}],objectives:["Identify nodal targets","Evaluate specimen adequacy","Reconcile specimens"],researchTruth:{T002A:"synthetic node; composition not assigned",T002B:"synthetic node; composition not assigned"}},
{id:"CASE-003",title:"Peripheral pulmonary nodule",presentation:"Synthetic peripheral pulmonary opacity.",targets:[{id:"T003",kind:"peripheral-lesion",anchor:"RB9",geometry:null}],objectives:["Plan target investigation","Localize lesion","Acquire and reconcile specimens"],researchTruth:{T003:"synthetic lesion; composition not assigned"}}];
const spec=freeze({version:VERSION,classification:"SYNTHETIC_SEMANTIC_REFERENCE",variant:"18-territory variant: left B1+2 and B7+8 combined",coordinate:{frame:"SYNTHETIC_RAS_MM",axes:["patient right","anterior","superior"],unit:"mm",origin:"carina",modelFromRAS:null,patientRegistration:false},lobes,branches,stations,cases,sources,parameterPolicy:{lengthMm:null,diameterMm:null,branchAngleDeg:null,wallThicknessMm:null,tissueParameters:null,reason:"Geometry and material parameters must be sourced, explicitly bounded, and reviewed before activation."},clinicalValidated:false,geometryReady:false,procedureReady:false});
function validate(candidate=spec){
 const errors=[],fail=x=>errors.push(x);
 if(!candidate||!Array.isArray(candidate.branches)||!Array.isArray(candidate.stations)||!Array.isArray(candidate.cases))return {ok:false,errors:["INVALID_SPEC"]};
 const map=new Map();for(const b of candidate.branches){if(!b||typeof b.id!=="string"||map.has(b.id)){fail("DUPLICATE_OR_INVALID_BRANCH");continue;}map.set(b.id,b);}
 const rootNodes=[...map.values()].filter(b=>b.parent===null);
 if(rootNodes.length!==1||rootNodes[0]?.id!=="TR")fail("INVALID_ROOT");
 for(const b of map.values()){
  if(b.parent!==null&&!map.has(b.parent))fail("MISSING_PARENT:"+b.id);
  if(b.lobe!==null&&!Object.hasOwn(lobes,b.lobe))fail("UNKNOWN_LOBE:"+b.id);
  const seen=new Set();let p=b;while(p){if(seen.has(p.id)){fail("CYCLE:"+b.id);break;}seen.add(p.id);if(p.parent===null){if(p.id!=="TR")fail("DISCONNECTED:"+b.id);break;}p=map.get(p.parent);}
  if(b.parent&&map.get(b.parent)?.lobe&&b.lobe!==map.get(b.parent).lobe)fail("LOBE_MISMATCH:"+b.id);
  if(b.kind==="segmental"&&[...map.values()].some(c=>c.parent===b.id))fail("CENTRAL_TERMINAL_HAS_CHILD:"+b.id);
 }
 for(const id of expected)if(map.get(id)?.kind!=="segmental")fail("MISSING_TERRITORY:"+id);
 if([...map.values()].filter(x=>x.kind==="segmental").length!==expected.length)fail("TERRITORY_COUNT");
 for(const [id,p] of [["RMB","TR"],["LMB","TR"],["RUL","RMB"],["BI","RMB"],["RML","BI"],["RLL","BI"],["LING","LUL"],["LUD","LUL"]])if(map.get(id)?.parent!==p)fail("REFERENCE_HIERARCHY:"+id);
 const nodeIds=new Set(candidate.stations.map(x=>x.id));if(nodeIds.size!==candidate.stations.length)fail("DUPLICATE_STATION");
 const caseIds=new Set(),targetIds=new Set();for(const c of candidate.cases){if(caseIds.has(c.id))fail("DUPLICATE_CASE");caseIds.add(c.id);if(!Array.isArray(c.targets)||!c.targets.length){fail("NO_TARGET:"+c.id);continue;}for(const t of c.targets){if(targetIds.has(t.id))fail("DUPLICATE_TARGET");targetIds.add(t.id);if(t.kind==="node"?!nodeIds.has(t.anchor):!["airway-lesion","peripheral-lesion"].includes(t.kind)||map.get(t.anchor)?.kind!=="segmental")fail("INVALID_TARGET:"+t.id);}}
 const f=candidate.coordinate;if(f?.frame!=="SYNTHETIC_RAS_MM"||f.unit!=="mm"||f.origin!=="carina"||JSON.stringify(f.axes)!==JSON.stringify(spec.coordinate.axes)||f.patientRegistration!==false)fail("COORDINATE_CONTRACT");
 if(candidate.clinicalValidated!==false||candidate.geometryReady!==false||candidate.procedureReady!==false||candidate.branches.some(b=>b.geometry!==null)||candidate.stations.some(b=>b.geometry!==null||b.stationBoundaryVerified!==false)||candidate.cases.some(c=>Array.isArray(c.targets)&&c.targets.some(t=>t.geometry!==null)))fail("UNSUPPORTED_READINESS");
 return {ok:errors.length===0,errors,counts:{branches:map.size,territories:[...map.values()].filter(x=>x.kind==="segmental").length,lobes:Object.keys(lobes).length,stations:nodeIds.size,cases:caseIds.size,targets:targetIds.size},geometryReady:false,procedureReady:false,clinicalValidated:false};
}
function operatorCase(id){const c=spec.cases.find(x=>x.id===id);if(!c)return null;return freeze({id:c.id,title:c.title,presentation:c.presentation,objectives:[...c.objectives],state:"SPECIFICATION_ONLY",launchEnabled:false});}
function route(id){const map=new Map(spec.branches.map(b=>[b.id,b]));const path=[];let b=map.get(id);while(b){path.unshift(b.id);b=map.get(b.parent);}return path;}
root.PulmoR3Reference=freeze({spec,validate,operatorCase,route});if(typeof module!=="undefined")module.exports=root.PulmoR3Reference;
})(typeof window!=="undefined"?window:globalThis);
