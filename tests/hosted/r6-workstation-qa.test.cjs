const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const source=fs.readFileSync('experimental/anatomy/hosted-workstation.js','utf8');
const segment=(a,b)=>source.slice(source.indexOf(a),source.indexOf(b));
function element(tag,text=''){
 return {tag,textContent:text,children:[],value:'',classList:{add(){},remove(){}},append(...x){this.children.push(...x)},prepend(...x){this.children.unshift(...x)},replaceChildren(...x){this.children=x},get firstChild(){return this.children[0]},setAttribute(){},hidden:false};
}
function env(){
 const nodes=Object.fromEntries(['parent','mode','parent-readiness','parameter-hint'].map(k=>[k,element(k)]));
 const c={assets:[],selected:'case-a',record:{},$:k=>nodes[k],el:element,console};
 vm.createContext(c);vm.runInContext(segment('const respiratoryResults=','function render(){'),c);
 return {c,nodes};
}
const artifact=(name,group='anatomy')=>({name,group,asset_id:group+name});
test('regional parent selectable, coupled reports exactly absent native artifacts',()=>{
 const {c,nodes}=env();c.assets=['atlas/territories.json','atlas/quality.json','lung-model/lobes.nii.gz'].map(n=>artifact(n));
 nodes.mode.value='dynamic_respiration';c.parentOptions();assert.equal(nodes.parent.value,'anatomyatlas/territories.json');assert.equal(nodes.parent.disabled,false);assert.equal(nodes['parent-readiness'].hidden,true);
 nodes.mode.value='coupled_respiration';c.parentOptions();assert.equal(nodes.parent.disabled,true);const list=nodes['parent-readiness'].children.find(x=>x.tag==='ul');assert.deepEqual(list.children.map(x=>x.textContent),['atlas/surfaces/atlas.glb','atlas/surfaces/quality.json']);
 c.assets.push(artifact('atlas/surfaces/atlas.glb'),artifact('atlas/surfaces/quality.json'));c.parentOptions();assert.equal(nodes.parent.disabled,false);
});
test('cardiopulmonary does not accept a regional result; job links stay in exact experiment group',()=>{
 const {c,nodes}=env();c.assets=[artifact('dynamic-respiration-experiment.json','job-a')];nodes.mode.value='cardiopulmonary';c.parentOptions();assert.equal(nodes.parent.disabled,true);
 c.assets.push(artifact('coupled-respiration-experiment.json','job-b'));c.parentOptions();assert.equal(nodes.parent.value,'job-bcoupled-respiration-experiment.json');
 assert.equal(c.resultForJob({experiment_id:'job-a',state:'RESULT_REVIEW_PENDING'}).group,'job-a');
 assert.equal(c.resultForJob({experiment_id:'job-b',state:'FAILED'}),null);
 assert.equal(c.resultForJob({experiment_id:'job-c',state:'RESULT_REVIEW_PENDING'}),undefined);
});
test('published result requires source identity, matching publication and active case',async()=>{
 const {c}=env();const a={...artifact('dynamic-respiration-experiment.json','job-a'),sha256:'res',bytes:42};
 const p=artifact('publication.json','job-a'),t={...artifact('atlas/territories.json'),sha256:'territories'};
 c.assets=[a,p,t];c.epoch=7;c.TextDecoder=TextDecoder;c.client={valid:()=>true,asset:async()=>new TextEncoder().encode(JSON.stringify({schema:'pulmo.hosted-publication/1',experiment_id:'job-a',request:{mode:'dynamic_respiration',review_attested:true,parent_sha256:'territories'},assets:{[a.name]:{sha256:'res',bytes:42}}}))};
 c.campusAccess={revalidate:async()=>true};
 const read=()=>c.respiratoryEvidence(a,{territories_sha256:'territories'},'case-a',7,[[t.name,t.sha256]]);
 assert.equal((await read()).length,3);c.epoch=8;assert.equal(await read(),null);c.epoch=7;c.campusAccess.revalidate=async()=>false;await assert.rejects(read,/authorization/);c.assets=[a,p];await assert.rejects(read,/unavailable/);
});
