/* UI-F03: presentation only. All geometry, revisions, visibility, camera and
 * validation remain owned by the original inspector. No geometry arrays read. */
(function(){
'use strict';
const $=id=>document.getElementById(id);
const task=$('task-segmentation'),surface=$('uif02-section-surface'),native=$('draft-native-twin');
const body=native?.querySelector(':scope > div'),scene=$('three-stage'),anatomy=$('task-anatomy');
const inspector=anatomy?.querySelector('.inspector');
if(!surface||!body||!scene||!inspector||document.documentElement.dataset.uiF02Ready!=='true')return;
const get=(id,parent)=>{let n=$(id);if(!n||!parent.contains(n))return null;while(n.parentElement!==parent)n=n.parentElement;return n;};
const nativeGroups={
 build:['twin-stride','twin-build','twin-clear'],
 view:['twin-stage','twin-canvas','twin-labels','twin-graphs','twin-opacity','twin-yaw','twin-pitch'],
 phase:['twin-fixture','twin-audit','twin-phase','twin-play','twin-phase-report'],
 evidence:['twin-export','twin-verification','twin-status']
};
const controls=new Map(Object.values(nativeGroups).flat().map(id=>[id,get(id,body)]));
const small=[...body.children].filter(e=>e.tagName==='SMALL');
const matched=new Set([...controls.values(),...small]);
const originalSurface=[...surface.children],mesh=get('draft-algorithm',surface),draftOverlay=get('draft-3d',surface);
const graph=$('draft-graph'),network=$('draft-network'),sourceGroups=['source-state','source-shape','registration','fidelity-file','structure-select','cross-3d','volume-stats','source-gates','qa-details'].map(id=>get(id,inspector));
if([...controls.values(),mesh,draftOverlay,graph,network,...sourceGroups].some(n=>!n)||small.length!==2||matched.size!==body.children.length||
 originalSurface.length!==5||![mesh,draftOverlay,graph,network,native].every(n=>originalSurface.includes(n))||
 new Set(sourceGroups).size!==inspector.children.length)return;

const make=(tag,cls='',txt='')=>{const e=document.createElement(tag);if(cls)e.className=cls;if(txt)e.textContent=txt;return e;};
const button=(txt,cls='')=>{const b=make('button',cls,txt);b.type='button';return b;};
const title=(txt)=>make('h3','uif03-section-title',txt);
const group=(parent,txt,cls='')=>{const e=make('section','uif03-group '+cls);if(txt)e.append(title(txt));parent.append(e);return e;};
const note=(txt)=>make('p','uif03-note',txt);
const put=(parent,ids)=>{for(const id of ids)parent.append(controls.get(id));};
const details=(parent,txt)=>{const e=make('details','uif03-details');e.append(make('summary','',txt));parent.append(e);return e;};
const tabs=make('div','uif03-tabs');tabs.setAttribute('role','tablist');tabs.setAttribute('aria-label','3D modelling tools');
// Keep the secondary tabs reachable from a scrolled modelling inspector.
const sticky=task.querySelector('.uif02-sticky');(sticky||surface).append(tabs);
const defs=[['objects','Objects'],['reconstruction','Reconstruct'],['quality','Quality']];
const sections=new Map(),buttons=new Map();
for(const [id,txt] of defs){
 const b=button(txt);b.id='uif03-tab-'+id;b.setAttribute('role','tab');b.setAttribute('aria-controls','uif03-panel-'+id);tabs.append(b);buttons.set(id,b);
 const s=make('div','uif03-panel');s.id='uif03-panel-'+id;s.setAttribute('role','tabpanel');s.setAttribute('aria-labelledby',b.id);s.tabIndex=0;
 surface.append(s);sections.set(id,s);
}
const objects=sections.get('objects'),reconstruction=sections.get('reconstruction'),quality=sections.get('quality');
let selected='objects';
function selectTab(id,focus=false){
 if(!sections.has(id))return;const changed=selected!==id;selected=id;
 for(const [key,b] of buttons){const active=id===key;b.setAttribute('aria-selected',String(active));b.tabIndex=active?0:-1;sections.get(key).hidden=!active;}
 if(changed){const scroller=task.closest('.work-task-scroll');if(scroller)scroller.scrollTop=0;}
 if(focus)buttons.get(id).focus();
}
for(const [key,b] of buttons){
 b.addEventListener('click',()=>selectTab(key));
 b.addEventListener('keydown',e=>{let i=defs.findIndex(x=>x[0]===key),id;if(e.key==='ArrowRight')id=defs[(i+1)%defs.length][0];else if(e.key==='ArrowLeft')id=defs[(i+defs.length-1)%defs.length][0];else if(e.key==='Home')id=defs[0][0];else if(e.key==='End')id=defs.at(-1)[0];else return;e.preventDefault();selectTab(id,true);});
}
surface.classList.add('uif03-modelling');
objects.append(native);native.open=true;native.classList.add('uif03-native');
native.querySelector(':scope > summary > strong').textContent='Multi-label native anatomy';
body.classList.add('uif03-native-body');
const assembly=group(body,'Build from current masks');
const maskCount=make('p','uif03-note');assembly.append(maskCount);
const chooseMasks=button('Manage mask drafts','uif03-subtle');chooseMasks.addEventListener('click',()=>$('uif02-tab-masks').click());assembly.append(chooseMasks);
assembly.append(small[0]);put(assembly,['twin-stride']);
const buildActions=make('div','uif03-actions');put(buildActions,['twin-build','twin-clear']);assembly.append(buildActions);
const buildStatus=make('p','uif03-build-status');buildStatus.setAttribute('role','status');assembly.append(buildStatus);
const sampling=make('p','uif03-note');assembly.append(sampling);

const visibility=group(body,'Anatomical object visibility');
const count=make('p','uif03-note');visibility.append(count);
const actionRow=make('div','uif03-actions');
const showAll=button('Show all'),hideAll=button('Hide all');actionRow.append(showAll,hideAll);visibility.append(actionRow);
put(visibility,['twin-labels']);
const empty=note('Build native anatomy from the current mask revisions to populate this list.');visibility.append(empty);
put(visibility,['twin-stage','twin-graphs']);
const camera=group(body,'Native view');
const opacity=make('div','uif03-opacity');put(opacity,['twin-opacity']);const opacityRead=make('output','uif03-number');opacityRead.setAttribute('for','twin-opacity');opacity.append(opacityRead);camera.append(opacity);
put(camera,['twin-yaw','twin-pitch','twin-canvas']);camera.append(small[1]);
const motion=details(body,'Audited motion controls');put(motion,nativeGroups.phase);
motion.append(note('Motion is available only after paired-source audit. Static geometry is not a physiological simulation.'));
const inspectQA=button('Review native QA','uif03-subtle');inspectQA.addEventListener('click',()=>selectTab('quality'));body.append(inspectQA);

reconstruction.append(mesh,draftOverlay);
mesh.classList.add('uif03-reconstruction');
const header=mesh.querySelector(':scope > div > strong');if(header)header.textContent='Active-mask surface reconstruction';
const explain=note('Reconstruct only the currently active mask. For multiple structures, use Objects → Build native anatomy.');
mesh.insertBefore(explain,mesh.firstElementChild.nextSibling);
const draftParams=group(mesh,'Refinement settings','uif03-refinement');
for(const id of ['draft-smooth','draft-reduction','draft-displacement'])draftParams.append(get(id,mesh));
const draftBuild=get('draft-surface',mesh);mesh.insertBefore(draftParams,draftBuild);
const singleEvidence=group(quality,'Active-mask surface QA');
for(const id of ['draft-mesh-qa','draft-mesh-export','draft-report'])singleEvidence.append(get(id,mesh));
const draftEmpty=note('Rebuild an active-mask surface to obtain its local mesh QA.');singleEvidence.prepend(draftEmpty);
const draftViewStatus=note('');mesh.append(draftViewStatus);
const bringDraft=button('Show active-mask preview in main 3D','uif03-subtle');
bringDraft.addEventListener('click',()=>{if(!$('draft-stage-overlay').hidden&&!$('twin-stage-overlay').hidden&&!$('twin-stage').disabled&&$('twin-stage').checked)$('twin-stage').click();schedule();});mesh.append(bringDraft);
const inspectDraftQA=button('Review surface QA','uif03-subtle');inspectDraftQA.addEventListener('click',()=>selectTab('quality'));mesh.append(inspectDraftQA);
const multiEvidence=group(quality,'Native multi-label reconstruction evidence');put(multiEvidence,['twin-status','twin-export','twin-verification']);
quality.append(graph,network);
const caution=note('Geometry evidence is source-linked and unreviewed. Mesh topology checks are not a clinical segmentation validation.');quality.append(caution);

// Preserve the source GLB inspection path and the original source gates.
inspector.classList.add('uif03-source');
const sourceIdentity=group(inspector,'Source identity and alignment','uif03-source-identity');
sourceIdentity.append(...sourceGroups.slice(0,3));
const sourceView=group(inspector,'Source GLB objects');
sourceView.append(sourceGroups[4],sourceGroups[5]);
sourceView.append(note('Choose all source surfaces or isolate one existing GLB mesh. Source opacity is global; names do not establish anatomical identity.'));
const sourceCount=make('p','uif03-note');sourceView.append(sourceCount);
const sourceEvidence=group(inspector,'Source quality and evidence');sourceEvidence.append(sourceGroups[6],sourceGroups[3],sourceGroups[7],sourceGroups[8]);

// Engine creates and owns one checkbox per built object. Re-style/reparent the
// existing labels, never infer an object from a mask name or fabricate metrics.
const root=$('twin-labels');
const names={lung:['Whole lung','Lungs'],RUL:['Right upper lobe','Lobes'],RML:['Right middle lobe','Lobes'],RLL:['Right lower lobe','Lobes'],LUL:['Left upper lobe','Lobes'],LLL:['Left lower lobe','Lobes'],airway_lumen:['Airway lumen','Airways'],pulmonary_artery:['Pulmonary artery','Vessels'],pulmonary_vein:['Pulmonary vein','Vessels']};
let prior=[],isolationButtons=new Map();
const inputs=()=>[...root.querySelectorAll('input[type=checkbox]')];
function changeVisibility(mode,chosen){
 const cs=inputs();if(!cs.length||cs.some(c=>c.disabled))return;
 for(const c of cs){const desired=mode==='all'||mode==='one'&&c===chosen;if(c.checked!==desired)c.click();}
 schedule();
}
showAll.addEventListener('click',()=>changeVisibility('all'));hideAll.addEventListener('click',()=>changeVisibility('none'));
function layoutObjects(){
 const cs=inputs();if(cs.length===prior.length&&cs.every((c,i)=>c===prior[i]))return;
 const rows=cs.map(c=>({c,label:c.closest('label')}));
 if(rows.some(r=>!r.label))return;
 const inventory=make('div','uif03-object-tree'),newButtons=new Map();
 for(const kind of ['Lungs','Lobes','Airways','Vessels','Other']){
  const members=rows.filter(({c})=>(names[c.value]?.[1]||'Other')===kind);if(!members.length)continue;
  const subgroup=make('div','uif03-object-group');subgroup.append(make('span','uif03-category',kind));inventory.append(subgroup);
  for(const {c,label:l} of members){
   const display=names[c.value]?.[0]||c.value;const color=l.style.color;
   for(const node of [...l.childNodes])if(node!==c)node.remove();
   const swatch=make('span','uif03-swatch');if(color)swatch.style.backgroundColor=color;swatch.setAttribute('aria-hidden','true');
   l.append(swatch,make('span','uif03-object-name',display));l.classList.add('uif03-object-label');l.style.color='';
   // The engine uses c.value and c.checked; the display name is visual only.
   c.setAttribute('aria-label','Show '+display);
   const row=make('div','uif03-object-row'),isolate=button('Only','uif03-isolate');isolate.setAttribute('aria-label','Isolate '+display);isolate.addEventListener('click',()=>changeVisibility('one',c));row.append(l,isolate);subgroup.append(row);newButtons.set(c,isolate);
  }
 }
 root.replaceChildren(inventory);prior=inputs();isolationButtons=newButtons;
}
root.classList.add('uif03-inventory');root.addEventListener('change',schedule);

// Small viewport controls delegate to the existing layout and native orbit
// sliders. Source camera fit remains the original reset-view command.
const stageTools=make('div','uif03-stage-tools');stageTools.setAttribute('role','group');stageTools.setAttribute('aria-label','3D viewport inspection');
const layout=button('Full 3D'),reset=button('Reset orbit');stageTools.append(layout,reset);scene.append(stageTools);
const viewports=document.querySelector('.work-viewports');
layout.addEventListener('click',()=>{const key=viewports.dataset.layout==='anatomy'?'balanced':'anatomy';document.querySelector('.work-view-controls [data-layout="'+key+'"]')?.click();});
const shown=id=>!$(id).hidden;
function sceneKind(){
 if(shown('twin-stage-overlay'))return 'native';
 if(shown('draft-stage-overlay'))return 'draft';
 if(shown('graph-stage-overlay'))return 'graph';
 return !$('structure-select').disabled?'source':'none';
}
function setRange(id,value){const c=$(id);if(c.disabled)return;c.value=String(value);c.dispatchEvent(new Event('input',{bubbles:true}));}
reset.addEventListener('click',()=>{switch(sceneKind()){
 case 'native':setRange('twin-yaw',0);setRange('twin-pitch',0);break;
 case 'draft':setRange('draft-orbit',0);break;
 case 'graph':setRange('graph-orbit',0);break;
 case 'source':$('reset-view').click();break;
 }schedule();});
const setText=(node,value)=>{if(node.textContent!==value)node.textContent=value;};
let queued=false,lastHasObjects=false;
function sync(){
 queued=false;layoutObjects();const cs=inputs(),visible=cs.filter(c=>c.checked),canChange=cs.length>0&&cs.every(c=>!c.disabled);
 const nMasks=$('draft-label').options.length;setText(maskCount,nMasks+' loaded mask draft'+(nMasks===1?'':'s')+' · builds use all current revisions.');
 const hasObjects=cs.length>0;if(hasObjects!==lastHasObjects){lastHasObjects=hasObjects;
  if(hasObjects){body.prepend(visibility);body.insertBefore(camera,assembly);}else{body.prepend(assembly);body.insertBefore(visibility,camera);}
  if(!surface.hidden&&!objects.hidden){const scroller=task.closest('.work-task-scroll');if(scroller)scroller.scrollTop=0;}
 }
 tabs.hidden=surface.hidden;
 setText(count,cs.length?visible.length+' / '+cs.length+' reconstructed objects visible':'No reconstructed objects');
 empty.hidden=cs.length!==0;actionRow.hidden=!cs.length;showAll.disabled=!canChange||visible.length===cs.length;hideAll.disabled=!canChange||!visible.length;
 for(const [c,b] of isolationButtons){if(b.disabled!==!canChange)b.disabled=!canChange;const pressed=String(visible.length===1&&c.checked);if(b.getAttribute('aria-pressed')!==pressed)b.setAttribute('aria-pressed',pressed);}
 const stride=$('twin-stride').value;setText(sampling,stride==='1'?'Native lattice · no occupancy-block downsampling.':'Approximate '+stride+'× occupancy blocks · static review only.');
 const text=$('twin-status').textContent,lines=text.split('\n');setText(buildStatus,lines[0]||'No native anatomy built.');
 setText(opacityRead,Math.round(Number($('twin-opacity').value)*100)+'%');
 draftEmpty.hidden=!!$('draft-mesh-qa').textContent.trim();
 const draftReady=!$('draft-surface-view').hidden,draftInStage=shown('draft-stage-overlay'),twinInStage=shown('twin-stage-overlay');
 draftViewStatus.hidden=!draftReady;
 setText(draftViewStatus,draftInStage?(twinInStage?'Native assembly is currently in front of the active-mask preview.':'Active-mask preview is displayed in the main 3D viewport.'):'Active-mask preview is available locally in the inspector. Registered source overlay remains subject to source gates.');
 bringDraft.hidden=!(draftReady&&draftInStage&&twinInStage);bringDraft.disabled=$('twin-stage').disabled;
 const sourceSelect=$('structure-select'),meshOptions=[...sourceSelect.options].filter(o=>o.value.startsWith('mesh:'));
 setText(sourceCount,sourceSelect.disabled?'No locally loaded source GLB.':meshOptions.length+' existing source mesh(es) · '+sourceSelect.selectedOptions[0]?.textContent);
 const type=sceneKind();stageTools.hidden=type==='none'||(task.hidden&&anatomy.hidden);
 setText(layout,viewports.dataset.layout==='anatomy'?'MPR + 3D':'Full 3D');
 setText(reset,type==='source'?'Fit source':'Reset orbit');
 reset.disabled=type==='none'||type==='native'&&$('twin-yaw').disabled||type==='draft'&&$('draft-orbit').disabled||type==='graph'&&$('graph-orbit').disabled;
}
function schedule(){if(!queued){queued=true;queueMicrotask(sync);}}
const observer=new MutationObserver(schedule);
for(const id of ['twin-labels','twin-status','twin-phase-report','twin-stride','twin-opacity','twin-yaw','draft-orbit','graph-orbit','draft-label','draft-mesh-qa','draft-surface-view','structure-select','source-state','twin-stage'])observer.observe($(id),{childList:true,subtree:true,characterData:true,attributes:true,attributeFilter:['disabled','hidden','checked','selected']});
for(const id of ['draft-stage-overlay','twin-stage-overlay','graph-stage-overlay','task-segmentation','task-anatomy','uif02-section-surface'])observer.observe($(id),{attributes:true,attributeFilter:['hidden']});
observer.observe(viewports,{attributes:true,attributeFilter:['data-layout']});
for(const id of ['twin-stride','twin-opacity','twin-yaw','twin-pitch','structure-select'])$(id).addEventListener('input',schedule);
$('structure-select').addEventListener('change',schedule);
selectTab('objects');sync();
document.documentElement.dataset.uiF03Ready='true';
})();
