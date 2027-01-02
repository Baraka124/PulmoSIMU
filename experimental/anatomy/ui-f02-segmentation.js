/* UI-F02 — segmentation presentation adapter.
   Original controls are moved, never cloned or replaced. The inspector owns
   all mask data, validation, proposals, mutations, revision and export rules. */
(function(){
'use strict';
const $=id=>document.getElementById(id);
const task=$('task-segmentation'),mode=$('draft-mode'),label=$('draft-label');
const panel=mode?.closest('.review-controls'),review=panel?.parentElement;
const toolbar=document.querySelector('.work-toolbar');
if(!task||!panel||!review||!toolbar||!label||!panel.contains(label))return;
const original=[...panel.children],staticControls=review.querySelector('.review-controls');
if(!staticControls||staticControls===panel)return;
const staticOriginal=[...staticControls.children];
const get=(id,parent=panel)=>{
 let n=$(id);if(!n||!parent.contains(n))return null;
 while(n.parentElement!==parent)n=n.parentElement;
 return n;
};
// Validate the known contract before moving anything; the legacy UI is the fallback.
const groups={
 masks:['draft-label','draft-lock','draft-new-label','draft-create-label'],
 common:['draft-mode','draft-radius','draft-min','draft-max'],
 transactions:['draft-apply','draft-cancel','draft-undo','draft-redo','draft-job-cancel','draft-hint'],
 edit:['draft-close-polygon','draft-exclude','draft-exclude-clear'],
 refine:['draft-roi','draft-operation','draft-cavity','draft-process','draft-audit','draft-gap'],
 surface:['draft-algorithm','draft-stride','draft-smooth','draft-reduction','draft-displacement','draft-surface','draft-hide-surface','draft-compare','draft-mesh-export','draft-report','draft-mesh-qa','draft-surface-view','draft-3d','draft-graph','draft-network','draft-native-twin'],
 output:['draft-nifti','draft-obj','draft-import','draft-revisions','draft-case-bundle','draft-case-receipt'],
 shared:['draft-advanced-status']
};
const map=new Map(Object.values(groups).flat().map(id=>[id,get(id)]));
const staticMap=new Map(['seg-manifest','seg-mask','seg-overlay','seg-add','seg-remove','seg-clear','seg-export'].map(id=>[id,get(id,staticControls)]));
const status=$('seg-status'),metrics=$('seg-metrics'),heading=review.querySelector('.review-heading');
const volumeHeader=original.find(n=>n.textContent.trim()==='Volumetric tools · crosshair ROI');
const surfaceHeader=original.find(n=>n.textContent.trim()==='Surface reconstruction & QA');
if([...map.values(),...staticMap.values(),status,metrics,heading,volumeHeader,surfaceHeader].some(n=>!n))return;
const assigned=new Set([...map.values(),volumeHeader,surfaceHeader]);
if(assigned.size!==original.length||original.some(n=>!assigned.has(n))||new Set(staticMap.values()).size!==staticOriginal.length)return;

const make=(tag,cls,txt)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(txt)e.textContent=txt;return e;};
const button=(txt,cls='')=>{const b=make('button',cls,txt);b.type='button';return b;};
const group=(parent,title,cls='')=>{const e=make('section','uif02-group '+cls);if(title)e.append(make('h3','uif02-section-title',title));parent.append(e);return e;};
const put=(parent,ids,lookup=map)=>{for(const id of ids)parent.append(lookup.get(id));};
const details=(parent,title)=>{const e=make('details','uif02-details');e.append(make('summary','',title));parent.append(e);return e;};

task.classList.add('uif02-task');panel.classList.add('uif02-panel');review.classList.add('uif02-review');
const sticky=make('div','uif02-sticky'),header=make('div','uif02-live');
const active=make('strong','uif02-active-name','No active mask');
header.append(active,status);sticky.append(header,metrics);
const transactions=make('div','uif02-transaction');
put(transactions,groups.transactions.slice(0,4));sticky.append(transactions);
const job=make('div','uif02-job');put(job,['draft-job-cancel']);sticky.append(job);
const hint=map.get('draft-hint');sticky.append(hint);
const tabs=make('div','uif02-tabs');tabs.setAttribute('role','tablist');tabs.setAttribute('aria-label','Segmentation tools');sticky.append(tabs);
panel.prepend(sticky);
const common=make('section','uif02-common');
const commonTitle=make('h3','uif02-section-title','Tool parameters');common.append(commonTitle);
put(common,['draft-mode']);const fields=make('div','uif02-parameter-grid');put(fields,['draft-radius','draft-min','draft-max']);common.append(fields);panel.append(common);
const tabDefs=[['masks','Masks'],['edit','Edit'],['refine','Refine'],['surface','3D'],['output','Review']];
const sections=new Map(),tabButtons=new Map();
for(const [id,title] of tabDefs){
 const b=button(title);b.id='uif02-tab-'+id;b.setAttribute('role','tab');b.setAttribute('aria-controls','uif02-section-'+id);tabs.append(b);tabButtons.set(id,b);
 const s=make('div','uif02-tab-panel');s.id='uif02-section-'+id;s.setAttribute('role','tabpanel');s.setAttribute('aria-labelledby',b.id);s.tabIndex=0;sections.set(id,s);panel.append(s);
}
const masks=sections.get('masks'),edit=sections.get('edit'),refine=sections.get('refine'),surface=sections.get('surface'),output=sections.get('output');
const inventory=group(masks,'Loaded masks');
const list=make('div','uif02-mask-list');list.setAttribute('role','group');list.setAttribute('aria-label','Loaded anatomical masks');inventory.append(list);
put(inventory,['draft-label','draft-lock']);map.get('draft-label').hidden=true;
const newMask=group(masks,'Create mask');put(newMask,['draft-new-label','draft-create-label']);
newMask.append(make('p','uif02-note','Creates an empty, source-linked binary label. It does not infer anatomy.'));
const contour=group(edit,'Contour and region tools');put(contour,groups.edit);
contour.append(make('p','uif02-note','Trace vertices on a CT slice and close the polygon. For interpolation, trace the second contour on a parallel slice.'));
const roi=group(refine,'');roi.append(volumeHeader);put(roi,['draft-roi','draft-operation','draft-cavity','draft-process','draft-audit']);
roi.append(make('p','uif02-note','ROI is centred on the CT crosshair. Preview the changes, then apply or cancel.'));
put(refine,['draft-gap']);
const mesh=group(surface,'');mesh.append(surfaceHeader);put(mesh,groups.surface.slice(0,12));
const meshNote=make('p','uif02-note','Block sampling is approximate. Use native voxels for quantitative review; local mesh QA does not establish anatomy accuracy.');
mesh.insertBefore(meshNote,map.get('draft-surface'));
put(surface,groups.surface.slice(12));
const exportGroup=group(output,'Local mask and surface files');put(exportGroup,groups.output.slice(0,3));
put(output,groups.output.slice(3));
const shared=group(panel,'Operation feedback','uif02-feedback');put(shared,groups.shared);
// Keep static original inputs OUTSIDE the engine-managed draft panel. Moving
// them inside would incorrectly make the engine disable source import.
const imports=group(review,'Import matching source mask','uif02-static uif02-imports');
put(imports,['seg-manifest','seg-mask','seg-overlay'],staticMap);
imports.append(make('p','uif02-note','Import both a matching manifest and its raw binary mask. Only the active mask is displayed on CT.'));
const direct=details(review,'Direct voxel actions');direct.classList.add('uif02-static','uif02-direct');
direct.append(make('p','uif02-note uif02-caution','These original actions edit the active draft immediately and reset its undo/redo history. Discard edits restores the base mask.'));
put(direct,['seg-add','seg-remove','seg-clear'],staticMap);
const patchExport=group(review,'Correction patch','uif02-static');put(patchExport,['seg-export'],staticMap);
heading.hidden=true;staticControls.hidden=true;
// Existing task content/the original source and unreviewed status are retained.
const names={
 lung:['Whole lung','Lungs'],RUL:['Right upper lobe','Lobes'],RML:['Right middle lobe','Lobes'],RLL:['Right lower lobe','Lobes'],LUL:['Left upper lobe','Lobes'],LLL:['Left lower lobe','Lobes'],
 airway_lumen:['Airway lumen','Airways'],pulmonary_artery:['Pulmonary artery','Vessels'],pulmonary_vein:['Pulmonary vein','Vessels']
};
for(const o of $('draft-new-label').options){const v=o.value;o.value=v;o.textContent=names[v]?.[0]||v;}
const modeNames={move:'Navigate',paint:'Paint',erase:'Erase',range:'HU brush',grow:'Seeded HU region',polygon:'Polygon add','polygon-erase':'Polygon erase','polygon-interpolate':'Interpolate contours'};
let current='masks',inventoryKey='',rows=new Map();
function selectTab(id,focus=false){
 if(!sections.has(id))return;const changed=current!==id;current=id;
 for(const [key,b] of tabButtons){const selected=key===id;b.setAttribute('aria-selected',String(selected));b.tabIndex=selected?0:-1;sections.get(key).hidden=!selected;}
 common.hidden=!['edit','refine'].includes(id);map.get('draft-mode').hidden=id!=='edit';
 imports.hidden=id!=='masks';direct.hidden=id!=='edit';patchExport.hidden=id!=='output';
 if(changed){const scroller=task.closest('.work-task-scroll');if(scroller)scroller.scrollTop=0;}
 if(focus)tabButtons.get(id).focus();
}
for(const [key,b] of tabButtons){
 b.addEventListener('click',()=>selectTab(key));
 b.addEventListener('keydown',e=>{const keys=tabDefs.map(x=>x[0]),i=keys.indexOf(key);let target;if(e.key==='ArrowRight')target=keys[(i+1)%keys.length];else if(e.key==='ArrowLeft')target=keys[(i+keys.length-1)%keys.length];else if(e.key==='Home')target=keys[0];else if(e.key==='End')target=keys.at(-1);else return;e.preventDefault();selectTab(target,true);});
}
function changeControl(control,value){
 if(control.disabled||control.value===value)return false;
 control.value=value;control.dispatchEvent(new Event('change',{bubbles:true}));return true;
}
function makeInventory(){
 const opts=[...label.options],key=opts.map(o=>o.value+'|'+o.textContent).join('\n');
 if(key!==inventoryKey||(!opts.length&&!list.childElementCount)){
  inventoryKey=key;list.replaceChildren();rows=new Map();
  if(!opts.length){list.append(make('p','uif02-note','No masks loaded. Create one or import a matching mask.'));return;}
  for(const category of ['Lungs','Lobes','Airways','Vessels','Other']){
   const os=opts.filter(o=>(names[o.value]?.[1]||'Other')===category);if(!os.length)continue;
   const g=make('div','uif02-mask-group');g.append(make('span','uif02-mask-category',category));list.append(g);
   for(const o of os){
    const row=button('','uif02-mask-row'),title=make('span','uif02-mask-name',names[o.value]?.[0]||o.value),state=make('span','uif02-mask-state');
    const lock=o.textContent.includes('(locked)');row.append(title,state);row.setAttribute('aria-pressed','false');
    row.addEventListener('click',()=>{changeControl(label,o.value);sync();});
    g.append(row);rows.set(o.value,{row,state,lock});
   }
  }
 }
 for(const [value,r] of rows){
  const selected=label.value===value;r.row.disabled=label.disabled;r.row.setAttribute('aria-pressed',String(selected));
  const txt=[selected?'Active':'',r.lock?'Locked':''].filter(Boolean).join(' · ');
  if(r.state.textContent!==txt)r.state.textContent=txt;
 }
}
// Viewport shortcuts delegate exclusively to original controls; the inspector
// provides the complete tool set and editable numerical parameters.
const quick=make('div','uif02-quick');quick.setAttribute('role','group');quick.setAttribute('aria-label','Segmentation viewport tools');
const quickTools=make('div','uif02-quick-tools'),quickActions=make('div','uif02-quick-actions'),quickStatus=make('span','uif02-quick-status');
quickStatus.setAttribute('role','status');
const toolButtons=new Map();
for(const [val,txt] of [['move','Navigate'],['paint','Paint'],['erase','Erase'],['range','HU brush'],['polygon','Contour']]){
 const b=button(txt);b.setAttribute('aria-pressed','false');b.addEventListener('click',()=>{if(mode.disabled)return;selectTab('edit');changeControl(mode,val);sync();});quickTools.append(b);toolButtons.set(val,b);
}
const actionButtons=new Map();
for(const [id,txt] of [['draft-apply','Apply'],['draft-cancel','Cancel'],['draft-undo','Undo'],['draft-redo','Redo'],['draft-close-polygon','Close contour'],['draft-job-cancel','Stop calculation']]){
 const b=button(txt,id==='draft-apply'?'uif02-primary':'');b.setAttribute('aria-label',txt+(id==='draft-apply'?' current mask proposal':''));b.addEventListener('click',()=>{const original=$(id);if(!original.disabled)original.click();sync();});quickActions.append(b);actionButtons.set(id,b);
}
quick.append(quickTools,quickActions,quickStatus);toolbar.append(quick);
let queued=false;
function sync(){
 queued=false;makeInventory();
 const activeLabel=names[label.value]?.[0]||label.value||'No active mask';
 if(active.textContent!==activeLabel)active.textContent=activeLabel;
 quick.hidden=task.hidden;
 for(const [val,b] of toolButtons){b.disabled=mode.disabled;b.setAttribute('aria-pressed',String(mode.value===val));}
 for(const [id,b] of actionButtons){b.disabled=$(id).disabled;if(id==='draft-close-polygon'||id==='draft-job-cancel')b.hidden=b.disabled;}
 job.hidden=$('draft-job-cancel').disabled;
 const pending=!$('draft-apply').disabled,working=!$('draft-job-cancel').disabled,contourPending=!$('draft-cancel').disabled&&!pending;
 sticky.dataset.stage=working?'working':pending?'pending':contourPending?'contour':'idle';
 const detail=hint.textContent;
 const info=!label.value?'Load or create a mask':$('draft-lock').checked?'Label locked':working?'Calculating locally':pending||contourPending?detail:modeNames[mode.value]||'Navigate';
 const summary=activeLabel+' · '+info;if(quickStatus.textContent!==summary)quickStatus.textContent=summary;
 if(quickStatus.title!==detail)quickStatus.title=detail;
 shared.hidden=!$('draft-advanced-status').textContent.trim();
}
function schedule(){if(!queued){queued=true;queueMicrotask(sync);}}
const observed=[label,mode,$('draft-lock'),$('draft-hint'),$('draft-advanced-status'),status,metrics,...[...actionButtons.keys()].map($)];
const observer=new MutationObserver(schedule);
for(const n of observed)observer.observe(n,{attributes:true,attributeFilter:['disabled','checked','selected'],childList:true,characterData:true,subtree:true});
observer.observe(task,{attributes:true,attributeFilter:['hidden']});
panel.addEventListener('change',schedule);selectTab('masks');sync();
document.documentElement.dataset.uiF02Ready='true';
})();
