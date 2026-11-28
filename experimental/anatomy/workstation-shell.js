/* UI15: presentation-only case workflow. Processing and research gates are
   retained in inspector-app and the source-bound worker. */
(function(){
'use strict';
const $=id=>document.getElementById(id),buttons=Array.from(document.querySelectorAll('.work-nav-item')),tasks=Array.from(document.querySelectorAll('.work-task'));
const shell=document.querySelector('.scientific-shell'),viewports=document.querySelector('.work-viewports'),layouts=Array.from(document.querySelectorAll('.work-view-controls [data-layout]'));
let activeTask='study',manualOpen=new URLSearchParams(location.search).get('referenceEmbed')==='1',lastMultiLayout='balanced';
const focusButtons=Array.from(document.querySelectorAll('.pane-focus'));
function setLayout(key,plane){
 if(key==='plane'&&!['axial','coronal','sagittal'].includes(plane))return;
 if(['balanced','ct'].includes(key))lastMultiLayout=key;
 viewports.dataset.layout=key;
 if(plane)viewports.dataset.plane=plane;else delete viewports.dataset.plane;
 for(const b of layouts)b.setAttribute('aria-pressed',String(b.dataset.layout===key));
 for(const b of focusButtons){const selected=key==='plane'&&b.dataset.plane===plane;b.setAttribute('aria-pressed',String(selected));b.textContent=selected?'⤡':'⤢';b.title=selected?'Restore multiplanar view':'Focus '+b.dataset.plane+' plane';}
}
layouts.forEach(b=>b.addEventListener('click',()=>setLayout(b.dataset.layout)));
focusButtons.forEach(b=>b.addEventListener('click',()=>viewports.dataset.layout==='plane'&&viewports.dataset.plane===b.dataset.plane?setLayout(lastMultiLayout):setLayout('plane',b.dataset.plane)));
function setTask(key){
 const b=buttons.find(n=>n.dataset.task===key);if(!b)return;activeTask=key;
 shell.classList.remove('inspector-collapsed');$('toggle-inspector')?.setAttribute('aria-pressed','true');
 refreshContext();for(const n of buttons)n.setAttribute('aria-pressed',String(n===b));for(const t of tasks)t.hidden=t.id!=='task-'+key;
 $('ui-task-title').textContent=b.firstElementChild.textContent;$('ui-visual-context').textContent=b.firstElementChild.textContent;document.querySelector('.work-task-scroll').scrollTop=0;
}
buttons.forEach((b,i)=>{b.addEventListener('click',()=>setTask(b.dataset.task));b.addEventListener('keydown',e=>{const d=e.key==='ArrowDown'||e.key==='ArrowRight'?1:e.key==='ArrowUp'||e.key==='ArrowLeft'?-1:0;if(d){e.preventDefault();const n=buttons[(i+d+buttons.length)%buttons.length];n.focus();setTask(n.dataset.task);}});});
for(const [id,name] of [['toggle-navigator','navigator'],['toggle-inspector','inspector']]){
 const b=$(id);if(!b)continue;b.addEventListener('click',()=>{const collapsed=shell.classList.toggle(name+'-collapsed');b.setAttribute('aria-pressed',String(!collapsed));});
}
const advanced=['ui-layer-route','ui-layer-shaft','ui-layer-rod','ui-layer-field'].map(id=>$(id)?.closest('label')).filter(Boolean);
advanced.forEach(n=>n.classList.add('advanced-layer'));
function refreshContext(){
 const routeActive=!$('route-step').disabled,show=['navigation','mechanics','optics','evidence','respiration'].includes(activeTask)||routeActive;
 document.querySelector('.route-context').classList.toggle('is-inactive',!routeActive&&!['navigation','mechanics','optics','evidence'].includes(activeTask));
 advanced.forEach(n=>n.classList.toggle('is-inactive',!show));
}
const caseInput=$('case-ct-file'),drop=$('case-dropzone');
function choose(){if(!caseInput.disabled)caseInput.click();}
$('welcome-choose').addEventListener('click',choose);
$('new-case-action').addEventListener('click',choose);
$('welcome-cancel').addEventListener('click',()=>$('case-cancel').click());
$('welcome-manual').addEventListener('click',()=>{if(caseInput.disabled)return;manualOpen=true;setTask('study');document.querySelector('.manual-source').open=true;refresh();});
for(const name of ['dragenter','dragover'])drop.addEventListener(name,e=>{e.preventDefault();if(!caseInput.disabled)drop.classList.add('is-dragging');});
drop.addEventListener('dragleave',e=>{if(!drop.contains(e.relatedTarget))drop.classList.remove('is-dragging');});
drop.addEventListener('drop',e=>{
 e.preventDefault();drop.classList.remove('is-dragging');if(caseInput.disabled)return;
 const files=e.dataTransfer.files;
 if(files.length!==1||!/\.nii$/i.test(files[0].name)){$('case-processing-status').textContent='Choose exactly one uncompressed NIfTI .nii file';return;}
 caseInput.files=files;caseInput.dispatchEvent(new Event('change',{bubbles:true}));
});
const statuses=Array.from(document.querySelectorAll('[data-status-source]'));
function refresh(){
 refreshContext();
 for(const n of statuses){const v=$(n.dataset.statusSource)?.textContent?.trim()||'Not available';if(n.textContent!==v)n.textContent=v;n.title=v;}
 const name=$('ct-file-name').textContent.trim(),ct=$('ct-state').textContent.trim(),study=$('study-status').textContent.trim(),reg=$('registration').textContent.trim();
 $('ui-study-name').textContent=name&&name!=='No file'?name:'No CT selected';$('ui-study-name').title=name;$('ui-study-sub').textContent=ct;
 $('ui-source-line').textContent=reg;$('ui-source-line').title=reg;$('ui-footer-study').textContent=study;
 const busy=caseInput.disabled,viewer=window.PulmoAnatomyInspector?.status;
 const open=manualOpen||(!busy&&Boolean(viewer?.hasCT||viewer?.hasGLB||viewer?.hasQA));
 const wasWelcome=shell.classList.contains('case-welcome-mode');
 shell.classList.toggle('case-welcome-mode',!open);
 const status=$('case-processing-status').textContent.trim();
 $('welcome-progress-text').textContent=status==='Ready for chest CT'?'Ready to create a local research case':status;
 $('welcome-progress-bar').hidden=!busy;$('welcome-cancel').hidden=$('case-cancel').hidden;
 $('welcome-choose').disabled=busy;$('welcome-manual').disabled=busy;$('new-case-action').disabled=busy;
 if(wasWelcome&&open){requestAnimationFrame(()=>requestAnimationFrame(()=>{if(window.PulmoAnatomyInspector?.status.hasGLB)$('reset-view').click();}));}
}
const watched=new Set([...statuses.map(n=>n.dataset.statusSource),'ct-file-name','ct-state','study-status','registration','case-processing-status']);
const observer=new MutationObserver(refresh);
for(const id of watched){const n=$(id);if(n)observer.observe(n,{childList:true,characterData:true,subtree:true});}
observer.observe($('route-step'),{attributes:true,attributeFilter:['disabled']});
observer.observe(caseInput,{attributes:true,attributeFilter:['disabled']});
observer.observe($('case-cancel'),{attributes:true,attributeFilter:['hidden']});
refresh();setTask('study');
})();