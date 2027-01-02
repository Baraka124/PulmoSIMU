/* UI-F04 — organize existing simulation controls. No model data, solver calls,
   admission changes, or synthetic playback. Keep every original control in its task. */
(function(){
'use strict';
const $=id=>document.getElementById(id);
if(document.documentElement.dataset.uiF03Ready!=='true')return;
const el=(tag,cls,txt)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(txt)n.textContent=txt;return n;};
const panel=key=>$('task-'+key)?.querySelector(':scope > .review-panel');
const controls=key=>panel(key)?.querySelectorAll(':scope > .review-controls');
if(!['respiration','airflow','physiology','mechanics','optics'].every(key=>panel(key)))return;
function section(parent,title,nodes){
 if(!nodes.length||nodes.some(n=>!n||n.parentElement!==parent))return;
 const s=el('section','uif04-control-group');s.append(el('h3','uif04-group-title',title));
 parent.insertBefore(s,nodes[0]);s.append(...nodes);return s;
}
function direct(parent,id){let n=$(id);if(!n||!parent.contains(n))return null;while(n.parentElement!==parent)n=n.parentElement;return n;}
function span(parent,from,to){let n=direct(parent,from),end=direct(parent,to),list=[];if(!n||!end)return [];while(n){list.push(n);if(n===end)return list;n=n.nextElementSibling;}return [];}
function link(label,url){const a=el('a','uif04-reference-link',label);a.href=url;a.target='_blank';a.rel='noopener noreferrer';a.setAttribute('aria-label',label+' (opens a new tab)');return a;}
function context(key,txt,label,url){
 const p=panel(key);p.classList.add('uif04-simulation-panel');
 const scope=el('p','uif04-task-scope',txt);p.prepend(scope);
 const box=el('div','uif04-independent');box.append(el('span','uif04-independent-label','Independent reference'),link(label,url));p.append(box);
}
context('respiration','SOURCE-LINKED · PAIRED GEOMETRY','Synchronized reference playback','./dt08-regional-playback.html');
context('airflow','SOURCE-LINKED · PRESCRIBED BOUNDARIES','Manufactured boundary physics','./dt08-boundary-reference.html');
context('physiology','SOURCE-BOUND · IMPORTED RESULTS','Cardiopulmonary simulation workspace','./simulation-workspace.html');
context('mechanics','SOURCE-LINKED · ASSUMED MATERIAL PARAMETERS','Reciprocal compartment reference','./dt08-reciprocal-reference.html');
context('optics','SOURCE-LINKED · ASSUMED IMAGING PARAMETERS','Simulation workspace','./simulation-workspace.html');

const motion=panel('respiration'),motionControls=controls('respiration')[0];
const ctInputGroup=section(motion,'Paired CT inputs',[motionControls]);
// Keep the three file selectors separate from the phase slider and its gate.
const phaseNodes=[motionControls.querySelector('label[for="motion-phase"]'),$('motion-phase'),$('motion-value'),$('motion-clear')];
if(ctInputGroup&&phaseNodes.every(n=>n&&n.parentElement===motionControls)){
 const phaseGroup=el('div','uif04-phase-controls');
 phaseGroup.append(...phaseNodes);ctInputGroup.append(phaseGroup);
}
section(motion,'Mapped-point evidence',[$('motion-detail')]);
const assembly=el('section','uif04-control-group');
assembly.append(el('h3','uif04-group-title','Native assembly motion'),el('p','uif04-note','Build from accepted mask revisions and use the original paired-source audit. Motion controls remain withheld until the audit admits them.'));
const open=el('button','uif04-action','Open audited assembly motion');open.id='uif04-open-native-motion';open.type='button';
const motionDetails=$('twin-phase')?.closest('details.uif03-details');
if(motionDetails&&$('uif02-tab-surface')&&$('uif03-tab-objects')){
 open.addEventListener('click',()=>{
   // Delegate to the existing task/tab actions. Never enable an engine control.
   $('nav-segmentation').click();$('uif02-tab-surface').click();$('uif03-tab-objects').click();
   motionDetails.open=true;const summary=motionDetails.querySelector('summary');summary?.focus({preventScroll:true});summary?.scrollIntoView({block:'center'});
 });
 assembly.append(open);motion.insertBefore(assembly,motion.querySelector('.uif04-independent'));
 motionDetails.id='uif04-audited-motion';
 const back=el('button','uif04-action','Paired CT inputs');back.type='button';back.id='uif04-back-motion';
 back.addEventListener('click',()=>{$('nav-respiration').click();$('motion-ct').focus();});
 motionDetails.append(back);
}
const flow=panel('airflow');
section(flow,'Reviewed native branch subset',span(flow,'local-flow-branches','local-flow-paths'));
section(flow,'Boundary conditions and assumptions',span(flow,'local-flow-root','local-flow-attest'));
section(flow,'Run and inspect evidence',span(flow,'local-flow-run','local-flow-results'));
const phys=panel('physiology');
section(phys,'Local execution and result import',span(phys,'session-folder','physiology-files').concat(direct(phys,'physiology-files')?.nextElementSibling?.tagName==='P'?[direct(phys,'physiology-files').nextElementSibling]:[]));
section(phys,'Result review',span(phys,'physiology-summary','physiology-clear'));
const mech=panel('mechanics'),mechCtrl=[...controls('mechanics')];
section(mech,'Geometry and endpoint',mechCtrl.slice(0,1));
section(mech,'Prescribed shaft parameters',mechCtrl.slice(1,2));
section(mech,'Mechanics evidence',span(mech,'shaft-plot','shaft-detail'));
const opt=panel('optics'),optCtrl=[...controls('optics')];
section(opt,'Camera and reference inputs',optCtrl);
section(opt,'Frame review',span(opt,'optic-canvas','optic-detail'));
document.documentElement.dataset.uiF04Ready='true';
})();
