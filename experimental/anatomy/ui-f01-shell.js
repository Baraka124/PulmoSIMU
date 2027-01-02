/* UI-F01 presentation adapter. Does not read CT, mask, case receipts or solver
   state. Keeps original workstation-shell controls and all source gates intact. */
(function(){
'use strict';
const $=id=>document.getElementById(id);
const shell=document.querySelector('.scientific-shell'),view=document.querySelector('.work-viewports');
const nav=$('uif01-navigator'),dock=$('uif01-tool-dock'),handle=$('uif01-dock-resize');
const focus=$('uif01-focus'),layers=$('uif01-layers'),close=$('uif01-close-inspector');
const navigator=$('toggle-navigator'),inspector=$('toggle-inspector');
if(!shell||!view||!nav||!dock||!handle||!focus||!layers||!navigator||!inspector||!close)return;
const desktop=window.matchMedia('(min-width:851px)'),KEY='pulmosimu.ui-f01.dock-width';
const clamp=(v,min,max)=>Math.max(min,Math.min(max,v));
let preferred=320,resizeFrame=0,drag=null,previousState='';
try{const saved=localStorage.getItem(KEY);if(saved!==null&&Number.isFinite(Number(saved)))preferred=clamp(Math.round(Number(saved)),260,480);}catch{}
const active=()=>!shell.classList.contains('case-welcome-mode');
const focused=()=>shell.classList.contains('uif01-focus');
const hiddenLayers=()=>shell.classList.contains('uif01-layers-hidden');
const hiddenNav=()=>shell.classList.contains('navigator-collapsed');
const hiddenDock=()=>shell.classList.contains('inspector-collapsed');
function limits(){
 const navWidth=hiddenNav()||focused()?0:nav.getBoundingClientRect().width;
 return {min:260,max:Math.min(480,Math.max(260,Math.floor(shell.clientWidth-navWidth-350)))};
}
function applyWidth(value,save=false){
 const {min,max}=limits();const width=clamp(Math.round(value),min,max);
 if(save){preferred=width;try{localStorage.setItem(KEY,String(width));}catch{}}
 document.body.style.setProperty('--ui-dock',width+'px');
 handle.setAttribute('aria-valuemin',String(min));handle.setAttribute('aria-valuemax',String(max));handle.setAttribute('aria-valuenow',String(width));handle.setAttribute('aria-valuetext',width+' pixels');
 return width;
}
function redraw(){
 if(resizeFrame)return;
 resizeFrame=requestAnimationFrame(()=>{resizeFrame=0;window.dispatchEvent(new Event('resize'));});
}
function sync(){
 const isFocus=focused(),isActive=active();
 focus.setAttribute('aria-pressed',String(isFocus));focus.textContent=isFocus?'Exit focus':'Focus view';
 focus.title=isFocus?'Restore docks and layers (Escape)':'Maximize imaging canvas (Escape to restore)';
 layers.setAttribute('aria-expanded',String(!hiddenLayers()&&!isFocus));
 navigator.setAttribute('aria-expanded',String(!hiddenNav()&&!isFocus));
 inspector.setAttribute('aria-expanded',String(!hiddenDock()&&!isFocus));
 navigator.disabled=inspector.disabled=layers.disabled=isFocus;
 // Existing dock toggles remain the sole owners of their collapsed state.
 if(desktop.matches&&isActive&&!hiddenDock()&&!isFocus&&!drag)applyWidth(preferred);
 const state=[isActive,isFocus,hiddenLayers(),hiddenNav(),hiddenDock(),view.dataset.layout,view.dataset.plane].join('|');
 if(state!==previousState){previousState=state;redraw();}
}
function setFocus(value){
 if(!active())return;
 shell.classList.toggle('uif01-focus',value);sync();
}
focus.addEventListener('click',()=>setFocus(!focused()));
layers.addEventListener('click',()=>{if(!focused()){shell.classList.toggle('uif01-layers-hidden');sync();}});
close.addEventListener('click',()=>{if(!focused()&&!hiddenDock()){inspector.click();inspector.focus();}});
document.addEventListener('keydown',e=>{
 if(e.key==='Escape'&&focused()&&!document.querySelector('dialog[open],.app-menu details[open]')){
  e.preventDefault();setFocus(false);focus.focus();
 }
});
handle.addEventListener('keydown',e=>{
 if(!desktop.matches||hiddenDock()||focused())return;
 const current=Number(handle.getAttribute('aria-valuenow')),bounds=limits(),step=e.shiftKey?40:12;
 let next;if(e.key==='ArrowLeft')next=current+step;else if(e.key==='ArrowRight')next=current-step;else if(e.key==='Home')next=bounds.min;else if(e.key==='End')next=bounds.max;else return;
 e.preventDefault();applyWidth(next,true);redraw();
});
handle.addEventListener('pointerdown',e=>{
 if(e.button!==0||!desktop.matches||hiddenDock()||focused())return;
 e.preventDefault();handle.focus();drag={id:e.pointerId,x:e.clientX,width:dock.getBoundingClientRect().width};
 handle.setPointerCapture(e.pointerId);handle.classList.add('is-resizing');
});
handle.addEventListener('pointermove',e=>{if(drag?.id===e.pointerId)applyWidth(drag.width+drag.x-e.clientX);});
function finish(e){
 if(!drag||drag.id!==e.pointerId)return;
 const width=Number(handle.getAttribute('aria-valuenow'));drag=null;handle.classList.remove('is-resizing');
 applyWidth(width,true);redraw();
}
handle.addEventListener('pointerup',finish);handle.addEventListener('pointercancel',finish);handle.addEventListener('lostpointercapture',finish);
new MutationObserver(sync).observe(shell,{attributes:true,attributeFilter:['class']});
new MutationObserver(sync).observe(view,{attributes:true,attributeFilter:['data-layout','data-plane']});
window.addEventListener('resize',()=>{if(desktop.matches&&active()&&!hiddenDock()&&!focused()&&!drag)applyWidth(preferred);});
desktop.addEventListener('change',()=>{if(!desktop.matches&&drag){drag=null;handle.classList.remove('is-resizing');}sync();});
sync();
document.documentElement.dataset.uiF01Ready='true';
})();
