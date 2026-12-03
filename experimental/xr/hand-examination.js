/* HMI07–08: bounded direct scientific interaction; no clinical accuracy claim. */
(function(root){"use strict";
const f3=p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite),clamp=(v,l,h)=>Math.max(l,Math.min(h,v));
function distance(a,b,mmPerUnit=null){
 if(!f3(a)||!f3(b))return null;
 const d=Math.hypot(...a.map((v,i)=>v-b[i]));
 if(!Number.isFinite(d))return null;
 const physical=Number.isFinite(mmPerUnit)&&mmPerUnit>0;
 return {value:physical?d*mmPerUnit:d,unit:physical?'mm':'model units',sourceScaleEligible:physical,clinicalValidated:false};
}
function fraction(start,delta,span){return [start,delta,span].every(Number.isFinite)&&span>1e-8?clamp(start+delta/span,.05,.95):null;}
function detent(initial,delta){return Number.isInteger(initial)&&initial>=0&&initial<=2&&Number.isFinite(delta)?clamp(initial+Math.round(delta/(Math.PI/3)),0,2):null;}
function angleDelta(a,b){return Number.isFinite(a)&&Number.isFinite(b)?Math.atan2(Math.sin(b-a),Math.cos(b-a)):null;}
function createCapture(){let data=null,starts=0,stops=0;
 function begin(owner,kind,point,context){if(data||!Number.isInteger(owner)||owner<0||owner>1||!['section','slider','dial'].includes(kind)||!f3(point)||!context)return false;data={owner,kind,start:point.slice(),last:point.slice(),context};starts++;return true;}
 function end(owner=null){if(data&&(owner===null||data.owner===owner)){data=null;stops++;return true;}return false;}
 function move(owner,point,valid){if(!data||owner!==data.owner)return null;if(!valid||!f3(point)||Math.hypot(...point.map((v,i)=>v-data.last[i]))>.16){end(owner);return null;}data.last=point.slice();return data;}
 return {begin,end,move,current:()=>data,reset(){data=null;starts=stops=0;},snapshot:()=>({starts,stops,held:Boolean(data),headsetValidated:false})};}
function createDeck(T,parent){
 const group=new T.Group();group.name='hmi08-tangible-examination-controls';group.visible=false;parent.add(group);
 const body=new T.MeshStandardMaterial({color:0x344550,roughness:.98,metalness:0}),cap=new T.MeshStandardMaterial({color:0x9ab3c3,roughness:.94,metalness:0}),dark=new T.MeshStandardMaterial({color:0x1d282f,roughness:1,metalness:0});
 function mesh(g,m,x,y,z,p=group){const o=new T.Mesh(g,m);p.add(o);o.position.set(x,y,z);return o;}
 mesh(new T.BoxGeometry(.27,.024,.021),dark,-.19,.038,.045);
 const slider=mesh(new T.BoxGeometry(.033,.048,.035),cap,-.19,.038,.059);
 const dial=new T.Group();dial.position.set(.19,.038,.064);group.add(dial);
 const disk=mesh(new T.CylinderGeometry(.052,.052,.026,28),body,0,0,0,dial);disk.rotation.x=Math.PI/2;
 mesh(new T.BoxGeometry(.008,.037,.008),cap,0,.022,.018,dial);
 function update({visible,section,gainIndex}){group.visible=Boolean(visible);slider.visible=Boolean(section!==null);slider.position.x=-.19+(section===null?0:section-.5)*.24;dial.rotation.z=-Math.PI/3*gainIndex;}
 function candidate(worldPoint){if(!group.visible)return null;parent.updateWorldMatrix(true,true);const p=parent.worldToLocal(worldPoint.clone());if(p.z<.035||p.z>.13)return null;
 if(slider.visible&&p.distanceTo(slider.position)<.045)return {kind:'slider',point:p.toArray()};
 const x=p.x-dial.position.x,y=p.y-dial.position.y,r=Math.hypot(x,y);
 if(r>=.021&&r<=.071&&Math.abs(p.z-dial.position.z)<.06)return {kind:'dial',point:p.toArray(),angle:Math.atan2(y,x)};
 return null;}
 return {group,update,candidate,local:point=>parent.worldToLocal(point.clone()),dialCenter:()=>dial.position.clone()};
}
root.PulmoXRHandExamination=Object.freeze({distance,fraction,detent,angleDelta,createCapture,createDeck});if(typeof module!=='undefined')module.exports=root.PulmoXRHandExamination;
})(globalThis);
