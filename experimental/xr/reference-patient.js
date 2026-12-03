(function patient(root){
'use strict';
const v3=p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite),sub=(a,b)=>a.map((x,i)=>x-b[i]),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=p=>Math.hypot(...p),unit=p=>{const n=norm(p);if(n<.001)throw Error('Invalid orientation');return p.map(v=>v/n);};
const dimensions=Object.freeze({bedLengthM:2.10,bedWidthM:.72,neckHeightM:.95,mouthLocal:[0,.19,.155],bodyLengthM:1.87});
function placement({head,forward,floor}){
 if(!v3(head)||!v3(forward)||!Number.isFinite(floor))throw Error('Invalid placement');
 // Head-end operator, body axis extends away from the operator. Right-handed frame.
 const F=unit([forward[0],0,forward[2]]),R=[-F[2],0,F[0]],X=R.map(v=>-v),Y=F.map(v=>-v),Z=[0,1,0];
 const neck=[head[0]+F[0]*.68,floor+dimensions.neckHeightM,head[2]+F[2]*.68];
 return {neck,basis:[X,Y,Z],floor,orientation:'SUPINE_REFERENCE_HEAD_END'};
}
function toWorld(spec,p){return spec.neck.map((x,i)=>x+spec.basis.reduce((s,b,j)=>s+b[i]*p[j],0));}
function toLocal(spec,p){const d=sub(p,spec.neck);return spec.basis.map(b=>dot(b,d));}
function operatorZone(spec,head){
 if(!spec||!v3(head))return {allowed:false,state:'NO_TRACKED_OPERATOR'};
 const p=toLocal(spec,head),mouth=dimensions.mouthLocal,d=Math.hypot(p[0]-mouth[0],p[1]-mouth[1]),above=p[2];
 // Head projection must be outside the mattress or at its head end.
 const outside=Math.abs(p[0])>=.34||p[1]>=.37;
 const allowed=outside&&d>=.28&&d<=1.15&&above>=.18&&above<=1.40;
 return {allowed,state:allowed?'OPERATOR_ZONE':'APPROACH_HEAD_OF_BED',horizontalDistanceM:d,heightAboveNeckM:above};
}
function createVisual(THREE,scene){
 const g=new THREE.Group();g.name='R01 reference supine manikin and bed';g.visible=false;scene.add(g);
 const skin=new THREE.MeshStandardMaterial({color:0xb9aaa0,roughness:.82});
 const transparent=skin.clone();transparent.transparent=true;transparent.opacity=.18;transparent.depthWrite=false;
 const sheet=new THREE.MeshStandardMaterial({color:0x899aa3,roughness:.96}),sheetTransparent=sheet.clone();sheetTransparent.transparent=true;sheetTransparent.opacity=.13;sheetTransparent.depthWrite=false;
 const metal=new THREE.MeshStandardMaterial({color:0x87949a,roughness:.42,metalness:.45}),base=new THREE.MeshStandardMaterial({color:0x30383d,roughness:.77}),mattress=new THREE.MeshStandardMaterial({color:0xd0d5d2,roughness:.94}),dark=new THREE.MeshStandardMaterial({color:0x3d2e30,roughness:.9});
 const body=new THREE.Group();g.add(body);const parts=[];
 const sphere=new THREE.SphereGeometry(1,24,16),box=new THREE.BoxGeometry(1,1,1),cyl=new THREE.CylinderGeometry(1,1,1,12);
 function mesh(geo,mat,p,s,parent=g){const m=new THREE.Mesh(geo,mat);m.position.set(...p);m.scale.set(...s);parent.add(m);return m;}
 function ell(p,s,mat=skin){const m=mesh(sphere,mat,p,s,body);parts.push({m,mat});return m;}
 function block(p,s,mat=base){return mesh(box,mat,p,s);}
 // Articulated-looking procedure trolley with separate platform, mattress and undercarriage.
 block([0,-.60,-.17],[.72,2.10,.10],base);
 const trim=new THREE.MeshStandardMaterial({color:0x68828d,roughness:.88,metalness:0});
 const padMat=new THREE.MeshStandardMaterial({color:0xc2cbca,roughness:.96});
 block([0,-1.59,-.116],[.70,.052,.095],trim);
 for(const x of [-.35,.35]){block([x,-.55,-.155],[.035,1.52,.045],trim);for(const y of [-.97,-.40])block([x,y,-.235],[.028,.065,.14],metal);}
 // Low side rails remain below the patient surface and leave the head end open.
 for(const x of [-.374,.374]){block([x,-.73,-.091],[.028,.92,.035],metal);for(const y of [-1.17,-.29])block([x,y,-.14],[.028,.027,.12],metal);}
 block([0,-.60,-.223],[.55,1.56,.035],padMat);
 for(const s of [-1,1]){block([s*.35,-.60,-.133],[.025,2.02,.035],metal);block([s*.34,-.60,-.22],[.025,1.55,.026],metal);}
 block([0,-.60,-.10],[.68,2.03,.07],mattress);
 for(const y of [-1.61,.405])block([0,y,-.106],[.64,.028,.055],mattress);
 block([0,-.60,-.73],[.53,1.42,.12],base);
 block([0,-.60,-.43],[.23,.54,.43],metal);block([0,-.60,-.65],[.35,.73,.10],base);
 for(const y of [-1.12,-.10]){block([0,y,-.46],[.18,.22,.49],metal);block([0,y,-.89],[.63,.12,.08],base);for(const x of [-.27,.27]){const wheel=mesh(cyl,base,[x,y,-.905],[.043,.065,.043]);wheel.rotation.z=Math.PI/2;}}
 block([0,.18,-.045],[.36,.36,.06],mattress);
 // Sculpted synthetic adult reference, not a patient scan.
 function sculpt(p,s,mat,deform){const geo=new THREE.SphereGeometry(1,48,32),a=geo.attributes.position;for(let i=0;i<a.count;i++){const v=deform(a.getX(i),a.getY(i),a.getZ(i));a.setXYZ(i,...v);}geo.computeVertexNormals();const m=mesh(geo,mat,p,s,body);parts.push({m,mat});return m;}
 const bell=(x,y,cx,cy,wx,wy)=>Math.exp(-(((x-cx)/wx)**2+((y-cy)/wy)**2));
 sculpt([0,.205,.055],[.091,.132,.098],skin,(x,y,z)=>{const face=Math.max(0,z)**4,lower=Math.max(0,-y);return [x*(1-.22*lower**1.4),y,z+face*(.08*bell(x,y,0,.36,.85,.15)+.17*bell(x,y,0,.09,.19,.36)+.18*bell(x,y,0,-.08,.24,.16)+.10*bell(Math.abs(x),y,.55,-.10,.23,.29)-.13*bell(Math.abs(x),y,.43,.30,.28,.14)+.12*bell(x,y,0,-.70,.44,.18))];});
 sculpt([0,.071,.006],[.067,.105,.073],skin,(x,y,z)=>[x*(.83+.17*(1-y)/2),y,z]);
 sculpt([0,-.39,.009],[.225,.43,.126],sheet,(x,y,z)=>[x*(.84+.12*Math.sin((y+1)*2.9)+.04*Math.cos(y*7)),y,z+.018*Math.cos(x*20+y*5)*Math.max(0,z)]);
 sculpt([0,-.98,.012],[.178,.49,.093],sheet,(x,y,z)=>[x*(.86+.14*(y+1)/2),y,z+.025*Math.cos(x*16+y*4)*Math.max(0,z)]);
 for(const s of [-1,1]){const arm=sculpt([s*.226,-.335,.001],[.063,.235,.055],sheet,(x,y,z)=>[x*(.8+.2*(y+1)/2),y,z]);arm.rotation.z=s*.10;ell([s*.233,-.575,-.002],[.041,.105,.032]);for(let i=0;i<4;i++)ell([s*(.208+i*.015),-.652,-.001],[.008,.038-i*.003,.011]);ell([s*.196,-.603,.014],[.014,.035,.014]);ell([s*.086,-1.39,-.007],[.064,.112,.067],sheet);const ear=ell([s*.089,.207,.037],[.014,.033,.023]);ear.rotation.y=s*.17;const lid=ell([s*.035,.244,.137],[.022,.0032,.005],dark);lid.rotation.z=s*.045;ell([s*.016,.193,.157],[.006,.004,.003],dark);}
 const lips=new THREE.MeshStandardMaterial({color:0x94736e,roughness:.88});ell([0,.187,.155],[.033,.014,.007],lips);
 const mouth=mesh(sphere,dark,dimensions.mouthLocal,[.025,.006,.008],g);mouth.name='Reference mouth landmark (not reconstructed upper airway)';
 mesh(new THREE.SphereGeometry(1,32,20),mattress,[0,.20,-.064],[.20,.215,.055]);
 let spec=null,view='external';
 function setView(next){if(!['external','transparent','internal'].includes(next))throw Error('Invalid patient view');view=next;body.visible=next!=='internal';mouth.visible=next!=='internal';for(const {m,mat} of parts)m.material=next==='transparent'?(mat===sheet?sheetTransparent:transparent):mat;}
 function place(p){spec=p;g.position.set(...p.neck);g.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(...p.basis.map(v=>new THREE.Vector3(...v))));g.updateWorldMatrix(true,false);g.visible=true;setView('external');}
 return {group:g,place,setView,hide(){g.visible=false;spec=null;},mouthWorld(){return spec?new THREE.Vector3(...toWorld(spec,dimensions.mouthLocal)):null;},zone(head){return operatorZone(spec,head);},snapshot(){return {active:!!spec,view,referenceManikin:true,visualModel:'SCULPTED_SYNTHETIC_ADULT_ON_PROCEDURE_TROLLEY',headEndOperator:true,sourceRegistered:false,upperAirwayReconstructed:false,physicalCollisionSolved:false,placement:spec?{...spec}:null};}};
}
root.PulmoXRPatient=Object.freeze({dimensions,placement,toWorld,toLocal,operatorZone,createVisual});
})(typeof window!=='undefined'?window:globalThis);
