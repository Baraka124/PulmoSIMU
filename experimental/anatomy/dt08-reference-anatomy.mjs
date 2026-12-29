/* DT.08.6-B: manufactured, dimensionless lobar envelopes.
   Anatomical ordering and fissure orientation are schematic, not CT geometry.
   Each closed lobe uses an affine display deformation with exact volume ratio.
   Adjacent lobes have no contact/sliding mechanics. */
const TAU=2*Math.PI;
const lobeDefs=[
 {side:-1,low:t=>.03+.29*Math.sin(t),high:()=>1},
 {side:-1,low:()=>-1,high:t=>.03+.29*Math.sin(t)},
 {side:1,low:()=>.37,high:()=>1},
 {side:1,low:t=>-.32+.26*Math.sin(t),high:()=>.37},
 {side:1,low:()=>-1,high:t=>-.32+.26*Math.sin(t)}
];
export function signedVolume(vertices,faces){
 let volume=0;for(const [i,j,k] of faces){const a=vertices[i],b=vertices[j],c=vertices[k];volume+=(a[0]*(b[1]*c[2]-b[2]*c[1])+a[1]*(b[2]*c[0]-b[0]*c[2])+a[2]*(b[0]*c[1]-b[1]*c[0]))/6;}return volume;
}
function envelope(side,y,t){
 const v=(y+1)/2,rad=.10+.90*Math.pow(Math.sin(Math.PI*(.09+.87*v)),.60),width=rad*(1.02-.20*v),depth=rad*(.77-.17*v);
 // In this anterior schematic viewer-left is declared patient-left by labels
 // independent of clinical radiology conventions. Left medial contour indents.
 const medial=Math.max(0,-side*Math.cos(t)),anterior=Math.max(0,Math.sin(t));
 const notch=side===-1?.20*medial*anterior*Math.exp(-(((y+.20)/.47)**2)):0;
 return [side*(1.00+.06*(1-v))+width*Math.cos(t)+side*notch,1.66*y,depth*Math.sin(t)];
}
function mesh(def,ringCount=11,segments=32){
 const vertices=[],faces=[];
 for(let i=0;i<=ringCount;i++)for(let j=0;j<segments;j++){
  const t=TAU*j/segments,y=def.low(t)+(def.high(t)-def.low(t))*i/ringCount;vertices.push(envelope(def.side,y,t));
 }
 for(let i=0;i<ringCount;i++)for(let j=0;j<segments;j++){
  const a=i*segments+j,b=i*segments+(j+1)%segments,c=b+segments,d=a+segments;
  faces.push([a,b,c],[a,c,d]);
 }
 for(let k=0;k<2;k++){
  const base=k*ringCount*segments,ring=vertices.slice(base,base+segments),center=ring[0].map((_,a)=>ring.reduce((s,p)=>s+p[a],0)/segments),ci=vertices.push(center)-1;
  for(let j=0;j<segments;j++){const a=base+j,b=base+(j+1)%segments;faces.push(k?[ci,a,b]:[ci,b,a]);}
 }
 if(signedVolume(vertices,faces)<0)faces.forEach(f=>f.reverse());
 const center=vertices[0].map((_,a)=>vertices.reduce((s,p)=>s+p[a],0)/vertices.length);
 return {vertices,faces,center,volume:signedVolume(vertices,faces)};
}
export const referenceLobes=lobeDefs.map(d=>mesh(d));
export function deformLobe(lobe,ratio){
 if(!Number.isFinite(ratio)||ratio<=0)throw Error('Invalid volume ratio');
 const factors=[ratio**.2,ratio**.6,ratio**.2];
 return lobe.vertices.map(p=>p.map((x,i)=>lobe.center[i]+(x-lobe.center[i])*factors[i]));
}
