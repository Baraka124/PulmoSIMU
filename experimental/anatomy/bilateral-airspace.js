/* Research-only bilateral airspace candidates.
 * The tissue-envelope centre is a proxy, not a verified sagittal landmark.
 * No removal of medial airway or tissue; uncertain voxels remain unassigned.
 */
(function(root){
'use strict';
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const quantile=(a,p)=>a[Math.floor((a.length-1)*p)];
function partition(volume,shape,stride,fractions,groups){
 const [nx,ny,nz]=shape,N=groups.length,d=volume.dims,a=volume.affine;
 const names={1:'left_airspace_candidate',2:'right_airspace_candidate',3:'unresolved_medial_airspace'};
 const fallback=(reason,details={})=>({groups:Uint8Array.from(groups,(g,i)=>fractions[i]>0?g+2:0),
   names:{3:'unresolved_airspace_component_1',4:'unresolved_airspace_component_2'},
   evidence:{status:'UNRESOLVED',reason,...details}});
 const spacing=[0,1,2].map(j=>Math.hypot(...a.slice(0,3).map(r=>r[j])));
 if(Math.abs(a[0][0])/spacing[0]<.98||Math.abs(a[2][2])/spacing[2]<.98)
  return fallback('Expected near-axial source with first axis aligned to RAS left/right');
 const coord=(i,h)=>(i*stride[h]+Math.min(d[h],(i+1)*stride[h])-1)/2;
 let kMin=nz,kMax=-1;
 for(let p=0;p<N;p++)if(fractions[p]>0){const k=Math.floor(p/(nx*ny));kMin=Math.min(kMin,k);kMax=Math.max(kMax,k);}
 if(kMax<kMin)return fallback('No candidate support');
 const envelopes=[];
 for(const f of [.25,.5,.75]){
  const k=Math.round(kMin+(kMax-kMin)*f),z=coord(k,2),xs=[];
  for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
   const x=coord(i,0),y=coord(j,1),hu=volume.voxel(x,y,z);
   if(Number.isFinite(hu)&&hu>=-300&&hu<=2000)xs.push(volume.ras(x,y,z)[0]);
  }
  if(xs.length>=20){xs.sort((a,b)=>a-b);const lo=quantile(xs,.03),hi=quantile(xs,.97);if(hi-lo>=35)envelopes.push({mid:(lo+hi)/2,width:hi-lo});}
 }
 if(envelopes.length<2)return fallback('Insufficient tissue-envelope evidence');
 const mids=envelopes.map(e=>e.mid).sort((a,b)=>a-b),widths=envelopes.map(e=>e.width).sort((a,b)=>a-b);
 const mid=quantile(mids,.5),width=quantile(widths,.5),band=clamp(width*.035,2,10);
 const evidence={midline_proxy_RAS_x_mm:mid,medial_half_width_mm:band,tissue_envelope_width_mm:width,
  envelope_centre_range_mm:mids.at(-1)-mids[0],midline_method:'median central-slice tissue-envelope percentile midpoint'};
 if(mids.at(-1)-mids[0]>Math.max(6,width*.07))return fallback('Unstable tissue-envelope midpoint',evidence);
 const mass=new Float64Array(N),side=new Uint8Array(N),hist=new Map(),stats=new Map();let total=0,left=0,right=0,central=0;
 for(let p=0;p<N;p++){
  if(!groups[p]||fractions[p]<=0)continue;
  const i=p%nx,j=Math.floor(p/nx)%ny,k=Math.floor(p/(nx*ny));
  const xyz=[coord(i,0),coord(j,1),coord(k,2)];
  const x=volume.ras(...xyz)[0]-mid;
  const w=fractions[p]*[i,j,k].reduce((m,v,h)=>m*(Math.min(d[h],(v+1)*stride[h])-v*stride[h]),1);
  mass[p]=w;total+=w;
  const region=x< -band?1:x>band?2:3;side[p]=region;
  if(region===1)left+=w;else if(region===2)right+=w;else central+=w;
  const bin=Math.floor((x+band)/(2*band));hist.set(bin,(hist.get(bin)||0)+w);
  if(!stats.has(groups[p]))stats.set(groups[p],[0,0,0,0]);
  const st=stats.get(groups[p]);st[0]+=w;st[region]+=w;
 }
 if(!total||Math.min(left,right)/total<.15)return fallback('Insufficient bilateral lateral mass',evidence);
 const sorted=[...stats.entries()];const byGroup=new Map();
 for(const [g,s] of sorted){
  if(s[1]/s[0]>=.97)byGroup.set(g,1);
  else if(s[2]/s[0]>=.97)byGroup.set(g,2);
 }
 if(byGroup.size===stats.size&&new Set(byGroup.values()).size===2){
  return {groups:Uint8Array.from(groups,(g,i)=>fractions[i]>0?(byGroup.get(g)||0):0),names,
    evidence:{...evidence,status:'BILATERAL_CANDIDATES',method:'distinct predominantly lateral coarse components',central_fraction:central/total}};
 }
 const lp=Math.max(0,...[...hist].filter(([k])=>k<0).map(([,v])=>v));
 const rp=Math.max(0,...[...hist].filter(([k])=>k>0).map(([,v])=>v));
 const ratio=central/Math.max(1,Math.min(lp,rp));
 if(ratio>.25||central/total>.08)return fallback('No sufficiently narrow medial bottleneck',{...evidence,central_to_lateral_peak_ratio:ratio});
 // The central region remains unassigned. Require each lateral region to
 // contain one dominant 6-connected component, not a collection of fragments.
 const out=new Uint8Array(N),visited=new Uint8Array(N),queue=new Int32Array(N),plane=nx*ny;
 for(const region of [1,2]){
  let bestStart=-1,bestMass=0;
  function flood(start,mark,emit){
   let h=0,t=0,sum=0;queue[t++]=start;visited[start]=mark;
   const push=p=>{if(side[p]===region&&visited[p]!==mark){visited[p]=mark;queue[t++]=p;}};
   while(h<t){const p=queue[h++],x=p%nx,y=Math.floor(p/nx)%ny,z=Math.floor(p/plane);sum+=mass[p];if(emit)out[p]=region;
    if(x>0)push(p-1);if(x<nx-1)push(p+1);if(y>0)push(p-nx);if(y<ny-1)push(p+nx);if(z>0)push(p-plane);if(z<nz-1)push(p+plane);
   }return sum;
  }
  for(let p=0;p<N;p++)if(side[p]===region&&!visited[p]){const w=flood(p,1,false);if(w>bestMass){bestMass=w;bestStart=p;}}
  if(bestStart<0||bestMass/(region===1?left:right)<.9)return fallback('Lateral support is too fragmented',evidence);
  flood(bestStart,2,true);
 }
 for(let p=0;p<N;p++)if(side[p]&&!out[p])out[p]=3;
 return {groups:out,names,evidence:{...evidence,status:'BILATERAL_CANDIDATES',method:'medial bottleneck with dominant lateral components',
   central_to_lateral_peak_ratio:ratio,central_fraction:central/total}};
}
root.PulmoBilateralAirspace=Object.freeze({partition});
})(typeof self!=='undefined'?self:globalThis);
