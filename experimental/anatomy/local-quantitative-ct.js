/* Quantitative CT of the retained airspace candidate, not whole-lung
 * densitometry. No phase inference, disease classification or ventilation. */
(function(root){
'use strict';
const bins=[-1000,-950,-900,-850,-800,-700,-600,-500,-450,0];
function accumulator(){return {n:0,mean:0,m2:0,min:Infinity,max:-Infinity,low950:0,low856:0,valid:0,tissue:0,hist:Array(bins.length+1).fill(0)};}
function add(a,v){
 a.n++;const delta=v-a.mean;a.mean+=delta/a.n;a.m2+=delta*(v-a.mean);
 a.min=Math.min(a.min,v);a.max=Math.max(a.max,v);
 a.low950+=v< -950;a.low856+=v< -856;
 if(v>=-1000&&v<=0){a.valid++;a.tissue+=(v+1000)/1000;}
 let k=0;while(k<bins.length&&v>=bins[k])k++;a.hist[k]++;
}
function summarize(a,ml){
 return {voxels:a.n,volume_ml:a.n*ml,mean_HU:a.n?a.mean:null,std_HU:a.n?Math.sqrt(Math.max(0,a.m2/a.n)):null,min_HU:a.n?a.min:null,max_HU:a.n?a.max:null,
 below_minus950_fraction:a.n?a.low950/a.n:null,below_minus856_fraction:a.n?a.low856/a.n:null,
 model_valid_voxels:a.valid,model_valid_fraction:a.n?a.valid/a.n:null,model_valid_volume_ml:a.valid*ml,
 tissue_equivalent_ml:a.valid?a.tissue*ml:null,air_equivalent_ml:a.valid?(a.valid-a.tissue)*ml:null,
 histogram_counts:a.hist};
}
function run(volume,shape,stride,labels,airway,progress=()=>{}){
 const d=volume.dims,N=d.reduce((a,b)=>a*b,1),G=shape.reduce((a,b)=>a*b,1),a=volume.affine;
 if(N>100000000||G>3000000||labels.length!==N||airway.length!==N||shape.length!==3||stride.length!==3||shape.some((v,i)=>!Number.isInteger(v)||v<1||!Number.isInteger(stride[i])||stride[i]<1||v!==Math.ceil(d[i]/stride[i])))throw Error('Invalid quantitative CT grid');
 const det=a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])-a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])+a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]);
 const ml=Math.abs(det)/1000;if(!Number.isFinite(ml)||ml<=0)throw Error('Invalid physical voxel volume');
 const total=accumulator(),regions=Array.from({length:5},accumulator);
 // Interleaved float32: support count, mean HU, population SD HU,
 // water-equivalent tissue fraction, valid composition count. Empty
 // cells use zero fill; support/valid counts are mandatory validity gates.
 const fields=new Float32Array(G*5);let excluded=0,sourceCount=0,supported=0;
 const [nx,ny,nz]=shape;
 progress('Measuring native CT attenuation and regional composition');
 for(let k=0;k<nz;k++)for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
  const lo=[i,j,k].map((v,h)=>v*stride[h]),hi=lo.map((v,h)=>Math.min(d[h],v+stride[h]));
  let n=0,mean=0,m2=0,valid=0,tissue=0;
  for(let z=lo[2];z<hi[2];z++)for(let y=lo[1];y<hi[1];y++)for(let x=lo[0];x<hi[0];x++){
   const p=x+d[0]*(y+d[1]*z),label=labels[p];
   if(label>4||airway[p]>1)throw Error('Invalid candidate label or airway mask');
   if(!label)continue;
   sourceCount++;if(airway[p]){excluded++;continue;}
   const hu=volume.voxel(x,y,z);if(!Number.isFinite(hu))throw Error('Nonfinite quantitative CT voxel');
   add(total,hu);add(regions[label],hu);
   n++;const delta=hu-mean;mean+=delta/n;m2+=delta*(hu-mean);
   if(hu>=-1000&&hu<=0){valid++;tissue+=(hu+1000)/1000;}
  }
  const p=5*(i+nx*(j+ny*k));
  if(n){supported++;fields[p]=n;fields[p+1]=mean;fields[p+2]=Math.sqrt(Math.max(0,m2/n));fields[p+3]=valid?tissue/valid:0;fields[p+4]=valid;}
 }
 if(total.n+excluded!==sourceCount)throw Error('Quantitative support conservation failed');
 return {fields,quality:{schema:'pulmo.local-quantitative-ct/1',status:total.n?'CANDIDATE_MEASURED':'NOT_ASSESSED',review:'PENDING',clinical_navigation_allowed:false,
  respiratory_phase:'UNKNOWN',scope:'native retained airspace candidate excluding recovered airway mask',
  grid_shape:shape,stride_vox:stride,voxel_volume_ml:ml,source_candidate_voxels:sourceCount,excluded_airway_voxels:excluded,supported_grid_cells:supported,
  field_encoding:'float32-le interleaved x-fast blocks',channels:['support_count','mean_HU','std_HU','tissue_fraction','composition_valid_count'],
  histogram_edges_HU:bins,histogram_convention:'underflow; half-open intervals [edge_i,edge_i+1); overflow >= last edge',
  global:summarize(total,ml),regions:regions.slice(1).map((a,i)=>({label:i+1,...summarize(a,ml)})).filter(a=>a.voxels),
  limitations:['Input is intensity-selected airspace, not complete lung parenchyma; all distributions are selection-biased',
  'Threshold fractions are descriptive only: no respiratory phase or emphysema/air trapping diagnosis inferred',
  'Water-equivalent two-compartment approximation only within [-1000,0] HU; no extrapolation',
  'Blockwise density variation measures local HU dispersion, not ventilation, perfusion or material stiffness',
  'Unrecovered airways may remain; dense tissue and vessels excluded by upstream airspace selection']}};
}
root.PulmoLocalQuantitativeCT=Object.freeze({run});
})(typeof self!=='undefined'?self:globalThis);
