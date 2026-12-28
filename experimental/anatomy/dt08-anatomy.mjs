/* DT.08.1–2: local, hash-bound native labels. No segmentation or upload. */
import './nifti-source.js';
export const LABELS=Object.freeze({1:'LUL',2:'LLL',3:'RUL',4:'RML',5:'RLL'});
export const SCHEMA='pulmo.dt08-source-anatomy/1';
const MAX_BYTES=256*1024*1024,MAX_VOXELS=60_000_000;
const finite=Number.isFinite, sum=a=>a.reduce((s,x)=>s+x,0);
function require(ok,msg){if(!ok)throw Error(msg)}
const hex=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);
export async function digest(buffer){
 return Array.from(new Uint8Array(await globalThis.crypto.subtle.digest('SHA-256',buffer)),b=>b.toString(16).padStart(2,'0')).join('');
}
async function unpack(input){
 require(input instanceof ArrayBuffer&&input.byteLength>=2&&input.byteLength<=MAX_BYTES,'File exceeds local size budget or is empty');
 const b=new Uint8Array(input,0,2);
 if(b[0]!==31||b[1]!==139)return input;
 require(typeof DecompressionStream==='function','Browser does not support local gzip decoding');
 const reader=new Blob([input]).stream().pipeThrough(new DecompressionStream('gzip')).getReader();
 let chunks=[],length=0;
 try{
  for(;;){const {done,value}=await reader.read();if(done)break;
   length+=value.byteLength;require(length<=MAX_BYTES,'Inflated NIfTI exceeds local size budget');chunks.push(value);}
 }catch(e){await reader.cancel();throw e}
 const out=new Uint8Array(length);let off=0;
 for(const chunk of chunks){out.set(chunk,off);off+=chunk.length}
 return out.buffer;
}
const close=(a,b,tol=1e-4)=>finite(a)&&finite(b)&&Math.abs(a-b)<=tol;
function determinant(m){
 const [a,b,c]=m;return a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0]);
}
function header(buffer,labels=false){
 const v=globalThis.PulmoNiftiSource.readNifti(buffer),d=new DataView(buffer),le=v.littleEndian;
 const f=o=>d.getFloat32(o,le),i=o=>d.getInt16(o,le);
 require([110,43,49,0].every((x,j)=>d.getUint8(344+j)===x),'Expected single-file NIfTI-1 magic');
 const n=v.dims.reduce((p,x)=>p*x,1);
 require(n<=MAX_VOXELS&&v.spatialUnit===2,'Expected bounded native millimetre grid');
 const offset=f(108);require(Number.isInteger(offset)&&offset>=352,'Invalid native data offset');
 const a=v.affine,cols=[0,1,2].map(j=>a.slice(0,3).map(r=>r[j])),spacing=cols.map(c=>Math.hypot(...c));
 require(spacing.every((s,j)=>s>=.1&&s<=10&&close(s,v.spacing[j])),'Affine spacing mismatch');
 for(let j=0;j<3;j++)for(let k=j+1;k<3;k++)
  require(Math.abs(sum(cols[j].map((x,r)=>x*cols[k][r]))/(spacing[j]*spacing[k]))<=1e-5,'Nonorthogonal grid');
 // If qform is supplied, independently reconstruct it and require agreement.
 require(i(252)>=0,'Invalid qform code');
 if(i(252)>0){
  let b=f(256),c=f(260),e=f(264),w2=1-b*b-c*c-e*e;
  require([b,c,e,w2].every(finite)&&w2>=-1e-5,'Invalid qform quaternion');
  let w=Math.sqrt(Math.max(0,w2));if(w2<1e-7){const s=Math.hypot(b,c,e);b/=s;c/=s;e/=s;w=0}
  const r=[[w*w+b*b-c*c-e*e,2*(b*c-w*e),2*(b*e+w*c)],
   [2*(b*c+w*e),w*w+c*c-b*b-e*e,2*(c*e-w*b)],
   [2*(b*e-w*c),2*(c*e+w*b),w*w+e*e-b*b-c*c]];
  const qfac=f(76);require(qfac===0||qfac===1||qfac===-1,'Invalid qform handedness');
  require(r.every((row,j)=>row.every((x,k)=>close(x*spacing[k]*(k===2&&qfac<0?-1:1),a[j][k]))&&close(f(268+4*j),a[j][3])),'qform and sform disagree');
 }
 if(labels){
  require(v.datatype===2&&(f(112)===0||f(112)===1)&&f(116)===0,'Lobar labelmap must be unscaled uint8');
 }
 // No scaling of CT voxels is performed: source verification, not densitometry.
 return {v,offset,n,spacing,voxel_ml:Math.abs(determinant(a))/1000};
}
function binding(manifest){
 require(manifest&&manifest.schema==='pulmo.dt08-input/1'&&hex(manifest.ct_sha256),'Expected CT SHA-256 from the source receipt');
 require(manifest.lobes_sha256===null||hex(manifest.lobes_sha256),'Expected lobar mask SHA-256 or null');
 require(['UNKNOWN','INSPIRATION','EXPIRATION','OTHER'].includes(manifest.acquisition_phase),'Explicit scan acquisition phase required');
 if(manifest.lobes_sha256!==null){
  require(manifest.ct_sha256!==manifest.lobes_sha256,'CT and labelmap must be distinct source files');
  require(manifest.label_convention==='PULMO_ATLAS_1_LUL_2_LLL_3_RUL_4_RML_5_RLL','Unsupported or unspecified lobe-label convention');
  require(manifest.same_source_attested===true,'Matching CT-mask provenance must be confirmed from the source receipt');
 }
}
function gridMatch(ct,lab){
 require(ct.v.dims.every((n,i)=>n===lab.v.dims[i])&&ct.v.affine.every((r,i)=>r.every((x,j)=>close(x,lab.v.affine[i][j]))),'Source and lobe mask native grids differ');
}
function nativeMetrics(data,h){
 const [nx,ny,nz]=h.v.dims,plane=nx*ny;
 const counts=Array(6).fill(0),coords=Array.from({length:6},()=>[0,0,0]),
 lo=Array.from({length:6},()=>[nx,ny,nz]),hi=Array.from({length:6},()=>[-1,-1,-1]);
 let contacts=0;
 const cross=(a,b)=>a>0&&b>0&&((a<=2)!==(b<=2));
 for(let z=0,p=0;z<nz;z++)for(let y=0;y<ny;y++)for(let x=0;x<nx;x++,p++){
  const l=data[p];require(l<=5,'Unexpected native label (expected 0–5)');
  if(!l)continue;
  counts[l]++;coords[l][0]+=x;coords[l][1]+=y;coords[l][2]+=z;
  if(x<lo[l][0])lo[l][0]=x;if(y<lo[l][1])lo[l][1]=y;if(z<lo[l][2])lo[l][2]=z;
  if(x>hi[l][0])hi[l][0]=x;if(y>hi[l][1])hi[l][1]=y;if(z>hi[l][2])hi[l][2]=z;
  if(x+1<nx&&cross(l,data[p+1]))contacts++;
  if(y+1<ny&&cross(l,data[p+nx]))contacts++;
  if(z+1<nz&&cross(l,data[p+plane]))contacts++;
 }
 const total=sum(counts.slice(1)),flags=[],rows=[];
 for(let l=1;l<=5;l++){
  const n=counts[l],faces=[];
  if(n){
   for(let j=0;j<3;j++){if(lo[l][j]===0)faces.push(j+':min');if(hi[l][j]===h.v.dims[j]-1)faces.push(j+':max')}
   if(faces.length)flags.push(LABELS[l]+':GRID_EDGE_CONTACT');
  }else flags.push(LABELS[l]+':MISSING');
  rows.push({label:l,lobe:LABELS[l],voxel_count:n,volume_ml:n*h.voxel_ml,fraction:total?n/total:null,
   centroid_ras_mm:n?h.v.ras(...coords[l].map(x=>x/n)):null,bounds_ijk:n?lo[l].map((x,j)=>[x,hi[l][j]+1]):null,boundary_faces:faces});
 }
 if(contacts)flags.push('CROSS_BILATERAL_FACE_CONTACT');
 if(counts.slice(1).every(n=>n>0)){
  const side=rows=>sum(rows.map(r=>r.voxel_count*r.centroid_ras_mm[0]))/sum(rows.map(r=>r.voxel_count));
  if(!(side(rows.slice(2))>side(rows.slice(0,2))))flags.push('BILATERAL_CENTROID_ORDER_CONFLICT');
 }
 return {lobes:rows,labeled_voxels:total,total_labeled_volume_ml:total*h.voxel_ml,cross_bilateral_face_contacts:contacts,flags};
}
export async function inspectSource({ct,labels=null,manifest}){
 binding(manifest);require(ct instanceof ArrayBuffer&&ct.byteLength<=MAX_BYTES,'CT file missing or exceeds size budget');
 require(await digest(ct)===manifest.ct_sha256,'CT SHA-256 mismatch');
 const h=header(await unpack(ct));
 const report={schema:SCHEMA,state:'SOURCE_VERIFIED_MASK_MISSING',ct_sha256:manifest.ct_sha256,
  lobes_sha256:null,acquisition_phase:manifest.acquisition_phase,grid:{shape:h.v.dims,affine_ras_mm:h.v.affine,spacing_mm:h.spacing,voxel_volume_ml:h.voxel_ml},
  lobar:null,source_verification:'BYTE_HASH_AND_NATIVE_HEADER_MATCH',clinical_validated:false,anatomical_review:'PENDING',
  limitations:['Hash match is not proof of segmentation validity or source-series correspondence.',
   'Source labels are segmentation candidates; CT mask volume is not functional resting gas volume.',
   'No fissure accuracy, connected-component review, pulmonary function or flow is verified.']};
 if(labels===null){require(manifest.lobes_sha256===null,'Expected lobar label file is missing');return report}
 require(manifest.lobes_sha256&&labels instanceof ArrayBuffer&&labels.byteLength<=MAX_BYTES,'Mask receipt and bounded label file required');
 require(await digest(labels)===manifest.lobes_sha256,'Lobe mask SHA-256 mismatch');
 const unpacked=await unpack(labels),lab=header(unpacked,true);gridMatch(h,lab);
 report.lobes_sha256=manifest.lobes_sha256;report.lobar=nativeMetrics(new Uint8Array(unpacked,lab.offset,lab.n),h);
 report.state=report.lobar.flags.length?'LOBE_QA_BLOCKED':'NATIVE_LOBES_REVIEW_PENDING';
 return report;
}

// Owner-scoped hosted atlas path. The source CT grid comes from the immutable
// normalized-source publication receipt; only the labelmap bytes are re-read.
export async function inspectPublishedLabel({labels,manifest,sourceFrame}){
 binding(manifest);
 require(sourceFrame?.ct_sha256===manifest.ct_sha256&&manifest.lobes_sha256,
  'Normalized source grid and both source identities required');
 require(labels instanceof ArrayBuffer&&labels.byteLength<=MAX_BYTES,'Bounded native label file required');
 require(await digest(labels)===manifest.lobes_sha256,'Published label byte identity mismatch');
 const unpacked=await unpack(labels),lab=header(unpacked,true);
 const shape=sourceFrame.shape,a=sourceFrame.affine_ras_mm;
 require(Array.isArray(shape)&&shape.length===3&&shape.every((n,i)=>n===lab.v.dims[i])&&
  Array.isArray(a)&&a.length===4&&a.every((r,i)=>Array.isArray(r)&&r.length===4&&r.every((v,j)=>close(v,lab.v.affine[i][j]))),
  'Native label grid differs from published normalized source frame');
 const axis=[0,1,2].map(j=>Math.hypot(a[0][j],a[1][j],a[2][j]));
 const voxel_ml=Math.abs(determinant(a))/1000;
 const nativeFrame={...lab,voxel_ml,v:{...lab.v,dims:shape,affine:a,
  ras:(i,j,k)=>a.slice(0,3).map(r=>r[0]*i+r[1]*j+r[2]*k+r[3])}};
 const lobar=nativeMetrics(new Uint8Array(unpacked,lab.offset,lab.n),nativeFrame);
 return {schema:SCHEMA,state:lobar.flags.length?'LOBE_QA_BLOCKED':'NATIVE_LOBES_REVIEW_PENDING',
  ct_sha256:manifest.ct_sha256,lobes_sha256:manifest.lobes_sha256,acquisition_phase:manifest.acquisition_phase,
  grid:{shape,affine_ras_mm:a,spacing_mm:axis,voxel_volume_ml:voxel_ml},lobar,
  source_verification:'HOSTED_NORMALIZED_GRID_RECEIPT_MATCH_LABEL_BYTES_RECOUNTED',clinical_validated:false,anatomical_review:'PENDING',
  limitations:['Normalized CT identity and frame are bound by the authorized atlas receipt; raw CT bytes were not downloaded for this verification.',
   'Source labels are segmentation candidates; CT mask volume is not functional resting gas volume.',
   'Anatomical morphology, fissures, source-series provenance and physiological validation remain separate.']};
}
