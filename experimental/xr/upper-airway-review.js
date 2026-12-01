/* Upper-airway source review: verified mask bytes and connected landmark
 * regions in a single metric frame. Connectivity is not traversability.
 * No anatomy inferred and no registration to the reference mannequin.
 */
(function(root){"use strict";
const check=(v,m)=>{if(!v)throw Error(m);},hash=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x),finite=Number.isFinite;
const labels=["oral_entry","oropharynx","hypopharynx","glottic_aperture","cervical_trachea"];
function review(m,mask,verifiedHash){
 check(m?.schema==="pulmo.upper-airway-mask/1"&&m.encoding==="UINT8_X_FASTEST_BINARY"&&m.frame==="RAS_AXIS_ALIGNED_MM","Unsupported mask contract");
 check(hash(m.sourceImageSha256)&&hash(m.maskSha256)&&verifiedHash===m.maskSha256,"Mask byte identity mismatch");
 check(["CT","CBCT","MR"].includes(m.modality)&&m.researchApproved===true&&typeof m.sourceNote==="string"&&m.sourceNote.trim().length>=8&&m.sourceNote.length<=400&&m.landmarkReview==="OPERATOR_REPORTED","Declared source and review required");
 const d=m.dimensions,s=m.spacingMm,o=m.originRasMm;
 check(Array.isArray(d)&&d.length===3&&d.every(v=>Number.isInteger(v)&&v>=2&&v<=512)&&Array.isArray(s)&&s.length===3&&s.every(v=>finite(v)&&v>0&&v<=5)&&Array.isArray(o)&&o.length===3&&o.every(v=>finite(v)&&Math.abs(v)<=10000),"Invalid metric grid");
 const [nx,ny,nz]=d,plane=nx*ny,N=plane*nz;
 check(N<=8000000&&mask instanceof Uint8Array&&mask.length===N,"Mask size or grid budget");
 let voxels=0;for(const v of mask){check(v===0||v===1,"Mask must be binary 0/1");voxels+=v;}
 const ls=m.landmarks;
 check(ls&&typeof ls==="object"&&Object.keys(ls).length===labels.length,"Five named landmarks required");
 const ids=labels.map(k=>{const p=ls[k];check(Array.isArray(p)&&p.length===3&&p.every((v,i)=>Number.isInteger(v)&&v>=0&&v<d[i]),"Invalid landmark: "+k);const i=p[0]+nx*p[1]+plane*p[2];check(mask[i]===1,"Landmark outside airspace: "+k);return i;});
 check(new Set(ids).size===ids.length,"Landmarks must occupy distinct voxels");
 // Flood fill with face-connected neighbours only, never bridge missing voxels.
 const seen=new Uint8Array(N),queue=new Int32Array(voxels);let head=0,tail=1;queue[0]=ids[0];seen[ids[0]]=1;
 function visit(i){if(mask[i]===1&&!seen[i]){seen[i]=1;queue[tail++]=i;}}
 while(head<tail){const i=queue[head++],x=i%nx,y=Math.floor(i/nx)%ny,z=Math.floor(i/plane);if(x>0)visit(i-1);if(x<nx-1)visit(i+1);if(y>0)visit(i-nx);if(y<ny-1)visit(i+nx);if(z>0)visit(i-plane);if(z<nz-1)visit(i+plane);}
 const landmarks=labels.map((name,i)=>({name,voxel:ls[name].slice(),rasMm:ls[name].map((v,j)=>o[j]+v*s[j]),connectedToOralEntry:seen[ids[i]]===1}));
 const connected=landmarks.every(v=>v.connectedToOralEntry);
 // Each consecutive pair is searched in the original binary mask, excluding
 // all other declared landmarks. Minimum face-step path, not a centerline,
 // shortest metric geodesic, or proof of a traversable anatomical route.
 const steps=[-1,1,-nx,nx,-plane,plane],weights=[s[0],s[0],s[1],s[1],s[2],s[2]];
 function segment(a,b){
  seen.fill(0);head=0;let count=1;queue[0]=a;seen[a]=7;
  const blocked=new Set(ids.filter(i=>i!==a&&i!==b));
  while(head<count&&!seen[b]){
   const i=queue[head++],x=i%nx,y=Math.floor(i/nx)%ny,z=Math.floor(i/plane);
   const valid=[x>0,x<nx-1,y>0,y<ny-1,z>0,z<nz-1];
   for(let k=0;k<6;k++){if(!valid[k])continue;const j=i+steps[k];if(mask[j]!==1||seen[j]||blocked.has(j))continue;seen[j]=k+1;queue[count++]=j;}
  }
  if(!seen[b])return {faceSteps:null,voxelPathLengthMm:null};
  let i=b,faceSteps=0,length=0;while(i!==a){const k=seen[i]-1;i-=steps[k];faceSteps++;length+=weights[k];}
  return {faceSteps,voxelPathLengthMm:length};
 }
 const landmarkSegments=labels.slice(1).map((to,i)=>({from:labels[i],to,...(connected?segment(ids[i],ids[i+1]):{faceSteps:null,voxelPathLengthMm:null})}));
 const allConsecutivePairsFound=landmarkSegments.every(v=>v.faceSteps!==null);
 return {schema:"pulmo.upper-airway-review/1",state:connected?"LANDMARK_CONNECTIVITY_PRESENT":"DISCONNECTED_LANDMARKS",maskSha256:verifiedHash,declaredSourceImageSha256:m.sourceImageSha256,sourceImageBytesVerified:false,modality:m.modality,dimensions:d.slice(),spacingMm:s.slice(),landmarks,foregroundVoxels:voxels,oralComponentVoxels:tail,oralComponentVolumeMm3:tail*s[0]*s[1]*s[2],landmarkSegments,allConsecutivePairsFound,routeMeasurement:"MINIMUM_FACE_STEPS_EXCLUDING_OTHER_LANDMARKS",segmentationValidated:false,landmarkAnatomyValidated:false,orderedPathValidated:false,scopeClearanceValidated:false,mannequinRegistrationAvailable:false,clinicalNavigationAllowed:false};
}
async function sha256(bytes){check(root.crypto?.subtle,"SHA-256 unavailable");return Array.from(new Uint8Array(await root.crypto.subtle.digest("SHA-256",bytes)),v=>v.toString(16).padStart(2,"0")).join("");}
root.PulmoUpperAirwayReview={review,sha256,labels};if(typeof module!=="undefined")module.exports=root.PulmoUpperAirwayReview;
})(globalThis);