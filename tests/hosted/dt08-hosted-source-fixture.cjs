const crypto=require('node:crypto'),zlib=require('node:zlib');
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const shape=[12,10,8],a=[[2,0,0,-12],[0,3,0,-15],[0,0,4,-16],[0,0,0,1]];
const names=['LUL','LLL','RUL','RML','RLL'];
function fixture(){
 const source='a'.repeat(64),model='b'.repeat(64),b=Buffer.alloc(352+shape.reduce((x,y)=>x*y));
 b.writeInt32LE(348);[3,...shape,1,1,1,1].forEach((n,j)=>b.writeInt16LE(n,40+2*j));
 b.writeInt16LE(2,70);b.writeInt16LE(8,72);[1,2,3,4,1,1,1,1].forEach((n,j)=>b.writeFloatLE(n,76+4*j));
 b.writeFloatLE(352,108);b.writeFloatLE(1,112);b[123]=2;b.writeInt16LE(1,254);
 a.slice(0,3).flat().forEach((n,j)=>b.writeFloatLE(n,280+4*j));b.set([110,43,49,0],344);
 const points=[];
 for(const [l,x,y,z,n] of [[1,2,2,2,2],[2,2,4,2,3],[3,8,2,2,4],[4,8,4,2,5],[5,8,6,2,6]]){
  const pp=[];for(let j=0;j<n;j++){const point=[x+j%2,y,z+Math.floor(j/2)];pp.push(point);b[352+point[0]+12*(point[1]+10*point[2])]=l}points.push(pp);
 }
 const assets={},files={},inventory=[],make=(name,raw)=>{const bytes=Buffer.isBuffer(raw)?raw:Buffer.from(JSON.stringify(raw));const m={asset_id:sha(Buffer.from(name)),group:'anatomy',name,sha256:sha(bytes),bytes:bytes.length};assets[name]={sha256:m.sha256,bytes:m.bytes};inventory.push(m);files[name]=bytes;return m};
 const label=make('lung-model/lobes.nii.gz',zlib.gzipSync(b)),airway=make('airway.nii.gz',Buffer.from('manufactured opaque airway receipt fixture')),
 artery=make('atlas/artery-mask.nii.gz',Buffer.from('manufactured opaque artery receipt fixture'));
 const sources={lobes:{state:'AVAILABLE',path:label.name,sha256:label.sha256},airway:{state:'AVAILABLE',path:airway.name,sha256:airway.sha256},artery:{state:'AVAILABLE',path:artery.name,sha256:artery.sha256},vein:{state:'BLOCKED',reason:'SOURCE_UNAVAILABLE_OR_INVALID'}};
 const geometry={},morph={};for(const [i,p] of points.entries()){
  const n=p.length,center=[0,1,2].map(j=>p.reduce((s,v)=>s+v[j],0)/n);
  const fields={volume_ml:n*.024,bounds_ijk:[0,1,2].map(j=>[Math.min(...p.map(v=>v[j])),Math.max(...p.map(v=>v[j]))+1]),
   centroid_ras_mm:center.map((v,j)=>a[j][j]*v+a[j][3]),boundary_faces:[]};
  geometry[names[i]]={voxels:n,...fields};
  morph[names[i]]={voxel_count:n,...fields,fraction_of_labeled_lung:n/20,components_6:1,largest_component_fraction:1};
 }
 const territories={schema:'pulmo.atlas-territories/1',ct_sha256:source,source_lobes_sha256:label.sha256,review:'PENDING',clinical_navigation_allowed:false,
 lobar_geometry:{state:'REVIEW_PENDING',lobes:geometry,voxel_volume_ml:.024,cross_bilateral_contacts:0}};
 const morphometry={schema:'pulmo.atlas-morphometry/1',ct_sha256:source,source_hashes:Object.fromEntries(Object.entries(sources).map(([k,v])=>[k,v.sha256||null])),
  review:'PENDING',clinical_validation:false,clinical_navigation_allowed:false,lobar:{state:'REVIEW_PENDING',total_labeled_volume_ml:.48,lobes:morph}};
 make('atlas/territories.json',territories);make('atlas/morphometry-quality.json',morphometry);
 const graph=make('atlas/network-graph.json',Buffer.from('manufactured opaque graph receipt fixture'));
 const atlas={schema:'pulmo.computational-atlas/1',ct_sha256:source,model_manifest_sha256:model,state:'PARTIAL_REVIEW_PENDING',review:'PENDING',clinical_validation:false,clinical_navigation_allowed:false,source_shape:shape,voxel_to_ras_mm:a,sources,
  assets:Object.fromEntries(Object.entries(assets).filter(([k])=>['atlas/territories.json','atlas/morphometry-quality.json','atlas/network-graph.json','atlas/artery-mask.nii.gz'].includes(k)))};
 const atlasMeta=make('atlas/quality.json',atlas);
 const receipt={schema:'pulmo.hosted-anatomy/1',request:{normalized_sha256:source,model_manifest_sha256:model},assets:{...assets}};
 const receiptMeta=make('anatomy-receipt.json',receipt);
 return {ct:source,inventory,receipt,atlas,territories,morphometry,files,label,atlasMeta,receiptMeta,graph};
}
module.exports={fixture,sha};
