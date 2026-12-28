const {test}=require('node:test'),assert=require('node:assert/strict'),{gzipSync}=require('node:zlib'),{createHash}=require('node:crypto');
const sha=b=>createHash('sha256').update(b).digest('hex');
function fixture(M){
 const group='a'.repeat(64),ct='c'.repeat(64),inventory=[],files={};
 function add(group,name,body){const bytes=Buffer.isBuffer(body)?body:Buffer.from(JSON.stringify(body)),meta={group,name,bytes:bytes.length,sha256:sha(bytes),asset_id:sha(Buffer.from(group+name+sha(bytes)))};inventory.push(meta);files[meta.asset_id]=bytes;return meta}
 const source={};for(const name of M.SOURCES)source[name]=add('anatomy',name,{name});
 const receipt={schema:'pulmo.hosted-anatomy/1',request:{normalized_sha256:ct},assets:Object.fromEntries(Object.entries(source).map(([name,v])=>[name,{sha256:v.sha256,bytes:v.bytes}]))};const receiptMeta=add('anatomy','anatomy-receipt.json',receipt);
 const derived={};const shape=[4,4,4],a=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
 function raster(dt,data){const width=dt===2?1:2,b=Buffer.alloc(352+64*width);b.writeInt32LE(348);b.writeInt16LE(3,40);shape.forEach((v,i)=>b.writeInt16LE(v,42+i*2));b.writeInt16LE(dt,70);b.writeInt16LE(width*8,72);b[123]=2;b.writeInt16LE(1,254);b.writeFloatLE(352,108);b.writeFloatLE(1,112);a.slice(0,3).forEach((row,i)=>row.forEach((v,j)=>b.writeFloatLE(v,280+16*i+4*j)));b.write('n+1\0',344,'binary');data.forEach((v,i)=>width===1?b.writeUInt8(v,352+i):b.writeUInt16LE(v,352+i*2));return gzipSync(b)}
 const lab=Array(64).fill(0),est=Array(64).fill(0),unc=Array(64).fill(0);lab[21]=1;lab[22]=1;est[21]=1;unc[23]=1;
 function asset(name,body){const m=add(group,name,body);derived[name]={sha256:m.sha256,bytes:m.bytes};return m}
 asset('candidate-lobes.nii.gz',raster(2,lab));asset('candidate-territories.nii.gz',raster(512,est));asset('bilateral-uncertainty.nii.gz',raster(2,unc));asset('candidate-territories.json',{seeds:[{id:1,lobe:'LUL'}],assigned_voxels:1,unassigned_voxels:1});
 asset('candidate-network-paths.json',Object.fromEntries(['airway','artery','vein'].map(n=>[n,{source_graph_sha256:source['atlas/network-graph.json'].sha256,added_paths:[]}])));
 const R3=Object.fromEntries(['airway','artery','vein'].map(n=>[n,{before:{largest_fraction:.5},after:{largest_fraction:.5,components:2},added_paths:0}]));
 const report={schema:'pulmo.dt08-refinement/1',profile:M.PROFILE,review:'PENDING',source_ct_sha256:ct,source_receipt_sha256:receiptMeta.sha256,clinical_navigation_allowed:false,physiology_promotion_allowed:false,native_shape:shape,voxel_to_ras_mm:a,source_artifacts:receipt.assets,R1:{state:'CANDIDATE_REVIEW_PENDING',original_contact_faces:1,candidate_contact_faces:0,removed_voxels:1},R2:{LLL:{state:'BLOCKED'},RLL:{state:'BLOCKED'}},R3,R4:{candidate_assigned:1,candidate_unassigned:1,candidate_label_voxels:2,baseline_assigned:0},R5:{source_hashes_reverified:true,coupled_physiology_allowed:false},candidate_artifacts:{...derived},display:{state:'BLOCKED',display_only:true,clinical_navigation_allowed:false}};
 const rm=add(group,'report.json',report),em=add(group,'experiment.json',{profile:M.PROFILE}),job={experiment_id:group,mode:M.MODE,state:'RESULT_REVIEW_PENDING'};
 const publication={schema:'pulmo.hosted-publication/1',experiment_id:group,request:{mode:M.MODE,parent_experiment_id:null,parent_sha256:receiptMeta.sha256,anatomy_receipt_sha256:receiptMeta.sha256,parameters:{profile:M.PROFILE},review_attested:true},assets:{...derived,'report.json':{bytes:rm.bytes,sha256:rm.sha256},'experiment.json':{bytes:em.bytes,sha256:em.sha256}}};
 add(group,'publication.json',publication);
 return {inventory,files,receipt,receiptMeta,report,ct,job,publication};
}
module.exports={fixture};
if(require.main===module){
 test('source-bound refinement accepts exact publication; rejects changed source, gate, and missing output',async()=>{const M=await import('../../experimental/anatomy/dt08-refinement-review.mjs'),f=fixture(M);assert.equal(M.bindCandidate(f).derived['candidate-lobes.nii.gz'].group,f.job.experiment_id);assert.throws(()=>M.bindCandidate({...f,report:{...f.report,physiology_promotion_allowed:true}}),/identity/);assert.throws(()=>M.bindCandidate({...f,inventory:f.inventory.filter(a=>a.name!=='candidate-lobes.nii.gz')}),/Unique/);assert.throws(()=>M.bindCandidate({...f,ct:'b'.repeat(64)}),/identity/)});
 test('bounded source rasters decode exact values and reject wrong frame and type',async()=>{const M=await import('../../experimental/anatomy/dt08-refinement-review.mjs'),f=fixture(M),a=f.inventory.find(a=>a.name==='candidate-territories.nii.gz'),data=await M.decodeRaster(f.files[a.asset_id],f.report,512);assert.equal(data.length,64);assert.equal(data[21],1);assert.equal(data[22],0);await assert.rejects(()=>M.decodeRaster(f.files[a.asset_id],f.report,2));await assert.rejects(()=>M.decodeRaster(f.files[a.asset_id],{...f.report,voxel_to_ras_mm:[[1,0,0,1],...f.report.voxel_to_ras_mm.slice(1)]},512),/frame/)});
}
