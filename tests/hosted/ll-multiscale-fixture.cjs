/* Manufactured native graph and metadata. No patient data. */
function fixture(){
 const ct="a".repeat(64),shape=[20,20,20],frame=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],inventory=[],sources={},assets={};
 function add(name,n,bytes=1000){const h=n.toString(16).padStart(64,"0"),a={name,group:"anatomy",sha256:h,asset_id:(n+100).toString(16).padStart(64,"0"),bytes};inventory.push(a);return a;}
 add("atlas/quality.json",1);for(const [i,n] of ["atlas/network-graph.json","atlas/territories.json","atlas/vascular.json"].entries()){const a=add(n,2+i);assets[n]={sha256:a.sha256,bytes:a.bytes};}
 for(const [i,[k,n]] of Object.entries({airway:"airway.nii.gz",artery:"atlas/artery-mask.nii.gz",vein:"atlas/vein-mask.nii.gz",lobes:"lung-model/lobes.nii.gz"}).entries()){const a=add(n,5+i);sources[k]={state:"AVAILABLE",path:n,sha256:a.sha256};}
 const atlas={schema:"pulmo.computational-atlas/1",ct_sha256:ct,clinical_navigation_allowed:false,source_shape:shape,voxel_to_ras_mm:frame,sources,assets};
 function net(y){const nodes_ijk=[[2,y,2],[3,y,2],[4,y,2],[11,y,3],[12,y,3]],nodes_ras_mm=nodes_ijk.map(x=>x.slice());return {state:"PARTIAL_OR_PARTITIONED",nodes_ijk,nodes_ras_mm,radii_mm:[1.2,1.1,1,1,.8],degrees:[1,2,1,1,1],seam_nodes:[false,false,false,true,false],node_lobes:[1,1,1,3,3],edges:[[0,1],[1,2],[3,4]],branches:[{id:0,nodes:[0,1,2],length_mm:2,closed:false,seam_contact:false},{id:1,nodes:[3,4],length_mm:1,closed:false,seam_contact:true}]};}
 const graph={schema:"pulmo.atlas-networks/1",ct_sha256:ct,source_shape:shape,voxel_to_ras_mm:frame,sources:JSON.parse(JSON.stringify(sources)),networks:{airway:net(3),artery:net(5),vein:net(6)},cross_network_proximity:[{airway_node:0,vascular_network:"artery",vascular_node:0,lobe:"LUL",distance_mm:2,kind:"PROXIMITY_ONLY"}],review:"PENDING",clinical_navigation_allowed:false,cross_network_connectivity_inferred:false,tile_seams_connected:false};
 const lobeKeys=["LUL","LLL","RUL","RML","RLL"],seeds=[{id:1,airway_node_id:0,lobe:"LUL",ijk:[2,3,2],ras_mm:[2,3,2]}],lobes=Object.fromEntries(lobeKeys.map((l,i)=>[l,{lobe_voxels:100,assigned_voxels:i===0?80:0,unassigned_voxels:i===0?20:100,seed_count:i===0?1:0,ambiguous_voxels:0}]));
 const territories={schema:"pulmo.atlas-territories/1",ct_sha256:ct,source_lobes_sha256:sources.lobes.sha256,review:"PENDING",clinical_navigation_allowed:false,lobar_geometry:{lobes:Object.fromEntries(lobeKeys.map(l=>[l,{voxels:100}]))},territories:{state:"ESTIMATED_REVIEW_PENDING",seeds,lobes,assigned_voxels:80,unassigned_voxels:420}};
 const vascular={schema:"pulmo.atlas-vascular/1",ct_sha256:ct,review:"PENDING",clinical_navigation_allowed:false,regional_correspondence:{perfusion_inferred:false,ventilation_inferred:false,connectivity_inferred:false,terminal_occupancy:[{id:1,lobe:"LUL",structures:{airway:10,artery:12,vein:8}}]}};
 return {caseId:"case-manufactured",ct,atlas,graph,inventory,territories,vascular};
}
module.exports={fixture};
