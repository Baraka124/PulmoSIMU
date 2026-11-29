const test=require("node:test"),assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path");
const THREE=require("../../experimental/xr/vendor/three-r147.min.js"),motion=require("../../experimental/xr/reference-motion.js");
require("../../experimental/xr/reference-envelope.js");require("../../experimental/xr/junction-navigation.js");require("../../experimental/xr/unified-lumen.js");require("../../experimental/xr/registered-geometry.js");
test("actual reference graph: all proximal segments traversable; default scope retains diameter limits",()=>{
 const html=fs.readFileSync(path.join(__dirname,"../../index.html"),"utf8");
 const start=html.indexOf("const SEGS=[")+"const SEGS=".length,end=html.indexOf("const SEG_MAP={}",start);
 assert.ok(start>0&&end>start);
 const segments=new Function("T","return "+html.slice(start,end).trim().replace(/;$/,""))((...a)=>new THREE.Vector3(...a));
 const curves=Object.fromEntries(segments.map(s=>[s.id,new THREE.CatmullRomCurve3(s.pts,false,"catmullrom",.5)])),L=globalThis.PulmoXRUnifiedLumen,pieces=L.sourcePieces(segments,curves),field=p=>L.fieldAt(pieces,p),results=[];
 for(const seg of segments){let t=0,reason=null;for(let i=0;i<200;i++){const r=motion.advance({curve:curves[seg.id],t,deltaMm:2,mmPerUnit:100,radiusMm:1.9,field,requireCertificate:true,clearance:t=>globalThis.PulmoXR08.assessLumenClearance({segment:seg,t,scopeDiameterMm:3.8,mmPerSceneUnit:100}).canAdvance});t=r.t;if(r.blocked){reason=r.reason;break;}if(r.atEnd)break;}results.push({id:seg.id,t,reason});}
 assert.equal(results.length,18);assert.equal(results.filter(r=>r.t===1).length,12);assert.ok(results.filter(r=>r.id<8).every(r=>r.t===1));assert.equal(results.find(r=>r.id===27).t,0);assert.ok(results.filter(r=>r.t<1).every(r=>r.reason==="NOMINAL_DIAMETER_LIMIT"));
 const map=Object.fromEntries(segments.map(s=>[s.id,s])),rows=segments.filter(s=>s.children.length).flatMap(segment=>globalThis.PulmoXRJunction.choices({segment,segments:map,curves,diameterMm:3.8,mmPerUnit:100,clearance:globalThis.PulmoXR08.assessLumenClearance,heading:[0,1,0],field}));assert.equal(rows.length,17);assert.equal(rows.filter(r=>r.available&&r.entryPreviewMm===3).length,16);assert.equal(rows.find(r=>r.id===27).available,false);
});