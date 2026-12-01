const test=require("node:test"),assert=require("node:assert/strict"),P=require("../../experimental/xr/hosted-point-cloud.js");
function fixture(){const field=(p,v)=>({quantity:"Pressure",unit:"Pa",time_s:null,sample_count:v.length,positions_RAS_mm:p,values:v,range:[Math.min(...v),Math.max(...v)]});return {schema:"pulmo.validated-field-review/1",lineageVerified:true,spatialOverlayAllowed:false,clinicalValidated:false,fields:[field([[0,0,0],[100,200,300]],[0,2]),field([[50,100,150]],[1])]};}
test("common RAS center and metric right-handed point-cloud frame",()=>{const p=P.prepare(fixture());assert.deepEqual(p.centerRASmm,[50,100,150]);assert.deepEqual(p.extentMM,[100,200,300]);assert.ok(Array.from(p.fields[0].positions).every((x,i)=>Math.abs(x-[-.05,-.15,.1,.05,.15,-.1][i])<1e-7));assert.deepEqual(Array.from(p.fields[1].positions),[0,0,0]);});
test("constant and varying sample colors remain finite and bounded",()=>{const p=P.prepare(fixture());for(const f of p.fields)assert.ok(Array.from(f.colors).every(x=>Number.isFinite(x)&&x>=0&&x<=1));assert.equal(p.fields[1].sampleCount,1);});
test("reject unauthorized or registered overlay mode",()=>{const f=fixture();assert.throws(()=>P.prepare({...f,lineageVerified:false}));assert.throws(()=>P.prepare({...f,spatialOverlayAllowed:true}));assert.throws(()=>P.prepare({...f,clinicalValidated:true}));});

test("switch exact time and quantity in same scene group without shifting coordinates",()=>{
 const f=fixture();f.fields[1]={...f.fields[0],quantity:"Speed",unit:"m/s",values:[0,1],range:[0,1]};f.temporal={times:[0,2],solvedCount:3,series:[{values:[[1,3],[0,2]],range:[0,3]},{values:[[.5,2],[0,1]],range:[0,2]}]};
 class Group{constructor(){this.children=[];}add(o){this.children.push(o);}remove(o){this.children=this.children.filter(x=>x!==o);}}
 class BufferGeometry{constructor(){this.attributes={};}setAttribute(n,a){this.attributes[n]=a;}computeBoundingBox(){}computeBoundingSphere(){}dispose(){}}
 class BufferAttribute{constructor(array,itemSize){this.array=array;this.itemSize=itemSize;}}
 class PointsMaterial{dispose(){this.disposed=true;}}
 class Points{constructor(geometry,material){this.geometry=geometry;this.material=material;}}
 const T={Group,BufferGeometry,BufferAttribute,PointsMaterial,Points},c=P.create(T,f,0,0),group=c.group,points=group.children[0],before=Array.from(points.geometry.attributes.position.array),colors=Array.from(points.geometry.attributes.color.array);
 assert.equal(c.snapshot().time_s,0);assert.equal(c.stepTime(1).time_s,2);assert.equal(c.stepTime(1).time_s,2);assert.deepEqual(Array.from(points.geometry.attributes.position.array),before);assert.ok(Array.from(points.geometry.attributes.color.array).some((v,i)=>v!==colors[i]));assert.deepEqual(c.snapshot().range,[0,3]);assert.equal(c.stepField().quantity,"Speed");assert.equal(c.snapshot().time_s,2);assert.equal(c.group,group);assert.equal(c.stepTime(-1).time_s,0);c.dispose();assert.equal(group.children.length,0);assert.throws(()=>c.stepField());
 assert.throws(()=>P.create(T,f,0,99));
});
