const {test}=require('node:test'),assert=require('node:assert/strict');
for(const grid of [4,8])test('DT06 pressure, volume and gauge invariance '+grid,async()=>{
 const {pressureClosure}=await import('../../experimental/anatomy/dt06-pressure.mjs');
 const f=pressureClosure({grid}),a=f(15,6,0),b=f(18,9,3),c=f(15,6,4),d=f(25,6,0);
 assert.ok(Math.abs(a.capillary_ml-70)<1e-9&&Math.abs(a.factor-1)<1e-9);
 assert.ok(Math.abs(a.factor-b.factor)<1e-6&&Math.abs(a.capillary_ml-b.capillary_ml)<1e-5);
 assert.ok(c.factor<a.factor&&d.factor>a.factor&&c.capillary_ml<a.capillary_ml&&d.capillary_ml>a.capillary_ml);
 for(const x of [a,b,c,d]){
  assert.ok(x.max_residual<2e-5&&x.lobes.length===5);
  assert.ok(Math.abs(x.capillary_ml-x.transfer_from_reservoir_ml-70)<1e-9);
 }
 for(const p of [[6,6,0],[4,6,0],[15,6,NaN],[80,6,0]])assert.throws(()=>f(...p),/domain/);
});
test('DT06 pressure evidence retained across structures',async()=>{
 const {pressureClosure}=await import('../../experimental/anatomy/dt06-pressure.mjs');
 const {rows}=require('../../experimental/DT06_2_EVIDENCE.json');
 assert.equal(rows.length,54);
 const cache=new Map();
 for(const r of rows){
  if(!cache.has(r.seed))cache.set(r.seed,[4,8].map(grid=>pressureClosure({seed:r.seed,grid})));
  const [a,b]=cache.get(r.seed).map(f=>f(...r.pressures));
  for(const [x,y] of [[a.raw_G/b.raw_G,r.raw],[a.volume_scaled_G/b.volume_scaled_G,r.volume_scaled],[a.factor/b.factor,r.anchored],[a.capillary_ml,r.grid4_ml],[b.capillary_ml,r.grid8_ml]])assert.ok(Math.abs(x/y-1)<1e-6);
 }
 assert.equal(cache.size,9);
});
