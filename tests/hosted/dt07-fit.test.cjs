const {test,before}=require('node:test'),assert=require('node:assert/strict');
let D;
before(async()=>{D=await import('../../experimental/anatomy/dt07-fit.mjs')});
test('local information handles zero, dependent and orthogonal responses',()=>{
 assert.equal(D.information([0,0],[0,0]).rank,0);
 assert.equal(D.information([1,2],[2,4]).rank,1);
 assert.deepEqual(D.information([2,0],[0,4]).sd,[.5,.25]);
 assert.throws(()=>D.information([1],[NaN]));
});
test('holdout cannot substitute for training or select an unknown lobe',()=>{
 const input=structuredClone(require('../../experimental/DT07_3_4.json').input);
 input.observations.slice(1).forEach(o=>o.role='holdout');
 assert.equal(D.fit(input,'RLL').status,'INSUFFICIENT_TRAINING');
 assert.throws(()=>D.fit(input,'unknown'));
});
test('blind replay with altered holdout and immutable profile',()=>{
 const {truth,input,result}=structuredClone(require('../../experimental/DT07_3_4.json'));
 input.observations.at(-1).measurement.value+=1;
 const before=structuredClone(input),r=D.fit(input,'RLL');
 assert.deepEqual(input,before);
 assert.equal(r.status,'LOCAL_FIT');
 for(let i=0;i<2;i++){
  assert.ok(Math.abs(r.estimates[i]-truth[i])<.001);
  assert.ok(Math.abs(r.estimates[i]-result.estimates[i])<1e-5);
 }
 assert.ok(r.history.every((v,i)=>!i||v<r.history[i-1]));
 assert.ok(Math.abs(r.scores.at(-1).standardized_error)>9);
});
