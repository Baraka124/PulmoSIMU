import {example,profileRunner} from '../../experimental/anatomy/dt07-profile.mjs';
const run=profileRunner(),a=example(),b=example(),c=example();
b.lobes.find(l=>l.lobe==='RML').airway.value=3;
c.lobes.find(l=>l.lobe==='LLL').vascular.value=2;
console.log(JSON.stringify([a,b,c].map(input=>({input,result:run(input)})),null,2));
