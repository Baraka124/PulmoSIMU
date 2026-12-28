import {readFileSync} from 'node:fs';
import {fit} from '../../experimental/anatomy/dt07-fit.mjs';
const {input,truth}=JSON.parse(readFileSync(new URL('../../experimental/DT07_3_4.json',import.meta.url)));
const offsets=[.5,-.5,.25];
input.observations.filter(o=>o.role==='training').forEach((o,i)=>o.measurement.value+=offsets[i]*o.sd.value);
const result=fit(input,'RLL');
console.log(JSON.stringify({truth,offsets_in_sd:offsets,result},null,2));
