import {pressureClosure} from '../../experimental/anatomy/dt06-pressure.mjs';
const cases=[[15,6,0],[10,6,0],[25,6,0],[15,6,4],[15,6,-3],[20,11,0]];
const rows=[];
for(const seed of [2317,2346,2375,101,997,4099,7927,12011,65521]){
 const beds=[4,8].map(grid=>pressureClosure({grid,seed}));
 for(const pressures of cases){
  const [a,b]=beds.map(fn=>fn(...pressures));
  rows.push({seed,pressures,raw:a.raw_G/b.raw_G,volume_scaled:a.volume_scaled_G/b.volume_scaled_G,
   anchored:a.factor/b.factor,grid8_ml:b.capillary_ml,grid4_ml:a.capillary_ml,max_residual:Math.max(a.max_residual,b.max_residual)});
 }
}
console.log(JSON.stringify({clinical_validated:false,pressure_order_mmHg:['inlet','outlet','external'],ratios:'4/8',rows},null,2));
