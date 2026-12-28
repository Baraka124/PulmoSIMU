import {profileRunner} from './dt07-profile.mjs';
import {fit} from './dt07-fit.mjs';
self.onmessage=({data:{input,base,target,mode}})=>{
 try{
  const run=profileRunner();
  let calibration=null;
  if(mode==='fit'){
   calibration=fit(input,target);
   if(!calibration.estimates){postMessage({error:'Fit withheld · '+calibration.status.replaceAll('_',' ')});return}
   base=structuredClone(input);
   const l=input.lobes.find(x=>x.lobe===target);
   [l.airway.value,l.vascular.value]=calibration.estimates;
  }
  postMessage({stage:'Running paired simulations…'});
  postMessage({a:run(base),b:run(input),calibration});
 }catch(e){postMessage({error:e.message})}
};
