import {example,profileRunner} from '../../experimental/anatomy/dt07-profile.mjs';
import {fit} from '../../experimental/anatomy/dt07-fit.mjs';
const truth=example(),lobe='RLL',row=truth.lobes.find(l=>l.lobe===lobe);
row.airway.value=2;row.vascular.value=1.6;
const y=profileRunner()(truth).summary,input=example();
input.observations=[['tidal_volume_L','L',.002],['mean_PA_mmHg','mmHg',.1],['mean_PaO2_mmHg','mmHg',.5],['mean_PaCO2_mmHg','mmHg',.2],['mean_cardiac_output_L_min','L/min',.1]].map(([key,unit,value],i)=>({key,measurement:{unit,value:y[key]},sd:{unit,value},role:i<3?'training':'holdout'}));
console.log(JSON.stringify({truth:[2,1.6],input,result:fit(input,lobe)},null,2));
