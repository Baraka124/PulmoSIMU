import {demo} from './dt07-example.mjs';
const $=id=>document.getElementById(id);
const names={tidal_volume_L:'Tidal volume',mean_PA_mmHg:'Mean PA pressure',mean_PaO2_mmHg:'PaO₂',mean_PaCO2_mmHg:'PaCO₂',mean_cardiac_output_L_min:'Cardiac output'};
let input,worker;
function field(q,label,min=.000001,max=1e6){
 return '<input required type="number" step="any" aria-label="'+label+'" min="'+min+'" max="'+max+'" value="'+q.value+'">';
}
function reset(){
 input=structuredClone(demo);
 $('global').innerHTML=[['heart','Heart rate · bpm',55,100],['respiration','Breaths/min',60/7,20],['oxygen','Inspired O₂ · %',15,40],['hemoglobin','Hemoglobin · g/L',100,180]].map(([k,l,a,b])=>'<label>'+l+field(input[k],l,a,b)+'</label>').join('');
 $('lobes').innerHTML=input.lobes.map(l=>'<tr><td>'+l.lobe+'</td>'+['rest','airway','vascular'].map((k,i)=>'<td>'+field(l[k],l.lobe+' '+k,[100,1,1][i],[3000,6,5][i])+'</td>').join('')+'</tr>').join('');
 $('target').innerHTML=input.lobes.map(l=>'<option>'+l.lobe+'</option>').join('');
 $('target').value='RLL';
 $('obs').innerHTML=input.observations.map(o=>'<div><b>'+names[o.key]+' · '+o.measurement.unit+'</b><label>Value'+field(o.measurement,names[o.key])+'</label><label>SD'+field(o.sd,names[o.key]+' SD')+'</label><select aria-label="'+names[o.key]+' role"><option>training</option><option>holdout</option></select></div>').join('');
 document.querySelectorAll('#obs select').forEach((el,i)=>el.value=input.observations[i].role);
}
function read(){
 const values=[...$('controls').querySelectorAll('input')].map(e=>e.valueAsNumber);
 for(const k of ['heart','respiration','oxygen','hemoglobin'])input[k].value=values.shift();
 for(const l of input.lobes)for(const k of ['rest','airway','vascular'])l[k].value=values.shift();
 input.observations.forEach((o,i)=>{o.measurement.value=values.shift();o.sd.value=values.shift();o.role=document.querySelectorAll('#obs select')[i].value});
}
const n=x=>x.toFixed(3);
function render({a,b,calibration:c}){
 const labels=c?['Initial','Fitted']:['Default','Profile'];
 let html=c?'<h3>'+c.lobe+' resistance multipliers</h3><p>Airway '+n(c.estimates[0])+' ± '+n(c.info.sd[0])+' · Vascular '+n(c.estimates[1])+' ± '+n(c.info.sd[1])+'<br>Local standard errors · Rank '+c.info.rank+'/2 · Condition '+n(c.info.condition)+'</p>':'';
 html+='<table><tr><th>Endpoint</th><th class="a">'+labels[0]+'</th><th class="b">'+labels[1]+'</th><th>Change</th></tr>';
 for(const o of input.observations){
  const k=o.key,x=a.summary[k],y=b.summary[k];
  html+='<tr><td>'+names[k]+' · '+o.measurement.unit+'</td><td>'+n(x)+'</td><td>'+n(y)+'</td><td>'+n(y-x)+'</td></tr>';
 }
 html+='</table>';
 for(const [k,l] of [['inspired_L_min','Inspired flow'],['perfusion_L_min','Perfusion']]){
  const max=Math.max(...[...a.lobes,...b.lobes].map(x=>x[k]));
  html+='<h3>'+l+' · L/min</h3><div class="bars">';
  a.lobes.forEach((x,i)=>{
   const y=b.lobes[i];
   html+='<b>'+x.lobe+'</b><div><meter max="'+max+'" value="'+x[k]+'"></meter><meter max="'+max+'" value="'+y[k]+'"></meter></div><span class="a">'+n(x[k])+' <span class="b">'+n(y[k])+'</span></span>';
  });
  html+='</div>';
 }
 if(c)html+='<h3>Prediction errors · SD units</h3>'+c.scores.map(o=>'<div class="row">'+names[o.key]+' · '+o.role+'<b>'+n(o.standardized_error)+'</b></div>').join('');
 $('results').innerHTML=html;
}
function stop(message){
 worker?.terminate();worker=null;$('controls').disabled=false;$('cancel').hidden=true;$('status').textContent=message;
}
$('form').oninput=()=>{$('results').replaceChildren();$('status').textContent='Inputs changed. Run again to update results.'};
$('reset').onclick=()=>{reset();$('results').replaceChildren();stop('Example restored.')};
$('cancel').onclick=()=>stop('Stopped.');
$('form').onsubmit=e=>{
 e.preventDefault();read();const mode=e.submitter?.value||'compare';
 $('results').replaceChildren();$('controls').disabled=true;$('cancel').hidden=false;
 $('status').textContent=mode==='fit'?'Fitting resistance multipliers… This can take a minute.':'Running simulations…';
 if(innerWidth<900)$('status').scrollIntoView({block:'center'});
 try{
 const w=worker=new Worker(new URL('./dt07-worker.mjs',import.meta.url),{type:'module'});
 w.onerror=()=>stop('Could not run the simulation worker. Reload and retry.');
 w.onmessage=({data})=>{
  if(worker!==w)return;
  if(data.stage){$('status').textContent=data.stage;return}
  if(data.error){stop(data.error);return}
  stop(data.calibration?'Calibration complete · Inputs preserved':'Comparison complete');render(data);
 };
 w.postMessage({input,base:demo,mode,target:$('target').value});
 }catch(err){stop(err.message)}
};
reset();
