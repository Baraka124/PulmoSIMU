import {mountLivingPlayback,acceptedSeries} from './dt08-living-playback.mjs?v=DT086B';
const $=id=>document.getElementById(id);
let worker=null,timer=null,playback=null;
const controls=['mechanism','target','factor','run'];
function busy(on){for(const id of controls)$(id).disabled=on;$('cancel').disabled=!on;}
function end(text){clearTimeout(timer);worker?.terminate();worker=null;busy(false);$('status').textContent=text;}
$('cancel').onclick=()=>end('Calculation canceled.');
$('run').onclick=()=>{
 if(worker)return;playback?.stop();playback=null;$('result').replaceChildren();busy(true);
 const config={scenario:$('mechanism').value,lobe:$('target').value,factor:Number($('factor').value)};
 $('status').textContent='Starting coupled reference…';
 try{
  worker=new Worker(new URL('./dt08-coupled-worker.mjs',import.meta.url),{type:'module'});
  const w=worker;timer=setTimeout(()=>end('Calculation exceeded 120 s.'),120000);
  w.onmessage=({data})=>{
   if(worker!==w)return;
   if(data.progress){$('status').textContent='Computing '+data.progress+'…';return;}
   if(data.error){end('Reference withheld: '+data.error);return;}
   try{
    const r=data.result;if(JSON.stringify(r.config)!==JSON.stringify(config))throw Error('Scenario mismatch');acceptedSeries(r);
    playback=mountLivingPlayback($('result'),r);
    end('Numerical checks passed. Playback uses the accepted fine-step solver frames.');
   }catch(e){end('Playback withheld: '+e.message);}
  };w.onerror=()=>end('Reference worker unavailable.');w.postMessage({kind:'reference',config});
 }catch(e){end('Reference unavailable: '+e.message);}
};
addEventListener('pagehide',()=>{playback?.stop();worker?.terminate();clearTimeout(timer);});
