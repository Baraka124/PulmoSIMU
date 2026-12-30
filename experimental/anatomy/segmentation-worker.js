'use strict';
importScripts('./segmentation-review.js?v=SEG05','./segmentation-advanced.js?v=SEG05');
self.onmessage=({data})=>{try{
 const fn={operate:PulmoSegAdvanced.operate,audit:PulmoSegAdvanced.audit,surface:PulmoSegAdvanced.surface}[data.kind];
 if(!fn)throw Error('Unknown segmentation job');const result=fn(data.input),transfer=Object.values(result).filter(v=>ArrayBuffer.isView(v)).map(v=>v.buffer);
 self.postMessage({result},transfer);
}catch(e){self.postMessage({error:e.message});}};
