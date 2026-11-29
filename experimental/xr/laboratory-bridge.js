/* R2-M02: shared reference-workspace handoff, no private payload. */
(function(root){"use strict";
const choices={layout:["stacked","side","focus"],video:["balanced","detail","economy"],optics:["standard","wide","detail"],control:["standard","fine"]};
function profile(input){const out={};for(const [k,v] of Object.entries(choices)){const value=input?.[k];out[k]=v.includes(value)?value:v[0];}return out;}
function url(p,immersive=false){const s=profile(p);return "/index.html?entry="+(immersive?"vr":"desktop")+"&lab=reference"+Object.keys(choices).map(k=>"&"+k+"="+s[k]).join("");}
function fromQuery(params){if(params.get("lab")!=="reference")return null;return profile(Object.fromEntries(Object.keys(choices).map(k=>[k,params.get(k)])));}
function summarize(report){const q=report?.metrics;if(!q)return {status:report?.status||"NO MEASUREMENT",rows:[],defects:report?.defects||[]};return {status:report.status,rows:[["Insertion P95",q.insertionP95Mm,"mm"],["Tip horizontal P95",q.tipHP95Deg,"deg"],["Tip vertical P95",q.tipVP95Deg,"deg"],["Roll P95",q.rollP95Deg,"deg"],["Samples",q.sampleCount,""],["Tracking losses",q.trackingLosses,""]],defects:report.defects||[]};}
root.PulmoLaboratoryBridge={profile,url,fromQuery,summarize};if(typeof module!=="undefined")module.exports=root.PulmoLaboratoryBridge;
})(globalThis);
