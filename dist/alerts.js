/* Pure threshold rule. Values and thresholds must use the same gauge reference. */
(function(root){
 function validThresholds(t){return Array.isArray(t)&&t.length===3&&t.every(Number.isFinite)&&t[0]<t[1]&&t[1]<t[2]}
 function classify(value,t){if(!Number.isFinite(value)||!validThresholds(t))throw new Error('Use a finite level and three increasing thresholds.');return t.reduce((level,threshold,i)=>value>=threshold?i+1:level,0)}
 function summarize(values,t){if(!Array.isArray(values)||values.length!==3)throw new Error('Three forecast levels are required.');const levels=values.map(v=>classify(v,t));return {levels,highest:Math.max(...levels),first:levels.findIndex(v=>v>0)}}
 const api={validThresholds,classify,summarize};if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.FloodAlert=api;
})(typeof window!=='undefined'?window:globalThis);
