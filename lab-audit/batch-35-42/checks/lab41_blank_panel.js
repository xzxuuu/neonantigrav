// Lab 41: the optimal-transport panel's target points are destroyed before drawing.
// Runs the page's own buildOT. Run: node lab41_blank_panel.js <path/to/ot_voronoi_viz.html>
// Cause: hungarian() returns an Int32Array, and Int32Array.map coerces each returned [x,y] to 0.
const src=require('fs').readFileSync(process.argv[2],'utf8');
const code=src.slice(src.indexOf('const N_OT'),src.indexOf('const otCanvas'));
const api=new Function('updateOTUI',`${code}return{buildOT,get:()=>({srcPts,dstOpt,dstRand,w2OptVal})};`)(()=>{});
for(const m of ['ringCirc','sqRing','twinRing']){api.buildOT(m);const {srcPts,dstOpt,dstRand,w2OptVal}=api.get();
 const x=0.5*srcPts[0][0]+0.5*dstOpt[0][0];
 console.log(`${m}: dstOpt is ${dstOpt.constructor.name}, dstOpt[0]=${dstOpt[0]}, midpoint x of particle 0 = ${x}; Rand targets[0]=[${dstRand[0].map(v=>v.toFixed(2))}]; W2 readout ${w2OptVal.toFixed(2)}`);}
