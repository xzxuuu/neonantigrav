// Lab 39: runs the page's own sampleShape/buildEpicycles. Run: node lab39_fourier.js <path/to/pythagoras_fourier_viz.html>
const src=require('fs').readFileSync(process.argv[2],'utf8');
const a=src.indexOf('function sampleShape'),b=src.indexOf('// Optional Web Audio');
const api=new Function(`let epicycles,epiTrail,tEpi;${src.slice(a,b)};return{sampleShape,build(k){buildEpicycles(k);return epicycles;}};`)();
for(const sh of ['star','trefoil','inf']){const P=api.sampleShape(sh),E=api.build(sh);const full=P.reduce((s,p)=>s+p[0]**2+p[1]**2,0)/P.length;
 console.log(`${sh}: mean|z|^2=${full.toFixed(6)} sum over |k|<=36 = ${E.totE.toFixed(6)}; "Parseval err" on page's own set = ${(full-E.totE).toExponential(2)}`);
 for(const M of [2,10,24]){let c=0;for(let i=0;i<M;i++)c+=E[i].amp**2;console.log(`   M=${M}: shown ${(100*c/E.totE).toFixed(2)}%  true share of curve energy ${(100*c/full).toFixed(2)}%`);}}
for(const k of [5,12,41,53]){const r=k*Math.log2(1.5);console.log('k',k,'cents',((r-Math.round(r))*1200).toFixed(2));}
console.log('comma Hz',261.63*1.5**12/128);
