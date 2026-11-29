// Runs the page's own Wolff code. Run from the project root: node <path>/lab26_page.js
const load=require('./load_page');
const {api}=load('labs/criticality_edge_viz.html',`globalThis.__api={step:wolffStep,M:()=>Math.abs(spins.reduce((s,v)=>s+v,0))/N,TC};`);
for(const T of [1.3,1.9,2.12,2.2691853,2.42,3.5]){for(let i=0;i<3000;i++)api.step(T);let s=0;for(let k=0;k<4000;k++){for(let i=0;i<4;i++)api.step(T);s+=api.M()}
 const onsager=T<api.TC?Math.pow(1-Math.pow(Math.sinh(2/T),-4),1/8):0; console.log(`T=${T.toFixed(2)}: page <|M|>=${(s/4000).toFixed(3)}  (infinite-lattice Onsager ${onsager.toFixed(3)})`)}
