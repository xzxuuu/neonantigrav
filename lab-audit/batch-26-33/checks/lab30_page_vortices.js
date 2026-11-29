// Runs the page's own vortex code. Run from the project root: node <path>/lab30_page_vortices.js
const fs=require('fs');
const src=fs.readFileSync('labs/vortex_pendulum_viz.html','utf8');
const code=src.slice(src.indexOf('let vortices'), src.indexOf('// 2. EXACT RK4')).replace(/\/\/ =+\s*$/,'');
const doc={getElementById:()=>({}),querySelectorAll:()=>[]};
const api=new Function('document',code+';return {init:initVortices,step:stepFluid,v:()=>vortices,t:()=>tracers}')(doc);
api.init('merge');
const clusters=()=>{const v=api.v(); const L=v.slice(0,7),R=v.slice(7,14);
 const cm=a=>[a.reduce((s,p)=>s+p.x,0)/a.length,a.reduce((s,p)=>s+p.y,0)/a.length];
 const rg=a=>{const c=cm(a);return Math.sqrt(a.reduce((s,p)=>s+(p.x-c[0])**2+(p.y-c[1])**2,0)/a.length)};
 const A=cm(L),B=cm(R); return `centroid distance ${Math.hypot(A[0]-B[0],A[1]-B[1]).toFixed(2)}, rms radius L ${rg(L).toFixed(2)} R ${rg(R).toFixed(2)}`};
console.log('merge t=0  ',clusters());
for(let f=1;f<=18000;f++){api.step(0.026); if([300,900,1800,3600,7200,18000].includes(f)) console.log(`merge t=${f/60}s`,clusters());}
api.init('dipole'); let y0=api.v().map(p=>p.y.toFixed(2)); for(let f=0;f<1200;f++)api.step(0.026);
console.log('dipole after 20 s: x,y =',api.v().map(p=>`(${p.x.toFixed(2)},${p.y.toFixed(2)})`).join(' '),' tracers within 0.6 of a core:',api.t().filter(t=>api.v().some(v=>Math.hypot(t.x-v.x,t.y-v.y)<0.6)).length,'/ 300');

// The same kernel advanced correctly (all vortices moved together, RK4) against the page's stepper
function vel(v){return v.map((p,i)=>{let x=0,y=0;v.forEach((q,j)=>{if(i===j)return;const dx=p.x-q.x,dy=p.y-q.y,f=q.g/(dx*dx+dy*dy+0.055);x-=dy*f;y+=dx*f});return[x,y]})}
function rk4(v,dt){const add=(k,h)=>v.map((p,i)=>({...p,x:p.x+h*k[i][0],y:p.y+h*k[i][1]}));const a=vel(v),b=vel(add(a,dt/2)),c=vel(add(b,dt/2)),d=vel(add(c,dt));
 return v.map((p,i)=>({...p,x:p.x+dt/6*(a[i][0]+2*b[i][0]+2*c[i][0]+d[i][0]),y:p.y+dt/6*(a[i][1]+2*b[i][1]+2*c[i][1]+d[i][1])}))}
const imp=v=>v.reduce((s,p)=>s+p.g*(p.x*p.x+p.y*p.y),0);
const sep=v=>Math.hypot(v[0].x-v[1].x,v[0].y-v[1].y);
for(const mode of ['merge','dipole','quad']){
  api.init(mode); let ref=api.v().map(p=>({...p})); let line=[];
  for(let f=0;f<=3600;f++){
    if([0,120,300,600,1200,3600].includes(f)){const v=api.v();
      line.push(mode==='dipole'?`t=${f/60}s page sep ${sep(v).toFixed(3)} / RK4 ${sep(ref).toFixed(3)}`
        :`t=${f/60}s page sum g r^2 ${imp(v).toFixed(2)} / RK4 ${imp(ref).toFixed(2)} (max radius ${Math.max(...v.map(p=>Math.hypot(p.x,p.y))).toFixed(2)}/${Math.max(...ref.map(p=>Math.hypot(p.x,p.y))).toFixed(2)})`)}
    api.step(0.026); ref=rk4(ref,0.026);
  }
  console.log(mode+':\n  '+line.join('\n  '));
}
api.init('dipole'); const out=[];
for(let f=1;f<=120;f++){api.step(0.026); if([10,20,30,45,60,90,120].includes(f)){const v=api.v();out.push(`${(f/60).toFixed(2)}s: sep ${sep(v).toFixed(3)} x ${v[0].x.toFixed(2)}`)}}
console.log('dipole collapse detail:',out.join(' | '));

// Would the two clusters of the "merger" preset merge under a correct integration of the same kernel?
api.init('merge'); let c=api.v().map(p=>({...p}));
const cl=v=>{const cm=a=>[a.reduce((s,p)=>s+p.x,0)/7,a.reduce((s,p)=>s+p.y,0)/7];const A=cm(v.slice(0,7)),B=cm(v.slice(7));
 const rg=(a,m)=>Math.sqrt(a.reduce((s,p)=>s+(p.x-m[0])**2+(p.y-m[1])**2,0)/7);return `centroid distance ${Math.hypot(A[0]-B[0],A[1]-B[1]).toFixed(2)}, cluster rms radii ${rg(v.slice(0,7),A).toFixed(2)}/${rg(v.slice(7),B).toFixed(2)}`};
for(let f=1;f<=18000;f++){for(let k=0;k<10;k++)c=rk4(c,0.0026); if([300,900,3600,18000].includes(f)) console.log(`fine RK4 control (dt/10) merge t=${f/60}s`,cl(c));}
