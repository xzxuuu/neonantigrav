// Lab 64: run the page's own lexicon/corpora, checked independently. run: node lab64_page.js  (from project root)
const fs=require('fs');const h=fs.readFileSync('labs/script_compression_viz.html','utf8');
const grab=n=>{const i=h.indexOf('const '+n+' = ');let j=h.indexOf('{',i),d=0,k=j;for(;;k++){if(h[k]=='{')d++;if(h[k]=='}'&&--d==0)break}return eval('('+h.slice(j,k+1)+')')};
const LEX=grab('SEG_LEX'),PRE=grab('SEG_PRESETS'),C=grab('BPE_CORPORA');
const count=(s,lex)=>{const w=[1];for(let i=1;i<=s.length;i++){w[i]=0;for(let L=1;L<=Math.min(i,10);L++)if(lex[s.slice(i-L,i)]!==undefined)w[i]+=w[i-L]}return w[s.length]};
for(const[k,p]of Object.entries(PRE)){const s=p.plain.replace(/\s/g,'');const noFrag={};for(const w in LEX)if(w.length>1||w==='a'||w==='i')noFrag[w]=1;
 console.log(k,'parses:',count(s,LEX),'bits',Math.log2(count(s,LEX)).toFixed(2),'| without single-letter fragments t,o,n,s,h,e:',count(s,noFrag));
 console.log('   plain letters :',s);console.log('   cased letters :',p.cased.replace(/[^A-Za-z]/g,'').toLowerCase());
 for(const t of p.traps)if(!/[A-Z:()]/.test(t))console.log('   trap is a parse of the string?',t.replace(/\s/g,'')===s,'->',t.replace(/\s/g,''))}
const H=a=>{const m=new Map();a.forEach(t=>m.set(t,(m.get(t)||0)+1));let x=0;for(const c of m.values())x-=c/a.length*Math.log2(c/a.length);return x};
for(const[k,text]of Object.entries(C)){let seq=[...text.replace(/\s+/g,'_')];const n=seq.length,nw=text.trim().split(/\s+/).length,V=new Set(seq),base=seq.length,b0=H(seq),rules=[];
 const rep=m=>{const dictBits=rules.length*2*Math.log2(V.size);return `m=${m} |V|=${V.size} L=${seq.length} ratio=${(base/seq.length).toFixed(2)} fert=${(seq.length/nw).toFixed(2)} bpc=${(seq.length*H(seq)/n).toFixed(3)} drop=${(100*(1-seq.length*H(seq)/n/b0)).toFixed(1)}% | drop incl. merge table=${(100*(1-(seq.length*H(seq)+dictBits)/n/b0)).toFixed(1)}%`};
 const out=[rep(0)];for(let m=1;m<=150;m++){const pc=new Map();let best=null,bc=1;for(let i=0;i<seq.length-1;i++){const key=seq[i]+'\u0001'+seq[i+1],c=(pc.get(key)||0)+1;pc.set(key,c);if(c>bc){bc=c;best=[seq[i],seq[i+1]]}}
  if(best){rules.push(best);V.add(best[0]+best[1]);const nx=[];for(let i=0;i<seq.length;i++){if(i<seq.length-1&&seq[i]===best[0]&&seq[i+1]===best[1]){nx.push(best[0]+best[1]);i++}else nx.push(seq[i])}seq=nx}
  if(m===45||m===90||m===150)out.push(rep(m))}
 console.log(k,'chars',n,'words',nw,'\n  '+out.join('\n  '))}

// the page's own DP (with its single-character fallback), as shown in "Valid Dictionary Parses"
{const a=h.indexOf('function runExactSegDP'),b=h.indexOf('function drawSpacesTab');const dpf=new Function('SEG_LEX',h.slice(a,b)+'return runExactSegDP')(LEX);
 for(const[k,p]of Object.entries(PRE)){const s=p.plain.replace(/\s/g,''),r=dpf(s);console.log('PAGE readout',k,r.total,'bits',Math.log2(r.total).toFixed(2),'| positions filled by the non-word fallback:',[...s].map((c,i)=>i+1).filter(i=>![...Array(Math.min(i,10)).keys()].some(L=>LEX[s.slice(i-L-1,i)]!==undefined&&(r.ways[i-L-1]>0))).length,'| Viterbi:',r.vit)}}
