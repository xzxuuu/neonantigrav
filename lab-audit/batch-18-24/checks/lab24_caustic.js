// node lab-audit/batch-18-24/checks/lab24_caustic.js   (prints JSON for lab24_caustic.py)
const L=require('./load_lab')('labs/caustic_arago_viz.html',['computeFresnel','radProf','Fnum','fresMode','updateFresUI','drawFresnel','besselJ0','modMult','causMode','updateCausUI']);const x=L.x;
const out={f:[],mod:{},j0:[]};
for(const mode of ['disk','pin'])for(let k=10;k<=120;k++){const F=+(k*0.05).toFixed(2);x.fresMode=mode;x.Fnum=F;x.computeFresnel();x.updateFresUI();L.log.text.length=0;x.drawFresnel();
 out.f.push({mode,F,stat:L.get('fresStat').textContent,hud:L.log.text.find(s=>/Center/.test(s)),prof:Array.from(x.radProf)})}
for(const m of [2,2.5,3,3.5,4,4.2,8]){x.causMode='mod';x.modMult=m;x.updateCausUI();out.mod[m]=L.get('causStat').textContent}
for(let t=0;t<95;t+=0.173)out.j0.push([t,x.besselJ0(t)]);
out.errors=L.log.errors;out.bad=L.badText();console.log(JSON.stringify(out));
