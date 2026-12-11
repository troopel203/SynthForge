'use strict';
/* ================= Core (pure logic) ================= */
let seed=1;
const rnd=()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
const gauss=()=>{let u=0;while(!u)u=rnd();return Math.sqrt(-2*Math.log(u))*Math.cos(6.283185307179586*rnd())};
const mean=a=>a.reduce((s,x)=>s+x,0)/(a.length||1);
const std=a=>{const m=mean(a);return Math.sqrt(mean(a.map(x=>(x-m)**2)))};
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const mn=a=>a.reduce((m,x)=>x<m?x:m,Infinity),mx=a=>a.reduce((m,x)=>x>m?x:m,-Infinity);
const sub=(a,n)=>{if(a.length<=n)return a;const s=a.length/n;return Array.from({length:n},(_,i)=>a[Math.floor(i*s)])};
const shuffle=a=>{for(let i=a.length-1;i>0;i--){const j=rnd()*(i+1)|0;[a[i],a[j]]=[a[j],a[i]]}return a};
const wpick=(keys,w)=>{let t=w.reduce((s,x)=>s+x,0)*rnd();for(let i=0;i<keys.length;i++){t-=w[i];if(t<=0)return keys[i]}return keys[keys.length-1]};

function parseCSV(t){
  t=t.replace(/^\uFEFF/,'');const first=t.split(/\r?\n/)[0]||'';
  const cnt=c=>first.split(c).length-1;const d=cnt(';')>cnt(',')?';':cnt('\t')>cnt(',')?'\t':',';
  const rows=[];let r=[],f='',q=false;
  for(let i=0;i<t.length;i++){const c=t[i];
    if(q){if(c=='"'){if(t[i+1]=='"'){f+='"';i++}else q=false}else f+=c}
    else if(c=='"')q=true;else if(c==d){r.push(f);f=''}
    else if(c=='\n'||c=='\r'){if(c=='\r'&&t[i+1]=='\n')i++;r.push(f);f='';rows.push(r);r=[]}
    else f+=c}
  if(q)throw Error('Malformed CSV: unterminated quoted field.');
  if(f!==''||r.length){r.push(f);rows.push(r)}
  return rows.filter(r=>r.some(x=>x.trim()!==''));
}
function buildDS(raw,name){
  if(raw.length<2)throw Error('CSV needs a header row and at least one data row.');
  const cols=raw[0].map((c,i)=>c.trim()||'col'+(i+1));
  if(new Set(cols).size!=cols.length)throw Error('Duplicate column names in header.');
  if(cols.length<2)throw Error('CSV needs at least two columns.');
  const body=raw.slice(1);
  if(body.length<30)throw Error('Need at least 30 data rows (found '+body.length+').');
  if(body.length>50000)throw Error('Too many rows (max 50,000 for in-browser processing).');
  body.forEach((r,i)=>{if(r.length!==cols.length)throw Error(`Row ${i+2} has ${r.length} fields; expected ${cols.length}.`)});
  const types=cols.map((_,j)=>{const v=body.map(r=>r[j].trim()).filter(x=>x!=='');
    const num=v.filter(x=>!isNaN(+x)).length;return v.length&&num/v.length>=.95&&new Set(v).size>2?'num':'cat'});
  const rows=body.map(r=>r.map((x,j)=>types[j]=='num'?(x.trim()===''||isNaN(+x)?NaN:+x):(x.trim()===''?'NA':x.trim())));
  types.forEach((ty,j)=>{if(ty=='num'){const ok=rows.map(r=>r[j]).filter(x=>!isNaN(x));if(!ok.length)throw Error(`Column "${cols[j]}" has no numeric values.`);const m=mean(ok);rows.forEach(r=>{if(isNaN(r[j]))r[j]=m})}});
  const bin=cols.map((_,j)=>j).filter(j=>types[j]=='cat'&&new Set(rows.map(r=>r[j])).size==2);
  if(!bin.length)throw Error('No binary categorical column found to use as target (e.g. a 0/1 or yes/no label).');
  return{name,cols,types,rows,bin};
}
function classInfo(ds,t){const c={};ds.rows.forEach(r=>c[r[t]]=(c[r[t]]||0)+1);const k=Object.keys(c).sort((a,b)=>c[a]-c[b]);return{min:k[0],maj:k[1],cm:c[k[0]],cM:c[k[1]]}}

/* ---- generators ---- */
function chol(A){const n=A.length,L=A.map(()=>Array(n).fill(0));for(let i=0;i<n;i++)for(let j=0;j<=i;j++){let s=A[i][j];for(let k=0;k<j;k++)s-=L[i][k]*L[j][k];if(i==j)L[i][i]=Math.sqrt(Math.max(s,1e-9));else L[i][j]=s/L[j][j]}return L}
function genGroup(rows,n,m,noise,ds,t,tv){
  const J=ds.cols.map((_,j)=>j).filter(j=>j!=t),N=J.filter(j=>ds.types[j]=='num'),st={},out=[];
  J.forEach(j=>{const v=rows.map(r=>r[j]);
    if(ds.types[j]=='num')st[j]={m:mean(v),s:std(v)||1e-9,lo:mn(v),hi:mx(v),int:v.every(Number.isInteger)};
    else{const c={};v.forEach(x=>c[x]=(c[x]||0)+1);st[j]={k:Object.keys(c),w:Object.values(c)}}});
  const fin=(j,x)=>{const s=st[j];x=clamp(x,s.lo,s.hi);return s.int?Math.round(x):+x.toFixed(3)};
  let L=null;
  if(m=='gaussian'&&N.length&&rows.length>2){
    const C=N.map(a=>N.map(b=>{let s=0;for(const r of rows)s+=(r[a]-st[a].m)*(r[b]-st[b].m);return s/rows.length}));
    C.forEach((r,i)=>r[i]=r[i]*1.0001+1e-9);L=chol(C)}
  for(let i=0;i<n;i++){const row=Array(ds.cols.length);row[t]=tv;
    if(m=='bootstrap'){const b=rows[rnd()*rows.length|0];
      J.forEach(j=>row[j]=ds.types[j]=='num'?fin(j,b[j]+gauss()*noise*st[j].s):b[j])}
    else{
      if(L){const z=N.map(gauss);N.forEach((j,a)=>{let s=0;for(let k=0;k<=a;k++)s+=L[a][k]*z[k];row[j]=fin(j,st[j].m+s)})}
      J.forEach(j=>{if(ds.types[j]=='num'){if(!L)row[j]=fin(j,st[j].m+gauss()*st[j].s)}else row[j]=wpick(st[j].k,st[j].w)})}
    out.push(row)}
  return out;
}
function generate(ds,t,cfg){
  const ci=classInfo(ds,t),total=cfg.n;
  const pct=cfg.pct==null?ci.cm/(ci.cm+ci.cM)*100:cfg.pct;
  let nm=clamp(Math.round(total*pct/100),1,total-1);const nM=total-nm;
  const gr=v=>ds.rows.filter(r=>r[t]==v);const rm=gr(ci.min),rM=gr(ci.maj);
  if(rm.length<2)throw Error('Minority class has fewer than 2 real rows.');
  return shuffle([...genGroup(rm,nm,cfg.g,cfg.noise,ds,t,ci.min),...genGroup(rM,nM,cfg.g,cfg.noise,ds,t,ci.maj)]);
}

/* ---- evaluation ---- */
function ks(a,b){a=[...a].sort((x,y)=>x-y);b=[...b].sort((x,y)=>x-y);let i=0,j=0,d=0;while(i<a.length&&j<b.length){const x=Math.min(a[i],b[j]);while(i<a.length&&a[i]<=x)i++;while(j<b.length&&b[j]<=x)j++;d=Math.max(d,Math.abs(i/a.length-j/b.length))}return d}
function corrM(rows,N){const v=N.map(j=>rows.map(r=>r[j])),m=v.map(mean),s=v.map(std);return N.map((_,a)=>N.map((_,b)=>{if(a==b)return 1;let c=0;for(let i=0;i<rows.length;i++)c+=(v[a][i]-m[a])*(v[b][i]-m[b]);return c/rows.length/((s[a]*s[b])||1)}))}
function makeEnc(ds,t,rows){
  const parts=[];ds.cols.forEach((_,j)=>{if(j==t)return;const v=rows.map(r=>r[j]);
    if(ds.types[j]=='num')parts.push({j,n:1,m:mean(v),s:std(v)||1});
    else{const c={};v.forEach(x=>c[x]=(c[x]||0)+1);parts.push({j,cats:Object.keys(c).sort((a,b)=>c[b]-c[a]).slice(0,20)})}});
  return rs=>rs.map(r=>{const x=[];parts.forEach(p=>{if(p.n)x.push((r[p.j]-p.m)/p.s);else p.cats.forEach(c=>x.push(r[p.j]==c?1:0))});return x});
}
function trainLR(X,y,ep=220,lr=.6,l2=1e-3){const d=X[0].length,n=X.length,w=Array(d).fill(0);let b=0;
  for(let e=0;e<ep;e++){const g=Array(d).fill(0);let gb=0;
    for(let i=0;i<n;i++){const x=X[i];let z=b;for(let k=0;k<d;k++)z+=w[k]*x[k];const er=1/(1+Math.exp(-z))-y[i];gb+=er;for(let k=0;k<d;k++)g[k]+=er*x[k]}
    for(let k=0;k<d;k++)w[k]-=lr*(g[k]/n+l2*w[k]);b-=lr*gb/n}
  return{w,b}}
const predLR=(m,X)=>X.map(x=>{let z=m.b;for(let k=0;k<x.length;k++)z+=m.w[k]*x[k];return 1/(1+Math.exp(-z))});
function auc(p,y){const o=p.map((v,i)=>[v,y[i]]).sort((a,b)=>a[0]-b[0]);let s=0,np=0,i=0;while(i<o.length){let j=i;while(j<o.length&&o[j][0]==o[i][0])j++;const r=(i+1+j)/2;for(let k=i;k<j;k++)if(o[k][1]){s+=r;np++}i=j}const nn=o.length-np;return np&&nn?(s-np*(np+1)/2)/(np*nn):.5}
const key=r=>r.map(v=>typeof v=='number'?+v.toFixed(3):v).join('|');
const dist2=(a,b)=>{let s=0;for(let k=0;k<a.length;k++){const d=a[k]-b[k];s+=d*d}return s};
const med=a=>{const s=[...a].sort((x,y)=>x-y);return s.length?s[s.length>>1]:0};

function evaluate(ds,t,syn,minority){
  const real=ds.rows,J=ds.cols.map((_,j)=>j).filter(j=>j!=t),N=J.filter(j=>ds.types[j]=='num'),det={cols:[]};
  /* Fidelity */
  const D=[],M=[],S=[];
  J.forEach(j=>{const o={name:ds.cols[j],type:ds.types[j]};
    if(o.type=='num'){const a=real.map(r=>r[j]),b=syn.map(r=>r[j]),sa=std(a)||1e-9;
      o.k=ks(sub(a,3000),sub(b,3000));o.rm=mean(a);o.rs=std(a);o.sm=mean(b);o.ss=std(b);
      M.push(Math.min(1,Math.abs(o.rm-o.sm)/sa));S.push(Math.min(1,Math.abs(o.rs-o.ss)/sa))}
    else{const f=(rs)=>{const c={};rs.forEach(r=>c[r[j]]=(c[r[j]]||0)+1);Object.keys(c).forEach(k=>c[k]/=rs.length);return c};
      const pa=f(real),pb=f(syn);const keys=new Set([...Object.keys(pa),...Object.keys(pb)]);let tv=0;keys.forEach(k=>tv+=Math.abs((pa[k]||0)-(pb[k]||0)));o.k=tv/2;
      const top=Object.keys(pa).sort((x,y)=>pa[y]-pa[x])[0];o.top=top;o.rp=pa[top]||0;o.sp=pb[top]||0}
    o.fid=1-o.k;D.push(o.k);det.cols.push(o)});
  let corrS=null;det.N=N.map(j=>ds.cols[j]);
  if(N.length>1){const A=corrM(real,N),B=corrM(syn,N);det.cd=A.map((r,i)=>r.map((v,k)=>Math.abs(v-B[i][k])));let s=0,c=0;det.cd.forEach((r,i)=>r.forEach((v,k)=>{if(i!=k){s+=v;c++}}));corrS=1-Math.min(1,s/c);det.cmad=s/c}
  const comp=[1-mean(D),1-mean(M),1-mean(S)];if(corrS!=null)comp.push(corrS);
  det.fc={dist:comp[0],mean:comp[1],std:comp[2],corr:corrS};
  const F=100*mean(comp);
  /* Utility (TSTR vs TRTR) */
  seed=7;const idx=shuffle(real.map((_,i)=>i)),cut=Math.floor(idx.length*.7);
  const tr=idx.slice(0,cut).map(i=>real[i]),te=idx.slice(cut).map(i=>real[i]);
  const enc=makeEnc(ds,t,tr),yl=rs=>rs.map(r=>r[t]==minority?1:0);
  const Xte=enc(te),yte=yl(te);
  const trS=sub(tr,3000),syS=sub(syn,3000);
  const aR=auc(predLR(trainLR(enc(trS),yl(trS)),Xte),yte),aS=auc(predLR(trainLR(enc(syS),yl(syS)),Xte),yte);
  det.aR=aR;det.aS=aS;const U=100*clamp(aS/Math.max(aR,.5),0,1);
  /* Privacy */
  const encA=makeEnc(ds,t,real),pool=encA(sub(real,1500)),poolRows=sub(real,1500);
  const sx=encA(sub(syn,250));const dS=sx.map(x=>{let b=Infinity;for(const p of pool){const d=dist2(x,p);if(d<b)b=d}return Math.sqrt(b)});
  const rs=sub(pool.map((_,i)=>i),250);const dR=rs.map(i=>{let b=Infinity;for(let k=0;k<pool.length;k++){if(k==i)continue;const d=dist2(pool[i],pool[k]);if(d<b)b=d}return Math.sqrt(b)});
  const mS=med(dS),mR=med(dR)||1e-9;const rk=new Set(real.map(key));const copies=syn.filter(r=>rk.has(key(r))).length/syn.length;
  det.mS=mS;det.mR=mR;det.copy=copies;const P=100*clamp(mS/mR,0,1)*(1-copies);
  const T=.35*F+.40*U+.25*P;
  return{F,U,P,T,det};
}

/* ---- NL parsing ---- */
function parseNL(text){
  const s=text.toLowerCase(),o={};
  let m=s.match(/(\d[\d,]*)\s+(?:[a-z-]+\s+){0,2}?(?:records?|rows?|samples?|entries|transactions|patients|customers)/);if(m)o.n=+m[1].replace(/,/g,'');
  const tm=s.match(/trust(?:\s+score)?\s*(?:of\s+)?(?:above|over|at least|>=|>|greater than|minimum of|min)?\s*(\d+(?:\.\d+)?)/);if(tm)o.target=+tm[1];
  const s2=s.replace(/trust(?:\s+score)?[^0-9]*\d+(?:\.\d+)?\s*%?/,'');
  m=s2.match(/(\d+(?:\.\d+)?)\s*%\s*(?:of\s+)?([a-z_]+)?/);if(m){o.pct=+m[1];if(m[2]&&!['of','and','with','a','the','trust'].includes(m[2]))o.cls=m[2]}
  const columnRequests=[...s.matchAll(/\b(?:add(?:ed)?|creat(?:e|ing)|generat(?:e|ing)|includ(?:e|ing)|need|want|with)\b(?:\s+(?:the|to|about|around|approximately|roughly|new|extra|additional|derived|related|more))*\s+(\d[\d,]*)\s+(?:(?:new|extra|additional|derived|related|more)\s+)*(?:columns?|cols?|features?)\b/g)];
  const bareColumnRequests=[...s.matchAll(/\b(\d[\d,]*)\s+(?:new|extra|additional|derived|related|more)\s+(?:columns?|cols?|features?)\b/g)];
  const requestedColumns=[...columnRequests,...bareColumnRequests].sort((a,b)=>a.index-b.index).pop();
  if(requestedColumns)o.autoColumns=+requestedColumns[1].replace(/,/g,'');
  m=s.match(/gaussian|bootstrap|independent/);if(m)o.g=m[0];
  if(/bank|fraud|transaction/.test(s))o.sample='bank';else if(/health|patient|diabet|medical/.test(s))o.sample='health';
  return o;
}

/* ---- sample datasets ---- */
function sample(kind){
  seed=42;const pk=(k,w)=>wpick(k,w),R=[];
  if(kind=='bank'){
    for(let i=0;i<2500;i++){const age=clamp(Math.round(42+13*gauss()),18,85),inc=Math.round(clamp(Math.exp(10.8+.5*gauss()),12000,400000)),cr=Math.round(clamp(680+70*gauss()+(inc>80000?15:0),300,850)),
      bal=Math.round(inc*(.2+.3*Math.abs(gauss()))),amt=+Math.exp(4+1.1*gauss()).toFixed(2),ntx=clamp(Math.round(1+2*Math.abs(gauss())),0,15),ch=pk(['online','mobile','atm','branch'],[.4,.3,.15,.15]),acc=pk(['checking','savings','premium'],[.6,.3,.1]);
      const lg=-4.3+.9*Math.log(amt/55)+.25*ntx-.006*(cr-680)+(ch=='online'?.6:0)+(age<25?.4:0);
      R.push([age,inc,bal,amt,cr,ntx,ch,acc,rnd()<1/(1+Math.exp(-lg))?'fraud':'legit'])}
    return buildDS([['age','income','balance','tx_amount','credit_score','tx_last_24h','channel','account_type','fraud'],...R.map(r=>r.map(String))],'Banking (sample)')}
  for(let i=0;i<2500;i++){const age=clamp(Math.round(50+14*gauss()),18,90),bmi=+clamp(27+4.5*gauss()+(age>50?1:0),15,50).toFixed(1),glu=Math.round(clamp(95+18*gauss()+.4*(bmi-27)*3,60,300)),bp=Math.round(clamp(115+.4*(age-40)+10*gauss(),80,200)),
    chol=Math.round(clamp(190+30*gauss(),100,350)),sm=pk(['yes','no'],[.2,.8]),act=pk(['low','medium','high'],[.35,.45,.2]);
    const lg=-2.6+.045*(glu-95)+.08*(bmi-27)+.02*(age-50)+(sm=='yes'?.3:0)-(act=='high'?.5:0);
    R.push([age,bmi,glu,bp,chol,sm,act,rnd()<1/(1+Math.exp(-lg))?'diabetic':'healthy'])}
  return buildDS([['age','bmi','glucose','blood_pressure','cholesterol','smoker','activity','diabetes'],...R.map(r=>r.map(String))],'Healthcare (sample)');
}
/* ---- derived columns (rule-based, computed after generation) ---- */
function parseExtras(text,ds){
  const re=/([a-z_][a-z0-9_]*)\s*=\s*(ratio|sum|product|diff|bucket|flag)\(([^)]*)\)/g,out=[];let m;
  const find=n=>ds.cols.findIndex(c=>c.toLowerCase()==n.trim());
  const opd=s=>{s=s.trim();const j=find(s);if(j>=0){if(ds.types[j]!='num')throw Error('"'+s+'" is not numeric.');return{j}}if(s!==''&&!isNaN(+s))return{c:+s};throw Error('Unknown column "'+s+'" in derived column.')};
  const taken=new Set(ds.cols.map(c=>c.toLowerCase()));
  while((m=re.exec(text.toLowerCase()))){
    const[,name,op,args]=m;if(taken.has(name))throw Error('Column name "'+name+'" already exists.');taken.add(name);
    if(op=='flag'){const f=args.match(/^\s*([a-z0-9_]+)\s*(>=|<=|>|<)\s*(-?\d+(?:\.\d+)?)\s*$/);if(!f)throw Error('flag needs the form flag(column>value).');out.push({name,op,a:opd(f[1]),cmp:f[2],v:+f[3]})}
    else if(op=='bucket'){const a=opd(args);if(a.j==null)throw Error('bucket needs a column.');const v=ds.rows.map(r=>r[a.j]).sort((x,y)=>x-y);out.push({name,op,a,q1:v[Math.floor(v.length/3)],q2:v[Math.floor(v.length*2/3)]})}
    else{const p=args.split(',');if(p.length!=2)throw Error(op+' needs two arguments.');out.push({name,op,a:opd(p[0]),b:opd(p[1])})}}
  return out;
}
function applyExtras(rows,ex){
  const val=(o,r)=>o.j!=null?r[o.j]:o.c,f2=x=>Number.isFinite(x)?+x.toFixed(2):0;
  return{names:ex.map(e=>e.name),formulas:ex.map(e=>e.formula||''),vals:rows.map(r=>ex.map(e=>{if(e.calc)return e.calc(r);
    const x=val(e.a,r);
    if(e.op=='bucket')return x<=e.q1?'low':x<=e.q2?'mid':'high';
    if(e.op=='flag')return({'>':x>e.v,'<':x<e.v,'>=':x>=e.v,'<=':x<=e.v})[e.cmp]?'yes':'no';
    const y=val(e.b,r);return e.op=='ratio'?(y?f2(x/y):0):f2(e.op=='sum'?x+y:e.op=='product'?x*y:x-y)}))};
}
function makeAutoExtras(ds,count,reserved,t){
  if(!count)return[];
  const taken=new Set([...ds.cols,...reserved].map(c=>String(c).toLowerCase()));
  const claim=base=>{
    const clean=String(base).toLowerCase().replace(/[^a-z0-9_]+/g,'_').replace(/^_+|_+$/g,'').slice(0,55)||'derived';
    let name=clean,n=2;while(taken.has(name))name=`${clean.slice(0,58)}_${n++}`;taken.add(name);return name;
  };
  const round=x=>Number.isFinite(x)?+x.toFixed(4):0,recipes=[],encoders=[];
  const numeric=ds.cols.map((_,j)=>j).filter(j=>j!=t&&ds.types[j]=='num');
  numeric.forEach(j=>{
    const name=ds.cols[j],values=ds.rows.map(r=>r[j]),sorted=[...values].sort((a,b)=>a-b),m=mean(values),s=std(values)||1e-9,lo=sorted[0],hi=sorted[sorted.length-1];
    const q=p=>sorted[Math.floor((sorted.length-1)*p)];
    const add=(suffix,label,calc)=>recipes.push({name:claim(`${name}_${suffix}`),formula:label,calc});
    add('zscore',`(${name} − ${m.toFixed(2)}) / ${s.toFixed(2)}`,r=>round((r[j]-m)/s));
    add('minmax',`(${name} − ${lo.toFixed(2)}) / range`,r=>round(hi==lo?0:(r[j]-lo)/(hi-lo)));
    add('tertile',`bucket(${name}; ${q(1/3).toFixed(2)}, ${q(2/3).toFixed(2)})`,r=>r[j]<=q(1/3)?'low':r[j]<=q(2/3)?'mid':'high');
    add('quartile',`quartile bucket(${name})`,r=>r[j]<=q(.25)?'q1':r[j]<=q(.5)?'q2':r[j]<=q(.75)?'q3':'q4');
    add('above_median',`${name} > median (${q(.5).toFixed(2)})`,r=>r[j]>q(.5)?'yes':'no');
    add('above_p25',`${name} > p25 (${q(.25).toFixed(2)})`,r=>r[j]>q(.25)?'yes':'no');
    add('above_p75',`${name} > p75 (${q(.75).toFixed(2)})`,r=>r[j]>q(.75)?'yes':'no');
    add('signed_log',`sign(${name}) × log(1 + |${name}|)`,r=>round(Math.sign(r[j])*Math.log1p(Math.abs(r[j]))));
    add('squared_zscore',`zscore(${name})²`,r=>round(((r[j]-m)/s)**2));
    encoders.push({name,value:r=>(r[j]-m)/s});
  });
  ds.cols.forEach((_,j)=>{
    if(j==t||ds.types[j]!='cat')return;
    const counts={};ds.rows.forEach(r=>counts[r[j]]=(counts[r[j]]||0)+1);
    Object.keys(counts).sort((a,b)=>counts[b]-counts[a]).slice(0,20).forEach(category=>{
      const p=counts[category]/ds.rows.length,scale=Math.sqrt(p*(1-p))||1,name=ds.cols[j];
      recipes.push({name:claim(`${name}_is_${category}`),formula:`${name} = ${category}`,calc:r=>r[j]==category?'yes':'no'});
      encoders.push({name:`${name}=${category}`,value:r=>((r[j]==category?1:0)-p)/scale});
    });
  });
  for(let a=0;a<numeric.length;a++)for(let b=a+1;b<numeric.length;b++){
    const j=numeric[a],k=numeric[b],na=ds.cols[j],nb=ds.cols[k],ma=mean(ds.rows.map(r=>r[j])),mb=mean(ds.rows.map(r=>r[k])),sa=std(ds.rows.map(r=>r[j]))||1e-9,sb=std(ds.rows.map(r=>r[k]))||1e-9;
    const za=r=>(r[j]-ma)/sa,zb=r=>(r[k]-mb)/sb;
    recipes.push({name:claim(`${na}_plus_${nb}`),formula:`z(${na}) + z(${nb})`,calc:r=>round(za(r)+zb(r))});
    recipes.push({name:claim(`${na}_minus_${nb}`),formula:`z(${na}) − z(${nb})`,calc:r=>round(za(r)-zb(r))});
    recipes.push({name:claim(`${na}_times_${nb}`),formula:`z(${na}) × z(${nb})`,calc:r=>round(za(r)*zb(r))});
    recipes.push({name:claim(`${na}_over_${nb}`),formula:`${na} / ${nb} (0 when denominator is 0)`,calc:r=>round(r[k]?r[j]/r[k]:0)});
  }
  const output=recipes.slice(0,count);
  for(let i=0;output.length<count;i++){
    const weights=encoders.map((_,j)=>Math.sin((i+1)*(j+1)*1.618033988749895+j*.37)),norm=Math.sqrt(weights.reduce((sum,w)=>sum+w*w,0))||1;
    const sources=encoders.slice(0,2).map(e=>e.name.replace(/[^a-z0-9_]+/gi,'_')).join('_');
    output.push({name:claim(`auto_mix_${sources}_${String(i+1).padStart(3,'0')}`),formula:`weighted mix of ${encoders.map((e,j)=>`${e.name} × ${(weights[j]/norm).toFixed(3)}`).join(' + ')}`,calc:r=>round(weights.reduce((sum,w,j)=>sum+w*encoders[j].value(r),0)/norm)});
  }
  return output;
}
//#UI
/* ================= UI ================= */
const $=id=>document.getElementById(id);
const S={ds:null,t:-1,res:null,attempts:[],cfg:null,v:'dashboard'};
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function toast(m,k=''){const d=document.createElement('div');d.className=k;d.textContent=m;$('toast').appendChild(d);setTimeout(()=>d.remove(),4500)}
function updateExportButtons(){
  const ready=!!S.res;
  document.querySelectorAll('.export-btn').forEach(b=>{b.disabled=!ready});
  $('exportStatus').textContent=ready?`${S.res.rows.length.toLocaleString()} synthetic rows ready to export.`:'Generate data to enable CSV export.';
}
const tick=()=>new Promise(r=>setTimeout(r,25));
const fmt=x=>x==null?'—':x.toFixed(1);
const colr=v=>v>=85?'#648968':v>=65?'#a87435':'#b4515b';
const themeColor=name=>getComputedStyle(document.body).getPropertyValue(name).trim();

/* charts */
function cv(id){const c=$(id),d=window.devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;c.width=w*d;c.height=h*d;const x=c.getContext('2d');x.scale(d,d);x.clearRect(0,0,w,h);x.font='11px Consolas,ui-monospace,monospace';return{x,w,h}}
function empty(id,msg='No data yet'){const{x,w,h}=cv(id);x.fillStyle=themeColor('--chart-muted');x.textAlign='center';x.fillText(msg,w/2,h/2)}
function bars(id,labels,series,cols,names,max){
  const{x,w,h}=cv(id),p={l:38,r:8,t:8,b:names?44:30},pw=w-p.l-p.r,ph=h-p.t-p.b;
  max=max||Math.max(...series.flat(),1e-9)*1.1;
  for(let i=0;i<=4;i++){const y=p.t+ph*(1-i/4);x.strokeStyle=themeColor('--chart-grid');x.beginPath();x.moveTo(p.l,y);x.lineTo(w-p.r,y);x.stroke();x.fillStyle=themeColor('--chart-muted');x.textAlign='right';x.fillText((max*i/4).toFixed(max<=2?2:0),p.l-5,y+4)}
  const gw=pw/labels.length,bw=Math.min(34,gw*.84/series.length);
  labels.forEach((l,i)=>{series.forEach((s,k)=>{const bh=ph*clamp(s[i]/max,0,1);const g=x.createLinearGradient(0,p.t+ph-bh,0,p.t+ph);g.addColorStop(0,cols[k]);g.addColorStop(1,cols[k]+'88');x.fillStyle=g;x.fillRect(p.l+gw*i+(gw-bw*series.length)/2+bw*k,p.t+ph-bh,Math.max(1,bw-(bw>6?2:0)),bh)});
    x.fillStyle=themeColor('--chart-muted');x.textAlign='center';x.fillText(l.length>10?l.slice(0,9)+'…':l,p.l+gw*(i+.5),h-p.b+14)});
  if(names)names.forEach((n,k)=>{x.fillStyle=cols[k];x.fillRect(p.l+k*120,h-12,10,10);x.fillStyle=themeColor('--chart-text');x.textAlign='left';x.fillText(n,p.l+k*120+14,h-3)});
}
function hist(id,j){
  const ds=S.res.source||S.ds,syn=S.res.rows;
  if(ds.types[j]=='num'){const a=ds.rows.map(r=>r[j]),b=syn.map(r=>r[j]),lo=mn(a),hi=mx(a),B=20,st=(hi-lo)/B||1;
    const f=v=>{const c=Array(B).fill(0);v.forEach(x=>c[clamp(Math.floor((x-lo)/st),0,B-1)]++);return c.map(n=>n/v.length)};
    const lb=Array.from({length:B},(_,i)=>i%4==0?(lo+st*i).toPrecision(3):'');
    bars(id,lb,[f(a),f(b)],['#ad6f96','#4c898b'],['Real','Synthetic'])}
  else{const c=r=>{const o={};r.forEach(x=>o[x[j]]=(o[x[j]]||0)+1);return o},A=c(ds.rows),B=c(syn),k=Object.keys(A).sort((x,y)=>A[y]-A[x]).slice(0,12);
    bars(id,k,[k.map(z=>A[z]/ds.rows.length),k.map(z=>(B[z]||0)/syn.length)],['#ad6f96','#4c898b'],['Real','Synthetic'])}
}
function heat(id,names,M){
  const{x,w,h}=cv(id),n=names.length,l=70,t=10,cs=Math.min((w-l-10)/n,(h-t-50)/n);
  M.forEach((r,i)=>r.forEach((v,k)=>{const a=clamp(v/.5,0,1);x.fillStyle=`rgba(${Math.round(183+a*65)},${Math.round(160-a*50)},${Math.round(201-a*70)},${.25+a*.75})`;x.fillRect(l+k*cs,t+i*cs,cs-2,cs-2);
    if(cs>26){x.fillStyle=themeColor('--chart-text');x.textAlign='center';x.fillText(v.toFixed(2),l+k*cs+cs/2-1,t+i*cs+cs/2+3)}}));
  x.fillStyle=themeColor('--chart-muted');x.textAlign='right';names.forEach((nm,i)=>x.fillText(nm.slice(0,10),l-6,t+i*cs+cs/2+3));
  x.textAlign='left';names.forEach((nm,k)=>{x.save();x.translate(l+k*cs+cs/2,t+n*cs+8);x.rotate(.7);x.fillText(nm.slice(0,10),0,0);x.restore()});
}

/* views */
function show(v){S.v=v;document.querySelectorAll('.view').forEach(e=>e.classList.toggle('on',e.id=='v-'+v));
  document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('on',b.dataset.v==v));
  ({dashboard:rDash,data:rData,generate:rGen,evaluation:rEval,scope(){}})[v]();scrollTo(0,0)}
function rDash(){
  updateExportButtons();
  const r=S.res,source=r?(r.source||S.ds):S.ds;$('kReal').textContent=source?source.rows.length.toLocaleString():'—';$('kSyn').textContent=r?r.rows.length.toLocaleString():'—';
  $('kGen').textContent=r?r.cfg.g+(r.cfg.g=='bootstrap'?` (σ×${r.cfg.noise})`:''):'—';$('kAtt').textContent=S.attempts.length||'—';
  const g=$('gauge');if(r){g.style.setProperty('--v',r.T);g.style.setProperty('--c',colr(r.T));$('gVal').textContent=r.T.toFixed(1);
    $('gStatus').textContent=r.T>=S.cfg.target?`Target ${S.cfg.target} reached.`:`Target ${S.cfg.target} not reached — best result retained.`}
  else{g.style.setProperty('--v',0);$('gVal').textContent='—';$('gStatus').textContent=S.ds?'Dataset loaded. Go to Generate.':'Load a dataset to begin.'}
  if(r){bars('cComp',['Fidelity','Utility','Privacy'],[[r.F,r.U,r.P]],['#ad6f96'],null,100);
    const t=r.target,ds=source,k=Object.keys(ds.rows.reduce((o,x)=>(o[x[t]]=1,o),{})),c=(rs,v)=>rs.filter(x=>x[t]==v).length/rs.length*100;
    bars('cBal',k,[k.map(v=>c(ds.rows,v)),k.map(v=>c(r.rows,v))],['#ad6f96','#4c898b'],['Real %','Synthetic %'],100)}
  else{empty('cComp');empty('cBal')}
}
function rData(){
  const ds=S.ds;$('dInfo').hidden=!ds;$('dName').textContent=ds?`${ds.name} · ${ds.rows.length.toLocaleString()} rows × ${ds.cols.length} cols`:'No dataset loaded';if(!ds)return;
  $('tSel').innerHTML=ds.bin.map(j=>`<option value="${j}" ${j==S.t?'selected':''}>${esc(ds.cols[j])}</option>`).join('');
  const ci=classInfo(ds,S.t);
  $('dStats').innerHTML=`<span class="chip">Numeric <b>${ds.types.filter(x=>x=='num').length}</b></span><span class="chip">Categorical <b>${ds.types.filter(x=>x=='cat').length}</b></span><span class="chip">Minority "<b>${esc(ci.min)}</b>" ${(ci.cm/ds.rows.length*100).toFixed(1)}%</span>`;
  $('prev').innerHTML=`<tr>${ds.cols.map((c,j)=>`<th>${esc(c)} <small class="mut">${ds.types[j]}</small></th>`).join('')}</tr>`+ds.rows.slice(0,10).map(r=>`<tr>${r.map(v=>`<td>${esc(v)}</td>`).join('')}</tr>`).join('');
}
function rGen(){
  updateExportButtons();
  const a=S.attempts,b=S.res;
  const active=b?(b.source||S.ds):S.ds;
  $('genDataset').textContent=active?`Using ${active.name} · ${active.rows.length.toLocaleString()} source rows · target "${active.cols[b?b.target:S.t]}"`:'No dataset loaded. Load a CSV or choose a sample from Data Input.';
  if(b){const e=b.ext||{names:[],formulas:[],vals:[]};$('synPrev').innerHTML=`<tr>${[...S.ds.cols,...e.names].map((c,j)=>{const formula=e.formulas[j-S.ds.cols.length];return`<th ${j>=S.ds.cols.length?'style="color:var(--acc2)"':''} ${formula?`title="${esc(formula)}"`:''}>${esc(c)}</th>`}).join('')}</tr>`+b.rows.slice(0,8).map((r,i)=>`<tr>${[...r,...e.vals[i]].map(v=>`<td>${esc(v)}</td>`).join('')}</tr>`).join('');$('synNote').textContent=e.names.length?`${b.autoCount?`${b.autoCount} auto-derived columns plus `:''}Calculated columns (cyan) are derived after generation and are not included in quality scores. Hover over auto-derived headers to see the formula.`:'Preview of the first 8 synthetic rows.'}
  $('attT').innerHTML=a.length?`<tr><th>#</th><th>Generator</th><th>Noise</th><th>F</th><th>U</th><th>P</th><th>Trust</th></tr>`+a.map((r,i)=>`<tr data-i="${i}" style="cursor:pointer" title="Click to view this attempt" class="${r===b?'best':''}"><td>${i+1}${r===b?' ★':''}</td><td>${r.cfg.g}</td><td>${r.cfg.g=='bootstrap'?r.cfg.noise:'—'}</td><td>${fmt(r.F)}</td><td>${fmt(r.U)}</td><td>${fmt(r.P)}</td><td><b>${fmt(r.T)}</b></td></tr>`).join(''):'<tr><td class="mut">No attempts yet.</td></tr>';
  $('attT').querySelectorAll('tr[data-i]').forEach(tr=>tr.onclick=()=>{S.res=S.attempts[+tr.dataset.i];rGen();toast('Showing attempt #'+(+tr.dataset.i+1),'ok')});
}
function rEval(){
  updateExportButtons();
  const r=S.res;if(!r){['sF','sU','sP','sT'].forEach(i=>$(i).textContent='—');['cHist','cFid','cCorr','cUtil','cPriv','cAtt'].forEach(i=>empty(i));$('cmp').innerHTML='';return}
  const d=r.det,ds=r.source||S.ds;$('eSub').textContent=`${r.rows.length.toLocaleString()} synthetic rows · ${ds.rows.length.toLocaleString()} filtered source rows · ${r.autoCount?`${r.autoCount} auto-derived columns · `:''}${r.cfg.g}${r.cfg.g=='bootstrap'?' σ×'+r.cfg.noise:''}${r.filters?` · Filters: ${r.filters.split(/\r?\n/).filter(x=>x.trim()).join(' AND ')}`:''} · Trust = 0.35·${fmt(r.F)} + 0.40·${fmt(r.U)} + 0.25·${fmt(r.P)}`;
  $('sF').textContent=fmt(r.F);$('sU').textContent=fmt(r.U);$('sP').textContent=fmt(r.P);$('sT').textContent=fmt(r.T);
  const cs=$('colSel'),cur=cs.value;cs.innerHTML=ds.cols.map((c,j)=>`<option value="${j}">${esc(c)}</option>`).join('');cs.value=cur&&cs.querySelector(`[value="${cur}"]`)?cur:(ds.types.indexOf('num')+1?ds.types.indexOf('num'):0);
  hist('cHist',+cs.value);
  bars('cFid',d.cols.map(c=>c.name),[d.cols.map(c=>c.fid)],['#648968'],null,1);
  d.cd?heat('cCorr',d.N,d.cd):empty('cCorr','Needs ≥2 numeric columns');
  bars('cUtil',['TRTR (real→real)','TSTR (synth→real)'],[[d.aR,d.aS]],['#ad6f96'],null,1);
  $('uTxt').textContent=`Logistic regression, minority class "${r.minority}" as positive. U = 100·min(1, AUC_TSTR / max(AUC_TRTR, 0.5)).`;
  bars('cPriv',['Synthetic→real','Real→real (baseline)'],[[d.mS,d.mR]],['#4c898b']);
  $('pTxt').textContent=`Median nearest-record distance (standardised space). Exact copies of real rows: ${(d.copy*100).toFixed(2)}%. P = 100·min(1, d_syn / d_real)·(1 − copy rate).`;
  bars('cAtt',S.attempts.map((a,i)=>`#${i+1} ${a.cfg.g.slice(0,4)}`),[S.attempts.map(a=>a.T)],['#ad6f96'],null,100);
  $('cmp').innerHTML='<tr><th>Column</th><th>Type</th><th>Real</th><th>Synthetic</th><th>Fidelity</th></tr>'+d.cols.map(c=>c.type=='num'
    ?`<tr><td>${esc(c.name)}</td><td>num</td><td>μ ${c.rm.toFixed(2)} · σ ${c.rs.toFixed(2)}</td><td>μ ${c.sm.toFixed(2)} · σ ${c.ss.toFixed(2)}</td><td>${(c.fid*100).toFixed(1)}</td></tr>`
    :`<tr><td>${esc(c.name)}</td><td>cat</td><td>${esc(c.top)} ${(c.rp*100).toFixed(1)}%</td><td>${esc(c.top)} ${(c.sp*100).toFixed(1)}%</td><td>${(c.fid*100).toFixed(1)}</td></tr>`).join('');
}

/* actions */
function setDS(ds){S.ds=ds;S.t=ds.bin[ds.bin.length-1];S.res=null;S.attempts=[];$('pFilters').value='';$('pFormula').value='';const ci=classInfo(ds,S.t);$('pPct').placeholder=`keep original (${(ci.cm/ds.rows.length*100).toFixed(1)}%)`;$('gMsg').textContent='';updateExportButtons()}
function filterSource(ds,t,text){
  let rows=ds.rows;
  const lines=text.split(/\r?\n/).map(x=>x.trim()).filter(Boolean);
  for(const line of lines){
    const m=line.match(/^(.+?)\s*(>=|<=|!=|=|>|<)\s*(.*?)\s*$/);
    if(!m)throw Error(`Invalid filter "${line}". Use a form like age >= 25.`);
    const j=ds.cols.findIndex(c=>c.toLowerCase()==m[1].trim().toLowerCase());
    if(j<0)throw Error(`Unknown filter column "${m[1].trim()}".`);
    const op=m[2];let value=m[3].trim();
    if(!value)throw Error(`Filter value is missing in "${line}".`);
    if((value[0]=='"'&&value[value.length-1]=='"')||(value[0]=="'"&&value[value.length-1]=="'"))value=value.slice(1,-1);
    if(ds.types[j]=='num'){
      const n=Number(value);if(!Number.isFinite(n))throw Error(`Filter value for "${ds.cols[j]}" must be numeric.`);
      rows=rows.filter(r=>op=='='?r[j]==n:op=='!='?r[j]!=n:op=='>'?r[j]>n:op=='>='?r[j]>=n:op=='<'?r[j]<n:r[j]<=n);
    }else{
      if(op!='='&&op!='!=')throw Error(`Categorical column "${ds.cols[j]}" supports only = and != filters.`);
      rows=rows.filter(r=>op=='='?String(r[j])==value:String(r[j])!=value);
    }
  }
  if(rows.length<30)throw Error(`Filters leave ${rows.length} rows; at least 30 are required.`);
  if(new Set(rows.map(r=>r[t])).size!=2)throw Error('Filters must leave both target classes in the source data.');
  return{...ds,rows};
}
function readDerived(ds){
  const fromRequest=parseExtras($('nl').value,ds),text=$('pFormula').value.trim();
  const lines=text?text.split(/\r?\n/).map(x=>x.trim()).filter(Boolean):[];
  const valid=/^[a-z_][a-z0-9_]*\s*=\s*(ratio|sum|product|diff|bucket|flag)\(.+\)$/i;
  const invalid=lines.find(line=>!valid.test(line));
  if(invalid)throw Error(`Invalid formula "${invalid}". See the supported formula examples.`);
  const manual=parseExtras(lines.join('\n'),ds),names=new Set(ds.cols.map(c=>c.toLowerCase()));
  [...fromRequest,...manual].forEach(e=>{if(names.has(e.name))throw Error(`Calculated column "${e.name}" is defined more than once.`);names.add(e.name)});
  return[...fromRequest,...manual];
}
function loadText(text,name){try{setDS(buildDS(parseCSV(text),name));toast('Loaded '+name,'ok');show('data')}catch(e){toast(e.message,'err')}}
function readFile(f){if(!f)return;if(!/\.(csv|txt)$/i.test(f.name)&&f.type!='text/csv')return toast('Please choose a .csv file.','err');
  if(f.size>25e6)return toast('File too large (max 25 MB).','err');const fr=new FileReader();fr.onload=()=>loadText(fr.result,f.name);fr.onerror=()=>toast('Could not read file.','err');fr.readAsText(f)}
function readCfg(){
  const n=+$('pN').value,pv=$('pPct').value.trim(),pct=pv===''?null:+pv,noise=+$('pNoise').value,target=+$('pTgt').value,autoColumns=+$('pAutoN').value;
  if(!Number.isFinite(n)||n<10||n>50000)throw Error('Rows must be between 10 and 50,000.');
  if(pct!==null&&(!Number.isFinite(pct)||pct<.5||pct>50))throw Error('Minority % must be between 0.5 and 50.');
  if(!Number.isFinite(target)||target<1||target>100)throw Error('Trust target must be 1–100.');
  if(!Number.isInteger(autoColumns)||autoColumns<0||autoColumns>100)throw Error('Auto-derived columns must be an integer from 0 to 100.');
  return{n:Math.round(n),pct,g:$('pGen').value,noise,target,repair:$('pRep').checked,filters:$('pFilters').value,autoColumns};
}
async function run(){
  if(!S.ds)return toast('Load a dataset first (Data Input).','err');
  let cfg,ds,ex;const t=S.t;
  try{cfg=readCfg();ds=filterSource(S.ds,t,cfg.filters);ex=readDerived(ds);ex=ex.concat(makeAutoExtras(ds,cfg.autoColumns,ex.map(e=>e.name),t))}catch(e){return toast(e.message,'err')}
  const ci=classInfo(ds,t);S.cfg=cfg;S.attempts=[];let best=null;
  const cands=[{g:cfg.g,noise:cfg.noise}];
  if(cfg.repair)[['gaussian',0],['bootstrap',.15],['bootstrap',.3],['independent',0],['bootstrap',.08],['bootstrap',.5]].forEach(([g,nz])=>{if(!cands.some(c=>c.g==g&&(g!='bootstrap'||c.noise==nz)))cands.push({g,noise:nz})});
  ['go','nlRun'].forEach(i=>$(i).disabled=true);
  try{
    for(let i=0;i<cands.length;i++){
      $('gMsg').textContent=`Attempt ${i+1}/${cands.length}: ${cands[i].g}…`;await tick();
      seed=(Date.now()+i*7919)|0;
      const rows=generate(ds,t,{n:cfg.n,pct:cfg.pct,...cands[i]});
      const r=evaluate(ds,t,rows,ci.min);Object.assign(r,{rows,cfg:{...cands[i]},minority:ci.min,ext:applyExtras(rows,ex),source:ds,target:t,filters:cfg.filters,autoCount:cfg.autoColumns});S.attempts.push(r);
      if(!best||r.T>best.T)best=r;rGen();
      if(r.T>=cfg.target)break}
    S.res=best;rGen();
    const ok=best.T>=cfg.target;$('gMsg').textContent=ok?`Done — Trust ${best.T.toFixed(1)} ≥ ${cfg.target}.`:`Best Trust ${best.T.toFixed(1)} (target ${cfg.target} not reached${cfg.repair?'':'; enable self-repair to retry'}).`;
    toast($('gMsg').textContent,ok?'ok':'');show('evaluation');
  }catch(e){toast(e.message,'err');$('gMsg').textContent='Failed: '+e.message}
  ['go','nlRun'].forEach(i=>$(i).disabled=false);
}
function applyNL(){
  const o=parseNL($('nl').value);const chips=[];
  if(o.sample){const want=o.sample=='bank'?'Banking':'Healthcare';if(!S.ds){setDS(sample(o.sample));chips.push(['dataset',want+' sample'])}else chips.push(['dataset',`keeping ${S.ds.name}`])}
  if(!S.ds){toast('Load a dataset first, or mention one (e.g. "banking").','err');return null}
  if(o.cls){const j=S.ds.bin.find(j=>S.ds.cols[j].toLowerCase()==o.cls||S.ds.rows.slice(0,200).some(r=>String(r[j]).toLowerCase()==o.cls));if(j!=null){S.t=j;chips.push(['target',S.ds.cols[j]])}}
  try{const extras=readDerived(S.ds);if(extras.length)chips.push(['derived columns',extras.map(e=>e.name).join(', ')])}catch(e){toast(e.message,'err');return null}
  if(o.autoColumns!=null){if(o.autoColumns>100){toast('Requests can add at most 100 derived columns.','err');return null}$('pAutoN').value=o.autoColumns;chips.push(['extra columns',o.autoColumns])}
  if(o.n){$('pN').value=clamp(o.n,10,50000);chips.push(['rows',$('pN').value])}
  if(o.pct!=null){$('pPct').value=o.pct;chips.push(['minority %',o.pct])}
  if(o.target){$('pTgt').value=clamp(o.target,1,100);chips.push(['trust ≥',o.target])}
  if(o.g){$('pGen').value=o.g;chips.push(['generator',o.g])}
  $('nlChips').innerHTML=chips.length?chips.map(c=>`<span class="chip">${c[0]}: <b>${esc(c[1])}</b></span>`).join(''):'<span class="chip">Nothing recognised — try "Generate 500 rows with 15% fraud"</span>';
  return o;
}
function download(){
  if(!S.res)return toast('Generate data first.','err');
  const q=v=>{v=String(v);return /[",\n\r]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v};
  const ext=S.res.ext||{names:[],vals:[]};
  const csv=[[...S.ds.cols,...ext.names].map(q).join(','),...S.res.rows.map((r,i)=>[...r,...(ext.vals[i]||[])].map(q).join(','))].join('\n');
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.download='synthforge_synthetic.csv';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  toast('Downloaded synthforge_synthetic.csv','ok');
}

/* wiring */
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>show(b.dataset.v));
document.querySelectorAll('[data-go]').forEach(a=>a.onclick=()=>show(a.dataset.go));
function setTheme(theme,save){
  const dark=theme=='dark';document.body.dataset.theme=dark?'dark':'light';
  $('themeToggle').setAttribute('aria-pressed',String(dark));
  $('themeIcon').textContent=dark?'☀':'☾';$('themeLabel').textContent=dark?'Light mode':'Dark mode';
  if(save){try{localStorage.setItem('synthforge-theme',dark?'dark':'light')}catch(e){console.warn('Could not save the theme preference.',e)}}
}
let initialTheme='light';
try{if(localStorage.getItem('synthforge-theme')==='dark')initialTheme='dark'}catch(e){console.warn('Could not load the saved theme preference.',e)}
setTheme(initialTheme,false);
$('themeToggle').onclick=()=>{setTheme(document.body.dataset.theme=='dark'?'light':'dark',true);({dashboard:rDash,data:rData,generate:rGen,evaluation:rEval,scope(){}})[S.v]()};
$('file').onchange=e=>{readFile(e.target.files[0]);e.target.value=''};
const dz=$('drop');['dragenter','dragover'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.classList.add('hot')}));
['dragleave','drop'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.classList.remove('hot')}));
dz.addEventListener('drop',e=>readFile(e.dataTransfer.files[0]));
$('sBank').onclick=()=>{setDS(sample('bank'));show('data')};
$('sHealth').onclick=()=>{setDS(sample('health'));show('data')};
$('tSel').onchange=e=>{S.t=+e.target.value;S.res=null;S.attempts=[];rData()};
$('pNoise').oninput=e=>$('nOut').textContent=(+e.target.value).toFixed(2);
$('nlParse').onclick=applyNL;
$('nlRun').onclick=()=>{if(applyNL())run()};
$('go').onclick=run;document.querySelectorAll('.export-btn').forEach(b=>b.onclick=download);
$('colSel').onchange=e=>S.res&&hist('cHist',+e.target.value);
addEventListener('resize',()=>{clearTimeout(S.rz);S.rz=setTimeout(()=>({dashboard:rDash,data:rData,generate:rGen,evaluation:rEval,scope(){}})[S.v](),150)});
show('dashboard');
