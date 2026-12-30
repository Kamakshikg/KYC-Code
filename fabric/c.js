// share of transactions that survive MVCC in blocks of 10
for (const mode of ['biased','uniform','top3']) for (const N of [5,10,20,50]) {
  let ok=0, B=200000;
  for (let b=0;b<B;b++){ const used=new Set();
    for(let t=0;t<10;t++){ let a=[...Array(N).keys()];
      if(mode==='biased') a.sort(()=>Math.random()-0.5);
      else if(mode==='uniform') for(let i=0;i<3;i++){const j=i+Math.floor(Math.random()*(N-i));[a[i],a[j]]=[a[j],a[i]];}
      const ids=a.slice(0,3);
      if(!ids.some(i=>used.has(i))){ids.forEach(i=>used.add(i));ok++;} } }
  console.log(mode,N,(100*ok/(B*10)).toFixed(1));
}
