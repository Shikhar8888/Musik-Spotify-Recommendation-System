/* 2D feature projection: covariance power iteration, no external library. */
window.ListeningMap={
 render(container,songs,match,onPick,onSeed){
  const usable=songs.filter(s=>[s.energy,s.danceability,s.valence,s.tempo].every(x=>x!=null&&Number.isFinite(Number(x))));
  if(!usable.length){container.textContent='This selection has no comparable audio coordinates.';return}
  const features=s=>[s.energy,s.danceability,s.valence,s.tempo/200,s.acousticness??0,s.speechiness??0].map(Number);
  // Only use additional dimensions when all tracks AND the seed actually have them.
  const dims=[0,1,2,3];if(match&&['acousticness','speechiness'].every(k=>match[k]!=null&&usable.every(s=>s[k]!=null)))dims.push(4,5);
  const seed=match&&[match.energy,match.danceability,match.valence,match.tempo].every(x=>x!=null)?features(match):null;
  const raw=usable.map(s=>features(s));const center=dims.map(j=>seed?seed[j]:raw.reduce((a,r)=>a+r[j],0)/raw.length);
  const X=raw.map(r=>dims.map((j,k)=>r[j]-center[k]));const n=dims.length;
  let C=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>X.reduce((a,r)=>a+r[i]*r[j],0)/X.length));
  const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
  function eigen(matrix,initial){let v=initial;for(let t=0;t<35;t++){const w=matrix.map(r=>dot(r,v)),norm=Math.hypot(...w);if(norm<1e-10)break;v=w.map(x=>x/norm)}return v}
  const v1=eigen(C,Array.from({length:n},(_,i)=>1+i*.1)),lambda=dot(v1,C.map(r=>dot(r,v1)));
  C=C.map((r,i)=>r.map((v,j)=>v-lambda*v1[i]*v1[j]));
  const v2=eigen(C,Array.from({length:n},(_,i)=>i%2?1:-1));
  const coords=X.map((r,i)=>({x:dot(r,v1),y:dot(r,v2),song:usable[i]}));
  const scale=Math.max(.01,...coords.map(p=>Math.max(Math.abs(p.x),Math.abs(p.y))));
  const canvas=document.createElement('canvas');canvas.className='audio-map';canvas.width=800;canvas.height=480;canvas.setAttribute('aria-label','Audio feature map; use the track list below for keyboard navigation');container.append(canvas);
  const ctx=canvas.getContext('2d');if(!ctx)return;
  const pos=p=>({x:400+p.x/scale*330,y:240+p.y/scale*190});
  const text=document.createElement('p');text.className='hint';text.textContent='Audio feature projection of loaded tracks. Select a dot to open its Spotify preview, or drag a rectangle to choose a cluster.';container.append(text);
  const detail=document.createElement('p');detail.className='map-detail';detail.setAttribute('aria-live','polite');detail.textContent='Seed at centre; distance is a projection, not the recommendation score.';container.append(detail);
  const access=document.createElement('details');const summary=document.createElement('summary');summary.textContent='Map tracks (keyboard accessible)';access.append(summary);for(const p of coords){const b=document.createElement('button');b.type='button';b.textContent=p.song.name+' — '+(p.song.artists||[]).join(', ');b.onclick=()=>onPick(p.song);access.append(b)}container.append(access);
  let selected=null,start=null,end=null;
  function draw(){ctx.clearRect(0,0,800,480);ctx.fillStyle='#101813';ctx.fillRect(0,0,800,480);ctx.strokeStyle='#526354';ctx.globalAlpha=.5;for(let r=65;r<320;r+=65){ctx.beginPath();ctx.arc(400,240,r,0,Math.PI*2);ctx.stroke()}ctx.globalAlpha=1;ctx.fillStyle='#c9fa72';ctx.beginPath();ctx.arc(400,240,12,0,Math.PI*2);ctx.fill();ctx.fillStyle='#f3f6ef';ctx.font='12px system-ui';ctx.fillText(seed?'SEED':'POOL CENTRE',417,236);
   for(const p of coords){const a=pos(p);ctx.fillStyle=p.song.section==='Wildcards'?'#c7b6ef':p.song.section==='Same scene'?'#f6cf81':'#b3de88';ctx.beginPath();ctx.arc(a.x,a.y,4+Math.max(0,p.song.match||0)/24,0,Math.PI*2);ctx.fill();if(selected===p){ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.stroke()}}
   if(start&&end){ctx.strokeStyle='#c9fa72';ctx.setLineDash([5,4]);ctx.strokeRect(start.x,start.y,end.x-start.x,end.y-start.y);ctx.setLineDash([])}
  }
  function point(e){const r=canvas.getBoundingClientRect();return{x:(e.clientX-r.left)*800/r.width,y:(e.clientY-r.top)*480/r.height}}
  function nearest(p){return coords.map(c=>({c,d:Math.hypot(pos(c).x-p.x,pos(c).y-p.y)})).sort((a,b)=>a.d-b.d)[0]}
  canvas.addEventListener('pointerdown',e=>{start=point(e);end=start;canvas.setPointerCapture(e.pointerId)});
  canvas.addEventListener('pointermove',e=>{const p=point(e);if(start){end=p;draw();return}const near=nearest(p);if(near?.d<22){selected=near.c;detail.textContent=near.c.song.name+' — '+near.c.song.artists.join(', ');draw()}});
  canvas.addEventListener('pointercancel',()=>{start=end=null;draw()});
  canvas.addEventListener('pointerup',e=>{if(!start)return;const p=point(e);if(Math.hypot(p.x-start.x,p.y-start.y)<12){const near=nearest(p);if(near?.d<25){selected=near.c;onPick(near.c.song)}}else{const cluster=coords.filter(c=>{const a=pos(c);return a.x>=Math.min(start.x,p.x)&&a.x<=Math.max(start.x,p.x)&&a.y>=Math.min(start.y,p.y)&&a.y<=Math.max(start.y,p.y)});if(cluster.length){const cx=cluster.reduce((a,c)=>a+c.x,0)/cluster.length,cy=cluster.reduce((a,c)=>a+c.y,0)/cluster.length;const representative=cluster.reduce((a,c)=>Math.hypot(c.x-cx,c.y-cy)<Math.hypot(a.x-cx,a.y-cy)?c:a);detail.replaceChildren(document.createTextNode(cluster.length+' selected · representative: '+representative.song.name+' '));const b=document.createElement('button');b.type='button';b.textContent='Use representative as seed';b.onclick=()=>onSeed(representative.song);detail.append(b)}}start=end=null;draw()});
  draw();
 }
};
