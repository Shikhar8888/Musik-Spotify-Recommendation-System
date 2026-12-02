const theme=document.getElementById('theme');try{document.body.classList.toggle('light',localStorage.getItem('musik-theme')==='light')}catch{}theme.addEventListener('click',()=>{const light=document.body.classList.toggle('light');try{localStorage.setItem('musik-theme',light?'light':'dark')}catch{}});const form=document.getElementById('search');form.addEventListener('submit',()=>{document.getElementById('submit').textContent='Discovering…';document.getElementById('submit').disabled=true});document.getElementById('refresh')?.addEventListener('click',()=>location.reload());window.addEventListener('pageshow',()=>{const b=document.getElementById('submit');b.disabled=false;b.textContent='Discover ↗'});document.querySelectorAll('.cover img').forEach(img=>img.addEventListener('error',()=>{const span=document.createElement('span');span.textContent='♫';img.replaceWith(span)}));document.addEventListener('play',e=>{if(e.target.tagName==='AUDIO')document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()})},true);
const liveButton=document.getElementById('live-search'), liveResults=document.getElementById('live-results'), queryInput=document.getElementById('query');
function player(button, url, title) {
  const box=button.nextElementSibling;
  const open=box.hidden;
  document.querySelectorAll('.player').forEach(p=>{p.replaceChildren();p.hidden=true;const b=p.previousElementSibling;if(b){b.setAttribute('aria-expanded','false');b.textContent=b.dataset.label||'▶ Play preview'}});
  if(!open)return;
  const frame=document.createElement('iframe');frame.src=url;frame.title=title;frame.width='100%';frame.height=url.includes('spotify.com')?'152':'175';frame.loading='lazy';frame.allow='autoplay; clipboard-write; encrypted-media; fullscreen; picture-in-picture';frame.setAttribute('allowfullscreen','');frame.style.border='0';box.append(frame);box.hidden=false;button.setAttribute('aria-expanded','true');button.textContent='Close player';
}
document.querySelectorAll('.preview-toggle').forEach(b=>{b.dataset.label=b.textContent;b.addEventListener('click',()=>player(b,b.dataset.embed,'Spotify track player'))});
function node(tag, value, cls){const e=document.createElement(tag);if(value)e.textContent=value;if(cls)e.className=cls;return e}
liveButton.addEventListener('click',async()=>{
  const q=queryInput.value.trim();if(!q){queryInput.reportValidity();return}
  liveResults.hidden=false;liveResults.replaceChildren(node('h2','Live catalog search'),node('p','Searching music catalog…','notice'));liveButton.disabled=true;
  try{
    const response=await fetch('/api/search?q='+encodeURIComponent(q));const data=await response.json();if(!response.ok)throw new Error(data.error||'Search unavailable');
    liveResults.replaceChildren(node('h2','Live results for '+q),node('p','Live catalog · iTunes / Apple Music. These are search results, not ML recommendations.','hint'));
    if(!data.songs.length){liveResults.append(node('p','No songs found. Try another title or artist.','notice'));return}
    const grid=node('div',null,'grid live-grid');
    for(const song of data.songs){
      const card=node('article',null,'track');const body=node('div',null,'trackbody');const cover=node('div',null,'cover');if(song.album_cover){const img=document.createElement('img');img.src=song.album_cover;img.alt='Album artwork for '+song.name;img.loading='lazy';img.addEventListener('error',()=>cover.replaceChildren(node('span','♫')));cover.append(img)}else{cover.append(node('span','♫'))}card.append(cover);
      body.append(node('h3',song.name),node('p',song.artist),node('p',song.album));
      const b=node('button','▶ Play preview','preview-toggle');b.type='button';b.dataset.label=b.textContent;b.setAttribute('aria-expanded','false');
      const p=node('div',null,'player');p.hidden=true;b.addEventListener('click',()=>player(b,song.embed_url,'Apple Music track player'));
      const a=node('a','Open in Apple Music ↗','listen');a.href=song.url;a.target='_blank';a.rel='noopener noreferrer';body.append(b,p,a);card.append(body);grid.append(card);
    }
    liveResults.append(grid);
  }catch(err){liveResults.replaceChildren(node('h2','Live catalog search'),node('p',err.message||'Search unavailable','notice'))}
  finally{liveButton.disabled=false}
});
