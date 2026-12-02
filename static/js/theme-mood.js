/* Mood calculations are derived solely from real indexed audio features. */
window.ListeningMood={
 apply(match){
  const root=document.documentElement;
  const v=Number(match?.valence),e=Number(match?.energy),d=Number(match?.danceability),b=Number(match?.tempo);
  const known=match&&match.valence!=null&&match.energy!=null&&Number.isFinite(v)&&Number.isFinite(e);
  const val=known?Math.min(1,Math.max(0,v)):.5,energy=known?Math.min(1,Math.max(0,e)):.4,dance=Number.isFinite(d)&&match?.danceability!=null?Math.min(1,Math.max(0,d)):.4;
  const hue=val<.5?220-160*val:140-230*(val-.5);
  const beat=Number.isFinite(b)&&b>0?60/Math.max(40,Math.min(250,b)):.6;
  const rpm=energy>=.65?45:33;
  root.style.setProperty('--mood-h',hue.toFixed(2));root.style.setProperty('--mood-c',(.045+energy*.115).toFixed(3));root.style.setProperty('--beat',beat.toFixed(3)+'s');root.style.setProperty('--spin',(60/rpm).toFixed(3)+'s');root.style.setProperty('--pulse-scale',(1+dance*.045).toFixed(3));
  return known?((val<.3?'Brooding':val>.68?'Bright':'Balanced')+' · '+(energy>.65?'high energy':energy<.35?'mellow':'steady')+(b>0?' · '+Math.round(b)+' BPM':'')):'No measured seed mood';
 }
};
