"""Rerank with raw mood penalties, artist/scene evidence and deterministic diversity."""
import re,hashlib,unicodedata
from collections import Counter
import numpy as np
from .candidates import overlap
def title_stem(s):
    s=unicodedata.normalize("NFKC",str(s)).casefold()
    s=re.sub(r"\s*\(\s*from\b.*$","",s)
    s=re.sub(r"\s*[([][^)\]]*(?:remix|remaster|sped up|slowed|version|tamil|telugu|hindi|dubbed|live|edit)[^)\]]*[)\]]","",s)
    s=re.sub(r"\s*[-–—]\s*(?:.*\b)?(?:remix|remaster(?:ed)?|sped up|slowed|version|tamil|telugu|hindi|dubbed|live|edit).*","",s)
    return " ".join(re.findall(r"\w+",s)) or s
def variant(s):return bool(re.search(r"\b(remix|remaster(?:ed)?|sped up|slowed|dubbed|tamil version|telugu version)\b",str(s),re.I))
def seed_value(q,seed):return int.from_bytes(hashlib.sha256((q+"|"+str(seed)).encode()).digest()[:8],"big")
def rank(e,ids,people,profile,source,genres,popular=.5):
    indices=np.array(list(source),dtype=int)
    if not len(indices):return [],{},{},{},{}
    # Compare to the robust artist median as well as a real recording. Extreme mood mismatches are not rewarded by cosine.
    med=profile["median"];refs=e.raw[e.prototypes(ids)[:8]]
    d=np.abs(e.raw[indices,None,:]-refs[None,:,:]);raw=e.raw[indices]
    weights=np.array([3,3.5,4,1.2,2.5,1,1,1])
    bpm=raw[:,None,3];rb=refs[None,:,3]
    d[:,:,3]=np.minimum(d[:,:,3],np.minimum(abs(bpm*2-rb),abs(bpm-rb*2))+.06)
    dist=np.average(d,axis=2,weights=weights)
    best=np.argmin(dist,axis=1);nearest=dist[np.arange(len(indices)),best]
    md=np.abs(raw-med);md[:,3]=np.minimum(md[:,3],np.minimum(abs(raw[:,3]*2-med[3]),abs(raw[:,3]-med[3]*2))+.06)
    median_dist=np.average(md,axis=1,weights=weights)
    audio=np.clip(1-(.55*nearest+.45*median_dist)*2.2,0,1)
    graph=profile["collaborators"];gs={};scores={};details={};valid=[];stems={title_stem(e.names[i]) for i in ids}
    # Missing era and language labels are not treated as evidence; redistribute weights among measured signals.
    for j,i in enumerate(indices):
        i=int(i);r=e.df.iloc[i];v=raw[j]
        if abs(v[2]-med[2])>.45 and abs(v[1]-med[1])>.4:continue
        if abs(v[2]-med[2])>.60 or median_dist[j]>.32 or audio[j]<.38:continue
        if title_stem(r["name"]) in stems:continue
        graphscore=max((graph.get(a,0) for a in e.artist_sets[i]),default=0)
        genre=overlap(e.genre_sets[i],genres);gs[i]=genre
        # Suppress unrelated scenes and misleading globally similar but culturally distant songs.
        if graphscore==0 and genre==0 and audio[j]<.82:continue
        pop=np.clip(float(r.popularity)/100,0,1)
        prior=(1-popular)*(1-pop)+popular*pop
        region=1. if e.indian_mask[i] and np.mean(e.indian_mask[ids])>=.75 else 0.
        val=(.35*audio[j]+.25*graphscore+.20*genre+.10*prior+.05*region)/.95
        val-=.24*abs(v[2]-med[2])+.10*abs(v[1]-med[1])+.035*variant(r["name"])
        scores[i]=float(val);valid.append(i)
        reason="Collab" if graphscore>=.65 else "Artist network" if graphscore>0 else "Same genre" if genre>=.3 else "Similar mood"
        details[i]=(float(audio[j]),reason,graphscore,int(best[j]))
    valid.sort(key=lambda i:-scores[i])
    return valid,scores,gs,details,graph
def diversify(e,ordered,scores,n=100):
    # Vectorized marginal redundancy; track/artist constraints are computed once.
    if not ordered:return []
    ids=np.array(ordered,dtype=int)
    stems=[title_stem(e.names[i]) for i in ids]
    people=[e.artist_sets[i] for i in ids]
    genres=[sorted(e.genre_sets[i])[0] if e.genre_sets[i] else "unknown" for i in ids]
    features=e.matrix[ids]
    base=np.array([scores[i] for i in ids])
    redundancy=np.zeros(len(ids),dtype=np.float32)
    available=np.ones(len(ids),dtype=bool)
    seen=set();counts=Counter();gc=Counter();result=[]
    while available.any() and len(result)<n:
        # Cap each scene at 40% of the final target. Small pools can yield fewer results.
        feasible=np.array([available[j] and stems[j] not in seen and not any(counts[a]>=2 for a in people[j]) and (genres[j]=="unknown" or gc[genres[j]]<max(1,int(n*.4))) for j in range(len(ids))])
        if not feasible.any():break
        value=np.where(feasible,.7*base-.06*redundancy,-np.inf)
        j=int(np.argmax(value));result.append(int(ids[j]));available[j]=False
        seen.add(stems[j]);counts.update(people[j]);gc[genres[j]]+=1
        redundancy=np.maximum(redundancy,features@features[j])
    return result
