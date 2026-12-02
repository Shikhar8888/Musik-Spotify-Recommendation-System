"""Musik multi-signal recommendation service. No network requests during ranking."""
from collections import Counter,OrderedDict
from threading import Lock
import numpy as np
from engine import key
from .resolve import resolve
from .artists import build_graph,profile,artist_results
from .candidates import CandidateIndex
from .rerank import rank,diversify,title_stem,variant,seed_value
class Recommender:
    def __init__(self,engine):
        self.engine=engine;self.key=key;self.graph=build_graph(engine.artist_sets);engine.graph=self.graph
        self.index=CandidateIndex(engine);self.cache=OrderedDict();self.lock=Lock()
    def record(self,i):
        e=self.engine;r=e.df.iloc[i]
        def scalar(k):
            v=r.get(k)
            return None if v is None or str(v)=="nan" else v.item() if hasattr(v,"item") else v
        return dict(id=str(r.id),name=str(r["name"]),artists=r.artists,energy=float(r.energy),danceability=float(r.danceability),valence=float(r.valence),acousticness=float(r.acousticness),speechiness=float(r.speechiness),instrumentalness=float(r.instrumentalness),tempo=round(float(r.tempo),1),year=scalar("year"),key=scalar("key"),explicit=bool(r.explicit),popularity=float(r.popularity),genres=sorted(e.genre_sets[i]),region="Indian catalog" if e.indian_mask[i] else "Other / unknown",variant=variant(r["name"]),source="Audio profile")
    def recommend(self,q,mode="auto",seed=0,popular=.5):
        e=self.engine;cachekey=(q,mode,int(seed),round(popular,2))
        with self.lock:
            if cachekey in self.cache:return self.cache[cachekey]
        ids,people,kind,choices=resolve(e,q,mode=="indian")
        empty=dict(songs=[],artists=[],more_from=[],choices=choices,candidate_count=0,source_counts={},match=None)
        if not ids:return empty
        p=profile(e,ids,people);mask=np.array([not bool(a&people) for a in e.artist_sets],dtype=bool)
        if mode=="indian":mask &= e.indian_mask
        source,genres=self.index.generate(ids,p,seed_value(q,seed),mode=="indian",mask)
        ordered,scores,gs,details,graph=rank(e,ids,people,p,source,genres,popular)
        # Keep display percentile tied to the un-diversified eligible pool, not an accuracy claim.
        pct={i:round(100*(len(ordered)-j)/max(len(ordered),1)) for j,i in enumerate(ordered)}
        picked=diversify(e,ordered,scores,n=100);anchors=e.prototypes(ids)[:8];songs=[]
        for i in picked:
            row=self.record(i);a,reason,g,j=details[i];wild=source[i]=={"wildcard"} or ("wildcard" in source[i] and pct[i]<75 and g==0)
            row.update(match=pct[i],audio_similarity=round(a,3),similarity=round(scores[i],4),reason=reason,source=reason,sources=sorted(source[i]),matched_track=str(e.df.iloc[anchors[j]]["name"]),section="Wildcards" if wild else "Same scene" if g>0 or gs[i]>=.3 else "Closest sound")
            songs.append(row)
        # Artist results aggregate over all qualifying candidates, not just the diverse song list.
        artists=artist_results(self,ordered,scores,graph,gs,people)
        more=[];seen=set()
        for i in sorted(ids,key=lambda i:-e.popularity[i]):
            stem=title_stem(e.names[i])
            if stem in seen:continue
            seen.add(stem);more.append(self.record(i))
            if len(more)>=8:break
        match=e.match_info(("artist:"+next(iter(people))) if kind=="artist" else "track:"+str(e.df.iloc[ids[0]].id),mode=="indian")
        if match:
            row=e.df.iloc[e.track_index[match["id"]]]
            for field in ("acousticness","speechiness","instrumentalness"):
                match[field]=float(np.median(e.df.iloc[ids][field])) if kind=="artist" else float(row[field])
            match["key"]=None if kind=="artist" else int(row["key"]) if "key" in row and np.isfinite(row["key"]) else None
        if match and kind=="artist":
            match.update(energy=float(p["median"][1]),danceability=float(p["median"][0]),valence=float(p["median"][2]),tempo=round(float(p["median"][3])*200,1),representative="Median of all indexed tracks")
        out=dict(songs=songs,artists=artists,more_from=more,choices=[],candidate_count=len(source),eligible_count=len(ordered),source_counts=dict(Counter(tag for tags in source.values() for tag in tags)),match=match)
        with self.lock:
            self.cache[cachekey]=out
            while len(self.cache)>24:self.cache.popitem(last=False)
        return out
