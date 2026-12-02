"""Observed collaboration graph, artist profiles and artist-level aggregation."""
from collections import Counter,defaultdict
from itertools import combinations
import numpy as np
def build_graph(artist_sets):
    graph=defaultdict(Counter)
    for group in artist_sets:
        for a,b in combinations(sorted(group),2):graph[a][b]+=1;graph[b][a]+=1
    return graph
def proximity(graph,seeds):
    scores={}
    for a in seeds:
        direct=graph.get(a,{})
        for b,n in direct.items():
            if b in seeds:continue
            value=min(1,.65+.14*np.log1p(n))
            scores[b]=max(scores.get(b,0),float(value))
            for c,m in graph.get(b,{}).items():
                if c not in seeds:scores[c]=max(scores.get(c,0),float(min(.58,value*(.35+.08*np.log1p(m)))))
    return scores
def profile(e,ids,people):
    raw=e.raw[ids]
    # All indexed tracks contribute; duplicate title versions do not get extra votes in the genre mix.
    counts=Counter(g for i in ids for g in e.genre_sets[i])
    return dict(median=np.median(raw,axis=0),variance=np.var(raw,axis=0),genre=counts,collaborators=proximity(e.graph,people),era=None)
def artist_results(e,indices,scores,graph,genre,people,limit=12):
    groups=defaultdict(list)
    for i in indices:
        for a in e.engine.artist_sets[i]:
            if a not in people:groups[a].append(i)
    ranked=[]
    for a,ii in groups.items():
        best=sorted(ii,key=lambda i:scores[i],reverse=True)[:4]
        g=graph.get(a,0)
        value=.78*float(np.mean([scores[i] for i in best]))+.22*g
        i=best[0];row=e.engine.df.iloc[i]
        name=next((x for x in row.artists if e.key(x)==a),a)
        reason="Direct collaboration" if g>=.65 else "Two-hop collaborator" if g>0 else "Related genre" if genre[i]>=.3 else "Similar audio profile"
        ranked.append((value,dict(name=name,query="artist:"+name,reason=reason,track_id=str(row.id),tracks=len(ii))))
    ranked.sort(key=lambda x:(-x[0],x[1]["name"]))
    total=len(ranked)
    return [dict(v,match=round(100*(total-j)/max(total,1))) for j,(_,v) in enumerate(ranked[:limit])]
