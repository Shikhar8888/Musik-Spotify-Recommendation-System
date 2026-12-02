"""Wide candidate retrieval using observed audio, collaboration and scene data."""
import numpy as np
from sklearn.neighbors import BallTree
from sklearn.preprocessing import StandardScaler
from collections import defaultdict
SCENES=[{"trap","hip-hop","hip hop","rage","cloud-rap","rap","drill"},{"alt-rock","alternative","alternative-rock","art-rock","britpop","indie","indie-pop","rock"},{"indian","pop-film","bollywood","filmi","bollywood-romance","sufi","hindi","ghazal"},{"punjabi","bhangra","haryanvi","desi"},{"trip-hop","downtempo","ambient","electronic"},{"r-n-b","soul","neo-soul","r&b"}]
def scene(g):
    return next((s for s in SCENES if g in s),{g})
def overlap(gs,ref):
    if not gs or not ref:return 0.
    exact=len(gs&ref)/len(gs|ref)
    related=max((.38 for g in gs for h in ref if h in scene(g)),default=0.)
    return max(exact,related)
class CandidateIndex:
    def __init__(self,e):
        self.engine=e;self.raw=e.raw.copy()
        # log2 tempo folded to one octave, projected as circular coordinates.
        beat=np.log2(np.maximum(e.df.tempo.to_numpy(dtype=np.float32),1))
        theta=2*np.pi*beat
        raw=np.column_stack((self.raw[:,[0,1,2,4,5,6,7]],np.cos(theta),np.sin(theta)))
        self.scaler=StandardScaler().fit(raw)
        self.weights=np.sqrt([2.5,3,4,2.5,1,.9,1,.6,.6])
        self.x=(self.scaler.transform(raw)*self.weights).astype(np.float32)
        self.tree=BallTree(self.x,leaf_size=48)
        self.genre_index=defaultdict(list)
        for i,gs in enumerate(e.genre_sets):
            for g in gs:self.genre_index[g].append(i)
    def generate(self,ids,profile,seed,indian_only,eligible):
        e=self.engine;rng=np.random.default_rng(seed)
        # Artist median plus several real anchor tracks, all used only as retrieval seeds.
        med=np.median(self.x[ids],axis=0)
        anchors=e.prototypes(ids)[:6]
        queries=np.vstack((med,self.x[anchors]))
        _,near=self.tree.query(queries,k=min(len(e.df),150))
        source=defaultdict(set)
        def add(ii,tag,cap):
            count=0
            for i in ii:
                i=int(i)
                if not eligible[i]:continue
                source[i].add(tag);count+=1
                if count>=cap:break
        # round-robin nearest matches across the profile.
        add(dict.fromkeys(near.T.flatten()),"audio",230)
        graph=profile["collaborators"]
        # Rank graph candidates by distance to the real seed median, not by popularity alone.
        collab=[]
        for a in sorted(graph,key=lambda a:-graph[a])[:100]:
            ii=[i for i in e.artist_index.get(a,[]) if eligible[i]]
            if ii:
                dist=np.linalg.norm(self.x[ii]-med,axis=1)
                collab.extend([ii[j] for j in np.argsort(dist)[:5]])
        add(collab,"collab",130)
        genres={g for g,n in profile["genre"].most_common(5) if n>=max(1,profile["genre"].most_common(1)[0][1]*.12)}
        gpool=set()
        for g in genres:
            for h in scene(g):gpool.update(self.genre_index.get(h,[]))
        gp=np.array(sorted(i for i in gpool if eligible[i]),dtype=int)
        if len(gp):
            dist=np.linalg.norm(self.x[gp]-med,axis=1);add(gp[np.argsort(dist)],"genre",100)
            # Seeded exploration from the less-close portion of the scene pool.
            order=np.argsort(dist);band=gp[order[min(80,len(order)//3):min(len(order),1200)]]
            if len(band):add(rng.permutation(band),"wildcard",50)
        if indian_only or np.mean(e.indian_mask[ids])>=.75:
            ip=np.flatnonzero(eligible&e.indian_mask)
            if len(ip):add(ip[np.argsort(np.linalg.norm(self.x[ip]-med,axis=1))],"region",60)
        return source,genres
