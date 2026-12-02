"""Build-time check of the in-memory index; no unsafe pickle deserialization."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine import Engine
from recommender import Recommender
if __name__=="__main__":
    t=time.perf_counter();r=Recommender(Engine(Path(__file__).resolve().parents[1]/"data.csv"))
    print("Indexed",len(r.engine.df),"tracks in",round(time.perf_counter()-t,2),"seconds")
