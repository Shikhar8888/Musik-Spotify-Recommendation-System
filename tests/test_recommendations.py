import unittest
from pathlib import Path
from collections import Counter
from recommender.rerank import title_stem
from app import recommender
class RelevanceTests(unittest.TestCase):
    def test_stem(self):
        self.assertEqual(title_stem("Track (From Film (Tamil))"),title_stem("Track - Remix"))
    @unittest.skipUnless(recommender,"Catalog not downloaded")
    def test_constraints(self):
        for q in ("artist:Travis Scott","Radiohead","artist:Arijit Singh","SICKO MODE","Diljit Dosanjh","Shreya Ghoshal"):
            data=recommender.recommend(q)
            songs=data["songs"]
            self.assertEqual(len(songs),len({title_stem(x["name"]) for x in songs}))
            counts=Counter(a.casefold() for x in songs for a in x["artists"])
            self.assertTrue(all(v<=2 for v in counts.values()))
            self.assertTrue(all(0<=x["match"]<=100 for x in songs))
            print("EVAL",q,"candidates",data["candidate_count"],"artists",[a["name"] for a in data["artists"]],"tracks",[(s["name"],s["artists"]) for s in songs[:12]])
    @unittest.skipUnless(recommender,"Catalog not downloaded")
    def test_reproducible(self):
        a=recommender.recommend("artist:Travis Scott",seed=7)
        b=recommender.recommend("artist:Travis Scott",seed=7)
        self.assertEqual(a,b)
