import tempfile, unittest
from pathlib import Path
import pandas as pd
from engine import Engine, FEATURES
class Tests(unittest.TestCase):
    def test_catalog(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.csv'; rows=[]
            for i in range(30):
                r={f: (2000+i if f=='year' else i/30) for f in FEATURES}; r.update(name='Song '+str(i), artists=str(['Artist '+str(i)]), id=str(i)); rows.append(r)
            pd.DataFrame(rows).to_csv(p,index=False); e=Engine(p)
            for query in ['Song 0','Artist 0']:
                result=e.recommend(query,seed=42); self.assertTrue(result); self.assertNotIn('0',[x['id'] for x in result])
            self.assertEqual(e.recommend('zzzzzzzz'),[])
            self.assertEqual(e.recommend(''),[])
            self.assertEqual(e.recommend('['),[])
            self.assertEqual(e.recommend('Song 0',seed=1),e.recommend('Song 0',seed=1))
    def test_vibe_rank_and_indian_filter(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"data.csv";rows=[]
            for i in range(15):
                close=i<8
                r={f:0.5 for f in FEATURES}
                r.update(name="Seed" if i==0 else "Track "+str(i),artists="Artist "+str(i),id=str(i),year=2020,energy=.8 if close else .15,danceability=.85 if close else .1,valence=.7 if close else .1,tempo=126 if close else 62,track_genre="indian" if close else "rock")
                rows.append(r)
            pd.DataFrame(rows).to_csv(p,index=False)
            e=Engine(p)
            for mode in (False,True):
                result=e.recommend("Seed",seed=3,indian_only=mode)
                self.assertEqual(len(result),5)
                self.assertTrue(all(r["danceability"]>.8 and r["energy"]>.7 and r["tempo"]==126 for r in result))
                self.assertTrue(all(r["audio_similarity"]>.95 for r in result))
            self.assertEqual(e.recommend("Unknown artist"),[])
    def test_exact_disambiguation_and_artist_profiles(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"data.csv";rows=[]
            for i in range(24):
                fast=(i%2==0)
                r={f:.5 for f in FEATURES}
                r.update(id=str(i),name="Same Title" if i<2 else "Track "+str(i),artists="Artist A" if i in (0,3) else "Artist B" if i==1 else "Other "+str(i),year=2020,popularity=80-i,energy=.86 if fast else .15,danceability=.85 if fast else .12,valence=.8 if fast else .15,tempo=130 if fast else 65,track_genre="pop")
                rows.append(r)
            pd.DataFrame(rows).to_csv(p,index=False);e=Engine(p)
            self.assertEqual(e.match_info("Same Title — Artist B")["id"],"1")
            self.assertEqual(e.match_info("Same Title Artist B")["id"],"1")
            self.assertEqual(e.match_info("Artist B Same Title")["id"],"1")
            self.assertEqual(e.match_info("track:0")["id"],"0")
            self.assertEqual(e.match_info("artist:Artist A")["track_count"],2)
            self.assertEqual(e.resolve("Same Title — Unknown Artist")[0],[])
            result=e.recommend("Same Title — Artist A")
            self.assertTrue(result)
            self.assertTrue(all(r["danceability"]>.8 for r in result))
            self.assertTrue(all(r["matched_track"]=="Same Title" for r in result))
            self.assertTrue(e.suggestions("Same Title"))
            self.assertTrue(e.recommend("Artist A"))
if __name__=='__main__': unittest.main()
