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
            for query in ['Song 0','Artist 0','S ong 0']:
                result=e.recommend(query,seed=42); self.assertEqual(len(result),5); self.assertNotIn('0',[x['id'] for x in result])
            self.assertEqual(e.recommend('zzzzzzzz'),[])
            self.assertEqual(e.recommend(''),[])
            self.assertEqual(e.recommend('['),[])
            self.assertEqual(e.recommend('Song 0',seed=1),e.recommend('Song 0',seed=1))
if __name__=='__main__': unittest.main()
