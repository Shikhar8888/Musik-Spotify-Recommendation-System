import unittest,tempfile,csv
from pathlib import Path
from indian import IndianCatalog
class IndianTests(unittest.TestCase):
    def test_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"catalog.csv"
            with p.open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=["name","artists","album","year","composer"]);w.writeheader()
                w.writerows([dict(name="Seed",artists="Singer A",album="Film",year="2025",composer="Composer"),dict(name="Related",artists="Singer B",album="Film",year="2025",composer="Composer")])
            catalog=IndianCatalog(p)
            self.assertEqual(catalog.recommend("Singer A")[0]["name"],"Related")
            self.assertIsNone(catalog.recommend("Seed")[0]["energy"])
            self.assertEqual(catalog.recommend("not a song"),[])
