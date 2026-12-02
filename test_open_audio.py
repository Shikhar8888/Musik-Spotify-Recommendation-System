import unittest
from open_audio import extract,rank,choose_seeds
class OpenAudioTests(unittest.TestCase):
    def test_no_fake_features(self):
        self.assertIsNone(extract({},{}))
    def test_rank(self):
        a=dict(mbid="a",name="Seed",artists=["A"],features=[120,.9,.8,.1,.2,.3,3])
        b=dict(mbid="b",name="Close",artists=["B"],features=[122,.88,.78,.1,.2,.3,3.1])
        c=dict(mbid="c",name="Far",artists=["C"],features=[60,.1,.1,.9,.9,.9,8])
        self.assertEqual(rank([a],[c,b])[0]["name"],"Close")
        self.assertIsNone(rank([a],[b])[0]["energy"])
        self.assertEqual(rank([a],[b],allowed_artists={"other"}),[])
    def test_match(self):
        a={"id":"770cc467-8dde-4d22-bc4c-a42f91e00001","title":"Song","artist-credit":[{"name":"Artist"}]}
        self.assertEqual(choose_seeds("Song — Artist",[a])[0]["name"],"Song")
        self.assertEqual(choose_seeds("Song — Other",[a]),[])
        self.assertEqual(choose_seeds("Song — Artist",[dict(a,id="invalid-id")]),[])
        self.assertEqual(choose_seeds("artist:Artist",[a])[0]["mbid"],a["id"])

    def test_offline_match(self):
        from open_audio import local_seeds
        rows=[dict(mbid="a",name="Same",artists=["A"],features=[120,.9,.8,.1,.2,.3,3]),dict(mbid="b",name="Same",artists=["B"],features=[122,.8,.7,.2,.3,.4,4])]
        self.assertEqual(local_seeds("Same",rows),[])
        self.assertEqual(local_seeds("Same — B",rows)[0]["mbid"],"b")
        self.assertEqual(local_seeds("artist:A",rows)[0]["mbid"],"a")
