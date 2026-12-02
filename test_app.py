import unittest
from pathlib import Path
from unittest.mock import patch
from app import app, engine
@unittest.skipUnless(Path(__file__).with_name("data.csv").exists(), "Catalog not downloaded")
class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
    def test_health(self):
        self.assertEqual(self.client.get('/health').status_code, 200)
        self.assertEqual(self.client.get('/health').get_json()['tracks'], 89740)
    def test_home(self):
        response=self.client.get('/')
        self.assertIn(b'Musik',response.data)
        self.assertIn(b'player-dock',response.data)
        self.assertIn(b'crate-dialog',response.data)
        self.assertIn(b'mode-segments',response.data)
        self.assertEqual(self.client.get('/static/js/theme-mood.js').status_code,200)
        self.assertIn(b'suggestions',response.data)
        self.assertIn(b'style.css?v=10',response.data)
        self.assertEqual(self.client.get('/static/app.js?v=10').status_code,200)
    @patch('app.enrich_players', side_effect=lambda songs:songs)
    def test_queries(self, mocked):
        for q in ['The Weeknd','Taylor Swift','Blinding Lights','Gen Hoshino']:
            r=self.client.get('/api/recommend',query_string={'q':q})
            self.assertEqual(r.status_code,200)
            songs=r.get_json()['songs']
            self.assertTrue(0 < len(songs) <= 24 or bool(r.get_json().get('choices')))
            self.assertTrue(all(s['track_url'].startswith('https://open.spotify.com/') for s in songs))
        self.assertEqual(self.client.get('/api/recommend?q=').status_code,400)
        self.assertEqual(self.client.get('/api/recommend?q=zzzzzzzzzzzz').get_json()['songs'],[])
