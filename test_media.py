import unittest
from unittest.mock import patch, Mock
from media import spotify_metadata, enrich_players, live_search

class MediaTests(unittest.TestCase):
    @patch("media.requests.get")
    def test_cover_and_player(self, get):
        get.return_value.json.return_value={"thumbnail_url":"https://i.scdn.co/image/example"}
        result=enrich_players([{"id":"1234567890123456789012","album_cover":None}])[0]
        self.assertEqual(result["album_cover"],"https://i.scdn.co/image/example")
        self.assertEqual(result["embed_url"],"https://open.spotify.com/embed/track/1234567890123456789012")
    @patch("media.requests.get")
    def test_search(self,get):
        get.return_value.json.return_value={"results":[{"trackName":"Song","artistName":"Artist","trackViewUrl":"https://music.apple.com/us/album/song/123?i=456"},{"trackViewUrl":"https://example.com/invalid"}]}
        result=live_search("song")
        self.assertEqual(len(result),1)
        self.assertIsNone(result[0]["embed_url"])
        self.assertTrue(result[0]["track_url"].startswith("https://open.spotify.com/search/"))

    @patch("media.requests.get")
    def test_alternate_cover(self,get):
        from media import alternate_cover
        get.return_value.json.return_value={"results":[{"trackName":"Todo De Ti","artistName":"Rauw Alejandro","artworkUrl100":"https://is1-ssl.mzstatic.com/image/thumb/example.jpg","trackViewUrl":"https://music.apple.com/us/album/example/123?i=456"}]}
        self.assertTrue(alternate_cover({"name":"Todo De Ti","artists":["Rauw Alejandro"]})["album_cover"].endswith(".jpg"))
        self.assertEqual(alternate_cover({"name":"Unrelated song","artists":["Different artist"]}),{})
