import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load_module(name):
    spec = importlib.util.spec_from_file_location("solfa_test." + name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stubs = {
    "comfy_api.latest": types.SimpleNamespace(io=types.SimpleNamespace(ComfyNode=object, NodeOutput=lambda *args: args)),
    "solfa_test.apex_audio_lyrics": types.SimpleNamespace(ApexAudioLyrics=object),
}
with patch.dict(sys.modules, stubs):
    sys.modules["solfa_test.apex_audio_cover"] = load_module("apex_audio_cover")
    solfa = load_module("apex_solfa_to_abc")


class SolfaTests(unittest.TestCase):
    def test_lyrics_preserve_review_text_and_optional_echoes(self):
        text = "[1]\nS: d:r:m:f\nW: 1. Ka- ngam (rin ne,) A - bu - maeng (mi hei)"
        result = solfa.ApexSolfaToABC.execute(solfa_text=text, language="nbu")
        self.assertEqual(result[2], "Kangam Abumaeng")
        self.assertIn("language: nbu", result[1])
        self.assertEqual(result[4], text)
        for options in ({"voice_mode": "satb"}, {"strip_echoes": False}):
            self.assertEqual(solfa.parse_solfa_to_abc(text, **options)[2], "Kangam (rin ne,) Abumaeng (mi hei)")
        self.assertEqual(solfa.parse_solfa_to_abc(text, language="zxx")[2], "")

    def test_pickup_half_beats_tie_and_rest(self):
        text = "KEY: Bb Major\nTIME: 6/8\n[1]\nS: :s | d' : -.d' : d' | r:-:- | -:-:"
        abc, _, _, seconds, _ = solfa.parse_solfa_to_abc(text, bpm=65)
        self.assertIn("K:Bb\n", abc)
        self.assertIn("F4 | B6 B2 B4 | C12- | C8 z4", abc)
        self.assertAlmostEqual(seconds, 10 * 30 / 65)

    def test_continuations_keep_first_music_band_and_header(self):
        bands = [(0, 10), (15, 30)]
        music = "S: d:r:m\nA: m:f:s\nW: Ka-ngam\nT: s:l:t\nB: d:r:m"
        page = torch.zeros(1, 100, 80, 3)
        with patch.object(solfa, "_page_bands", return_value=(Image.new("RGB", (80, 100)), bands)), \
             patch.object(solfa, "_vlm_read", side_effect=["KEY: Bb\nTIME: 6/8"] + [music] * 5):
            text = solfa.read_solfa_from_image(None, page.repeat(2, 1, 1, 1), next_page=page)
        self.assertEqual(text.count("KEY:"), 1)
        self.assertEqual(text.count("S: d:r:m"), 5)
        self.assertIn("[SYSTEM 5]", text)
        self.assertAlmostEqual(solfa.parse_solfa_to_abc(text, bpm=65)[3], 15 * 30 / 65)

    def test_score_over_limit_is_not_silently_truncated(self):
        with self.assertRaisesRegex(ValueError, "600-second"):
            solfa.parse_solfa_to_abc("S: " + "d:r:m:f|" * 51, bpm=20)
