"""Run from the repository with ComfyUI's Python environment."""
import ast
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
package = types.ModuleType('apex_music_tests')
package.__path__ = [str(ROOT)]
sys.modules[package.__name__] = package
optional = importlib.import_module('apex_music_tests.apex_optional_images')
lyrics = importlib.import_module('apex_music_tests.apex_audio_lyrics')
cuts = importlib.import_module('apex_music_tests.apex_timeline_cut_window')
timeline = importlib.import_module('apex_music_tests.apex_timeline')
import torch


class MusicNodes(unittest.TestCase):
    def test_nodes_are_registered_and_described(self):
        tree = ast.parse((ROOT/'__init__.py').read_text(encoding='utf-8'))
        mapping = next(n.value for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'NODE_CLASS_MAPPINGS' for t in n.targets))
        registered = {key.value for key in mapping.keys}
        described = {n['id'] for n in json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))['nodes']}
        self.assertEqual(registered, described)
        self.assertTrue({'ApexAudioLyrics', 'ApexOptionalImages', 'ApexTimelineCutWindow'} <= registered)

    def test_empty_and_growing_images(self):
        empty, count = optional.ApexOptionalImages.execute().result
        self.assertIsNone(empty)
        self.assertEqual(count, 0)
        image = torch.zeros(1, 8, 8, 3)
        batch, count = optional.ApexOptionalImages.execute({'image_0':image, 'image_1':image+1}).result
        self.assertEqual(count, 2)
        self.assertEqual(batch.shape, (2,8,8,3))
        self.assertEqual(float(batch[1].mean()), 1)

    def test_lyrics_override_does_not_load_model(self):
        with patch.object(lyrics, 'model_directory', side_effect=AssertionError('Model must not load')):
            text, document = lyrics.ApexAudioLyrics.execute(None, corrected_lyrics='  Exact reviewed lyrics.  ').result
        self.assertEqual(text, 'Exact reviewed lyrics.')
        self.assertEqual(json.loads(document)['source'], 'user_corrected')

    def test_lyrics_controls_keep_old_widget_positions(self):
        schema = lyrics.ApexAudioLyrics.INPUT_TYPES()
        widgets = [k for group in ('required','optional') for k in schema[group] if k != 'audio']
        self.assertEqual(widgets, ['language','device','corrected_lyrics','model_name',
                                   'beam_size','condition_on_previous_text','initial_prompt',
                                   'download_if_missing'])
        self.assertEqual(schema['optional']['beam_size'][1]['default'], 5)
        self.assertFalse(schema['optional']['condition_on_previous_text'][1]['default'])
        self.assertTrue(schema['optional']['download_if_missing'][1]['default'])

    def test_local_model_path_cannot_escape(self):
        for name in ('../model', '..\\model', '/model', '.', '..', '.. ', '...'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                lyrics.model_directory(name)

    def test_whisper_download_missing_and_reuse_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def download(**kwargs):
                self.assertEqual(kwargs['repo_id'], 'openai/whisper-large-v3-turbo')
                self.assertFalse(kwargs['token'])
                self.assertEqual(set(kwargs['allow_patterns']), set(lyrics.DOWNLOAD_FILES))
                target = Path(kwargs['local_dir'])
                target.mkdir(parents=True)
                for name in lyrics.DOWNLOAD_FILES:
                    (target/name).write_text('{}' if name.endswith('.json') else 'test')
            with patch.object(lyrics.folder_paths, 'get_folder_paths', return_value=[str(root)]), \
                    patch.object(lyrics, 'snapshot_download', side_effect=download) as fetch:
                target = lyrics.model_directory(download_if_missing=True)
                self.assertEqual(target, root/lyrics.DEFAULT_MODEL)
                self.assertEqual(lyrics.model_directory(download_if_missing=True), target)
                self.assertEqual(fetch.call_count, 1)

    def test_whisper_offline_and_unknown_model_never_download(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(lyrics.folder_paths, 'get_folder_paths', return_value=[directory]), \
                patch.object(lyrics, 'snapshot_download') as fetch:
            for name, enabled in [(lyrics.DEFAULT_MODEL, False), ('custom-local-model', True)]:
                with self.subTest(name=name), self.assertRaises(FileNotFoundError):
                    lyrics.model_directory(name, enabled)
            fetch.assert_not_called()

    def test_whisper_repairs_partial_files_in_existing_model_root(self):
        with tempfile.TemporaryDirectory() as directory:
            roots = [Path(directory)/'first', Path(directory)/'second']
            target = roots[1]/lyrics.DEFAULT_MODEL
            target.mkdir(parents=True)
            (target/'model.safetensors').write_text('existing weights')
            def download(**kwargs):
                self.assertEqual(Path(kwargs['local_dir']), target)
                for name in lyrics.DOWNLOAD_FILES:
                    if name != 'model.safetensors':
                        (target/name).write_text('{}' if name.endswith('.json') else 'test')
            with patch.object(lyrics.folder_paths, 'get_folder_paths', return_value=list(map(str,roots))), \
                    patch.object(lyrics, 'snapshot_download', side_effect=download):
                self.assertEqual(lyrics.model_directory(download_if_missing=True), target)
                self.assertEqual((target/'model.safetensors').read_text(), 'existing weights')

    def test_whisper_incomplete_download_is_not_loaded(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(lyrics.folder_paths, 'get_folder_paths', return_value=[directory]), \
                patch.object(lyrics, 'snapshot_download'):
            with self.assertRaises(FileNotFoundError):
                lyrics.model_directory(download_if_missing=True)

    def test_whisper_download_failure_preserves_partial_files(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/lyrics.DEFAULT_MODEL
            target.mkdir()
            weights = target/'model.safetensors'
            weights.write_text('existing partial installation')
            with patch.object(lyrics.folder_paths, 'get_folder_paths', return_value=[directory]), \
                    patch.object(lyrics, 'snapshot_download', side_effect=OSError('Network unavailable')):
                with self.assertRaisesRegex(OSError, 'Network unavailable'):
                    lyrics.model_directory(download_if_missing=True)
            self.assertEqual(weights.read_text(), 'existing partial installation')

    def test_windows_follow_actual_v1_joins(self):
        project = {'fps':24,'tracks':[{'index':0,'clips':[
            {'start':0,'duration':10}, {'start':10,'duration':7.5}, {'start':17.5,'duration':8}]}]}
        self.assertEqual(cuts.v1_cut_windows(project,3,2),[(8,3,10),(15.5,3,17.5)])
        project['tracks'][0]['clips'] = project['tracks'][0]['clips'][:1]
        self.assertEqual(cuts.v1_cut_windows(project,3,2),[])

    def test_editor_snapshot_opens_without_overwriting_source(self):
        with tempfile.TemporaryDirectory() as directory:
            store = timeline.TimelineStore(Path(directory)/'timelines')
            project = store._new_project(store.project_id('Original','1'),'Original','Multi',60)
            project['fps'] = 24
            store.save(project)
            original = (store.project_dir(project['project_id'])/'project.json').read_bytes()
            snapshot = store.project_snapshot(project['project_id'])
            opened = store.open_snapshot(snapshot,'2')
            self.assertNotEqual(opened['project_id'],project['project_id'])
            self.assertEqual(opened['tracks'],project['tracks'])
            self.assertEqual((store.project_dir(project['project_id'])/'project.json').read_bytes(),original)

    def test_collapse_runaway_repetitions(self):
        loop = 'Oh, ' + 'oh, ' * 39 + 'oh'
        cleaned, changed = lyrics.collapse_runaway_repetitions(loop)
        self.assertTrue(changed)
        self.assertEqual(cleaned, 'Oh, oh, oh')

        uni_loop = 'Ca xeong lau, thê ơ ' + 'ờ ' * 12
        cleaned_uni, changed_uni = lyrics.collapse_runaway_repetitions(uni_loop.strip())
        self.assertTrue(changed_uni)
        self.assertEqual(cleaned_uni, 'Ca xeong lau, thê ơ ờ ờ ờ')

        phrase_loop = ', '.join(['I love you'] * 6)
        cleaned_p, changed_p = lyrics.collapse_runaway_repetitions(phrase_loop)
        self.assertTrue(changed_p)
        self.assertEqual(cleaned_p, 'I love you, I love you')

        for normal in (
            'quick grips,',
            'Light it up again, light it up again',
            'Oh, oh, oh, yeah',
        ):
            out, did_change = lyrics.collapse_runaway_repetitions(normal)
            self.assertFalse(did_change)
            self.assertEqual(out, normal)

    def test_normalize_whisper_language(self):
        self.assertIsNone(lyrics.normalize_language('auto'))
        self.assertIsNone(lyrics.normalize_language(''))
        self.assertEqual(lyrics.normalize_language('en'), 'en')
        self.assertEqual(lyrics.normalize_language('English'), 'en')
        self.assertEqual(lyrics.normalize_language('Hindi'), 'hi')

    def test_lyrics_node_uses_guarded_generate_and_newline_segments(self):
        captured = {}

        class FakeTensor:
            def __init__(self, data=None):
                self.data = data

            def to(self, *args, **kwargs):
                return self

        class FakeInputs(dict):
            input_features = FakeTensor()
            attention_mask = FakeTensor()

        class FakeTokenizer:
            def __init__(self):
                self.texts = {
                    1: 'First line',
                    2: 'Oh, oh, oh, oh, oh, oh, oh, oh',
                    3: 'Past end',
                    4: '   ',
                }

            def decode(self, tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False):
                return self.texts[tokens[0]]

        class FakeProcessor:
            tokenizer = FakeTokenizer()

            def __call__(self, samples, sampling_rate=16000, return_tensors='pt', **kwargs):
                return FakeInputs(input_features=FakeTensor(), attention_mask=FakeTensor())

            def get_prompt_ids(self, text, return_tensors='pt'):
                return FakeTensor(text)

        class FakeModel:
            def __init__(self):
                self.generation_config = types.SimpleNamespace(lang_to_id={}, decoder_start_token_id=50258)
                self.moved_to = []

            def to(self, device):
                self.moved_to.append(str(device))
                return self

            def eval(self):
                return self

            def generate(self, feats, **kwargs):
                captured.update(kwargs)
                return {
                    'segments': [[
                        {'start': 0.0, 'end': 2.5, 'tokens': [1]},
                        {'start': 2.5, 'end': 99.0, 'tokens': [2]},
                        {'start': 99.0, 'end': 102.0, 'tokens': [3]},
                        {'start': 1.0, 'end': 0.5, 'tokens': [4]},
                    ]]
                }

        fake_model = FakeModel()
        audio = {'waveform': torch.ones(1, 1, 16000 * 4) * 0.1, 'sample_rate': 16000}
        fake_mm = types.SimpleNamespace(
            get_torch_device=lambda: torch.device('cpu'),
            free_memory=lambda *args, **kwargs: None,
            soft_empty_cache=lambda: None,
        )
        fake_comfy_audio = types.SimpleNamespace(resample=lambda w, src, dst: w)
        fake_transformers = types.SimpleNamespace(
            AutoModelForSpeechSeq2Seq=types.SimpleNamespace(from_pretrained=lambda *a, **k: fake_model),
            AutoProcessor=types.SimpleNamespace(from_pretrained=lambda *a, **k: FakeProcessor()),
        )
        with patch.object(lyrics, 'model_directory', return_value=Path('fake')), \
                patch.dict(sys.modules, {
                    'comfy.audio': fake_comfy_audio,
                    'comfy.model_management': fake_mm,
                    'transformers': fake_transformers,
                }):
            text, doc_raw = lyrics.ApexAudioLyrics.execute(audio=audio, language='en', device='cpu', download_if_missing=False).result

        self.assertEqual(text, 'First line\nOh, oh, oh')
        self.assertEqual(captured['temperature'], lyrics.WHISPER_TEMPERATURES)
        self.assertEqual(captured['compression_ratio_threshold'], lyrics.COMPRESSION_RATIO_THRESHOLD)
        self.assertEqual(captured['logprob_threshold'], lyrics.LOGPROB_THRESHOLD)
        self.assertEqual(captured['no_speech_threshold'], lyrics.NO_SPEECH_THRESHOLD)
        self.assertFalse(captured['condition_on_prev_tokens'])
        self.assertEqual(captured['language'], 'en')
        doc = json.loads(doc_raw)
        self.assertEqual(len(doc['segments']), 2)
        self.assertEqual(doc['segments'][1]['end'], 4.0)
        self.assertEqual(doc['settings']['collapsed_segments'], 1)
        self.assertEqual(fake_model.moved_to[-1], 'cpu')

    def test_cover_resolves_auto_language_and_rejects_manual_auto(self):
        cover = importlib.import_module('apex_music_tests.apex_audio_cover')
        score = 'X:1\nM:4/4\nQ:1/4=120\nK:C\nC4|\n'
        audio = {'waveform': torch.ones(1, 1, 16000) * 0.2, 'sample_rate': 16000}
        stub_doc = json.dumps({
            'detected_language': 'vi',
            'detected_language_probability': 0.57,
            'language_warning': '',
            'segments': [],
        })
        with patch.object(cover.ApexAudioLyrics, 'execute', return_value=('Line one', stub_doc)):
            abc, plan, out_lyrics, dur = cover.ApexAudioCover.execute(
                score_mode='melody', vocals='transcribe', language='auto',
                lyrics='', edited_abc=score, source_audio=audio,
            ).result
        self.assertIn('language: vi', plan)
        self.assertEqual(out_lyrics, 'Line one')
        self.assertEqual(dur, 1.0)
        with self.assertRaises(ValueError):
            cover.ApexAudioCover.execute(
                score_mode='melody', vocals='manual', language='auto',
                lyrics='Hello world', edited_abc=score, source_audio=audio,
            )

    def test_cover_chords_and_bass_keeps_chords_and_ins_rests_vocal(self):
        cover = importlib.import_module('apex_music_tests.apex_audio_cover')
        schema = cover.ApexAudioCover.define_schema()
        score_input = next(inp for inp in schema.inputs if inp.id == 'score_mode')
        self.assertEqual(score_input.options, ['melody', 'full', 'chords_and_bass'])
        vocals_input = next(inp for inp in schema.inputs if inp.id == 'vocals')
        self.assertEqual(vocals_input.display_name, 'song_mode')
        self.assertEqual(vocals_input.options, ['transcribe', 'manual', 'instrumental'])

        full_abc = (
            'X:1\n'
            'T:\n'
            'M:4/4\n'
            'L:1/8\n'
            'Q:1/4=76\n'
            'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
            'V: Ins clef=treble name="Ins Melody" snm="Inst."\n'
            'K:G\n'
            '% Verse\n'
            'V: Vocal\n'
            '"G"G2 A2 B2 c2|"G/B"d2- d2 "C"[K:C]e2 z2|Z2|\n'
            'V: Ins\n'
            'G,4 D4|B,4 C4|Z2|\n'
        )
        expected_abc = (
            'X:1\n'
            'T:\n'
            'M:4/4\n'
            'L:1/8\n'
            'Q:1/4=76\n'
            'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
            'V: Ins clef=treble name="Ins Melody" snm="Inst."\n'
            'K:G\n'
            '% Verse\n'
            'V: Vocal\n'
            '"G"z8|"G/B"z4"C"[K:C]z4|Z2|\n'
            'V: Ins\n'
            'G,4 D4|B,4 C4|Z2|\n'
        )
        self.assertEqual(cover.chords_and_ins_abc(full_abc), expected_abc)

        called = {}

        class FakeEncoder:
            def generate_abc(self, waveform, rate, melody_only=True):
                called['melody_only'] = melody_only
                return [full_abc]

        audio = {'waveform': torch.ones(1, 1, 16000) * 0.2, 'sample_rate': 16000}
        abc, plan, out_lyrics, dur = cover.ApexAudioCover.execute(
            score_mode='chords_and_bass', vocals='instrumental', language='en',
            lyrics='', edited_abc='', source_audio=audio, audio_encoder=FakeEncoder(),
        ).result
        self.assertFalse(called['melody_only'])
        self.assertEqual(abc, expected_abc)
        self.assertIn('language: zxx', plan)
        self.assertEqual(out_lyrics, '')
        self.assertEqual(dur, 1.0)


if __name__ == '__main__':
    unittest.main()
