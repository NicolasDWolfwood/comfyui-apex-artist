"""Local Whisper transcription of a standard ComfyUI AUDIO selection."""
import json
import logging
from pathlib import Path
import re

import folder_paths
from comfy_api.latest import io
from huggingface_hub import snapshot_download

DEFAULT_MODEL = 'whisper-large-v3-turbo'
DOWNLOAD_FILES = ['model.safetensors', 'config.json', 'generation_config.json',
                  'preprocessor_config.json', 'tokenizer_config.json', 'tokenizer.json',
                  'special_tokens_map.json', 'added_tokens.json', 'normalizer.json',
                  'vocab.json', 'merges.txt']

# Standard OpenAI Whisper / Transformers long-form fallback guards.
# Prevents runaway "oh, oh, oh..." loops and skips non-speech piano intros/outros.
WHISPER_TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
COMPRESSION_RATIO_THRESHOLD = 1.35
LOGPROB_THRESHOLD = -1.0
NO_SPEECH_THRESHOLD = 0.6

_SINGLE_REPEAT_RE = re.compile(
    r"(?i)(?:^|(?<=[\s,.;:!?]))([^\s,.;:!?]+)(?:[\s,;]+\1(?=$|[\s,.;:!?])){4,}"
)
_PHRASE_REPEAT_RE = re.compile(
    r"(?i)(?:^|(?<=[\s,.;:!?]))((?:[^\s,.;:!?]+[\s,;]+){1,3}[^\s,.;:!?]+)(?:[\s,;]+\1(?=$|[\s,.;:!?])){3,}"
)


def collapse_runaway_repetitions(text, keep_single=3, keep_phrase=2):
    """Collapse runaway consecutive token/phrase loops while leaving normal lyrics intact."""
    if not text:
        return '', False

    def _shrink(match, keep):
        full = match.group(0)
        parts = re.findall(r'[^\s,.;:!?]+', full)
        seps = re.findall(r'[\s,;]+', full)
        sep = seps[0] if seps else ' '
        return sep.join(parts[:keep])

    def _shrink_phrase(match):
        unit = match.group(1)
        full = match.group(0)
        sep_match = re.search(re.escape(unit) + r'([\s,;]+)', full, flags=re.IGNORECASE)
        sep = sep_match.group(1) if sep_match else ' '
        return sep.join([unit] * keep_phrase)

    cleaned = _SINGLE_REPEAT_RE.sub(lambda m: _shrink(m, keep_single), text)
    cleaned = _PHRASE_REPEAT_RE.sub(_shrink_phrase, cleaned)
    if cleaned == text:
        return text, False
    cleaned = re.sub(r'[ \t]{2,}', ' ', cleaned).strip(' ,;')
    return cleaned, True


def normalize_language(language):
    """Map language names or codes to a Whisper ISO code, or None for auto-detect."""
    value = (language or '').strip().lower()
    if value in ('', 'auto'):
        return None
    try:
        from transformers.models.whisper.tokenization_whisper import LANGUAGES, TO_LANGUAGE_CODE
    except ImportError:
        return value
    if value in LANGUAGES:
        return value
    return TO_LANGUAGE_CODE.get(value, value)


def _detect_audio_language(model, processor, samples, device, dtype, requested_code):
    """Estimate spoken/sung language on the first active 30s window and flag mismatches."""
    lang_to_id = getattr(model.generation_config, 'lang_to_id', None) or {}
    if not lang_to_id:
        return None, None, ''
    import torch

    window = 30 * 16000
    if len(samples) > window:
        # Pick the first 1s block with meaningful energy so quiet intros do not skew detection.
        blocks = [samples[i:i + 16000] for i in range(0, len(samples), 16000)]
        rms = [float((b * b).mean() ** 0.5) for b in blocks if len(b) > 0]
        peak = max(rms, default=0.0)
        first_active = next((i for i, val in enumerate(rms) if peak > 0 and val >= peak * 0.15), 0)
        start = min(first_active * 16000, max(0, len(samples) - window))
        probe = samples[start:start + window]
    else:
        probe = samples

    feats = processor(probe, sampling_rate=16000, return_tensors='pt').input_features.to(device, dtype=dtype)
    dec_start = model.generation_config.decoder_start_token_id
    decoder_input_ids = torch.tensor([[dec_start]], device=device)
    with torch.no_grad():
        logits = model(feats, decoder_input_ids=decoder_input_ids).logits[0, 0].float()
    probs = torch.softmax(logits, dim=-1)
    scored = sorted(
        ((float(probs[tid].item()), tok.strip('<|>')) for tok, tid in lang_to_id.items() if tid < probs.shape[0]),
        reverse=True,
    )
    if not scored:
        return None, None, ''
    detected_prob, detected_code = scored[0]
    warning = ''
    if requested_code:
        req_prob = next((p for p, code in scored if code == requested_code), 0.0)
        if detected_code != requested_code and detected_prob >= 0.45 and req_prob < 0.15:
            warning = (
                f"Detected audio language '{detected_code}' ({detected_prob:.0%}) disagrees with requested "
                f"'{requested_code}' ({req_prob:.0%}). Check the language setting, or use manual lyrics if "
                "the song language is not supported by Whisper."
            )
        elif req_prob < 0.25 and detected_prob < 0.45:
            warning = (
                f"Low Whisper language confidence for '{requested_code}' ({req_prob:.0%}; top guess "
                f"'{detected_code}' {detected_prob:.0%}). Review the draft lyrics or switch to manual lyrics."
            )
    return detected_code, round(detected_prob, 3), warning


def model_ready(directory):
    required = ['model.safetensors', 'config.json', 'generation_config.json',
                'preprocessor_config.json', 'tokenizer_config.json']
    tokenizer = (directory / 'tokenizer.json').is_file() or all(
        (directory / name).is_file() for name in ('vocab.json', 'merges.txt'))
    return tokenizer and all((directory / name).is_file() for name in required)


def installed_models():
    """List local Whisper folders without importing/loading Transformers."""
    names = set()
    for root in folder_paths.get_folder_paths('audio_encoders'):
        directory = Path(root)
        if not directory.is_dir():
            continue
        for child in directory.iterdir():
            if not child.is_dir() or not (child / 'model.safetensors').is_file():
                continue
            try:
                config = json.loads((child / 'config.json').read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            if config.get('model_type') == 'whisper':
                names.add(child.name)
    return sorted(names | {DEFAULT_MODEL})


def model_directory(model_name=DEFAULT_MODEL, download_if_missing=False):
    if not model_name or model_name != model_name.rstrip(' .') or Path(model_name).name != model_name or '/' in model_name or '\\' in model_name:
        raise ValueError('Choose a local Whisper model from the model dropdown.')
    roots = folder_paths.get_folder_paths('audio_encoders')
    candidates = [Path(root) / model_name for root in roots]
    for directory in candidates:
        if model_ready(directory):
            return directory
    if download_if_missing and model_name == DEFAULT_MODEL:
        directory = next((path for path in candidates if (path / 'model.safetensors').is_file()), candidates[0])
        if not directory.resolve().is_relative_to(directory.parent.resolve()):
            raise ValueError('Whisper download folder must stay inside audio_encoders.')
        snapshot_download(repo_id='openai/' + DEFAULT_MODEL, local_dir=str(directory),
                          allow_patterns=DOWNLOAD_FILES, token=False)
        if model_ready(directory):
            return directory
    raise FileNotFoundError(f'Whisper model files are missing in models/audio_encoders/{model_name}. '
                            'Enable Download missing model for whisper-large-v3-turbo, or install the selected model and processor files locally.')


class ApexAudioLyrics(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        models = installed_models()
        return io.Schema(
            node_id='ApexAudioLyrics', display_name='Apex Audio Lyrics', category='Apex Artist/Audio',
            description='Transcribe the supplied song selection locally with Whisper. Automatic lyrics are a draft; review unclear lines before using them for a story.',
            inputs=[
                io.Audio.Input('audio', tooltip='The selected song AUDIO. Trim the song upstream with Apex Audio.'),
                io.String.Input('language', display_name='Language', default='auto', tooltip='auto detects the language; enter English, Hindi, a language name or its Whisper code.'),
                io.Combo.Input('device', display_name='Device', options=['auto', 'cpu'], default='auto',
                               tooltip='auto uses ComfyUI\'s processing device. cpu keeps Whisper off the GPU.'),
                # Keep the original three widget positions for older saved workflows.
                io.String.Input('corrected_lyrics', display_name='Corrected lyrics', optional=True, multiline=True, default='',
                                tooltip='Optional reviewed lyrics. Nonempty text overrides transcription and skips loading Whisper.'),
                io.Combo.Input('model_name', display_name='Whisper model', optional=True, options=models, default=DEFAULT_MODEL if DEFAULT_MODEL in models else models[0],
                               tooltip='Local Whisper folders under models/audio_encoders. Missing official whisper-large-v3-turbo files can download on first use.'),
                io.Int.Input('beam_size', display_name='Beam size', optional=True, default=5, min=1, max=10, step=1,
                             tooltip='1 is fastest. Larger values compare more candidate transcriptions and take longer; default 5.'),
                io.Boolean.Input('condition_on_previous_text', display_name='Previous segment text', optional=True, default=False,
                                 tooltip='Use preceding transcription as context for the next long-audio segment. Off reduces repetition or carryover; default off.'),
                io.String.Input('initial_prompt', display_name='Vocabulary hint', optional=True, default='', multiline=False,
                                tooltip='Optional names or unusual vocabulary to help recognition. This is a hint, not replacement lyrics.'),
                io.Boolean.Input('download_if_missing', display_name='Download missing model', optional=True, default=True,
                                 tooltip='Download official Whisper Turbo weights and processor files only when missing. Saves to the first configured audio_encoders folder; existing partial weights are reused. Requires internet on first use.'),
            ],
            outputs=[io.String.Output(display_name='lyrics', tooltip='Editable draft transcription for downstream text or C-roll planning.'),
                     io.String.Output(display_name='segments_json', tooltip='Approximate segment times in seconds relative to the supplied AUDIO selection.')],
        )

    @classmethod
    def execute(cls, audio, language='auto', device='auto', corrected_lyrics='', model_name=DEFAULT_MODEL,
                beam_size=5, condition_on_previous_text=False, initial_prompt='', download_if_missing=True):
        if corrected_lyrics.strip():
            return io.NodeOutput(corrected_lyrics.strip(), json.dumps({'source':'user_corrected','segments':[]}))
        import torch
        import comfy.audio
        import comfy.model_management as mm
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        if device not in ('auto', 'cpu'):
            raise ValueError('Device must be auto or cpu.')
        if isinstance(beam_size, bool) or not isinstance(beam_size, int) or beam_size < 1:
            raise ValueError('Beam size must be a positive integer.')
        waveform = audio['waveform']
        if waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.shape[-1] == 0:
            raise ValueError('Apex Audio Lyrics expects one nonempty AUDIO selection.')
        rate = int(audio['sample_rate'])
        if rate <= 0:
            raise ValueError('Invalid audio sample rate.')
        mono = waveform[0].detach().float().cpu().mean(dim=0, keepdim=True)
        if rate != 16000:
            mono = comfy.audio.resample(mono, rate, 16000)
        samples = mono.squeeze(0).contiguous().numpy()
        duration = len(samples) / 16000
        target = torch.device('cpu') if device == 'cpu' else mm.get_torch_device()
        dtype = torch.float16 if target.type == 'cuda' else torch.float32
        directory = model_directory(model_name, download_if_missing)
        requested_code = normalize_language(language)
        model = None
        processor = None
        try:
            # Ask ComfyUI for only the memory this short-lived model needs.
            # It is offloaded again before the audio/video samplers execute.
            if target.type != 'cpu':
                mm.free_memory(3 * 1024**3, target)
            processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                directory, dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True,
                local_files_only=True, attn_implementation='sdpa')
            model.to(target).eval()

            detected_code, detected_prob, language_warning = _detect_audio_language(
                model, processor, samples, target, dtype, requested_code,
            )
            if language_warning:
                logging.warning('Apex Audio Lyrics: %s', language_warning)

            inputs = processor(
                samples, sampling_rate=16000, return_tensors='pt',
                truncation=False, padding='longest', return_attention_mask=True,
            )
            features = inputs.input_features.to(target, dtype=dtype)
            options = {
                'task': 'transcribe',
                'num_beams': beam_size,
                'condition_on_prev_tokens': bool(condition_on_previous_text),
                'return_timestamps': True,
                'return_segments': True,
                # Whisper fallback guards stop "oh, oh, oh..." loops and skip silent/music-only tails.
                'temperature': WHISPER_TEMPERATURES,
                'compression_ratio_threshold': COMPRESSION_RATIO_THRESHOLD,
                'logprob_threshold': LOGPROB_THRESHOLD,
                'no_speech_threshold': NO_SPEECH_THRESHOLD,
            }
            if 'attention_mask' in inputs and inputs.attention_mask is not None:
                options['attention_mask'] = inputs.attention_mask.to(target)
            if requested_code:
                options['language'] = requested_code
            if initial_prompt.strip():
                options['prompt_ids'] = processor.get_prompt_ids(initial_prompt.strip(), return_tensors='pt').to(target)

            with torch.no_grad():
                result = model.generate(features, **options)

            raw_segments = result.get('segments') or []
            chunk_list = raw_segments[0] if raw_segments else []
            segments = []
            lines = []
            collapsed_count = 0
            for chunk in chunk_list:
                raw_start = chunk.get('start')
                raw_end = chunk.get('end')
                start = None if raw_start is None else float(raw_start)
                end = None if raw_end is None else float(raw_end)
                if start is not None and start >= duration:
                    continue
                if start is not None:
                    start = max(0.0, min(duration, start))
                if end is not None:
                    end = max(0.0, min(duration, end))
                    if start is not None and end < start:
                        end = start
                raw_text = processor.tokenizer.decode(
                    chunk['tokens'], skip_special_tokens=True, clean_up_tokenization_spaces=False,
                ).strip()
                clean_text, was_collapsed = collapse_runaway_repetitions(raw_text)
                if was_collapsed:
                    collapsed_count += 1
                if not clean_text:
                    continue
                segments.append({'start': start, 'end': end, 'text': clean_text})
                lines.append(clean_text)

            text = '\n'.join(lines)
            document = {
                'source': 'local_whisper',
                'model': model_name,
                'duration_seconds': duration,
                'language': language,
                'detected_language': detected_code,
                'detected_language_probability': detected_prob,
                'language_warning': language_warning,
                'draft': True,
                'segments': segments,
                'settings': {
                    'beam_size': beam_size,
                    'condition_on_previous_text': bool(condition_on_previous_text),
                    'initial_prompt': initial_prompt.strip(),
                    'device': str(target),
                    'temperature_fallback': list(WHISPER_TEMPERATURES),
                    'compression_ratio_threshold': COMPRESSION_RATIO_THRESHOLD,
                    'logprob_threshold': LOGPROB_THRESHOLD,
                    'no_speech_threshold': NO_SPEECH_THRESHOLD,
                    'collapsed_segments': collapsed_count,
                },
            }
            return io.NodeOutput(text, json.dumps(document, ensure_ascii=False, indent=2))
        finally:
            if model is not None:
                model.to('cpu')
                del model
            if processor is not None:
                del processor
            if target.type != 'cpu' and hasattr(mm, 'soft_empty_cache'):
                mm.soft_empty_cache()
