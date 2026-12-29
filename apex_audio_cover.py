"""Prepare a recording for ACE Music V1 Flash's supplied-score path."""
import json
import logging
import re

import yaml
from comfy_api.latest import io

from .apex_audio_lyrics import ApexAudioLyrics

_VOCAL_ELEMENT_RE = re.compile(
    r'"(?P<quoted>[^"]*)"'
    r"|\[K:(?P<key>[^\]]+)\]"
    r"|(?P<rest>Z\d*)"
    r"|(?P<note>[_=^]*[A-Ga-gz][,']*)(?P<duration>\d*)(?P<tie>-?)"
)


def _strip_bar_notes_keep_chords(bar):
    """Replace pitched notes in one ABC bar with rests while keeping chords and key markers."""
    out = []
    pending_rest = 0
    cursor = 0

    def flush_rest():
        nonlocal pending_rest
        if pending_rest > 0:
            out.append("z" if pending_rest == 1 else f"z{pending_rest}")
            pending_rest = 0

    for match in _VOCAL_ELEMENT_RE.finditer(bar):
        gap = bar[cursor:match.start()]
        if gap.strip():
            flush_rest()
            out.append(gap)
        cursor = match.end()
        if match.group("quoted") is not None or match.group("key") is not None or match.group("rest") is not None:
            flush_rest()
            out.append(match.group(0))
        else:
            dur_text = match.group("duration")
            pending_rest += int(dur_text) if dur_text else 1

    flush_rest()
    if cursor < len(bar):
        out.append(bar[cursor:])
    return "".join(out)


def chords_and_ins_abc(score):
    """Keep chord symbols (incl. slash bass) and V: Ins from SheetSage2 full ABC; rest out V: Vocal melody."""
    in_body = False
    active_voice = None
    out_lines = []
    for line in score.splitlines():
        stripped = line.strip()
        if not in_body:
            out_lines.append(line)
            if stripped.startswith("K:"):
                in_body = True
            continue
        voice_match = re.match(r"^V:\s*(\S+)\s*$", stripped)
        if voice_match:
            active_voice = voice_match.group(1)
            out_lines.append(line)
            continue
        if (
            active_voice != "Vocal"
            or not stripped
            or stripped[0] == "%"
            or re.match(r"^[A-Za-z]:", stripped)
        ):
            out_lines.append(line)
            continue
        # Preserve barlines exactly while turning Vocal melody pitches into rests.
        parts = line.split("|")
        out_lines.append("|".join(_strip_bar_notes_keep_chords(part) for part in parts))
    return "\n".join(out_lines) + ("\n" if score.endswith("\n") else "")


def score_plan(score, language):
    """Read the opening header. Later changes stay in the ABC body."""
    tempo = re.search(r"(?m)^Q:[ \t]*1/4=(\d+)", score)
    meter = re.search(r"(?m)^M:[ \t]*(\d+/\d+)", score)
    key = re.search(r"(?m)^K:[ \t]*([A-G][b#]?)(m?)[ \t]*\r?$", score)
    if not (tempo and meter and key):
        raise ValueError("Expected SheetSage2 ABC headers Q:1/4=..., M: and K: (major or minor).")
    plan = {
        "bpm": int(tempo[1]),
        "keyscale": key[1] + (" minor" if key[2] else " major"),
        "language": language,
        "timesignature": meter[1],
    }
    return yaml.safe_dump(plan, sort_keys=False)


def lyrics_audio(audio):
    """Skip quiet edges for Whisper while keeping the complete recording for the score."""
    waveform = audio["waveform"]
    rate = audio["sample_rate"]
    # Whole seconds retain context around the first and last sung syllables.
    import torch

    levels = torch.stack([chunk.float().square().mean() for chunk in waveform.split(rate, dim=-1)])
    active = (levels > levels.max() * 0.0001).nonzero().flatten()
    if not active.numel():
        raise ValueError("No sound detected for lyrics transcription.")
    start = int(active[0]) * rate
    end = (int(active[-1]) + 1) * rate
    return {**audio, "waveform": waveform[..., start:end]}


class ApexAudioCover(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ApexAudioCover",
            display_name="Apex Audio Cover",
            category="Apex Artist/Audio",
            description="Transcribe a recording or MIDI input for ACE Music V1 Flash Generate Music.",
            inputs=[
                io.Audio.Input("source_audio", optional=True,
                               tooltip="Source recording for SheetSage2 and/or Whisper lyrics. Optional when supplying MIDI or edited ABC."),
                io.AudioEncoder.Input("audio_encoder", optional=True,
                                      tooltip="Select SheetSage2 in Load Audio Encoder."),
                io.String.Input("midi", force_input=True, optional=True,
                                tooltip="Connect Apex Load MIDI (midi_path) or a STRING of MIDI notes to skip SheetSage2."),
                io.Combo.Input("score_mode", options=["melody", "full", "chords_and_bass"],
                               tooltip="Melody allows new chords. Full keeps melody and chords. Chords_and_bass uses SheetSage2 full mode, turns Vocal melody notes into rests while keeping chord symbols (incl. slash bass) and V: Ins (SheetSage2 has no separate bass stem)."),
                io.Combo.Input("vocals", display_name="song_mode", options=["transcribe", "manual", "instrumental"],
                               tooltip="Choose transcribe (auto-transcribe vocals with local Whisper), manual (use your pasted lyrics), or instrumental (no singing)."),
                io.String.Input("language", default="en", tooltip="Language code for the sung lyrics."),
                io.String.Input("lyrics", default="", multiline=True),
                io.String.Input("edited_abc", default="", multiline=True,
                                tooltip="Paste an edited SheetSage2 score here to skip score transcription."),
            ],
            outputs=[
                io.String.Output(display_name="abc"),
                io.String.Output(display_name="plan"),
                io.String.Output(display_name="lyrics"),
                io.Float.Output(display_name="duration"),
            ],
        )

    @classmethod
    def execute(cls, score_mode, vocals, language, lyrics, edited_abc, source_audio=None, audio_encoder=None, midi=None):
        midi_text = (midi or "").strip() if isinstance(midi, str) else ""
        score = (edited_abc or "").strip()
        has_audio = source_audio is not None
        if not has_audio and not (score or midi_text):
            raise ValueError("Connect a source recording, connect MIDI, or paste edited ABC.")
        if has_audio:
            waveform = source_audio["waveform"]
            rate = source_audio["sample_rate"]
            if waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.shape[1] not in (1, 2):
                raise ValueError("Select one mono or stereo recording.")
            if rate <= 0 or not 0.08 <= waveform.shape[-1] / rate <= 600:
                raise ValueError("Select a recording between 0.08 and 600 seconds for ACE Music V1 Flash.")
            audio_duration = waveform.shape[-1] / rate
        else:
            audio_duration = None
        language = language.strip().lower()
        if vocals != "instrumental" and not language:
            raise ValueError("Enter a language code for the singing.")
        if vocals == "manual" and language == "auto":
            raise ValueError("Enter a lyrics language code (for example 'en') when vocals is manual.")
        if vocals == "manual" and not lyrics.strip():
            raise ValueError("Enter lyrics or select transcribe or instrumental.")
        midi_duration = None
        if not score and midi_text:
            from .apex_midi_to_abc import midi_to_abc
            score, midi_duration = midi_to_abc(midi_text)
        elif not score:
            if not has_audio:
                raise ValueError("Connect a source recording or MIDI input.")
            if not hasattr(audio_encoder, "generate_abc"):
                raise ValueError("Choose sheetsage2_bf16.safetensors in Load Audio Encoder.")
            scores = audio_encoder.generate_abc(waveform, rate, melody_only=score_mode == "melody")
            if len(scores) != 1 or not scores[0].strip():
                raise ValueError("SheetSage2 did not return a single score. Try a clearer recording.")
            score = chords_and_ins_abc(scores[0]) if score_mode == "chords_and_bass" else scores[0]
        plan_language = "zxx" if vocals == "instrumental" else language
        if vocals == "instrumental":
            lyrics = ""
        elif vocals == "transcribe":
            if not has_audio:
                raise ValueError("Connect a source recording to transcribe vocals, or choose manual/instrumental.")
            result = ApexAudioLyrics.execute(
                audio=lyrics_audio(source_audio), language=language, download_if_missing=False,
            )
            lyrics = result[0]
            try:
                meta = json.loads(result[1])
            except (IndexError, TypeError, ValueError):
                meta = {}
            warning = meta.get("language_warning")
            if warning:
                logging.warning("Apex Audio Cover: %s", warning)
            if language == "auto":
                plan_language = meta.get("detected_language") or "en"
            if not lyrics.strip():
                raise ValueError("Whisper found no words. Enter lyrics manually or select instrumental.")
        plan = score_plan(score, plan_language)
        duration = audio_duration if audio_duration is not None else (midi_duration if midi_duration is not None else 30.0)
        return io.NodeOutput(score.rstrip() + "\n", plan, lyrics.strip(), duration)
