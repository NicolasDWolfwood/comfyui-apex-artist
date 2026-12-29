"""Convert MIDI notes text or a .mid file into an ACE Music V1 Flash ABC score and plan."""
import os
import re
import struct

from comfy_api.latest import io

from .apex_audio_cover import score_plan

_NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_PC_TO_ABC = ["C", "^C", "D", "^D", "E", "F", "^F", "G", "^G", "A", "^A", "B"]
_MIDI_KEY_MAJOR = {
    -7: "Cb", -6: "Gb", -5: "Db", -4: "Ab", -3: "Eb", -2: "Bb", -1: "F",
    0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#",
}
_MIDI_KEY_MINOR = {
    -7: "Abm", -6: "Ebm", -5: "Bbm", -4: "Fm", -3: "Cm", -2: "Gm", -1: "Dm",
    0: "Am", 1: "Em", 2: "Bm", 3: "F#m", 4: "C#m", 5: "G#m", 6: "D#m", 7: "A#m",
}


def _midi_pitch_to_abc(midi_num):
    """Convert a MIDI note number (60 = C4) to an ABC pitch token."""
    midi_num = max(0, min(127, int(midi_num)))
    octave = (midi_num // 12) - 1
    note = _PC_TO_ABC[midi_num % 12]
    if octave == 4:
        return note
    if octave == 5:
        return note.lower()
    if octave > 5:
        return note.lower() + ("'" * (octave - 5))
    return note + ("," * (4 - octave))


def _format_abc_duration(sixteenths):
    """Format duration in 1/16-note units for L:1/16."""
    n = max(1, int(round(sixteenths)))
    return "" if n == 1 else str(n)


def _read_vlq(data, pos):
    val = 0
    while pos < len(data):
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos
    raise ValueError("Truncated variable-length quantity in MIDI file.")


def _events_to_abc(events, bpm=120, meter="4/4", key_sig="C"):
    """Quantize (start16, end16, midi_pitch) events into an ACE-compatible ABC score and duration."""
    num, den = (int(x) for x in meter.split("/", 1))
    measure_16ths = max(1, int(round(num * (16 / den))))
    total_16ths = max(e[1] for e in events)
    total_measures = max(1, (total_16ths + measure_16ths - 1) // measure_16ths)

    by_start = {}
    for s16, e16, pitch in events:
        by_start.setdefault(s16, []).append((pitch, e16 - s16))
    starts = sorted(by_start.keys())

    tokens = []
    pos = 0
    for i, s16 in enumerate(starts):
        if s16 > pos:
            gap = s16 - pos
            tokens.append((pos, f"z{_format_abc_duration(gap)}"))
            pos = s16
        group = sorted(by_start[s16], key=lambda x: x[0])
        next_start = starts[i + 1] if i + 1 < len(starts) else total_16ths
        dur = max(1, min(max(d for _p, d in group), max(1, next_start - s16)))
        if len(group) == 1:
            abc_note = _midi_pitch_to_abc(group[0][0]) + _format_abc_duration(dur)
        else:
            chord = "".join(_midi_pitch_to_abc(p) for p, _d in group)
            abc_note = f"[{chord}]{_format_abc_duration(dur)}"
        tokens.append((pos, abc_note))
        pos += dur

    bar_strs = []
    for m in range(total_measures):
        m_start = m * measure_16ths
        m_end = (m + 1) * measure_16ths
        m_toks = [tok for t_pos, tok in tokens if m_start <= t_pos < m_end]
        bar_strs.append(" ".join(m_toks) if m_toks else f"z{_format_abc_duration(measure_16ths)}")

    lines = [
        "X:1",
        "T:",
        f"M:{meter}",
        "L:1/16",
        f"Q:1/4={bpm}",
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
        f"K:{key_sig}",
        "V: Vocal",
    ]
    for i in range(0, len(bar_strs), 4):
        lines.append(" | ".join(bar_strs[i:i + 4]) + " |")
    duration = (total_16ths / 4.0) * (60.0 / bpm)
    return "\n".join(lines) + "\n", max(0.08, min(600.0, duration))


def _parse_midi_file(path):
    """Pure-Python Standard MIDI File (.mid) parser returning ACE ABC and duration."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError(f"Not a valid MIDI file: {path}")
    hdr_len = struct.unpack(">I", data[4:8])[0]
    _fmt, n_tracks, division = struct.unpack(">HHH", data[8:14])
    if division <= 0 or (division & 0x8000):
        raise ValueError("SMPTE-timed MIDI files are not supported; export with PPQ/ticks per beat.")
    pos = 8 + hdr_len

    bpm = 120
    meter_num, meter_den = 4, 4
    key_sig = "C"
    notes = []

    for _ in range(n_tracks):
        if pos + 8 > len(data) or data[pos:pos + 4] != b"MTrk":
            break
        trk_len = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        trk_end = pos + 8 + trk_len
        pos += 8
        tick = 0
        running_status = 0
        active = {}

        while pos < trk_end and pos < len(data):
            delta, pos = _read_vlq(data, pos)
            tick += delta
            if pos >= trk_end:
                break
            status = data[pos]
            if status & 0x80:
                pos += 1
                if status < 0xF0:
                    running_status = status
            else:
                status = running_status

            if status == 0xFF:
                if pos >= trk_end:
                    break
                meta_type = data[pos]
                pos += 1
                length, pos = _read_vlq(data, pos)
                payload = data[pos:pos + length]
                pos += length
                if meta_type == 0x51 and len(payload) == 3:
                    us_per_beat = (payload[0] << 16) | (payload[1] << 8) | payload[2]
                    if us_per_beat > 0:
                        bpm = max(20, min(300, int(round(60_000_000 / us_per_beat))))
                elif meta_type == 0x58 and len(payload) >= 2:
                    meter_num = max(1, payload[0])
                    meter_den = max(1, 1 << payload[1])
                elif meta_type == 0x59 and len(payload) == 2:
                    sf = struct.unpack("b", payload[0:1])[0]
                    mi = payload[1]
                    key_sig = (_MIDI_KEY_MINOR if mi else _MIDI_KEY_MAJOR).get(sf, "C")
                continue

            if status in (0xF0, 0xF7):
                length, pos = _read_vlq(data, pos)
                pos += length
                continue

            cmd = status & 0xF0
            ch = status & 0x0F
            if cmd in (0xC0, 0xD0):
                pos += 1
                continue
            if pos + 2 > trk_end:
                break
            d1, d2 = data[pos], data[pos + 1]
            pos += 2

            if ch == 9:  # Skip GM drum channel
                continue
            if cmd == 0x90 and d2 > 0:
                active.setdefault((ch, d1), []).append(tick)
            elif cmd == 0x80 or (cmd == 0x90 and d2 == 0):
                starts = active.get((ch, d1))
                if starts:
                    notes.append((starts.pop(0), tick, d1))

        for (_ch, pitch), starts in active.items():
            for s in starts:
                if tick > s:
                    notes.append((s, tick, pitch))
        pos = trk_end

    if not notes:
        raise ValueError(f"No melodic MIDI notes found in: {path}")

    ticks_per_16th = division / 4.0
    events = []
    for start_t, end_t, pitch in notes:
        s16 = max(0, int(round(start_t / ticks_per_16th)))
        e16 = max(s16 + 1, int(round(end_t / ticks_per_16th)))
        events.append((s16, e16, pitch))

    return _events_to_abc(events, bpm=bpm, meter=f"{meter_num}/{meter_den}", key_sig=key_sig)


def _parse_note_token(tok):
    """Parse a note name (e.g. C#4, Bb3) or MIDI integer (0-127), or return None for rest."""
    t = tok.strip()
    if t.lower() in ("r", "rest", "-", "_"):
        return None
    if re.fullmatch(r"\d{1,3}", t):
        val = int(t)
        if not 0 <= val <= 127:
            raise ValueError(f"MIDI note out of range (0-127): {tok}")
        return val
    m = re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d)", t)
    if not m:
        raise ValueError(f"Unrecognized MIDI note token: {tok!r}. Use e.g. C4, F#4, Bb3, 60, or r.")
    letter, acc, oct_str = m.groups()
    pc = _NOTE_PC[letter.upper()]
    if acc == "#":
        pc += 1
    elif acc == "b":
        pc -= 1
    octave = int(oct_str)
    return max(0, min(127, (octave + 1) * 12 + pc))


def _parse_midi_text(text):
    """Parse simple pasted MIDI notes text (e.g. 'C4 D4 E4 G4 | A4:2 G4:2' or '60 62 64 67')."""
    bpm = 120
    meter = "4/4"
    key_sig = "C"
    events = []
    cursor = 0.0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        m_bpm = re.match(r"(?i)^bpm\s*[:=]\s*(\d+)$", line)
        if m_bpm:
            bpm = max(20, min(300, int(m_bpm[1])))
            continue
        m_key = re.match(r"(?i)^key\s*[:=]\s*([A-G][b#]?m?)$", line)
        if m_key:
            key_sig = m_key[1]
            continue
        m_time = re.match(r"(?i)^(?:time|meter)\s*[:=]\s*(\d+/\d+)$", line)
        if m_time:
            meter = m_time[1]
            continue

        for raw_tok in re.split(r"[\s,|]+", line):
            if not raw_tok:
                continue
            if ":" in raw_tok:
                note_part, dur_part = raw_tok.split(":", 1)
                beats = float(dur_part)
                if beats <= 0:
                    raise ValueError(f"Note duration must be > 0: {raw_tok}")
            else:
                note_part, beats = raw_tok, 1.0
            dur16 = max(1, int(round(beats * 4)))
            if "+" in note_part:
                for p_str in note_part.split("+"):
                    if p_str.strip():
                        p = _parse_note_token(p_str)
                        if p is not None:
                            events.append((int(round(cursor)), int(round(cursor)) + dur16, p))
            else:
                p = _parse_note_token(note_part)
                if p is not None:
                    events.append((int(round(cursor)), int(round(cursor)) + dur16, p))
            cursor += dur16

    if not events:
        raise ValueError("No MIDI notes found. Enter notes like 'C4 D4 E4 G4' or '60 62 64 67', or a .mid file path.")
    return _events_to_abc(events, bpm=bpm, meter=meter, key_sig=key_sig)


def midi_to_abc(midi_input):
    """Resolve a .mid/.midi path (absolute or under ComfyUI input/) or parse pasted note text."""
    text = midi_input.strip()
    candidate = text.strip('"').strip("'")
    if candidate.lower().endswith((".mid", ".midi")):
        resolved = candidate
        if not os.path.isabs(resolved):
            try:
                import folder_paths
                resolved = os.path.join(folder_paths.get_input_directory(), candidate)
            except Exception:
                pass
        if not os.path.isfile(resolved):
            raise ValueError(f"MIDI file not found: {resolved}")
        return _parse_midi_file(resolved)
    return _parse_midi_text(text)


class ApexMidiToABC(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ApexMidiToABC",
            display_name="Apex MIDI to ABC",
            category="Apex Artist/Audio",
            description="Convert MIDI notes text or a .mid file into an ACE Music V1 Flash ABC score and YAML plan.",
            inputs=[
                io.String.Input(
                    "midi_notes",
                    default="",
                    multiline=True,
                    tooltip="Paste MIDI notes (e.g. 'C4 D4 E4 G4 | A4:2 G4:2', chords 'A4+C5+E5:2', numbers '60 62 64 67', optional BPM=138 / KEY=Am / TIME=4/4 lines) or a .mid file path.",
                ),
                io.String.Input(
                    "language",
                    default="zxx",
                    tooltip="Language code for the plan header ('zxx' for instrumental, 'en' for English, etc.).",
                ),
            ],
            outputs=[
                io.String.Output(display_name="abc"),
                io.String.Output(display_name="plan"),
                io.Float.Output(display_name="duration"),
            ],
        )

    @classmethod
    def execute(cls, midi_notes, language="zxx"):
        text = (midi_notes or "").strip()
        if not text:
            raise ValueError("Enter MIDI notes (e.g. 'C4 D4 E4 G4') or a .mid file path.")
        score, duration = midi_to_abc(text)
        lang = (language or "").strip().lower() or "zxx"
        plan = score_plan(score, lang)
        return io.NodeOutput(score.rstrip() + "\n", plan, duration)
