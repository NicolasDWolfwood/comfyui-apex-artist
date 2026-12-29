"""Read Tonic Sol-fa hymn sheets (via native VLM) and convert Sol-fa text to ACE Music V1 Flash ABC + plan."""
import re

import numpy as np
import torch
from PIL import Image, ImageFilter
from comfy_api.latest import io

from .apex_audio_cover import score_plan

# Semitone offset from tonic Do (d = 0)
_SOLFA_SEMITONES = {
    "d": 0, "de": 1, "di": 1, "ra": 1,
    "r": 2, "re": 3, "ri": 3, "ma": 3, "me": 3,
    "m": 4, "fe": 6, "fi": 6, "fa": 5, "f": 5,
    "ba": 6, "s": 7, "se": 8, "si": 8, "la": 8, "lo": 8,
    "l": 9, "le": 10, "li": 10, "ta": 10, "te": 10,
    "t": 11,
}

# Key root name -> MIDI pitch class (C=0 .. B=11)
_KEY_TO_PC = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}

# Use flat spellings for flat keys, sharp spellings otherwise (key signature handles diatonic notes;
# we write explicit ABC pitches with ^ / = / _ accidentals relative to C so they are always unambiguous!)
_PC_TO_ABC_SHARP = ["C", "^C", "D", "^D", "E", "F", "^F", "G", "^G", "A", "^A", "B"]
_PC_TO_ABC_FLAT = ["C", "_D", "D", "_E", "E", "F", "_G", "G", "_A", "A", "_B", "B"]
_FLAT_KEYS = {"F", "Bb", "Eb", "Ab", "Db", "Gb", "Cb", "Dm", "Gm", "Cm", "Fm", "Bbm", "Ebm", "Abm"}

_KEY_MAJOR_ACC = {
    "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7,
    "F": -1, "Bb": -2, "Eb": -3, "Ab": -4, "Db": -5, "Gb": -6, "Cb": -7,
}
_KEY_MINOR_ACC = {
    "Am": 0, "Em": 1, "Bm": 2, "F#m": 3, "C#m": 4, "G#m": 5, "D#m": 6, "A#m": 7,
    "Dm": -1, "Gm": -2, "Cm": -3, "Fm": -4, "Bbm": -5, "Ebm": -6, "Abm": -7,
}
_LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_SHARP_ORDER = ["F", "C", "G", "D", "A", "E", "B"]
_FLAT_ORDER = ["B", "E", "A", "D", "G", "C", "F"]

HEADER_SYSTEM_PROMPT = (
    "You read ONLY the header text (title, Key, and time signature) from the top of a printed Tonic Sol-fa hymn sheet. "
    "Output plain text only with exactly these 3 lines and NOTHING else:\n"
    "TITLE: <title>\n"
    "KEY: <key, e.g. Bb or G or C>\n"
    "TIME: <time signature, e.g. 6/8 or 4/4>"
)

SYSTEM_PROMPT = (
    "You are an expert Tonic Sol-fa hymn sheet transcriber. "
    "Output plain text only (no markdown, no code fences, no TITLE/KEY/TIME lines). "
    "Ignore faint ghost text bleeding through from the back page. "
    "Each curly brace { } contains EXACTLY 5 rows in this fixed vertical order:\n"
    "  Row 1 -> S: (Soprano notes)\n"
    "  Row 2 -> A: (Alto notes)\n"
    "  Row 3 -> W: (Lyrics words - NEVER put notes here)\n"
    "  Row 4 -> T: (Tenor notes - NEVER put lyrics here)\n"
    "  Row 5 -> B: (Bass notes - NEVER put lyrics here)\n"
    "Keep the entire left-to-right brace on ONE line per row (never split a brace across two blocks). "
    "Keep leading pickup beats (like :s or :f or :l at the far left). "
    "Preserve exact lowercase syllables (d r m f s l t, plus chromatics like fe, de, re, se, le, ta, ma), "
    "high-octave apostrophes (d' r' m' f' s' l' t'), low-octave subscripts as trailing comma (s, t, d, r,), "
    "and exact rhythm marks (| barline, : beat colon, - sustain dash, . half-beat dot, || double bar). "
    "Do NOT confuse vertical barlines | with the lowercase note letter l (la)."
)

SYSTEM_USER_PROMPT = (
    "Transcribe this braced SATB Tonic Sol-fa system using exactly these 5 lines in vertical top-to-bottom order:\n"
    "S: ...\nA: ...\nW: ...\nT: ...\nB: ..."
)


def _key_accidentals(key_sig):
    """Map diatonic letter C..B -> accidental offset (-1, 0, +1) for key_sig."""
    acc = {k: 0 for k in _LETTER_PC}
    count = _KEY_MINOR_ACC.get(key_sig, _KEY_MAJOR_ACC.get(key_sig, 0))
    if count > 0:
        for ch in _SHARP_ORDER[:count]:
            acc[ch] = 1
    elif count < 0:
        for ch in _FLAT_ORDER[:-count]:
            acc[ch] = -1
    return acc


def _midi_to_abc_in_key(midi_num, key_sig="C"):
    """Format a MIDI note number as an ABC pitch token respecting K:<key_sig> accidentals."""
    midi_num = max(0, min(127, int(midi_num)))
    octave = (midi_num // 12) - 1
    pc = midi_num % 12
    key_acc = _key_accidentals(key_sig)

    # First see if pc matches any diatonic letter in the key signature
    token = None
    for letter, base_pc in _LETTER_PC.items():
        if (base_pc + key_acc[letter]) % 12 == pc:
            token = letter
            # Adjust octave when Cb/B# wraps across C
            if letter == "C" and pc == 11:
                octave += 1
            elif letter == "B" and pc == 0:
                octave -= 1
            break

    if token is None:
        # Chromatic note outside the key: spell explicitly relative to the key's natural/sharp/flat preference
        table = _PC_TO_ABC_FLAT if key_sig in _FLAT_KEYS else _PC_TO_ABC_SHARP
        raw = table[pc]
        letter = raw[-1]
        if raw.startswith("^"):
            token = raw
        elif raw.startswith("_"):
            token = raw
        elif key_acc[letter] != 0:
            token = "=" + letter
        else:
            token = letter

    if octave == 4:
        return token
    if octave == 5:
        return token.lower()
    if octave > 5:
        return token.lower() + ("'" * (octave - 5))
    return token + ("," * (4 - octave))


def _format_abc_dur(units):
    n = max(1, int(round(units)))
    return "" if n == 1 else str(n)


def clean_bleedthrough(img_pil, blur_radius=41, black_pt=0.35, white_pt=0.82):
    """Remove back-page bleed-through and uneven lighting via local background normalization."""
    gray = img_pil.convert("L")
    arr = np.asarray(gray, dtype=np.float32)
    bg = np.asarray(gray.filter(ImageFilter.GaussianBlur(radius=blur_radius)), dtype=np.float32)
    ratio = arr / np.maximum(bg, 1.0)
    clean = np.clip((ratio - black_pt) / (white_pt - black_pt) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(clean, mode="L").convert("RGB"), clean


def detect_solfa_bands(clean_gray):
    """Split a cleaned Tonic Sol-fa page into header + individual { ... } brace bands."""
    H, W = clean_gray.shape
    x0, x1 = int(W * 0.10), int(W * 0.90)
    ink = (clean_gray[:, x0:x1] < 180).sum(axis=1)

    min_row_h = max(6, int(H * 0.005))
    in_b = ink > 3
    raw_bands = []
    start = None
    for y, active in enumerate(in_b):
        if active and start is None:
            start = y
        elif not active and start is not None:
            if y - start >= min_row_h:
                raw_bands.append((start, y))
            start = None
    if start is not None and H - start >= min_row_h:
        raw_bands.append((start, H))

    gap_thresh = max(8, int(H * 0.0095))
    merged = []
    for s, e in raw_bands:
        if merged and (s - merged[-1][1]) < gap_thresh:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    # Safety split if two braces still touched (height > 19% of page)
    max_single_h = int(H * 0.19)
    split_bands = []
    for s, e in merged:
        if e - s > max_single_h and (e - s) > 120:
            # Split at the lowest-ink horizontal valley in the middle 70%
            sub = ink[s:e]
            lo = int(len(sub) * 0.25)
            hi = int(len(sub) * 0.75)
            # Smooth slightly to find true inter-system gap
            win = max(3, int(H * 0.005))
            sm = np.convolve(sub, np.ones(win) / win, mode="same")
            mid = s + lo + int(np.argmin(sm[lo:hi]))
            split_bands.append((s, mid))
            split_bands.append((mid, e))
        else:
            split_bands.append((s, e))

    pad = max(10, int(H * 0.009))
    min_band_h = max(35, int(H * 0.03))
    padded = []
    for s, e in split_bands:
        if (e - s) < min_band_h:
            continue
        padded.append((max(0, s - pad), min(H, e + pad)))
    return padded


def _pil_to_tensor(img_pil):
    arr = np.asarray(img_pil.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _tensor_to_pil(img_tensor):
    t = img_tensor[0] if img_tensor.ndim == 4 else img_tensor
    arr = np.clip(t.detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _vlm_read(clip, img_pil, prompt, system_prompt, max_length=512):
    tokens = clip.tokenize(
        prompt,
        images=[_pil_to_tensor(img_pil)],
        skip_template=False,
        min_length=1,
        thinking=False,
        system_prompt=system_prompt,
    )
    ids = clip.generate(tokens, do_sample=False, max_length=max_length, mtp=True)
    text = clip.decode(ids)
    # Strip any accidental <think>...</think> or markdown fences
    if "</think>" in text:
        text = text.partition("</think>")[2]
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text.strip())
    return text.strip()


def _normalize_key(raw_key):
    if not raw_key:
        return "C"
    k = raw_key.strip()
    k = k.replace("♭", "b").replace("♯", "#").replace("♭", "b")
    m = re.match(r"^([A-Ga-g])([#b]?)(?:\s*(minor|min|major|maj|m))?", k, re.IGNORECASE)
    if not m:
        return "C"
    root = m[1].upper() + m[2]
    qual = (m[3] or "").lower()
    is_minor = qual in ("minor", "min", "m")
    return root + ("m" if is_minor else "")


def _normalize_time(raw_time):
    if not raw_time:
        return "4/4"
    m = re.search(r"(\d+)\s*/\s*(\d+)", raw_time)
    return f"{int(m[1])}/{int(m[2])}" if m else "4/4"


def _normalize_solfa_line(line):
    """Fix common VLM quirks (t1/s1 -> t,/s,, uppercase S/R -> s/r, d'l -> d', slur underscores)."""
    s = line.strip()
    s = s.replace("│", "|").replace("┃", "|").replace("｜", "|")
    s = s.replace("’", "'").replace("‘", "'").replace("′", "'")
    s = s.replace("₁", ",").replace("₂", ",,")
    s = s.replace("__", "").replace("_", "")
    # Remove accidental trailing 'l' / '|' misread glued directly onto an octave mark (e.g. d'l -> d', f'l -> f', m'l -> m')
    s = re.sub(r"([dDrRmMfFsSlLtT]['`,]+)l(?![A-Za-z])", r"\1", s)
    # Normalize trailing '1' octave digit on solfa notes (e.g. t1, s1, d1) -> trailing comma
    s = re.sub(r"(?<![A-Za-z0-9])([dDrRmMfFsSlLtT])1(?![0-9])", lambda m: m[1].lower() + ",", s)
    # Normalize uppercase single-letter solfa notes & chromatics to lowercase
    s = re.sub(r"(?<![A-Za-z])(de|di|ra|re|ri|ma|me|fe|fi|fa|ba|se|si|la|lo|le|li|ta|te|[drmfslt])(?![A-Za-z])",
               lambda m: m[1].lower(), s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _is_lyrics_line(text):
    """Detect whether a row is sung lyrics (contains multi-letter non-solfa words) rather than Tonic Sol-fa."""
    stripped = re.sub(r"^\s*W\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    words = re.findall(r"[A-Za-z]{3,}", stripped)
    return len(words) >= 1


def _extract_system_rows(raw_text):
    """Parse one braced VLM system output into ordered [('S'|'A'|'T'|'B'|'W', value), ...].

    Handles explicit labels (S:/A:/T:/B:/W:), curly-brace wrapped lines ({s: ...}), and unlabeled 5-row output.
    """
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    # Ignore stray header/markdown lines
    lines = [ln for ln in lines if not re.match(r"(?i)^(TITLE|KEY|TIME)\s*:", ln) and not ln.startswith("```")]
    if not lines:
        return []

    # Check if the VLM consistently emitted explicit uppercase row labels (at least S:, A:, T:, B:)
    explicit = {}
    for ln in lines:
        m = re.match(r"^\s*([SATBW])\s*:\s*(.*)$", ln)
        if m:
            explicit[m[1]] = m[2].strip()
    if all(k in explicit for k in ("S", "A", "T", "B")):
        return [(k, explicit[k] if k == "W" else _normalize_solfa_line(explicit[k])) for k in ("S", "A", "T", "B", "W") if k in explicit]

    # Otherwise clean wrapping braces and assign positionally: [S, A, W, T, B]
    cleaned = []
    for ln in lines:
        had_brace = ln.startswith("{")
        s = ln.strip().strip("{}").strip()
        # Handle '{s: d' ...' where the opening brace + pickup note ':s' got read as '{s:'
        if had_brace and re.match(r"^([drmfslt]['`,]?)\s*:\s*", s, re.IGNORECASE):
            m = re.match(r"^([drmfslt]['`,]?)\s*:\s*(.*)$", s, re.IGNORECASE)
            if not _is_lyrics_line(m[2]):
                s = f":{m[1]} | {m[2]}"
        # Strip explicit W: / S: / A: / T: / B: prefix if only partially labeled
        s_nolabel = re.sub(r"^\s*[SATBW]\s*:\s*", "", s).strip()
        # Never strip a pickup note like "s: d'" if it came from a lowercase note line without lyrics
        if re.match(r"^[SATBW]\s*:\s*", s):
            s = s_nolabel
        cleaned.append(s)

    # Identify lyrics row by content (or middle row 2 in standard 5-row S/A/W/T/B brace)
    lyric_idx = next((i for i, c in enumerate(cleaned) if _is_lyrics_line(c)), None)
    rows = []
    if lyric_idx is not None:
        w_line = cleaned[lyric_idx]
        note_lines = [c for i, c in enumerate(cleaned) if i != lyric_idx]
        for tag, val in zip(("S", "A", "T", "B"), note_lines):
            rows.append((tag, _normalize_solfa_line(val)))
        rows.append(("W", w_line))
    else:
        for tag, val in zip(("S", "A", "T", "B"), cleaned):
            rows.append((tag, _normalize_solfa_line(val)))
    return rows


def read_solfa_from_image(clip, image_tensor, clean=True, next_page=None):
    """Read pages in batch order, keeping the first page's title, key and meter."""
    lines = []
    system = 0
    for batch in (image_tensor, next_page):
        if batch is None:
            continue
        pages = batch if batch.ndim == 4 else [batch]
        for page in pages:
            rgb, bands = _page_bands(page, clean)
            if not lines:
                lines.extend(_read_header(clip, rgb, bands))
                if len(bands) > 1 and bands[0][1] - bands[0][0] <= int(rgb.height * 0.16):
                    bands = bands[1:]
            for top, bottom in bands:
                crop = rgb.crop((0, top, rgb.width, bottom))
                raw = _vlm_read(clip, crop, SYSTEM_USER_PROMPT, SYSTEM_PROMPT, max_length=512)
                rows = _extract_system_rows(raw)
                if not any(tag == "S" and val for tag, val in rows):
                    raise ValueError(f"Cannot read soprano in system {system + 1}. Check the page crop.")
                system += 1
                lines.append(f"[SYSTEM {system}]")
                lines.extend(f"{tag}: {val}" for tag, val in rows)
                lines.append("")
    return "\n".join(lines).strip() + "\n"


def _page_bands(image_tensor, clean):
    """Run bleed-through cleanup + auto-band VLM transcription and return structured Sol-fa text."""
    pil = _tensor_to_pil(image_tensor)
    if clean:
        clean_rgb, clean_gray = clean_bleedthrough(pil)
    else:
        clean_rgb = pil.convert("RGB")
        clean_gray = np.asarray(clean_rgb.convert("L"), dtype=np.uint8)

    bands = detect_solfa_bands(clean_gray)
    if not bands:
        raise ValueError("No text or music systems detected in the Tonic Sol-fa image.")

    return clean_rgb, bands


def _read_header(clip, clean_rgb, bands):
    W = clean_rgb.width
    first_h = bands[0][1] - bands[0][0]
    header_crop = clean_rgb.crop((0, bands[0][0], W, bands[0][1])) if first_h <= int(clean_rgb.height * 0.16) else clean_rgb.crop((0, 0, W, int(clean_rgb.height * 0.15)))
    header_text = _vlm_read(clip, header_crop, "Read TITLE, KEY, and TIME from this header.", HEADER_SYSTEM_PROMPT, max_length=128)

    title, key_sig, time_sig = "", "C", "4/4"
    for line in header_text.splitlines():
        if re.match(r"(?i)^TITLE\s*:", line):
            title = line.split(":", 1)[1].strip()
        elif re.match(r"(?i)^KEY\s*:", line):
            key_sig = _normalize_key(line.split(":", 1)[1])
        elif re.match(r"(?i)^TIME\s*:", line):
            time_sig = _normalize_time(line.split(":", 1)[1])

    return [
        f"TITLE: {title}" if title else "TITLE: Untitled Sol-fa",
        f"KEY: {key_sig}",
        f"TIME: {time_sig}",
        "",
    ]


def _parse_solfa_pitch(tok, tonic_midi):
    """Parse one Sol-fa note token like d', fe, t,, into MIDI note number (tonic Do = tonic_midi)."""
    m = re.fullmatch(r"(de|di|ra|re|ri|ma|me|fe|fi|fa|ba|se|si|la|lo|le|li|ta|te|[drmfslt])(['`,]*)", tok.strip().lower())
    if not m:
        return None
    syl, oct_marks = m.groups()
    semi = _SOLFA_SEMITONES.get(syl)
    if semi is None:
        return None
    oct_shift = oct_marks.count("'") - oct_marks.count(",")
    return max(0, min(127, tonic_midi + semi + oct_shift * 12))


def _tokenize_voice_line(line, tonic_midi, beat_units=4):
    """Parse one Tonic Sol-fa voice line into list of (pitch_or_None_or_TIE, units) + bar_boundaries.

    Each ':' pulse equals 1 beat (= beat_units = 4 subdivisions for L:1/16 or 1/32-safe grid).
    Returns list of measures, where each measure is a list of (kind, pitch, units):
      kind in ('note', 'tie', 'rest')
    """
    # Normalize bar separators: replace || with |, preserve leading pickup ':'
    cleaned = _normalize_solfa_line(line)
    cleaned = cleaned.replace("||", "|").replace("||:", "|").replace(":||", "|")
    # Split on barlines '|' (keep whether there was a leading pickup before the first '|')
    raw_bars = cleaned.split("|")
    measures = []

    for bar_raw in raw_bars:
        bar = bar_raw.strip()
        if not bar:
            continue
        # Remove one leading ':' (beat marker right after barline / pickup start)
        if bar.startswith(":"):
            bar = bar[1:].strip()
        # Split into beats by ':'
        beat_strs = bar.split(":")
        events = []
        for b_raw in beat_strs:
            b = b_raw.strip()
            if not b:
                events.append(("rest", None, beat_units))
                continue
            # Handle half-beat split '.' (e.g. '-.d'' or 'd'.r')
            if "." in b:
                parts = b.split(".")
                sub_units = max(1, beat_units // len(parts))
                remainder = beat_units - sub_units * len(parts)
                for idx, part in enumerate(parts):
                    u = sub_units + (remainder if idx == len(parts) - 1 else 0)
                    events.append(_parse_sub_beat(part.strip(), tonic_midi, u))
            else:
                events.append(_parse_sub_beat(b, tonic_midi, beat_units))
        measures.append(events)
    return measures


def _parse_sub_beat(tok, tonic_midi, units):
    if not tok:
        return ("rest", None, units)
    if tok == "-":
        return ("tie", None, units)
    # Strip trailing punctuation/spaces
    tok_clean = tok.replace(" ", "")
    if tok_clean == "-":
        return ("tie", None, units)
    pitch = _parse_solfa_pitch(tok_clean, tonic_midi)
    if pitch is None:
        return ("rest", None, units)
    return ("note", pitch, units)


def _collapse_ties(events, carry_pitch=None):
    """Merge consecutive ('tie', None, dur) events into the preceding note or carry_pitch from the previous bar."""
    out = []
    for kind, pitch, dur in events:
        if kind == "tie" and out:
            pk, pp, pd = out[-1]
            out[-1] = (pk, pp, pd + dur)
        elif kind == "tie" and carry_pitch is not None:
            out.append(("note", carry_pitch, dur))
        elif kind == "tie":
            out.append(("rest", None, dur))
        else:
            out.append((kind, pitch, dur))
    return out


def _render_abc_event(pitches, dur, key_sig):
    dur_str = _format_abc_dur(dur)
    valid = sorted(set(p for p in pitches if p is not None))
    if not valid:
        return f"z{dur_str}"
    if len(valid) == 1:
        return _midi_to_abc_in_key(valid[0], key_sig) + dur_str
    chord = "".join(_midi_to_abc_in_key(p, key_sig) for p in valid)
    return f"[{chord}]{dur_str}"


def parse_solfa_to_abc(solfa_text, voice_mode="soprano", bpm=92, language="en", key_override="", time_override="", strip_echoes=True):
    """Deterministically convert structured Tonic Sol-fa text to ABC, YAML plan, lyrics, duration, and warnings."""
    key_sig = ""
    time_sig = ""
    title = ""
    systems = []
    cur = None

    for raw_line in solfa_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_t = re.match(r"(?i)^TITLE\s*:\s*(.*)$", line)
        if m_t:
            title = m_t[1].strip()
            continue
        m_k = re.match(r"(?i)^KEY\s*:\s*(.*)$", line)
        if m_k:
            key_sig = _normalize_key(m_k[1])
            continue
        m_tm = re.match(r"(?i)^TIME\s*:\s*(.*)$", line)
        if m_tm:
            time_sig = _normalize_time(m_tm[1])
            continue
        m_sec = re.match(r"^\[(.+)\]$", line)
        if m_sec:
            cur = {"name": m_sec[1].strip(), "S": "", "A": "", "T": "", "B": "", "W": ""}
            systems.append(cur)
            continue
        m_v = re.match(r"^([SATBW])\s*:\s*(.*)$", line, re.IGNORECASE)
        if m_v:
            tag = m_v[1].upper()
            if cur is None:
                cur = {"name": f"SYSTEM {len(systems) + 1}", "S": "", "A": "", "T": "", "B": "", "W": ""}
                systems.append(cur)
            cur[tag] = m_v[2].strip()

    if key_override.strip():
        key_sig = _normalize_key(key_override)
    if not key_sig:
        key_sig = "C"
    if time_override.strip():
        time_sig = _normalize_time(time_override)
    if not time_sig:
        time_sig = "4/4"

    num, den = (int(x) for x in time_sig.split("/", 1))
    # Tonic Do near C4 (e.g. Bb -> Bb3 = 58 so d' lands on Bb4 = 70, natural vocal range)
    root_name = key_sig.rstrip("m")
    root_pc = _KEY_TO_PC.get(root_name, 0)
    tonic_midi = 60 + root_pc if root_pc <= 5 else 48 + root_pc

    # Grid: 4 subdivisions per beat; L:1/16 for x/4 meters, L:1/32 for x/8 compound meters (exact . half-beat!)
    beat_units = 4
    if den == 8:
        unit_den = 32
        units_per_measure = num * 4  # 6/8 -> 24 thirty-second units (6 beats * 4)
        beats_per_bar_note = f"{num} eighth-note beats"
    else:
        unit_den = 16
        units_per_measure = num * 4  # 4/4 -> 16 sixteenth units (4 beats * 4)
        beats_per_bar_note = f"{num} beats"

    warnings = [f"Header: KEY={key_sig}, TIME={time_sig}, BPM={bpm} (Q:1/4={bpm}), voice_mode={voice_mode}"]
    if not systems:
        raise ValueError("No Tonic Sol-fa voice lines (S:, A:, T:, B:) found.")

    all_bars_abc = []
    lyric_lines = []
    total_units = 0
    last_s_pitch = None
    last_voice_pitches = [None, None, None, None]

    for sys_obj in systems:
        s_bars = _tokenize_voice_line(sys_obj["S"], tonic_midi, beat_units) if sys_obj["S"] else []
        a_bars = _tokenize_voice_line(sys_obj["A"], tonic_midi, beat_units) if sys_obj["A"] else []
        t_bars = _tokenize_voice_line(sys_obj["T"], tonic_midi, beat_units) if sys_obj["T"] else []
        b_bars = _tokenize_voice_line(sys_obj["B"], tonic_midi, beat_units) if sys_obj["B"] else []
        if not s_bars:
            warnings.append(f"{sys_obj['name']}: missing S: (soprano) line — skipped.")
            continue

        for bi, s_ev in enumerate(s_bars):
            bar_sum = sum(d for _k, _p, d in s_ev)
            is_edge = (bi == 0 or bi == len(s_bars) - 1)
            if not is_edge and bar_sum != units_per_measure and bar_sum != units_per_measure // 2:
                warnings.append(
                    f"{sys_obj['name']} bar {bi + 1}: expected {beats_per_bar_note} ({units_per_measure} units), got {bar_sum / beat_units:g} beats."
                )

            if voice_mode == "soprano":
                if s_ev[0][0] == "tie" and last_s_pitch is not None:
                    all_bars_abc[-1] += "-"
                collapsed = _collapse_ties(s_ev, carry_pitch=last_s_pitch)
                if collapsed:
                    last_s_pitch = collapsed[-1][1] if collapsed[-1][0] == "note" else None
                bar_str = " ".join(_render_abc_event([p], d, key_sig) for _k, p, d in collapsed)
                total_units += sum(d for _k, _p, d in collapsed)
            else:
                # Build step-aligned chord timeline across available SATB voices while preserving re-articulations
                voice_lists = [s_bars, a_bars, t_bars, b_bars]
                active_evs = [(vi, vl[bi]) for vi, vl in enumerate(voice_lists) if bi < len(vl)]
                bar_len = max(sum(d for _k, _p, d in ve) for _vi, ve in active_evs)
                grid = [[] for _ in range(bar_len)]
                attacks = [False] * bar_len
                for vi, ve in active_evs:
                    pos = 0
                    last_p = last_voice_pitches[vi]
                    for kind, pitch, dur in ve:
                        if kind == "note":
                            last_p = pitch
                            if pos < bar_len:
                                attacks[pos] = True
                        elif kind == "rest":
                            last_p = None
                        # kind == "tie" carries last_p without triggering a new attack
                        for u in range(pos, min(bar_len, pos + dur)):
                            if last_p is not None:
                                grid[u].append(last_p)
                        pos += dur
                    last_voice_pitches[vi] = last_p
                # Run-length encode identical chords, splitting at any note onset/attack
                runs = []
                for u, step in enumerate(grid):
                    key = tuple(sorted(set(step)))
                    if runs and runs[-1][0] == key and not attacks[u]:
                        runs[-1] = (key, runs[-1][1] + 1)
                    else:
                        runs.append((key, 1))
                bar_str = " ".join(_render_abc_event(k, d, key_sig) for k, d in runs)
                total_units += bar_len
            all_bars_abc.append(bar_str)

        if sys_obj["W"]:
            # Strip leading verse numbers ("1.") and join Sol-fa syllable hyphens ("Ka- ngam" / "A - bu - maeng" -> "Kangam" / "Abumaeng")
            w_clean = re.sub(r"^\d+\.\s*", "", sys_obj["W"]).strip()
            if voice_mode == "soprano" and strip_echoes:
                w_clean = re.sub(r"\([^()]*\)", " ", w_clean)
                w_clean = re.sub(r"\s+([,.;!?])", r"\1", w_clean)
            w_clean = re.sub(r"(?<=[^\W\d_])\s*-\s*(?=[^\W\d_])", "", w_clean)
            w_clean = re.sub(r"\s+", " ", w_clean).strip()
            if w_clean:
                lyric_lines.append(w_clean)

    if not all_bars_abc:
        raise ValueError("No valid Tonic Sol-fa bars could be parsed.")

    abc_lines = [
        "X:1",
        f"T:{title}" if title else "T:",
        f"M:{time_sig}",
        f"L:1/{unit_den}",
        f"Q:1/4={int(bpm)}",
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
        f"K:{key_sig}",
        "V: Vocal",
    ]
    for i in range(0, len(all_bars_abc), 4):
        abc_lines.append(" | ".join(all_bars_abc[i:i + 4]) + " |")
    abc = "\n".join(abc_lines) + "\n"

    # Duration: total_units * (unit note value in quarter notes) * (60 / bpm)
    quarter_units = unit_den / 4.0
    duration = max(0.08, (total_units / quarter_units) * (60.0 / bpm))
    if duration > 600:
        raise ValueError("Score exceeds ACE Flash's 600-second limit. Split it at a system boundary.")

    lang = (language or "").strip().lower() or "zxx"
    plan = score_plan(abc, lang)
    lyrics = "" if lang == "zxx" else "\n".join(lyric_lines)
    if len(warnings) == 1:
        warnings.append("OK: all bar beat counts match the time signature.")
    return abc, plan, lyrics, duration, "\n".join(warnings)


class ApexSolfaToABC(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ApexSolfaToABC",
            display_name="Apex Solfa to ABC",
            category="Apex Artist/Audio",
            description="Read a Tonic Sol-fa hymn image with a local VLM (auto bleed-through cleanup + brace slicing) or parse pasted Sol-fa text into ACE Music V1 Flash ABC, plan, lyrics, and duration.",
            inputs=[
                io.Combo.Input(
                    "voice_mode",
                    options=["soprano", "satb"],
                    default="soprano",
                    tooltip="Soprano outputs a clean single melody line; satb merges all 4 voices into ABC chords.",
                ),
                io.Int.Input(
                    "bpm",
                    default=92,
                    min=20,
                    max=300,
                    tooltip="Quarter-note BPM written to Q:1/4=<bpm> (Sol-fa sheets do not print tempo).",
                ),
                io.String.Input(
                    "language",
                    default="en",
                    tooltip="Language code for the plan header ('zxx' for instrumental, 'en' for English, etc.).",
                ),
                io.String.Input(
                    "key_override",
                    default="",
                    tooltip="Optional key override (e.g. Bb, G, Am). Leave blank to use the sheet's KEY header.",
                ),
                io.String.Input(
                    "time_override",
                    default="",
                    tooltip="Optional time signature override (e.g. 6/8, 4/4). Leave blank to use the sheet's TIME header.",
                ),
                io.String.Input(
                    "solfa_text",
                    default="",
                    multiline=True,
                    tooltip="Paste or edit extracted Sol-fa text here to skip VLM image reading.",
                ),
                io.Boolean.Input(
                    "clean_bleedthrough",
                    default=True,
                    tooltip="Remove back-page bleed-through and uneven lighting before sending the image to the VLM.",
                ),
                io.Image.Input("image", optional=True, tooltip="First page or ordered image batch. Keep the header on page one. Crop continuation pages to systems only."),
                io.Clip.Input("clip", optional=True, tooltip="Local VLM (recommended: qwen3.5_9b_w4a8_gptq via CLIPLoader type minimax)."),
                io.Image.Input("next_page", optional=True, tooltip="Append a continuation page or batch, cropped to music only. Uses the first page key and meter."),
                io.Boolean.Input("strip_echoes", default=True, tooltip="Omit parenthesized backing lines in soprano mode. Disable for sung parentheses."),
            ],
            outputs=[
                io.String.Output(display_name="abc"),
                io.String.Output(display_name="plan"),
                io.String.Output(display_name="lyrics"),
                io.Float.Output(display_name="duration"),
                io.String.Output(display_name="solfa_text"),
                io.String.Output(display_name="warnings"),
            ],
        )

    @classmethod
    def execute(
        cls,
        voice_mode="soprano",
        bpm=92,
        language="en",
        key_override="",
        time_override="",
        solfa_text="",
        clean_bleedthrough=True,
        image=None,
        clip=None,
        next_page=None,
        strip_echoes=True,
    ):
        text = (solfa_text or "").strip()
        if not text:
            if image is None or clip is None:
                raise ValueError("Connect both image and clip (VLM), or paste Tonic Sol-fa text into solfa_text.")
            text = read_solfa_from_image(clip, image, clean=clean_bleedthrough, next_page=next_page)
        abc, plan, lyrics, duration, warnings = parse_solfa_to_abc(
            text,
            voice_mode=voice_mode,
            bpm=bpm,
            language=language,
            key_override=key_override,
            time_override=time_override,
            strip_echoes=strip_echoes,
        )
        return io.NodeOutput(abc, plan, lyrics, duration, text, warnings)
