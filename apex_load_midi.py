"""Load a .mid / .midi file from ComfyUI's input folder for Apex MIDI to ABC."""
import os
from pathlib import Path

import folder_paths
from comfy_api.latest import io

NO_FILE = "(none)"
MIDI_EXTS = {".mid", ".midi"}


def midi_path(filename):
    if not filename or filename == NO_FILE:
        raise ValueError("Choose or upload a .mid / .midi file in Apex Load MIDI.")
    path = Path(folder_paths.get_annotated_filepath(filename))
    if not path.is_file() or path.suffix.lower() not in MIDI_EXTS:
        raise ValueError(f"MIDI file not found or invalid extension: {filename}")
    return path


def list_midi_files():
    directory = Path(folder_paths.get_input_directory())
    if not directory.is_dir():
        return []
    return sorted(
        str(p.relative_to(directory)).replace(os.sep, "/")
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in MIDI_EXTS
    )


class ApexLoadMidi(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = list_midi_files()
        return io.Schema(
            node_id="ApexLoadMidi",
            display_name="Apex Load MIDI",
            category="Apex Artist/Audio",
            description="Choose or upload a .mid / .midi file from ComfyUI's input folder and output its path for Apex MIDI to ABC.",
            inputs=[
                io.Combo.Input(
                    "midi_file",
                    options=[NO_FILE, *files],
                    default=NO_FILE,
                    tooltip="Select a .mid / .midi file in ComfyUI's input folder or click Upload MIDI.",
                ),
            ],
            outputs=[
                io.String.Output(display_name="midi_path"),
                io.String.Output(display_name="filename"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, midi_file=NO_FILE):
        if not midi_file or midi_file == NO_FILE:
            return None
        path = midi_path(midi_file)
        stat = path.stat()
        return (str(path), stat.st_mtime_ns, stat.st_size)

    @classmethod
    def execute(cls, midi_file=NO_FILE):
        if not midi_file or midi_file == NO_FILE:
            return io.NodeOutput("", "")
        path = midi_path(midi_file)
        return io.NodeOutput(str(path), path.stem)
