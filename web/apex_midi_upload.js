import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

app.registerExtension({
    name: "ApexArtist.LoadMidi",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "ApexLoadMidi") return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);
            const node = this;
            const combo = () => node.widgets?.find((w) => w.name === "midi_file");
            const picker = document.createElement("input");
            picker.type = "file";
            picker.accept = ".mid,.midi,audio/midi,audio/x-midi";
            picker.style.display = "none";

            const btn = node.addWidget("button", "Upload .mid / .midi", null, () => picker.click());
            btn.serialize = false;

            picker.onchange = async () => {
                const file = picker.files?.[0];
                if (!file) return;
                const origLabel = btn.name;
                btn.name = `Uploading ${file.name}…`;
                node.setDirtyCanvas(true, true);
                try {
                    const form = new FormData();
                    form.append("image", file);
                    form.append("type", "input");
                    const res = await api.fetchApi("/upload/image", { method: "POST", body: form });
                    const result = await res.json();
                    if (!res.ok || !result?.name) {
                        throw new Error(result?.error || `Upload failed (HTTP ${res.status}).`);
                    }
                    const filename = [result.subfolder, result.name].filter(Boolean).join("/");
                    const w = combo();
                    if (w) {
                        if (Array.isArray(w.options?.values) && !w.options.values.includes(filename)) {
                            w.options.values.push(filename);
                        }
                        w.value = filename;
                        w.callback?.(filename);
                    }
                } catch (err) {
                    alert(`MIDI upload failed: ${err.message}`);
                } finally {
                    btn.name = origLabel;
                    picker.value = "";
                    node.setDirtyCanvas(true, true);
                }
            };
        };
    },
});
