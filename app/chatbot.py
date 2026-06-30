"""TalapatraAI - conversational layer over the manuscript pipeline.

Rule-based intent routing + a small domain knowledge base. Sessions keep
the last uploaded image, so follow-ups like "now segment the lines" work.
"""
from __future__ import annotations

import base64
import re
import time

import cv2
import numpy as np

from manuscript.infer import ManuscriptPipeline

# ----------------------------------------------------------------------
# knowledge base (keyword patterns -> answer)
# ----------------------------------------------------------------------
KNOWLEDGE = [
    (r"what (is|are) (a )?palm.?lea(f|ves)|talapatra|about palm",
     "Palm-leaf manuscripts (tālapatra) are one of the oldest writing media of "
     "South and Southeast Asia - dried, smoke-treated leaves of palmyra or "
     "talipot palms, inscribed with a stylus or ink and bound with a cord "
     "through one or two holes. They carry everything from the Vedas and "
     "Bhagavad Gita to medicine, astronomy and poetry, in scripts such as "
     "Devanagari, Sharada, Grantha, Telugu and Balinese."),
    (r"shara?da|script.*(used|written)|which script|devanagari",
     "This system is trained on **Devanagari**, the script of Sanskrit and "
     "Hindi, and outputs IAST romanisation (ā ī ū ṛ ṃ ḥ ś ṣ...). The problem "
     "statement also references the **Sharada** script of Kashmir - e.g. the "
     "McGill Bhagavadgita manuscript on archive.org. The same pipeline can be "
     "retrained for Sharada, Grantha, Telugu or Balinese by swapping the font "
     "and corpus in the synthetic data engine."),
    (r"how.*(preserv|conserv|stor)|damage.*(why|cause)|deteriorat",
     "Palm leaves are organic: they suffer insect boreholes, fungal stains, "
     "fibre cracks, ink fade and edge chipping. Conservators store them in "
     "low humidity, away from light, interleaved with acid-free paper, and "
     "digitise them - which is exactly where this system helps: my damage "
     "model maps holes, stains and cracks so curators can triage leaves by "
     "condition."),
    (r"how (do|does|did).*(work|train)|architecture|model.*(used|behind)|"
     r"what model|neural|technolog",
     "Under the hood:\n"
     "- **Denoising / text extraction** - a compact U-Net that predicts an ink "
     "mask per pixel.\n"
     "- **Line segmentation** - a two-headed U-Net (text + line-core bands); "
     "text pixels are assigned to the nearest core to form line instances.\n"
     "- **Transcription** - a CRNN (CNN + BiLSTM) trained with CTC loss that "
     "reads Devanagari patches into IAST romanisation - no off-the-shelf OCR.\n"
     "- **Damage detection** - a 4-class U-Net (background / hole / stain / "
     "crack).\n"
     "All four are trained on a synthetic palm-leaf engine: procedural leaf "
     "textures + HarfBuzz-shaped Devanagari + simulated ageing and damage, "
     "which gives pixel-perfect ground truth for free."),
    (r"who (are|made) you|your name|what can you do|help|what.*you.*do",
     "I'm **TalapatraAI**, a research assistant for palm-leaf manuscripts. "
     "Upload a manuscript image (or click *Try a sample*) and ask me to:\n"
     "- 🧹 **Denoise** - extract clean text regions\n"
     "- 📏 **Segment lines** - outline each text line\n"
     "- 📜 **Transcribe** - read Devanagari into IAST romanisation\n"
     "- 🔍 **Detect damage** - map holes, stains and cracks\n"
     "- 📋 **Full analysis** - all of the above plus a condition report\n"
     "You can also ask me about palm-leaf manuscripts in general."),
]

GREET_RE = re.compile(
    r"^\s*(hi|hii+|hello|hey|namaste|namaskar|good (morning|afternoon|evening)|yo)\b",
    re.I)

INTENTS = [
    ("analyze", r"analy|full report|everything|complete|all (four|task)|"
                r"condition report|study (it|this)"),
    ("denoise", r"de.?nois|clean|binari[sz]|extract.*text|text.*(region|extract)|"
                r"remove.*(background|noise)"),
    ("lines", r"\bline|segment(?!.*damage)|layout"),
    ("transcribe", r"transcri|transliterat|read (it|th|the)|what does it say|"
                   r"ocr|iast|romani[sz]"),
    ("damage", r"damage|hole|crack|stain|condition|deteriorat|broken|insect"),
]


def _b64(img: np.ndarray, max_w: int = 1400) -> str:
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, int(h * max_w / w)),
                         interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf).decode()


class ManuscriptBot:
    def __init__(self, pipeline: ManuscriptPipeline):
        self.pipeline = pipeline
        self.sessions: dict[str, dict] = {}

    def _session(self, sid: str) -> dict:
        s = self.sessions.setdefault(sid, {"image": None, "ts": 0})
        s["ts"] = time.time()
        if len(self.sessions) > 200:  # drop oldest
            for k, _ in sorted(self.sessions.items(),
                               key=lambda kv: kv[1]["ts"])[:50]:
                del self.sessions[k]
        return s

    # ------------------------------------------------------------------
    def handle(self, sid: str, message: str,
               image: np.ndarray | None) -> dict:
        """Returns {"text": str, "images": [{"title", "data_url"}, ...]}."""
        s = self._session(sid)
        msg = (message or "").strip()

        got_new_image = image is not None
        if got_new_image:
            s["image"] = image

        intent = self._intent(msg)

        if intent is None and got_new_image:
            h, w = image.shape[:2]
            return {"text":
                    f"Got it - a {w}x{h} manuscript image. 🪶 What shall I do?\n"
                    "Try **denoise**, **segment lines**, **transcribe**, "
                    "**detect damage**, or **full analysis**.",
                    "images": []}

        if intent is None:
            for pattern, answer in KNOWLEDGE:
                if re.search(pattern, msg, re.I):
                    return {"text": answer, "images": []}
            if GREET_RE.search(msg):
                return {"text":
                        "Namaste! 🙏 I'm **TalapatraAI**. Upload a palm-leaf "
                        "manuscript (or press *Try a sample*) and I'll clean it, "
                        "segment its lines, transcribe the Devanagari, or map "
                        "its damage. Ask *\"what can you do\"* for details.",
                        "images": []}
            return {"text":
                    "I'm not sure what you meant. I can **denoise**, **segment "
                    "lines**, **transcribe** or **detect damage** on a "
                    "manuscript image - or answer questions about palm-leaf "
                    "manuscripts (try *\"what are palm leaf manuscripts?\"*).",
                    "images": []}

        if s["image"] is None:
            return {"text":
                    "I'd love to - but I don't have a manuscript yet. 📜 "
                    "Upload an image (drag & drop works) or press "
                    "*Try a sample*, then ask me again.",
                    "images": []}

        return getattr(self, f"_do_{intent}")(s["image"])

    def _intent(self, msg: str) -> str | None:
        for name, pattern in INTENTS:
            if re.search(pattern, msg, re.I):
                return name
        return None

    # ------------------------------------------------------------------
    def _do_denoise(self, img: np.ndarray) -> dict:
        r = self.pipeline.denoise(img)
        pct = r["ink_coverage"] * 100
        return {"text":
                f"Done! 🧹 I isolated the ink layer - it covers about "
                f"**{pct:.1f}%** of the leaf. First image: extracted text "
                "on black (the denoised output). Second: where I found text "
                "on the original.",
                "images": [
                    {"title": "Extracted text", "data_url": _b64(r["extracted"])},
                    {"title": "Text regions on original",
                     "data_url": _b64(r["overlay"])},
                ]}

    def _do_lines(self, img: np.ndarray) -> dict:
        r = self.pipeline.segment_lines(img)
        return {"text":
                f"I found **{r['count']} text line"
                f"{'s' if r['count'] != 1 else ''}** 📏 - each outlined in its "
                "own colour. Ask me to **transcribe** to read them.",
                "images": [{"title": f"{r['count']} lines detected",
                            "data_url": _b64(r["overlay"])}]}

    def _do_transcribe(self, img: np.ndarray) -> dict:
        r = self.pipeline.transcribe(img)
        if len(r["lines"]) > 1:
            body = "\n".join(f"{ln['line']}. {ln['iast']}" for ln in r["lines"])
            text = (f"Here's my reading, line by line (IAST romanisation) 📜:\n\n"
                    f"```\n{body}\n```\n"
                    "_Experimental - palm-leaf transcription is an open research "
                    "problem, so expect imperfections._")
        else:
            text = (f"My reading of this patch (IAST) 📜:\n\n"
                    f"```\n{r['full_text']}\n```\n"
                    "_Experimental output - treat as a starting point for "
                    "scholars, not a final edition._")
        return {"text": text,
                "images": [{"title": "Lines read",
                            "data_url": _b64(r["overlay"])}]}

    def _do_damage(self, img: np.ndarray) -> dict:
        r = self.pipeline.detect_damage(img)
        rows = "\n".join(f"- **{k}**: {v * 100:.2f}% of leaf area"
                         for k, v in r["stats"].items())
        emoji = {"good": "🟢", "fair": "🟡", "poor": "🔴"}[r["condition"]]
        return {"text":
                f"Condition assessment {emoji} **{r['condition'].upper()}** - "
                f"total damage ≈ **{r['total_damage'] * 100:.1f}%** of the "
                f"leaf.\n{rows}\n\n"
                "Overlay: 🔵 holes, 🟢 stains, 🔴 cracks.",
                "images": [{"title": "Damage map",
                            "data_url": _b64(r["overlay"])}]}

    def _do_analyze(self, img: np.ndarray) -> dict:
        r = self.pipeline.analyze(img)
        dmg, seg = r["damage"], r["lines"]
        emoji = {"good": "🟢", "fair": "🟡", "poor": "🔴"}[dmg["condition"]]
        trans_preview = r["transcription"]["full_text"]
        if len(trans_preview) > 300:
            trans_preview = trans_preview[:300] + "…"
        text = (
            "## 📋 Full manuscript analysis\n"
            f"- **Text lines:** {seg['count']}\n"
            f"- **Ink coverage:** {r['denoise']['ink_coverage'] * 100:.1f}%\n"
            f"- **Condition:** {emoji} {dmg['condition']} "
            f"({dmg['total_damage'] * 100:.1f}% damaged - "
            + ", ".join(f"{k} {v * 100:.1f}%" for k, v in dmg["stats"].items())
            + ")\n"
            f"- **Transcription (IAST, experimental):**\n```\n{trans_preview}\n```"
        )
        return {"text": text,
                "images": [
                    {"title": "Extracted text",
                     "data_url": _b64(r["denoise"]["extracted"])},
                    {"title": "Line segmentation",
                     "data_url": _b64(seg["overlay"])},
                    {"title": "Damage map",
                     "data_url": _b64(dmg["overlay"])},
                ]}
