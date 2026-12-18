"""
Metadata evidence. Shown to the user but NEVER multiplied into the probability:
we have no validated likelihood for it, and it is correlated with the pixels
(e.g. a platform that strips EXIF also recompresses the image).
"""
import hashlib
import re

from PIL import Image

AI_SOFTWARE = re.compile(
    r"stable.?diffusion|midjourney|dall.?e|firefly|comfyui|automatic1111|invokeai|novelai|"
    r"flux|openai|imagen|gemini|leonardo|ideogram|sora", re.I)
GEN_KEYS = {"parameters", "prompt", "workflow", "invokeai_metadata", "sd-metadata", "dream", "comment"}
EXIF_FIELDS = {271: "camera_make", 272: "camera_model", 305: "software", 306: "datetime"}


def extract(img: Image.Image, raw: bytes) -> dict:
    exif = {}
    gps = False
    try:
        ex = img.getexif()
        for tag, name in EXIF_FIELDS.items():
            v = ex.get(tag)
            if v:
                exif[name] = str(v).strip("\x00 ")[:80]
        sub = ex.get_ifd(0x8769) if hasattr(ex, "get_ifd") else {}
        if sub.get(36867):
            exif["datetime_original"] = str(sub[36867])
        if sub.get(42036):
            exif["lens"] = str(sub[42036])[:80]
        gps = 34853 in ex
        n_tags = len(ex)
    except Exception:
        n_tags = 0

    info_keys = [str(k) for k in (img.info or {}).keys() if isinstance(k, str)]
    gen_hits = [k for k in info_keys if k.lower() in GEN_KEYS]
    soft = exif.get("software", "") + " " + " ".join(str(img.info.get(k, ""))[:200] for k in gen_hits)
    ai_text = sorted({m.group(0).lower() for m in AI_SOFTWARE.finditer(soft)})
    c2pa = b"c2pa" in raw[:200000] or b"jumb" in raw[:200000]

    notes = []
    if not exif:
        notes.append("No camera EXIF found. This is common for real photos that were shared through "
                     "messaging apps or social media, so it proves nothing on its own.")
    if gen_hits:
        notes.append("Text fields that generation tools often write were found. They can be copied or edited, "
                     "so treat them as a lead, not proof.")
    if c2pa:
        notes.append("Bytes that look like a Content Credentials (C2PA) block were found. VERITY does not "
                     "verify signatures; use a C2PA verifier to check them.")
    if exif and not gen_hits:
        notes.append("EXIF can be added or edited by anyone, so its presence does not prove a camera took the image.")

    return {"exif_present": bool(exif), "exif": exif, "exif_tag_count": n_tags,
            "gps_present": bool(gps), "text_fields": info_keys[:12], "generation_fields": gen_hits,
            "ai_software_mentions": ai_text, "c2pa_marker": bool(c2pa), "notes": notes}


def facts(img: Image.Image, raw: bytes) -> dict:
    w, h = img.size
    return {"width": w, "height": h, "megapixels": round(w * h / 1e6, 2), "format": img.format,
            "mode": img.mode, "size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
