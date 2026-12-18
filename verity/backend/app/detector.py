"""
Community Forensics ViT-S/16 (384 px) wrapper. Returns RAW LOGITS.
Preprocessing copies the authors' test-time pipeline (JeongsooP/Community-Forensics):
resize short side to 440 -> centre-crop 384 -> ImageNet normalisation.
Higher logit = more likely AI-generated.
"""
import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms

REPO_ID = "OwensLab/commfor-model-384"
REVISION = "6076002bf0d9dd37537f965ee2f06f826c333b61"  # pinned for reproducibility
ARCH = "vit_small_patch16_384.augreg_in21k_ft_in1k"

_TRANSFORM = transforms.Compose([
    transforms.Resize(440),
    transforms.CenterCrop(384),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _find_weights(weights_path=None) -> str:
    if weights_path:
        return str(weights_path)
    from huggingface_hub import hf_hub_download, list_repo_files
    try:
        return hf_hub_download(REPO_ID, "model.safetensors", revision=REVISION)
    except Exception:
        files = [f for f in list_repo_files(REPO_ID, revision=REVISION) if f.endswith(".safetensors")]
        if not files:
            raise
        return hf_hub_download(REPO_ID, files[0], revision=REVISION)


class Detector:
    name = "Community Forensics ViT-S/16 (384)"

    def __init__(self, device=None, weights_path=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # pretrained=False: we load the forensic weights ourselves (no ImageNet download)
        model = timm.create_model(ARCH, pretrained=False, num_classes=1)
        path = _find_weights(weights_path)
        if str(path).endswith(".safetensors"):
            from safetensors.torch import load_file
            state = load_file(path)
        else:
            state = torch.load(path, map_location="cpu")
            state = state.get("model", state) if isinstance(state, dict) else state
        state = {k.removeprefix("vit."): v for k, v in state.items()}  # authors store the ViT under "vit."
        res = model.load_state_dict(state, strict=False)
        if res.missing_keys or res.unexpected_keys:
            raise RuntimeError(f"Weight mismatch. missing={res.missing_keys[:5]} unexpected={res.unexpected_keys[:5]}")
        self.model = model.eval().to(self.device)

    @torch.inference_mode()
    def logits(self, images):
        batch = torch.stack([_TRANSFORM(i.convert("RGB")) for i in images]).to(self.device)
        return np.atleast_1d(self.model(batch).squeeze(-1).float().cpu().numpy())
