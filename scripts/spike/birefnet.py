"""BiRefNet_HR-matting spike: RGB photo -> alpha matte -> RGBA cutout, per fixture image.

Also writes the cutouts to tests/fixtures/cutouts/ (input of the Direct3D-S2 spike).
"""

import shutil

import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

from scripts.spike._common import CUTOUTS, IMAGES, MODEL_DIR, measure, out_dir, save_results

SIZE = (2048, 2048)  # HR-matting was trained at 2048x2048
# Faint matte noise on busy backgrounds widens Direct3D-S2's crop (alpha > 0) and yields a
# ground plate under the object; zero it.
MIN_ALPHA = 0.1


def main() -> None:
    results: dict = {}
    out = out_dir("birefnet")
    CUTOUTS.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    with measure(results, "load"):
        model = AutoModelForImageSegmentation.from_pretrained(
            str(MODEL_DIR / "BiRefNet_HR-matting"), trust_remote_code=True
        )
        model = model.to("cuda").eval().half()
    tf = transforms.Compose(
        [
            transforms.Resize(SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    for path in sorted(IMAGES.glob("*.jpg")):
        image = Image.open(path).convert("RGB")
        x = tf(image).unsqueeze(0).to("cuda").half()
        with torch.no_grad(), measure(results, f"{path.stem}/matte"):
            alpha = model(x)[-1].sigmoid()[0, 0].float().cpu()
        alpha[alpha < MIN_ALPHA] = 0
        matte = transforms.functional.to_pil_image(alpha).resize(image.size, Image.BILINEAR)
        cutout = image.copy()
        cutout.putalpha(matte)
        cutout.save(out / f"{path.stem}.png")
        shutil.copy(out / f"{path.stem}.png", CUTOUTS / f"{path.stem}.png")
        a = alpha.numpy()
        results[f"{path.stem}/info"] = {
            "fg_fraction": round(float((a > 0.5).mean()), 3),
            "soft_fraction": round(float(((a > 0.05) & (a < 0.95)).mean()), 4),
        }
        print(path.stem, results[f"{path.stem}/info"])
    save_results("birefnet", results)


if __name__ == "__main__":
    main()
