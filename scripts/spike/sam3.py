"""SAM 3 spike: text prompt, then a point prompt at the detected box centre, per fixture image."""

import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

from scripts.spike._common import IMAGES, MODEL_DIR, measure, out_dir, save_results

PROMPTS = {"mug.jpg": "mug", "toy_car.jpg": "toy car", "rubber_duck.jpg": "rubber duck"}


def main() -> None:
    results: dict = {}
    out = out_dir("sam3")
    with measure(results, "load"):
        model = build_sam3_image_model(
            checkpoint_path=str(MODEL_DIR / "sam3/sam3.pt"),
            load_from_HF=False,
            enable_inst_interactivity=True,
        )
        processor = Sam3Processor(model)

    for name, prompt in PROMPTS.items():
        image = Image.open(IMAGES / name).convert("RGB")
        stem = name.split(".")[0]
        with torch.autocast("cuda", dtype=torch.bfloat16), measure(results, f"{stem}/text"):
            state = processor.set_image(image)
            r = processor.set_text_prompt(state=state, prompt=prompt)
        scores = r["scores"].float().cpu().numpy()
        assert len(scores), f"no '{prompt}' found in {name}"
        best = int(scores.argmax())
        mask = r["masks"][best, 0].cpu().numpy()
        Image.fromarray(mask.astype(np.uint8) * 255).save(out / f"{stem}_text.png")

        x0, y0, x1, y1 = r["boxes"][best].float().cpu().numpy()
        point = np.array([[(x0 + x1) / 2, (y0 + y1) / 2]])
        with torch.autocast("cuda", dtype=torch.bfloat16), measure(results, f"{stem}/point"):
            masks, pscores, _ = model.predict_inst(
                state, point_coords=point, point_labels=np.array([1]), multimask_output=True
            )
        pmask = masks[int(np.argmax(pscores))]
        Image.fromarray(pmask.astype(np.uint8) * 255).save(out / f"{stem}_point.png")
        iou = (mask & (pmask > 0)).sum() / max((mask | (pmask > 0)).sum(), 1)
        results[f"{stem}/info"] = {
            "n_detections": len(scores),
            "best_score": round(float(scores[best]), 3),
            "text_vs_point_iou": round(float(iou), 3),
            "mask_shape": list(mask.shape),
        }
        print(stem, results[f"{stem}/info"])
    save_results("sam3", results)


if __name__ == "__main__":
    main()
