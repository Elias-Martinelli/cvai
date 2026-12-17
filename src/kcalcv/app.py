"""Gradio demo for the presentation: test dishes with reveal, and your own photos."""

import logging
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import torch

from kcalcv import audience, benchmark, data, depth, features, gradcam
from kcalcv.llm import PROMPT, EstimateCache, estimate_photo
from kcalcv.model import VARIANTS, to_input, to_scalars
from kcalcv.own import predict_photo
from kcalcv.train import load_model

logger = logging.getLogger(__name__)

DEMO_DISHES = 100
VARIANT_LABELS = {
    "rgb": "CNN, nur Foto",
    "rgbd": "CNN, Foto + Tiefe",
    "rgb_vol": "CNN, Foto + Volumen",
    "rgbd_vol": "CNN, Foto + Tiefe + Volumen",
}


def overlay(rgb: np.ndarray, result: depth.DepthResult) -> np.ndarray:
    """Green food mask and darkened plate on top of the photo.

    Args:
        rgb: ``uint8`` RGB image.
        result: Depth analysis of the same frame.

    Returns:
        ``uint8`` RGB image.
    """
    out = rgb.astype(np.float32)
    plate_only = result.plate_mask & ~result.food_mask
    out[plate_only] *= 0.6
    out[result.food_mask] = 0.5 * out[result.food_mask] + [0, 127, 0]
    return out.clip(0, 255).astype(np.uint8)


def height_image(result: depth.DepthResult) -> np.ndarray:
    """Food height above the plate as a blue-to-red colour map (0 to 60 mm).

    Args:
        result: Depth analysis.

    Returns:
        ``uint8`` RGB image.
    """
    h = np.clip(np.where(result.food_mask, result.above_plate_mm, 0.0) / 60.0, 0.0, 1.0)
    rgb = np.stack([h, 1.0 - np.abs(2 * h - 1), 1.0 - h], axis=-1)
    rgb[~result.food_mask] = 0.15
    return (rgb * 255).astype(np.uint8)


class Demo:
    """State shared by the callbacks: data paths, predictions, models, LLMs."""

    def __init__(self, root: Path, model_dir: Path, llm_cache: Path, providers: list[str]) -> None:
        """Load test predictions, the RGB model and the LLM estimators.

        Args:
            root: Nutrition5k root.
            model_dir: Holds ``<variant>.pt`` and ``<variant>_test.csv``.
            llm_cache: JSONL answer cache.
            providers: LLM providers to query (may be empty).
        """
        from kcalcv.cli import _estimators  # avoid an import cycle with the CLI module

        self.root = root
        self.meta = data.load_metadata(root)
        self.dishes = benchmark.test_sample(root, DEMO_DISHES)
        self.preds = {
            v: pd.read_csv(model_dir / f"{v}_test.csv").set_index("dish_id")
            for v in VARIANTS
            if (model_dir / f"{v}_test.csv").exists()
        }
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rgb_ckpt = model_dir / "rgb.pt"
        self.rgb_model = load_model(rgb_ckpt, self.device) if rgb_ckpt.exists() else None
        self.estimators = _estimators(providers)
        self.cache = EstimateCache(llm_cache)
        self.board = audience.Board()

    def _llm_lines(self, photo: Path) -> list[str]:
        lines = []
        for provider, (model_id, call) in self.estimators.items():
            est = estimate_photo(photo, provider, model_id, call, self.cache)
            lines.append(f"| {provider} ({model_id}) | **{est.kcal:.0f} kcal** | {est.dish} |")
        return lines

    def _cam(self, rgb: np.ndarray) -> np.ndarray | None:
        """Grad-CAM of the photo-only CNN, drawn over the model-sized photo."""
        if self.rgb_model is None:
            return None
        small = features.resize_rgb(rgb)
        cfg = self.rgb_model.config
        zeros = np.zeros(1, dtype=np.float32)
        x = to_input(small[None], None, cfg).to(self.device)
        cam = gradcam.grad_cam(self.rgb_model, x, to_scalars(zeros, zeros, cfg).to(self.device))
        return gradcam.overlay_cam(small, cam)

    def show_dish(
        self, dish_id: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, str, str]:
        """Photo, segmentation, height map, Grad-CAM and the hidden estimates of a dish."""
        folder = data.overhead_dir(self.root, dish_id)
        rgb = data.load_rgb(folder / "rgb.png")
        result = depth.analyse(data.load_depth(folder / "depth_raw.png"), rgb)
        lines = ["| Schätzer | Kalorien | Erkannt |", "|---|---:|---|"]
        for variant, preds in self.preds.items():
            if dish_id in preds.index:
                kcal = preds.loc[dish_id, "kcal_pred"]
                lines.append(f"| {VARIANT_LABELS[variant]} | **{kcal:.0f} kcal** | |")
        lines += self._llm_lines(folder / "rgb.png")
        info = (
            f"Volumen aus Tiefenbild: **{result.volume_ml:.0f} ml**, "
            f"Essensfläche {result.food_mask.mean():.0%}"
        )
        text = "\n".join(lines) + "\n\n" + info
        return rgb, overlay(rgb, result), height_image(result), self._cam(rgb), text, ""

    def reveal(self, dish_id: str) -> str:
        """Measured truth of a test dish."""
        row = self.meta.loc[dish_id]
        return f"### Gemessen: {row.kcal:.0f} kcal, {row.mass_g:.0f} g\n{row.ingredients}"

    def random_dish(self) -> str:
        """A random dish id from the demo subset."""
        return str(np.random.default_rng().choice(self.dishes))

    def own_photo(
        self,
        path: str | None,
        true_kcal: float | None,
        chatbot: str | None = None,
        chatbot_kcal: float | None = None,
    ) -> tuple[str, np.ndarray | None]:
        """Estimate an uploaded or webcam photo; also return the Grad-CAM image.

        If the student typed in their own chatbot's answer, it is shown next to the CNN and
        added to the audience board (numbers only).
        """
        if not path:
            return "Bitte zuerst ein Foto hochladen.", None
        photo = Path(path)
        lines = ["| Schätzer | Kalorien | Erkannt |", "|---|---:|---|"]
        cnn_kcal = None
        if self.rgb_model is not None:
            cnn_kcal, _ = predict_photo(self.rgb_model, photo, self.device)
            lines.append(f"| {VARIANT_LABELS['rgb']} | **{cnn_kcal:.0f} kcal** | |")
        lines += self._llm_lines(photo)
        if chatbot and chatbot_kcal and chatbot_kcal > 0:
            lines.append(f"| Dein {chatbot} | **{chatbot_kcal:.0f} kcal** | |")
            if cnn_kcal is not None:
                sub = audience.Submission(chatbot, float(chatbot_kcal), cnn_kcal)
                self.board.add(audience.photo_key(photo), sub)
        if true_kcal:
            lines.append(f"\n**Gewogen: {true_kcal:.0f} kcal**")
        return "\n".join(lines), self._cam(data.load_rgb(photo))


def build(demo: Demo) -> gr.Blocks:
    """Assemble the Gradio interface.

    Args:
        demo: Loaded state.

    Returns:
        The Blocks app.
    """
    with gr.Blocks(title="Kalorien aus Fotos") as ui:
        gr.Markdown("# Wie viele Kalorien sind auf dem Teller?")
        with gr.Tab("Testgericht (Nutrition5k)"):
            with gr.Row():
                dish = gr.Dropdown(demo.dishes, value=demo.dishes[0], label="Gericht")
                rnd = gr.Button("Zufälliges Gericht")
            with gr.Row():
                photo = gr.Image(label="Foto von oben")
                seg = gr.Image(label="Segmentierung (grün = Essen)")
                height = gr.Image(label="Höhe über dem Teller")
                cam = gr.Image(label="Grad-CAM: wohin schaut das CNN?")
            show = gr.Button("Schätzen", variant="primary")
            estimates = gr.Markdown()
            reveal = gr.Button("Auflösen")
            truth = gr.Markdown()
            rnd.click(demo.random_dish, outputs=dish)
            show.click(
                demo.show_dish, inputs=dish, outputs=[photo, seg, height, cam, estimates, truth]
            )
            reveal.click(demo.reveal, inputs=dish, outputs=truth)
        with gr.Tab("Eigenes Foto"):
            gr.Markdown(
                "1. Teller **senkrecht von oben** fotografieren, ganzer Teller im Bild. "
                "Auf dem Handy öffnet «Upload» direkt die Kamera.\n"
                "2. Dasselbe Foto mit diesem Prompt in **deinen** ChatGPT, Claude, Gemini "
                "oder DeepSeek geben und die kcal-Zahl unten eintragen.\n"
                "3. «Schätzen» drücken: CNN gegen deinen Chatbot."
            )
            gr.Textbox(value=PROMPT, label="Prompt für deinen Chatbot", lines=4, buttons=["copy"])
            upload = gr.Image(
                type="filepath", sources=["upload", "webcam", "clipboard"], label="Foto"
            )
            with gr.Row():
                chatbot = gr.Dropdown(
                    list(audience.CHATBOTS), value="ChatGPT", label="Dein Chatbot"
                )
                chatbot_kcal = gr.Number(label="kcal laut deinem Chatbot (optional)")
                weighed = gr.Number(label="Gewogene kcal (optional)")
            go = gr.Button("Schätzen", variant="primary")
            with gr.Row():
                own_out = gr.Markdown()
                own_cam = gr.Image(label="Grad-CAM: wohin schaut das CNN?")
            go.click(
                demo.own_photo,
                inputs=[upload, weighed, chatbot, chatbot_kcal],
                outputs=[own_out, own_cam],
            )
        with gr.Tab("Publikum"):
            gr.Markdown(
                "Alle eingetragenen Chatbot-Antworten gegen das CNN. Es werden nur Zahlen "
                "gespeichert, keine Fotos, und nur bis die Demo beendet wird."
            )
            refresh = gr.Button("Aktualisieren", variant="primary")
            board_md = gr.Markdown()
            refresh.click(demo.board.summary, outputs=board_md)
    return ui


def launch(root: Path, model_dir: Path, llm_cache: Path, providers: list[str], share: bool) -> None:
    """Start the demo server (http://127.0.0.1:7860).

    Args:
        root: Nutrition5k root.
        model_dir: Trained models and test predictions.
        llm_cache: JSONL answer cache.
        providers: LLM providers to query.
        share: Create a public Gradio link (off by default).
    """
    build(Demo(root, model_dir, llm_cache, providers)).launch(share=share)
