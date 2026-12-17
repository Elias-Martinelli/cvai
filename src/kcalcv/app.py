"""Gradio demo for the presentation: test dishes with reveal, and your own photos."""

import base64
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
LOGO_PATH = Path(__file__).parent / "assets" / "cookie-logo.png"
VARIANT_LABELS = {
    "rgb": "cookie-1 Nano (RGB, nur Foto)",
    "rgbd": "cookie-1 Pro (RGB + Tiefe)",
    "rgb_vol": "cookie-1 Flash (RGB + Volumen)",
    "rgbd_vol": "cookie-1 Ultra (RGB + Tiefe + Volumen)",
}

COOKIE_CSS = """
:root, .dark, body, .gradio-container {
    --body-background-fill: #000000 !important;
    --background-fill-primary: #05070a !important;
    --background-fill-secondary: #0a0d12 !important;
    --border-color-primary: rgba(255, 255, 255, 0.10) !important;
    --border-color-accent: rgba(255, 255, 255, 0.24) !important;
    --block-background-fill: transparent !important;
    --block-border-color: rgba(255, 255, 255, 0.08) !important;
    --block-label-background-fill: rgba(0, 0, 0, 0.72) !important;
    --block-label-text-color: #9ca3af !important;
    --block-title-text-color: #9ca3af !important;
    --body-text-color: #f4f5f7 !important;
    --body-text-color-subdued: #8f95a0 !important;
    --input-background-fill: #090b0f !important;
    --input-border-color: rgba(255, 255, 255, 0.12) !important;
    --button-primary-background-fill: #f4f5f7 !important;
    --button-primary-background-fill-hover: #ffffff !important;
    --button-primary-text-color: #050608 !important;
    --button-primary-border-color: #f4f5f7 !important;
    --button-secondary-background-fill: transparent !important;
    --button-secondary-background-fill-hover: rgba(255, 255, 255, 0.07) !important;
    --button-secondary-text-color: #e5e7eb !important;
    --button-secondary-border-color: rgba(255, 255, 255, 0.16) !important;
    --color-accent: #f4f5f7 !important;
    --color-accent-soft: rgba(255, 255, 255, 0.08) !important;
    --font: "General Sans", "Helvetica Neue", -apple-system, BlinkMacSystemFont, sans-serif !important;
}

body {
    background-color: #000000 !important;
    background-image:
        radial-gradient(ellipse 46% 38% at 0% 0%, rgba(28, 86, 138, 0.24), transparent 72%),
        radial-gradient(1px 1px at 14% 22%, rgba(255,255,255,0.45), transparent),
        radial-gradient(1px 1px at 29% 68%, rgba(255,255,255,0.32), transparent),
        radial-gradient(1.2px 1.2px at 47% 14%, rgba(255,255,255,0.40), transparent),
        radial-gradient(1px 1px at 63% 79%, rgba(255,255,255,0.28), transparent),
        radial-gradient(1.2px 1.2px at 78% 31%, rgba(255,255,255,0.38), transparent),
        radial-gradient(1px 1px at 89% 62%, rgba(255,255,255,0.30), transparent),
        radial-gradient(1px 1px at 22% 88%, rgba(255,255,255,0.25), transparent),
        radial-gradient(1px 1px at 94% 16%, rgba(255,255,255,0.36), transparent) !important;
    background-attachment: fixed !important;
}

.gradio-container {
    background: transparent !important;
    max-width: 1360px !important;
    margin: 0 auto !important;
    padding: 28px 32px 48px !important;
}

.cookie-hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 6px 0 26px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.09);
    margin-bottom: 22px;
}
.cookie-brand {
    display: flex;
    align-items: center;
    gap: 14px;
}
.cookie-brand img {
    height: 34px;
    width: auto;
    display: block;
}
.cookie-brand-name {
    font-size: 24px;
    font-weight: 400;
    letter-spacing: -0.02em;
    color: #f8fafc;
}
.cookie-tagline {
    font-size: 14px;
    color: #8f95a0;
    letter-spacing: 0.02em;
}

/* Tabs: minimalist hairline underline, no orange */
.tab-nav, .tabs > .tab-nav {
    border-bottom: 1px solid rgba(255, 255, 255, 0.10) !important;
    gap: 24px !important;
    margin-bottom: 22px !important;
}
.tab-nav button {
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    color: #8f95a0 !important;
    font-weight: 400 !important;
    font-size: 15px !important;
    padding: 10px 2px !important;
    transition: color 0.15s ease, border-color 0.15s ease !important;
}
.tab-nav button.selected {
    color: #ffffff !important;
    border-bottom: 2px solid #ffffff !important;
}

/* Remove boxy frames on panels */
.block, .form, .panel {
    background: transparent !important;
    box-shadow: none !important;
}
.image-container, .gr-image {
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 10px !important;
    background: rgba(8, 10, 14, 0.65) !important;
}

/* Buttons: crisp monochrome pill/rounded style */
button.primary {
    border-radius: 999px !important;
    font-weight: 500 !important;
    letter-spacing: -0.01em !important;
    padding: 11px 26px !important;
}
button.secondary {
    border-radius: 999px !important;
    font-weight: 400 !important;
    padding: 11px 22px !important;
}

/* Minimalist borderless-feeling tables */
.prose table {
    width: 100% !important;
    border-collapse: collapse !important;
    margin-top: 12px !important;
    background: transparent !important;
}
.prose th, .prose td {
    border: none !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.09) !important;
    padding: 12px 14px !important;
    background: transparent !important;
}
.prose th {
    color: #8f95a0 !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}
.prose td {
    color: #f4f5f7 !important;
    font-size: 15px !important;
}
footer { display: none !important; }
"""


def _header_html() -> str:
    if LOGO_PATH.exists():
        b64 = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
        img = f'<img src="data:image/png;base64,{b64}" alt="cookie-1" />'
    else:
        img = ""
    return (
        '<div class="cookie-hero">'
        f'<div class="cookie-brand">{img}<span class="cookie-brand-name">cookie-1</span></div>'
        '<div class="cookie-tagline">the first multi-menu calorie model</div>'
        "</div>"
    )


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
            lines.append(
                f"| {provider} ({model_id}) | **{est.kcal:.0f} kcal** | {est.mass_g:.0f} g | {est.dish} |"
            )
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
        has_llms = bool(self.estimators)
        if has_llms:
            lines = ["| Schätzer | Kalorien | Masse | Erkannt (LLM) |", "|---|---:|---:|---|"]
        else:
            lines = ["| Schätzer | Kalorien | Masse |", "|---|---:|---:|"]
        for variant, preds in self.preds.items():
            if dish_id in preds.index:
                kcal = preds.loc[dish_id, "kcal_pred"]
                mass = preds.loc[dish_id, "mass_pred"] if "mass_pred" in preds.columns else None
                mass_s = f"{mass:.0f} g" if mass is not None else "—"
                if has_llms:
                    lines.append(f"| {VARIANT_LABELS[variant]} | **{kcal:.0f} kcal** | {mass_s} | — |")
                else:
                    lines.append(f"| {VARIANT_LABELS[variant]} | **{kcal:.0f} kcal** | {mass_s} |")
        if has_llms:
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
        has_llms = bool(self.estimators)
        if has_llms:
            lines = ["| Schätzer | Kalorien | Masse | Erkannt (LLM) |", "|---|---:|---:|---|"]
        else:
            lines = ["| Schätzer | Kalorien | Masse |", "|---|---:|---:|"]
        cnn_kcal = None
        if self.rgb_model is not None:
            cnn_kcal, cnn_mass = predict_photo(self.rgb_model, photo, self.device)
            if has_llms:
                lines.append(
                    f"| {VARIANT_LABELS['rgb']} | **{cnn_kcal:.0f} kcal** | {cnn_mass:.0f} g | — |"
                )
            else:
                lines.append(
                    f"| {VARIANT_LABELS['rgb']} | **{cnn_kcal:.0f} kcal** | {cnn_mass:.0f} g |"
                )
        if has_llms:
            lines += self._llm_lines(photo)
        if chatbot and chatbot_kcal and chatbot_kcal > 0:
            if has_llms:
                lines.append(f"| Dein {chatbot} | **{chatbot_kcal:.0f} kcal** | — | — |")
            else:
                lines.append(f"| Dein {chatbot} | **{chatbot_kcal:.0f} kcal** | — |")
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
    with gr.Blocks(title="cookie-1 · Kalorien aus Fotos") as ui:
        gr.HTML(_header_html())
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
    theme = gr.themes.Monochrome(
        neutral_hue="zinc",
        font=["General Sans", "Helvetica Neue", "ui-sans-serif", "system-ui", "sans-serif"],
    )
    build(Demo(root, model_dir, llm_cache, providers)).launch(
        share=share, theme=theme, css=COOKIE_CSS
    )
