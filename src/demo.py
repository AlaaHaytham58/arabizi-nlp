"""Interactive Working Demo for Egyptian Arabizi -> Egyptian Arabic (Deliverable #4).

Loads one or more checkpoints ONCE into GPU/CPU memory and serves an interactive
Gradio web interface (or terminal CLI fallback via --cli) using the exact same
bidirectional L2R+R2L decoding and official FAQ post-processing as src/predict.py.

Colab example (with public shareable link for TA discussion):
  !pip install -q gradio rapidfuzz
  !python -X utf8 src/demo.py \
      --checkpoints \
          /content/drive/MyDrive/arabizi_nlp/models/char_transformer_full_modern_512_ep8_avg3.pt \
          /content/drive/MyDrive/arabizi_nlp/models/char_transformer_full_diff_conformer_512_best.pt \
      --r2l-checkpoints \
          /content/drive/MyDrive/arabizi_nlp/models/char_transformer_full_frontier_512_r2l_best.pt \
      --weights 1.0 0.5 --r2l-weights 1.5 --beam-size 5 --share
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Sequence

import torch

try:
    from char_transformer import load_checkpoint, translate_sentences
    from ensemble_decode import _default_amp_dtype, translate_ensemble
    from predict import apply_faq_postprocess
except ImportError:
    from src.char_transformer import load_checkpoint, translate_sentences
    from src.ensemble_decode import _default_amp_dtype, translate_ensemble
    from src.predict import apply_faq_postprocess


EXAMPLE_INPUTS = [
    ["ana 3ayza aroo7 el gam3a"],
    ["enta 3amel eh?"],
    ["ana mesh fahma el mawdoo3"],
    ["momken tes3edny?"],
    ["el-sa3a 4:59, 50% men el-nas fe 2026!\nah, tab; enta fein?"],
]


class ArabiziDemoEngine:
    """Keeps loaded model checkpoint(s) warm in memory for instant interactive decoding."""

    def __init__(
        self,
        checkpoints: Sequence[str | Path],
        r2l_checkpoints: Sequence[str | Path] = (),
        weights: Sequence[float] | None = None,
        r2l_weights: Sequence[float] | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        if not checkpoints and not r2l_checkpoints:
            raise ValueError("Pass at least one checkpoint via --checkpoints or --r2l-checkpoints.")

        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )
        self.amp_dtype = _default_amp_dtype(self.device)

        l2r_w = [1.0] * len(checkpoints) if weights is None else [float(w) for w in weights]
        r2l_w = [1.0] * len(r2l_checkpoints) if r2l_weights is None else [float(w) for w in r2l_weights]
        if len(l2r_w) != len(checkpoints):
            raise ValueError(f"--weights length ({len(l2r_w)}) != --checkpoints ({len(checkpoints)}).")
        if len(r2l_w) != len(r2l_checkpoints):
            raise ValueError(f"--r2l-weights length ({len(r2l_w)}) != --r2l-checkpoints ({len(r2l_checkpoints)}).")

        self.l2r_bundle = []
        self.r2l_bundle = []
        self.loaded_names: list[str] = []

        for p, w in zip(checkpoints, l2r_w):
            m, sv, tv, _ = load_checkpoint(p, device=self.device)
            is_rev = bool(getattr(m, "reverse_target", False))
            (self.r2l_bundle if is_rev else self.l2r_bundle).append((m, sv, tv, w))
            self.loaded_names.append(f"{Path(p).name} ({m.arch}, {'R2L' if is_rev else 'L2R'}, w={w})")
        for p, w in zip(r2l_checkpoints, r2l_w):
            m, sv, tv, _ = load_checkpoint(p, device=self.device)
            self.r2l_bundle.append((m, sv, tv, w))
            self.loaded_names.append(f"{Path(p).name} ({m.arch}, R2L, w={w})")

    def translate(
        self,
        text: str,
        beam_size: int = 5,
        faq_postprocess: bool = True,
        use_mbr: bool = False,
    ) -> tuple[str, str]:
        raw = ("" if text is None else str(text)).replace("\r\n", "\n").replace("\r", "\n")
        if not raw.strip():
            return "", "Enter a Franco sentence above."

        t0 = time.time()
        beam = max(1, int(beam_size))
        if len(self.l2r_bundle) == 1 and not self.r2l_bundle and not use_mbr:
            m, sv, tv, _ = self.l2r_bundle[0]
            pred = translate_sentences(
                m,
                sv,
                tv,
                [raw],
                beam_size=beam,
                batch_size=1,
                apply_clean=True,
                pass_through_arabic=True,
                preserve_newlines=True,
                show_progress=False,
                device=self.device,
                amp_dtype=self.amp_dtype,
            )[0]
        else:
            pred = translate_ensemble(
                self.l2r_bundle,
                [raw],
                r2l_bundle=self.r2l_bundle,
                beam_size=beam,
                batch_size=1,
                apply_clean=True,
                pass_through_arabic=True,
                preserve_newlines=True,
                use_mbr=use_mbr,
                show_progress=False,
                device=self.device,
                amp_dtype=self.amp_dtype,
            )[0]

        if faq_postprocess:
            pred = apply_faq_postprocess(pred, raw_franco=raw)
        elapsed_ms = (time.time() - t0) * 1000.0
        n_models = len(self.l2r_bundle) + len(self.r2l_bundle)
        status = f"Decoded in {elapsed_ms:.0f} ms on {self.device} | {n_models} model(s) | beam={beam}"
        return pred, status


def run_cli_demo(engine: ArabiziDemoEngine, beam_size: int, faq_pp: bool) -> None:
    print(f"Loaded on {engine.device}: {', '.join(engine.loaded_names)}")
    print("Interactive Arabizi -> Arabic Demo (type 'quit' to exit)\n")
    while True:
        try:
            line = input("Franco > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting demo.")
            break
        if not line or line.lower() in {"quit", "exit"}:
            break
        pred, status = engine.translate(line, beam_size=beam_size, faq_postprocess=faq_pp)
        print(f"Arabic > {pred}")
        print(f"         [{status}]\n")


def run_gradio_demo(engine: ArabiziDemoEngine, args: argparse.Namespace) -> None:
    try:
        import gradio as gr
    except ImportError as exc:
        raise SystemExit(
            "Gradio is not installed. Run `pip install gradio` or pass `--cli` for terminal mode."
        ) from exc

    model_summary = " + ".join(engine.loaded_names)
    css = ".rtl-box textarea { direction: rtl; text-align: right; font-size: 18px !important; }"

    with gr.Blocks(title="Egyptian Arabizi to Arabic Transliterator", css=css) as demo:
        gr.Markdown(
            f"# Egyptian Arabizi (Franco) → Egyptian Arabic\n"
            f"**Active system ({engine.device}):** `{model_summary}`"
        )
        with gr.Row():
            inp = gr.Textbox(
                label="Egyptian Arabizi (Franco) Input",
                placeholder="Type Franco here, e.g. ana 3ayza aroo7 el gam3a",
                lines=4,
            )
            out = gr.Textbox(
                label="Egyptian Arabic Output",
                lines=4,
                elem_classes=["rtl-box"],
                interactive=False,
            )
        with gr.Row():
            beam_slider = gr.Slider(1, 5, value=args.beam_size, step=1, label="Beam Size")
            faq_chk = gr.Checkbox(value=not args.no_faq_postprocess, label="Apply FAQ Rules (٠-٩, ٪ ؟ ، ؛)")
            btn = gr.Button("Transliterate", variant="primary")
        status_box = gr.Markdown("")

        def _predict_ui(text: str, beam: int, faq: bool) -> tuple[str, str]:
            return engine.translate(text, beam_size=beam, faq_postprocess=faq, use_mbr=args.mbr)

        btn.click(_predict_ui, inputs=[inp, beam_slider, faq_chk], outputs=[out, status_box])
        inp.submit(_predict_ui, inputs=[inp, beam_slider, faq_chk], outputs=[out, status_box])
        gr.Examples(examples=EXAMPLE_INPUTS, inputs=[inp], label="Sample Egyptian Arabizi Inputs")

    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Interactive Working Demo for Arabizi -> Egyptian Arabic.")
    ap.add_argument("--checkpoints", nargs="*", default=[], help="L2R checkpoint .pt path(s).")
    ap.add_argument("--r2l-checkpoints", nargs="*", default=[], help="Optional R2L checkpoint .pt path(s).")
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--r2l-weights", nargs="*", type=float, default=None)
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--mbr", action="store_true", help="Enable CER-MBR selection.")
    ap.add_argument("--no-faq-postprocess", action="store_true", help="Disable FAQ Q5/Q6 post-processing.")
    ap.add_argument("--cli", action="store_true", help="Run interactive terminal demo instead of Gradio.")
    ap.add_argument("--share", action="store_true", help="Create a public Gradio link (useful on Colab).")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    engine = ArabiziDemoEngine(
        checkpoints=args.checkpoints,
        r2l_checkpoints=args.r2l_checkpoints,
        weights=args.weights,
        r2l_weights=args.r2l_weights,
    )
    if args.cli:
        run_cli_demo(engine, beam_size=args.beam_size, faq_pp=not args.no_faq_postprocess)
    else:
        run_gradio_demo(engine, args)


if __name__ == "__main__":
    main()
