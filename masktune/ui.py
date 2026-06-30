import gradio as gr

from .config import DEFAULT_DURATION_SECONDS, GENRE_PROMPTS, MAX_SECONDS, MIN_SECONDS
from .pipeline import genre_workflow, reference_guided_workflow, save_human_rating


CSS = """
.gradio-container {
    max-width: 1180px !important;
}
#title {
    text-align: center;
    margin-bottom: 0.2rem;
}
.subtitle {
    text-align: center;
    opacity: 0.78;
}
"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(css=CSS, theme=gr.themes.Soft(primary_hue="violet", neutral_hue="slate")) as demo:
        gr.Markdown(
            """
            <h1 id="title">MaskTune</h1>
            <p class="subtitle">
            Melody-Conditioned Audio Generation using MusicGen, EnCodec-based AudioCraft representations,
            mixed-precision inference, and reference-guided audio evaluation.
            </p>
            """
        )

        with gr.Accordion("System Details", open=False):
            gr.Markdown(
                """
                **Core capabilities**
                - Reference-guided audio conversion
                - Prompt-driven genre manipulation
                - Melody-conditioned MusicGen generation
                - EnCodec-based AudioCraft neural audio representation
                - FFmpeg/PyDub audio conversion and preprocessing
                - Mixed-precision PyTorch inference on CUDA
                - Evaluation using tempo, spectral, chroma, timbral, and SNR metrics
                """
            )

        with gr.Tab("Reference-Guided Audio Conversion"):
            with gr.Row():
                with gr.Column():
                    ref_source_upload = gr.Audio(label="Source Audio Upload", type="filepath")
                    ref_source_url = gr.Textbox(label="Source YouTube URL")

                with gr.Column():
                    reference_upload = gr.Audio(label="Reference Audio Upload", type="filepath")
                    reference_url = gr.Textbox(label="Reference YouTube URL")

            ref_prompt = gr.Textbox(
                label="Additional Prompt",
                lines=3,
                placeholder="Example: cinematic orchestral cover, keep the original structure, no added motifs",
            )

            with gr.Row():
                ref_duration = gr.Slider(
                    MIN_SECONDS,
                    MAX_SECONDS,
                    value=DEFAULT_DURATION_SECONDS,
                    step=1,
                    label=f"Duration ({MIN_SECONDS}-{MAX_SECONDS}s)",
                )
                ref_wet = gr.Slider(0.0, 1.0, value=0.85, step=0.05, label="Transformation Strength")

            with gr.Accordion("Generation Controls", open=False):
                with gr.Row():
                    ref_temp = gr.Slider(0.1, 2.0, value=1.0, step=0.05, label="Temperature")
                    ref_topk = gr.Slider(50, 500, value=100, step=10, label="Top-k")
                    ref_cfg = gr.Slider(1.0, 8.0, value=3.0, step=0.25, label="CFG Prompt Strength")

            ref_button = gr.Button("Generate Reference-Guided Output", variant="primary")

            with gr.Row():
                ref_final = gr.Audio(label="Final Blended Output", type="filepath")
                ref_raw = gr.Audio(label="Raw Generated Output", type="filepath")

            ref_prompt_output = gr.Textbox(label="Generated Prompt", lines=5)
            ref_metrics = gr.Textbox(label="Evaluation + Latency Metrics", lines=14)

            ref_button.click(
                fn=reference_guided_workflow,
                inputs=[
                    ref_source_upload,
                    ref_source_url,
                    reference_upload,
                    reference_url,
                    ref_prompt,
                    ref_duration,
                    ref_wet,
                    ref_temp,
                    ref_topk,
                    ref_cfg,
                ],
                outputs=[ref_final, ref_raw, ref_prompt_output, ref_metrics],
            )

        with gr.Tab("Prompt-Driven Genre Manipulation"):
            with gr.Row():
                with gr.Column():
                    genre_source_upload = gr.Audio(label="Source Audio Upload", type="filepath")
                    genre_source_url = gr.Textbox(label="Source YouTube URL")

                with gr.Column():
                    genre = gr.Dropdown(
                        choices=list(GENRE_PROMPTS.keys()),
                        value="Chiptune",
                        label="Target Genre",
                    )
                    genre_prompt = gr.Textbox(
                        label="Custom Prompt",
                        lines=5,
                        placeholder="Example: orchestral, no vocals, keep the hook and avoid adding new sections",
                    )

            with gr.Row():
                genre_duration = gr.Slider(
                    MIN_SECONDS,
                    MAX_SECONDS,
                    value=DEFAULT_DURATION_SECONDS,
                    step=1,
                    label=f"Duration ({MIN_SECONDS}-{MAX_SECONDS}s)",
                )
                genre_wet = gr.Slider(0.0, 1.0, value=0.9, step=0.05, label="Transformation Strength")

            with gr.Accordion("Generation Controls", open=False):
                with gr.Row():
                    genre_temp = gr.Slider(0.1, 2.0, value=1.0, step=0.05, label="Temperature")
                    genre_topk = gr.Slider(50, 500, value=100, step=10, label="Top-k")
                    genre_cfg = gr.Slider(1.0, 8.0, value=3.0, step=0.25, label="CFG Prompt Strength")

            genre_button = gr.Button("Generate Genre Transformation", variant="primary")

            with gr.Row():
                genre_final = gr.Audio(label="Final Blended Output", type="filepath")
                genre_raw = gr.Audio(label="Raw Generated Output", type="filepath")

            genre_prompt_output = gr.Textbox(label="Generated Prompt", lines=5)
            genre_metrics = gr.Textbox(label="Evaluation + Latency Metrics", lines=14)

            genre_button.click(
                fn=genre_workflow,
                inputs=[
                    genre_source_upload,
                    genre_source_url,
                    genre,
                    genre_prompt,
                    genre_duration,
                    genre_wet,
                    genre_temp,
                    genre_topk,
                    genre_cfg,
                ],
                outputs=[genre_final, genre_raw, genre_prompt_output, genre_metrics],
            )

        with gr.Tab("Human Evaluation"):
            rating = gr.Slider(1, 5, value=4, step=1, label="Style / Genre Adherence Rating")
            notes = gr.Textbox(label="Evaluator Notes", lines=4)
            prompt_notes = gr.Textbox(label="Prompt or Run Notes", lines=4)
            save_button = gr.Button("Save Human Evaluation")
            save_status = gr.Textbox(label="Status")

            save_button.click(
                fn=save_human_rating,
                inputs=[rating, notes, prompt_notes],
                outputs=[save_status],
            )

    return demo
