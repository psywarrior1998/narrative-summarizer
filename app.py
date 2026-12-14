import math
import tempfile
import time

import chardet
import gradio as gr

from core.summarizer import NarrativeSummarizer

# Valid sequence-to-sequence summarization models compatible with Hugging Face summarization
MODEL_OPTIONS = [
    "facebook/bart-large-cnn",
    "sshleifer/distilbart-cnn-12-6",
    "google/long-t5-local-base",
]

PROMPT_OPTIONS = [
    "Bread only",
    "Butter only",
    "Bread and Butter",
    "Custom Prompt",
]


def _read_uploaded_file(file_obj) -> str:
    file_path = getattr(file_obj, "name", file_obj)
    with open(file_path, "rb") as f:
        raw_data = f.read()
    detected = chardet.detect(raw_data)
    encoding = detected.get("encoding") or "utf-8"
    return raw_data.decode(encoding, errors="replace")


def run_app(
    file_obj,
    text_input,
    model_name,
    local_model_path,
    prompt_type,
    custom_prompt_text,
    iterations,
    batch_size,
    target_word_count,
    progress=gr.Progress(),
):
    start_time = time.time()
    log_messages = []

    if prompt_type == "Custom Prompt" and not (custom_prompt_text and custom_prompt_text.strip()):
        return (
            "❌ Error: 'Custom Prompt' selected but no custom prompt provided.",
            "",
            None,
            gr.Button(value="Summarize", interactive=True),
        )

    if file_obj is not None:
        progress(0, desc="Reading file and detecting encoding...")
        try:
            text = _read_uploaded_file(file_obj)
        except Exception as e:
            return (
                f"❌ Unable to read the file: {str(e)}",
                "",
                None,
                gr.Button(value="Summarize", interactive=True),
            )
    elif text_input and text_input.strip():
        text = text_input
    else:
        return (
            "❌ Please upload a file or enter text to summarize.",
            "",
            None,
            gr.Button(value="Summarize", interactive=True),
        )

    input_word_count = len(text.split())
    actual_model_name = local_model_path.strip() if local_model_path and local_model_path.strip() else model_name

    try:
        progress(0.1, desc=f"Loading model: {actual_model_name}...")
        summarizer = NarrativeSummarizer(model_name=actual_model_name)

        chunks = summarizer.chunk_text_tokenwise(text, max_tokens=512, overlap=50)
        if not chunks:
            return (
                "❌ Input text produced no processable tokens.",
                "",
                None,
                gr.Button(value="Summarize", interactive=True),
            )

        total_chunks = len(chunks)
        batch_size = max(1, int(batch_size))
        iterations = max(1, int(iterations))
        total_batches = math.ceil(total_chunks / batch_size)

        log_messages = [
            f"✅ Input ready. Word Count: {input_word_count}",
            f"✅ Using model: {actual_model_name}",
            f"✅ Split into {total_chunks} chunks.",
            f"✅ Beginning summarization with {iterations} passes...",
        ]

        condensed_chunks = []
        for batch_idx, i in enumerate(range(0, total_chunks, batch_size), start=1):
            batch = chunks[i : i + batch_size]
            frac = min(0.95, 0.1 + 0.8 * (batch_idx - 1) / total_batches)
            progress(frac, desc=f"Processing batch {batch_idx} of {total_batches}...")

            for _ in range(iterations):
                batch = summarizer.summarize_batch(
                    batch,
                    prompt_type,
                    custom_prompt_text if prompt_type == "Custom Prompt" else None,
                    target_word_count,
                )
            condensed_chunks.extend(batch)

        log_messages.append("✅ Pass 1 complete. Combining summaries...")
        combined = " ".join(condensed_chunks)

        final_summary = combined
        combined_token_len = len(
            summarizer.tokenizer.encode(combined, add_special_tokens=False, truncation=False)
        )
        if combined_token_len > summarizer._safe_model_max_length() * 0.8:
            log_messages.append("✅ Final text is large, performing global summarization...")
            final_summary = summarizer.summarize_batch(
                [combined],
                prompt_type,
                custom_prompt_text if prompt_type == "Custom Prompt" else None,
                target_word_count,
            )[0]

        duration = round(time.time() - start_time, 2)
        summary_word_count = len(final_summary.split())
        log_messages.append(f"✅ Summarization complete in {duration} seconds.")
        log_messages.append(f"✅ Final Summary Word Count: {summary_word_count}")

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", prefix="summary_", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(final_summary)
            output_file_path = tmp.name

        progress(1.0, desc="Done!")
        return (
            final_summary,
            "✅\n" + "\n".join(log_messages),
            output_file_path,
            gr.Button(value="Summarize", interactive=True),
        )

    except Exception as e:
        log_messages.append(f"❌ An error occurred: {str(e)}")
        return (
            f"An error occurred during summarization: {str(e)}",
            "\n".join(log_messages),
            None,
            gr.Button(value="Summarize", interactive=True),
        )


model_tip = gr.Markdown(
    """
    **Model Selection Tips:**
    - **facebook/bart-large-cnn:** Fast, general-purpose summarization for short to medium texts.
    - **sshleifer/distilbart-cnn-12-6:** Lighter, faster DistilBART model ideal for CPU Spaces.
    - **google/long-t5-local-base:** Designed for longer documents with extended context handling.
    - **Custom Local Model:** Specify a path to a downloaded seq2seq model (e.g., `./models/my-bart-model`).
    """
)

with gr.Blocks(css="#status-log { overflow-y: scroll; max-height: 200px; }") as demo:
    gr.Markdown("# Narrative Summarizer")
    gr.Markdown("Upload your text file OR enter text below to get a summarized version.")

    with gr.Row():
        file_input = gr.File(label="Upload Text File (.txt)", file_types=[".txt"])
        text_input = gr.Textbox(label="Or, paste your text here", lines=10)

    gr.Markdown("---")

    with gr.Accordion("Model & Prompt Settings", open=True):
        with gr.Row():
            model_dropdown = gr.Dropdown(
                choices=MODEL_OPTIONS, label="Choose Model", value=MODEL_OPTIONS[0]
            )
            local_model_path_input = gr.Textbox(label="Local Model Path (optional)")

        model_tip.render()

        with gr.Row():
            prompt_dropdown = gr.Dropdown(
                choices=PROMPT_OPTIONS, label="Choose Compression Mode", value=PROMPT_OPTIONS[0]
            )
            custom_prompt_input = gr.Textbox(label="Custom Prompt (use {chunk} placeholder)")

    gr.Markdown("---")

    with gr.Accordion("Advanced Parameters", open=False):
        with gr.Row():
            iterations_slider = gr.Slider(
                minimum=1, maximum=5, step=1, label="Summarization Iterations", value=1
            )
            batch_size_slider = gr.Slider(
                minimum=1, maximum=8, step=1, label="Batch Size (for GPU)", value=4
            )

        with gr.Row():
            target_word_count_slider = gr.Slider(
                minimum=20, maximum=200, step=10, label="Target Summary Word Count", value=50
            )

    summarize_button = gr.Button("Summarize")

    with gr.Row():
        output_text = gr.Textbox(label="Summary Output", lines=15)
        status_log = gr.Textbox(
            label="Process Log", lines=15, interactive=False, elem_id="status-log"
        )

    download_button = gr.File(label="Download Summary", file_types=[".txt"])

    def update_ui_on_click():
        return gr.Button(interactive=False)

    summarize_button.click(
        fn=update_ui_on_click,
        outputs=summarize_button,
    ).then(
        fn=run_app,
        inputs=[
            file_input,
            text_input,
            model_dropdown,
            local_model_path_input,
            prompt_dropdown,
            custom_prompt_input,
            iterations_slider,
            batch_size_slider,
            target_word_count_slider,
        ],
        outputs=[output_text, status_log, download_button, summarize_button],
    )

if __name__ == "__main__":
    demo.launch()
