import gradio as gr
import torch
from transformers import DonutProcessor, VisionEncoderDecoderModel
from PIL import Image
import re

# ── Load model from HuggingFace ─────────────────────────────
MODEL_ID = "SirineBenYedder/donut-coru-receipt-qa"

processor = DonutProcessor.from_pretrained(MODEL_ID)
processor.image_processor.size = {"height": 640, "width": 480}

model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID)
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.decoder_start_token_id = processor.tokenizer.convert_tokens_to_ids("")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()


def ask_receipt(image, question):
    """Ask a question about a receipt image."""
    if image is None:
        return "Please upload a receipt image first."
    if not question.strip():
        return "Please type a question."

    # Prepare image
    image = image.convert("RGB")
    pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)

    # Build the prompt
    prompt = f"<s_question>{question}</s_question><s_answer>"
    decoder_ids = processor.tokenizer(
        prompt,
        add_special_tokens=False,
        return_tensors="pt"
    ).input_ids.to(device)

    # Generate answer
    with torch.no_grad():
        outputs = model.generate(
            pixel_values,
            decoder_input_ids=decoder_ids,
            max_length=256,
            num_beams=3,
            early_stopping=True,
        )

    # Decode and clean the answer
    raw = processor.tokenizer.decode(outputs[0], skip_special_tokens=False)
    print(f"RAW OUTPUT: {raw}")

    # Extract text between <s_answer> and </s_answer>
    match = re.search(r"<s_answer>(.*?)(?:</s_answer>|$)", raw)
    if match:
        answer = match.group(1).strip()
    else:
        answer = processor.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    return answer if answer else "Could not extract an answer."


# ── Example questions ────────────────────────────────────────
example_questions = [
    "What is the store name?",
    "What is the total amount?",
    "What is the date of the transaction?",
    "What is the VAT amount?",
    "What is the receipt number?",
    "What is the cashier name?",
    "What is the payment method?",
]

# ── Gradio UI ────────────────────────────────────────────────
with gr.Blocks(
    title="Receipt QA — Donut",
    theme=gr.themes.Soft(),
) as demo:

    gr.Markdown(
        """
        # 🧾 Receipt QA with Donut
        Upload a receipt image and ask any question about it.
        Trained on the **CORU dataset** (Arabic & English receipts).
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Upload receipt")
            question_input = gr.Textbox(
                label="Your question",
                placeholder="e.g. What is the total amount?",
                lines=2,
            )
            ask_btn = gr.Button("Ask", variant="primary", size="lg")

            gr.Markdown("**Example questions:**")
            for q in example_questions:
                gr.Button(q, size="sm").click(
                    fn=lambda x=q: x,
                    outputs=question_input,
                )

        with gr.Column(scale=1):
            answer_output = gr.Textbox(
                label="Answer",
                lines=4,
                interactive=False,
            )

    ask_btn.click(
        fn=ask_receipt,
        inputs=[image_input, question_input],
        outputs=answer_output,
    )

    question_input.submit(
        fn=ask_receipt,
        inputs=[image_input, question_input],
        outputs=answer_output,
    )

demo.launch(js="""
() => {
    document.documentElement.lang = 'en';
    const observer = new MutationObserver(() => {
        document.querySelectorAll('span, p, div').forEach(el => {
            if (el.textContent.includes('Déposez')) el.textContent = 'Drop image here - or - Click to upload';
            if (el.textContent.includes('télécharger')) el.textContent = 'Drop image here - or - Click to upload';
        });
    });
    observer.observe(document.body, {childList: true, subtree: true});
}
""")