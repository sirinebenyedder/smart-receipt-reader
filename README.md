
---
title: Donut Receipt Qa
emoji: 🚀
colorFrom: gray
colorTo: pink
sdk: gradio
sdk_version: 6.20.0
python_version: '3.13'
app_file: app.py
pinned: false
---




# 🧾 Arabic & English Receipt Information Extraction with Donut

## What we did

We fine-tuned the **Donut** (Document Understanding Transformer) model to extract structured information from receipt images — without using any OCR.

Given a receipt image and a question like *"What is the total amount?"*, the model reads the image directly from its pixels and generates the answer.

The model was trained on the **CORU dataset**, a bilingual Arabic/English receipt collection, and deployed as a live demo on HuggingFace Spaces.

🔗 **Live demo**: [huggingface.co/spaces/SirineBenYedder/donut-receipt-qa](https://huggingface.co/spaces/SirineBenYedder/donut-receipt-qa)

🤗 **Model weights**: [huggingface.co/SirineBenYedder/donut-coru-receipt-qa](https://huggingface.co/SirineBenYedder/donut-coru-receipt-qa)

---

## Donut: OCR-free document understanding

Traditional receipt extraction follows a two-step pipeline:
1. **OCR** (Tesseract, Google Vision, etc.) converts the image to text
2. **NLP model** parses that text to extract fields

This approach has problems: OCR errors propagate irreversibly, Arabic script is particularly error-prone due to cursive ligatures and right-to-left direction, and spatial layout information is often lost.

**Donut** (Kim et al., 2022) eliminates OCR entirely. It is a Vision Encoder-Decoder model that goes directly from image pixels to structured text:

- **Encoder**: a Swin Transformer processes the receipt image as a grid of patches — exactly the same self-attention mechanism used in language models, but applied to image patches instead of words
- **Decoder**: an mBART decoder generates the answer token by token (autoregressively), attending to the encoded image features via cross-attention

The entire pipeline — from raw pixels to structured output — is trained end-to-end with a single loss function. No OCR, no intermediate text, no error propagation.

📄 Paper: [OCR-free Document Understanding Transformer](https://arxiv.org/abs/2111.15664)

---

## The CORU dataset

The **CORU** (Comprehensive Post-OCR Parsing and Receipt Understanding Dataset) was introduced by Abdallah et al. (2024). It is a multilingual Arabic/English dataset of annotated receipt images from diverse retail environments — supermarkets, restaurants, cafes, clothing stores — across various geographical regions.

The dataset was originally designed for the **OCR-based pipeline** — "Post-OCR" means the annotations were intended for models that work *after* OCR has been applied. CORU supports four tasks in its original design:
1. **Key Information Detection** — 20,000 annotated receipts for extracting merchant names, dates, receipt numbers, items, and totals
2. **OCR** — 30,000 annotated images for character and word-level text recognition
3. **Item Information Extraction** — 10,000 items annotated with names, prices, quantities, categories, and brands
4. **Receipt QA** — 1,265 receipt images with 40 QA pairs each (~50,600 QA pairs total)

### Language distribution
| Language | Percentage |
|----------|-----------|
| Arabic | 53.6% |
| English | 26.2% |
| Mixed (Arabic + English) | 20.3% |

### QA coverage
| Category | Coverage |
|----------|---------|
| Merchant, payment, date metadata | 30% |
| Item-level information | 50% |
| Tax, total, payment details | 20% |

**What we did differently**: we used only the **Receipt QA** split (1,265 receipts, ~50,600 QA pairs) and skipped OCR entirely. Donut reads the pixels directly, repurposing a Post-OCR dataset for an OCR-free model.

The QA annotations cover diverse question types:
- **Structured fields**: store name, date, time, receipt number, VAT number, cashier name
- **Financial fields**: total amount, VAT amount, item prices, discounts, payment method
- **Item-specific fields**: item descriptions, quantities, item codes (asked individually: *"What is the description of the first item?"*)
- **Boolean questions**: *"Is this a sales receipt?"*, *"Was there a discount?"*
- **Arabic content**: store names, item descriptions, and closing statements in Arabic



📄 Paper: [CORU: Comprehensive Post-OCR Parsing and Receipt Understanding Dataset](https://arxiv.org/abs/2406.04493)

📦 Dataset: [huggingface.co/datasets/abdoelsayed/CORU](https://huggingface.co/datasets/abdoelsayed/CORU)

---

## Examples

<table>
  <tr>
    <td><img src="screenshots/example1.png" width="400"/></td>
    <td><img src="screenshots/example2.png" width="400"/></td>
  </tr>
</table>

<table>
  <tr>
    <td><img src="screenshots/example3.png" width="400"/></td>
    <td><img src="screenshots/example4.png" width="400"/></td>
  </tr>
</table>
| Question | Model answer |
|----------|-------------|
| What is the store name? | LC WAIKIKI |
| What is the total amount? | 349.00 |
| What is the date of the transaction? | 16-May-21 |
| What is the VAT amount? | LE 42.86 |
| What is the receipt number? | 010200000000061684 |
| What is the payment method? | Cards |
| What is the description of the first item? | WOVEN TROUSERS |



---

## Use the model

```python
from transformers import DonutProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch, re

# Load
model = VisionEncoderDecoderModel.from_pretrained("SirineBenYedder/donut-coru-receipt-qa")
processor = DonutProcessor.from_pretrained("SirineBenYedder/donut-coru-receipt-qa")
processor.image_processor.size = {"height": 640, "width": 480}
model.eval()

# Ask a question
image = Image.open("receipt.jpg").convert("RGB")
pixel_values = processor(image, return_tensors="pt").pixel_values

question = "What is the total amount?"
prompt = f"<s_question>{question}</s_question><s_answer>"
decoder_ids = processor.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids

with torch.no_grad():
    outputs = model.generate(pixel_values, decoder_input_ids=decoder_ids, max_length=256, num_beams=3)

raw = processor.tokenizer.decode(outputs[0], skip_special_tokens=False)
match = re.search(r"<s_answer>(.*?)(?:</s_answer>|$)", raw)
answer = match.group(1).strip() if match else raw
print(answer)
```

---

## Fine-tune further

The model was trained with limited compute (free-tier Kaggle, single NVIDIA T4 GPU) and reached a validation loss of **0.593** — still decreasing when training was stopped. This means the model can be significantly improved with more training.

To continue fine-tuning:

```python
from transformers import VisionEncoderDecoderModel

# Load the current weights
model = VisionEncoderDecoderModel.from_pretrained("SirineBenYedder/donut-coru-receipt-qa")

# Continue training with your own data or more epochs on CORU
# The model will pick up from where it left off
```

**What would improve with more training:**
- Item name and description extraction (currently the weakest area)
- Arabic text accuracy
- Reading small or blurry text
- Generalizing to receipt formats not seen in training

**Ideal training setup for better results:**
- GPU: A100 80GB (or any GPU with >24GB VRAM)
- Image resolution: 960×720 or higher (we used 640×480 due to memory)
- Batch size: 4 with gradient accumulation 2 (we used 1 with accumulation 8)
- Epochs: 4–5 full epochs (we completed ~40% of 2 epochs across multiple interrupted sessions)

---

## Limitations

### Accuracy requires more fine-tuning
The model learned the receipt **schema** correctly — it returns numbers for price questions, text for name questions, dates for date questions. However, it often returns the **wrong value** from the correct type (e.g., returning the phone number instead of the store name). This is because training was interrupted 4 times across 10 days due to free-tier GPU limits, and the model only completed ~40% of the planned training. Each restart reset the optimizer state, reducing training efficiency. A single uninterrupted training run with better hardware would significantly improve value accuracy.

### Arabic text extraction
Despite the CORU dataset being 53.6% Arabic, the model struggles to read Arabic text from images. It can return Arabic answers when they appear in the training data, but it cannot reliably extract Arabic text from new receipt images. This is the area that would benefit most from additional fine-tuning, particularly with higher image resolution (960×720 or above) where Arabic script becomes more readable.

### Item descriptions
The model returns `<unk>` for the question *"What items were purchased?"* because the CORU dataset never asks about items as a general list — it always asks individually:
-  *"What is the description of the first item?"* → works
-  *"What is the price of the first item?"* → works
-  *"What items were purchased?"* → returns `<unk>`

### Image quality
The model was trained at 640×480 resolution (reduced from the original to fit in GPU memory). Small text, blurry images, or receipts with unusual layouts may produce less accurate results.

---

## Training details

| Parameter | Value |
|-----------|-------|
| Base model | `naver-clova-ix/donut-base` |
| Dataset | CORU QA/test split (~50,000 QA pairs) |
| Image resolution | 640 × 480 |
| Batch size | 1 (effective 8 with gradient accumulation) |
| Learning rate | 2e-5 |
| Precision | FP16 |
| Platform | Kaggle, NVIDIA Tesla T4 (16GB) |
| Final validation loss | 0.593 |

---


## Project structure

```
├── app.py                 # Gradio web interface (HuggingFace Space)
├── requirements.txt       # Python dependencies
├── README.md              
├── coru-donut.ipynb       # Data loading, preprocessing, and training script
├── donut_receipt_qa.pdf   # Technical & learning documentation
└── screenshots/           # Demo screenshots
```
---

## References

- Kim, G. et al. (2022). *OCR-free Document Understanding Transformer (Donut)*. ECCV 2022. [arXiv:2111.15664](https://arxiv.org/abs/2111.15664)
- Abdallah, A. et al. (2024). *CORU: Comprehensive Post-OCR Parsing and Receipt Understanding Dataset*. [arXiv:2406.04493](https://arxiv.org/abs/2406.04493)
- Liu, Z. et al. (2021). *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*. ICCV 2021. [arXiv:2103.14030](https://arxiv.org/abs/2103.14030)

---
