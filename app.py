import os
import gradio as gr
from PIL import Image, ImageOps
from torchvision import transforms
import torch
import torch.nn as nn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Model Architecture
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return torch.relu(out)

class CRNN(nn.Module):
    def __init__(self, vocab_size, hidden_size=512):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2),
            ResidualBlock(64, 128),
            nn.MaxPool2d(2, 2),
            ResidualBlock(128, 256),
            ResidualBlock(256, 256),
            nn.MaxPool2d((2, 1), (2, 1)),
            ResidualBlock(256, 512),
            nn.MaxPool2d((8, 1), (8, 1))
        )
        self.rnn = nn.LSTM(512, hidden_size, bidirectional=True, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, x):
        x = self.cnn(x)
        b, c, h, w = x.size()
        x = x.permute(0, 3, 1, 2).reshape(b, w, c * h)
        x, _ = self.rnn(x)
        return self.fc(x).log_softmax(2)

# 2. Load Weights & Vocabulary (supports standalone deploy or in-memory notebook)
if 'model' not in globals() or 'num_to_char' not in globals():
    checkpoint = torch.load('geez_ocr_deploy.pth', map_location=device, weights_only=False)
    num_to_char = checkpoint['num_to_char']
    vocab_size = checkpoint['vocab_size']
    model = CRNN(vocab_size, hidden_size=512).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])

model.eval()

# 3. Inference & Preprocessing Pipeline
def extract_geez(input_img, invert_colors, contrast_cutoff):
    if input_img is None:
        return "⚠️ እባክዎ መጀመሪያ ምስል ያስገቡ (Please upload and crop a line of text).", None, "—", None

    img = Image.fromarray(input_img).convert('L')
    if invert_colors:
        img = ImageOps.invert(img)
    img = ImageOps.autocontrast(img, cutoff=int(contrast_cutoff))

    w, h = img.size
    ratio = w / h
    new_w = int(64 * ratio)
    img = img.resize((min(new_w, 512), 64), Image.Resampling.LANCZOS)

    # Pad right side with parchment white to 512px
    processed_img = ImageOps.expand(img, (0, 0, max(0, 512 - img.size[0]), 0), fill=255)

    tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])(processed_img).unsqueeze(0).to(device)

    with torch.no_grad():
        log_probs = model(tensor)
        probs = torch.exp(log_probs[0])
        max_probs, chars = torch.max(probs, dim=1)

        res, confs, prev = [], [], -1
        for c, p in zip(chars, max_probs):
            val = c.item()
            if val != prev and val != 0:
                res.append(num_to_char[val])
                confs.append(p.item())
            prev = val

        prediction = "".join(res)
        avg_conf = (sum(confs) / len(confs) * 100) if confs else 0.0

    file_path = "geez_prediction.txt"
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(prediction)

    status_badge = f"Confidence: {avg_conf:.1f}%  |  Characters: {len(prediction)}"
    return prediction, processed_img, status_badge, file_path

def append_to_page(current_line, full_page):
    if not current_line or current_line.startswith("⚠️"):
        return full_page, None
    updated = f"{full_page}\n{current_line}".strip() if full_page else current_line
    page_path = "geez_manuscript_page.txt"
    with open(page_path, "w", encoding="utf-8") as f:
        f.write(updated)
    return updated, page_path

def clear_page():
    return "", None

# 4. Custom Ethiopic Manuscript Theme & CSS
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Serif+Ethiopic:wght@400;600;700&display=swap');

.gradio-container {
    background-color: #f6efe2 !important;
    background-image: radial-gradient(#e6dac3 1px, transparent 1px);
    background-size: 20px 20px;
    font-family: 'Noto Serif Ethiopic', Georgia, serif !important;
}

.geez-header {
    background: linear-gradient(135deg, #2c1e16 0%, #4a2c1d 100%);
    border-top: 5px solid #8b1e1e;
    border-bottom: 5px solid #b8860b;
    border-radius: 12px;
    padding: 22px 20px;
    text-align: center;
    color: #fbf7ee;
    box-shadow: 0 6px 18px rgba(44, 30, 22, 0.18);
    margin-bottom: 14px;
}

.geez-header h1 {
    font-family: 'Noto Serif Ethiopic', serif;
    font-size: 2.1rem;
    margin: 0;
    letter-spacing: 0.5px;
    color: #f8e7c1;
}

.geez-header p {
    margin: 6px 0 0 0;
    color: #e5d3b3;
    font-size: 1.02rem;
}

.hareg-divider {
    text-align: center;
    color: #8b1e1e;
    font-size: 1.2rem;
    letter-spacing: 6px;
    margin: 6px 0;
    user-select: none;
}

.geez-textbox textarea {
    font-family: 'Noto Serif Ethiopic', serif !important;
    font-size: 1.45rem !important;
    line-height: 1.9 !important;
    background-color: #fffdf8 !important;
    color: #1f140e !important;
    border: 1.5px solid #c9b48c !important;
}

.primary-btn {
    background: linear-gradient(135deg, #8b1e1e 0%, #6b1414 100%) !important;
    border: 1px solid #b8860b !important;
    color: #fffaf0 !important;
    font-weight: 600 !important;
}
"""

# 5. Interactive UI Layout
with gr.Blocks() as demo:
    gr.HTML("""
        <div class="geez-header">
            <h1>📜 ሥርዓተ ንባብ ግእዝ — Ge'ez Manuscript OCR</h1>
            <p>Ethiopic Script Recognition Engine (ResNet-BiLSTM-CTC) • ጥንታዊ የብራና ጽሑፍ ማንበቢያ</p>
        </div>
        <div class="hareg-divider">❖ ═══ ✥ ═══ ❖ ═══ ✥ ═══ ❖</div>
    """)

    with gr.Row():
        # Left Column: Manuscript Image Input & Preprocessing Controls
        with gr.Column(scale=5):
            gr.Markdown("### 1. የብራና ምስል ያስገቡ (Upload & Crop Single Line)")
            image_input = gr.Image(
                label="Manuscript Line Image",
                show_label=False,
                type="numpy",
                height=260
            )

            with gr.Accordion("⚙️ የምስል ማስተካከያ (Preprocessing Options)", open=False):
                invert_chk = gr.Checkbox(
                    label="Invert Colors (ለጥቁር ዳራ / White text on dark background)",
                    value=False
                )
                cutoff_slider = gr.Slider(
                    minimum=0, maximum=10, value=1, step=1,
                    label="Contrast Normalization Cutoff (የቀለም ንፅፅር)"
                )

            extract_btn = gr.Button("🔍 ጽሑፉን አውጣ (Extract Ge'ez Text)", variant="primary", elem_classes=["primary-btn"])

            gr.Markdown("#### 👁️ Model's Eye View (64×512 Normalized Strip)")
            model_view = gr.Image(
                label="What the CRNN sees",
                show_label=False,
                interactive=False,
                height=90
            )

        # Right Column: Recognized Text, Confidence & Full Page Builder
        with gr.Column(scale=6):
            gr.Markdown("### 2. የተነበበው የግእዝ ጽሑፍ (Recognized Ge'ez Text)")
            metrics_box = gr.Textbox(
                label="Recognition Metrics",
                value="Ready — upload and crop a single horizontal line",
                interactive=False
            )
            text_output = gr.Textbox(
                label="Current Line Output (የአንድ መስመር ውጤት)",
                lines=3,
                placeholder="ውጤቱ እዚህ ይታያል... (Prediction will appear here)",
                elem_classes=["geez-textbox"],
                buttons=["copy"]
            )

            with gr.Row():
                append_btn = gr.Button("➕ ወደ ገጽ ጨምር (Append Line to Page)")
                line_download = gr.File(label="Download Line (.txt)")

            gr.Markdown("### 3. ሙሉ ገጽ ማጠራቀሚያ (Manuscript Page Builder)")
            page_output = gr.Textbox(
                label="Accumulated Lines (የተጠራቀሙ መስመሮች)",
                lines=5,
                placeholder="ብዙ መስመሮችን በተከታታይ እያነበቡ እዚህ መሰብሰብ ይችላሉ...",
                elem_classes=["geez-textbox"],
                buttons=["copy"]
            )
            with gr.Row():
                clear_btn = gr.Button("🗑️ ገጹን አጽዳ (Clear Page)")
                page_download = gr.File(label="Download Full Page (.txt)")

    gr.HTML("""
        <div class="hareg-divider">❖ ═══ ✥ ═══ ❖ ═══ ✥ ═══ ❖</div>
    """)
    gr.Markdown(
        "**💡 ጠቃሚ ምክር (Tip):** ለተሻለ ውጤት በምስሉ ላይ ያለውን የመቁረጫ መሳሪያ (**Crop tool**) በመጠቀም **አንድ መስመር ብቻ** ለይተው ይምረጡ። "
        "(Isolate a single horizontal line of Ge'ez text before clicking Extract.)"
    )

    # Event Wiring
    extract_btn.click(
        fn=extract_geez,
        inputs=[image_input, invert_chk, cutoff_slider],
        outputs=[text_output, model_view, metrics_box, line_download]
    )
    append_btn.click(
        fn=append_to_page,
        inputs=[text_output, page_output],
        outputs=[page_output, page_download]
    )
    clear_btn.click(
        fn=clear_page,
        inputs=[],
        outputs=[page_output, page_download]
    )

# Launch compatible with both Render (PORT env) and Kaggle (share=True)
is_render = "PORT" in os.environ
demo.launch(
    server_name="0.0.0.0" if is_render else None,
    server_port=int(os.environ.get("PORT", 7860)),
    share=not is_render,
    theme=gr.themes.Base(primary_hue="red", secondary_hue="amber", neutral_hue="stone"),
    css=custom_css
)
