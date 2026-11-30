[12/1/2026 1:00 AM] Amenta🤪: import os
import gradio as gr
from PIL import Image, ImageOps
from torchvision import transforms
import torch
import torch.nn as nn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Model Architecture
class ResidualBlock(nn.Module):
    def init(self, in_channels, out_channels, stride=1):
        super().init()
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
    def init(self, vocab_size, hidden_size=512):
        super().init()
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

# 2. Load Weights & Vocabulary
if 'model' not in globals() or 'num_to_char' not in globals():
    checkpoint = torch.load('geez_ocr_deploy.pth', map_location=device, weights_only=False)
    num_to_char = checkpoint['num_to_char']
    vocab_size = checkpoint['vocab_size']
    model = CRNN(vocab_size, hidden_size=512).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])

model.eval()

# 3. Inference & Page Management
def extract_geez(input_img, invert_colors, contrast_cutoff, auto_append, current_page):
    if input_img is None:
        return (
            "",
            None,
            "<div class='status-pill'>እባክዎ መጀመሪያ ምስል ያስገቡ • Upload and crop a single line</div>",
            None,
            current_page,
            None
        )

    img = Image.fromarray(input_img).convert('L')
    if invert_colors:
        img = ImageOps.invert(img)
    img = ImageOps.autocontrast(img, cutoff=int(contrast_cutoff))

    w, h = img.size
    ratio = w / h
    new_w = int(64 * ratio)
    img = img.resize((min(new_w, 512), 64), Image.Resampling.LANCZOS)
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

    line_file = "geez_line.txt"
    with open(line_file, "w", encoding="utf-8") as f:
        f.write(prediction)
[12/1/2026 1:00 AM] Amenta🤪: # Update accumulated manuscript page if auto-append is enabled
    updated_page = current_page
    page_file = None
    if auto_append and prediction.strip():
        updated_page = f"{current_page}\n{prediction}".strip() if current_page else prediction
        page_file = "geez_manuscript_page.txt"
        with open(page_file, "w", encoding="utf-8") as f:
            f.write(updated_page)
    elif current_page.strip():
        page_file = "geez_manuscript_page.txt"
        with open(page_file, "w", encoding="utf-8") as f:
            f.write(current_page)

    status_html = (
        f"<div class='status-pill success'>"
        f"<span>የንባብ ትክክለኛነት (Confidence): <b>{avg_conf:.1f}%</b></span>"
        f"<span>•</span>"
        f"<span>ፊደላት (Characters): <b>{len(prediction)}</b></span>"
        f"</div>"
    )
    return prediction, processed_img, status_html, line_file, updated_page, page_file

def append_manual(current_line, full_page):
    if not current_line or not current_line.strip():
        return full_page, None
    updated = f"{full_page}\n{current_line}".strip() if full_page else current_line.strip()
    page_file = "geez_manuscript_page.txt"
    with open(page_file, "w", encoding="utf-8") as f:
        f.write(updated)
    return updated, page_file

def clear_page():
    return "", None

# 4. Refined Brana (ብራና) Parchment Styling
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Serif+Ethiopic:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap');

:root {
    --parchment-bg: #f8f4ec;
    --vellum-card: #fffdf9;
    --ink-primary: #1f1712;
    --ink-muted: #6b5b4d;
    --rubric-red: #8b1e1e;
    --rubric-hover: #701616;
    --gold-border: #d8c8ae;
}

.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
    background-color: var(--parchment-bg) !important;
    font-family: 'Inter', 'Noto Serif Ethiopic', sans-serif !important;
    color: var(--ink-primary) !important;
    padding-top: 18px !important;
}

/* Elegant Manuscript Banner */
.brana-banner {
    background: var(--vellum-card);
    border: 1px solid var(--gold-border);
    border-top: 4px solid var(--rubric-red);
    border-radius: 14px;
    padding: 24px 28px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(31, 23, 18, 0.05);
    margin-bottom: 18px;
}

.brana-kicker {
    color: var(--rubric-red);
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 6px;
}

.brana-title {
    font-family: 'Noto Serif Ethiopic', Georgia, serif;
    font-size: 1.95rem;
    font-weight: 700;
    color: var(--ink-primary);
    margin: 0;
}

.brana-subtitle {
    font-family: 'Noto Serif Ethiopic', 'Inter', sans-serif;
    color: var(--ink-muted);
    font-size: 0.96rem;
    margin: 6px 0 0 0;
}

/* Cards */
.manuscript-card {
    background: var(--vellum-card) !important;
    border: 1px solid var(--gold-border) !important;
    border-radius: 14px !important;
    padding: 18px !important;
    box-shadow: 0 2px 12px rgba(31, 23, 18, 0.04) !important;
}

.section-label {
    font-family: 'Noto Serif Ethiopic', 'Inter', sans-serif;
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--ink-primary);
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 8px;
}

.step-badge {
    background: var(--rubric-red);
    color: #fff;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
}

/* Ethiopic Output Typography */
.ethiopic-output textarea {
    font-family: 'Noto Serif Ethiopic', serif !important;
    font-size: 1.45rem !important;
    line-height: 1.85 !important;
    background-color: #fcfaf5 !important;
    color: var(--ink-primary) !important;
    border: 1px solid var(--gold-border) !important;
    border-radius: 10px !important;
}
[12/1/2026 1:00 AM] Amenta🤪: /* Status Pill */
.status-pill {
    display: flex;
    justify-content: center;
    gap: 12px;
    padding: 8px 14px;
    border-radius: 8px;
    background: #f3ece0;
    color: var(--ink-muted);
    font-size: 0.88rem;
    margin-bottom: 8px;
}

.status-pill.success {
    background: #f7efe2;
    border: 1px solid #e2d1b5;
    color: var(--ink-primary);
}

/* Rubrication Primary Button */
.rubric-btn {
    background: var(--rubric-red) !important;
    border: none !important;
    color: #ffffff !important;
    font-family: 'Noto Serif Ethiopic', 'Inter', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    padding: 12px 18px !important;
    border-radius: 10px !important;
    box-shadow: 0 3px 10px rgba(139, 30, 30, 0.22) !important;
}

.rubric-btn:hover {
    background: var(--rubric-hover) !important;
}

.footer-note {
    text-align: center;
    color: var(--ink-muted);
    font-size: 0.88rem;
    margin-top: 14px;
    padding: 10px;
}
"""

# 5. Clean Two-Column Manuscript Layout
with gr.Blocks() as demo:
    gr.HTML("""
        <div class="brana-banner">
            <div class="brana-kicker">❖ ETHIOPIC MANUSCRIPT DIGITIZATION ❖</div>
            <h1 class="brana-title">ሥርዓተ ንባብ ግእዝ • Ge'ez Manuscript OCR</h1>
            <p class="brana-subtitle">ጥንታዊ የብራና ጽሑፍ ማንበቢያ — Upload a manuscript image, crop a single line, and extract Unicode Ge'ez text</p>
        </div>
    """)

    with gr.Row(equal_height=False):
        # Left Column: Manuscript Image & Controls
        with gr.Column(scale=5, elem_classes=["manuscript-card"]):
            gr.HTML("<div class='section-label'><span class='step-badge'>1</span> የብራና ምስል (Manuscript Line Input)</div>")
            image_input = gr.Image(
                label="Upload Manuscript Image",
                show_label=False,
                type="numpy",
                height=290
            )

            extract_btn = gr.Button(
                "ጽሑፉን አንብብ • Extract Ge'ez Text",
                variant="primary",
                elem_classes=["rubric-btn"]
            )

            with gr.Accordion("⚙️ Preprocessing & Model View (64×512)", open=False):
                with gr.Row():
                    invert_chk = gr.Checkbox(label="Invert Dark Background", value=False)
                    auto_append_chk = gr.Checkbox(label="Auto-add to Page", value=True)
                cutoff_slider = gr.Slider(
                    minimum=0, maximum=10, value=1, step=1,
                    label="Auto-Contrast Cutoff"
                )
                model_view = gr.Image(
                    label="Normalized CRNN Input (64×512)",
                    interactive=False,
                    height=80
                )

        # Right Column: Extracted Text & Page Compilation
        with gr.Column(scale=6, elem_classes=["manuscript-card"]):
            gr.HTML("<div class='section-label'><span class='step-badge'>2</span> የተነበበው መስመር (Recognized Line)</div>")
            status_display = gr.HTML(
                "<div class='status-pill'>ዝግጁ • Upload an image and crop a single horizontal line</div>"
            )
            text_output = gr.Textbox(
                show_label=False,
                lines=2,
                placeholder="ውጤቱ እዚህ ይታያል... (Extracted Ge'ez text appears here)",
                elem_classes=["ethiopic-output"],
                buttons=["copy"]
            )

            with gr.Row():
                append_btn = gr.Button("➕ ወደ ገጽ ጨምር (Add to Page)")
                line_download = gr.File(label="Line (.txt)", height=46)

            gr.HTML("<div class='section-label' style='margin-top:12px;'><span class='step-badge'>3</span> ሙሉ ገጽ (Compiled Manuscript Page)</div>")
            page_output = gr.Textbox(
                show_label=False,
                lines=5,
                placeholder="በተከታታይ የተነበቡ መስመሮች እዚህ ይሰበሰባሉ... (Multi-line transcription)",
                elem_classes=["ethiopic-output"],
                buttons=["copy"]
            )
[12/1/2026 1:00 AM] Amenta🤪: with gr.Row():
                clear_btn = gr.Button("🗑 አጽዳ (Clear)")
                page_download = gr.File(label="Full Page (.txt)", height=46)

    gr.HTML("""
        <div class="footer-note">
            <b>ጠቃሚ ምክር (Tip):</b> ለተሻለ ትክክለኛነት በምስሉ ላይ ያለውን የመቁረጫ መሳሪያ (<b>Crop tool</b>) በመጠቀም <b>አንድ መስመር ብቻ</b> ይምረጡ።
        </div>
    """)

    # Event Wiring
    extract_btn.click(
        fn=extract_geez,
        inputs=[image_input, invert_chk, cutoff_slider, auto_append_chk, page_output],
        outputs=[text_output, model_view, status_display, line_download, page_output, page_download]
    )
    append_btn.click(
        fn=append_manual,
        inputs=[text_output, page_output],
        outputs=[page_output, page_download]
    )
    clear_btn.click(
        fn=clear_page,
        inputs=[],
        outputs=[page_output, page_download]
    )

# Launch compatible with both Render and Kaggle
is_render = "PORT" in os.environ
demo.launch(
    server_name="0.0.0.0" if is_render else None,
    server_port=int(os.environ.get("PORT", 7860)),
    share=not is_render,
    theme=gr.themes.Base(primary_hue="red", secondary_hue="amber", neutral_hue="stone"),
    css=custom_css
)
