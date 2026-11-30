
import os
import gradio as gr
from PIL import Image, ImageOps
from torchvision import transforms
import torch
import torch.nn as nn

# ==========================================
# 1. DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 2. MODEL ARCHITECTURE
# ==========================================

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=1, stride=stride
                ),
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
            nn.Conv2d(1, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.MaxPool2d(2, 2),

            ResidualBlock(64, 128),

            nn.MaxPool2d(2, 2),

            ResidualBlock(128, 256),
            ResidualBlock(256, 256),

            nn.MaxPool2d((2, 1), (2, 1)),

            ResidualBlock(256, 512),

            nn.MaxPool2d((8, 1), (8, 1))
        )

        self.rnn = nn.LSTM(
            512,
            hidden_size,
            bidirectional=True,
            batch_first=True,
            dropout=0.3
        )

        self.fc = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, x):
        x = self.cnn(x)

        b, c, h, w = x.size()

        x = x.permute(0, 3, 1, 2).reshape(
            b, w, c * h
        )

        x, _ = self.rnn(x)

        return self.fc(x).log_softmax(2)


# ==========================================
# 3. LOAD MODEL AND VOCABULARY
# ==========================================

if "model" not in globals() or "num_to_char" not in globals():

    checkpoint = torch.load(
        "geez_ocr_deploy.pth",
        map_location=device,
        weights_only=False
    )

    num_to_char = checkpoint["num_to_char"]
    vocab_size = checkpoint["vocab_size"]

    model = CRNN(
        vocab_size,
        hidden_size=512
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

model.eval()


# ==========================================
# 4. INFERENCE AND PAGE MANAGEMENT
# ==========================================

def extract_geez(
    input_img,
    invert_colors,
    contrast_cutoff,
    auto_append,
    current_page
):

    if input_img is None:
        return (
            "",
            None,
            """
            <div class="status-pill warn">
                ⚠️ Please upload and crop a manuscript line first.
            </div>
            """,
            None,
            current_page or "",
            None,
            """
            <div class="page-status">
                Waiting for manuscript text.
            </div>
            """
        )

    # Convert image to grayscale
    img = Image.fromarray(input_img).convert("L")

    # Optional color inversion
    if invert_colors:
        img = ImageOps.invert(img)

    # Contrast enhancement
    img = ImageOps.autocontrast(
        img,
        cutoff=int(contrast_cutoff)
    )

    # Resize to height 64 and maximum width 512
    w, h = img.size
    ratio = w / h

    new_w = int(64 * ratio)

    img = img.resize(
        (min(new_w, 512), 64),
        Image.Resampling.LANCZOS
    )

    # White right padding
    processed_img = ImageOps.expand(
        img,
        (0, 0, max(0, 512 - img.size[0]), 0),
        fill=255
    )

    # Convert image to tensor
    tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])(processed_img).unsqueeze(0).to(device)

    # ======================================
    # CTC GREEDY DECODING
    # ======================================

    with torch.no_grad():

        log_probs = model(tensor)

        probs = torch.exp(log_probs[0])

        max_probs, chars = torch.max(
            probs,
            dim=1
        )

        res = []
        confs = []
        prev = -1

        for c, p in zip(chars, max_probs):

            val = c.item()

            if val != prev and val != 0:

                res.append(num_to_char[val])
                confs.append(p.item())

            prev = val

        prediction = "".join(res)

        avg_conf = (
            sum(confs) / len(confs) * 100
            if confs else 0.0
        )

    # ======================================
    # SAVE SINGLE LINE
    # ======================================

    line_file = "geez_line.txt"

    with open(
        line_file,
        "w",
        encoding="utf-8"
    ) as f:
        f.write(prediction)

    # ======================================
    # AUTO APPEND TO MANUSCRIPT
    # ======================================

    updated_page = current_page or ""
    page_file = None

    if auto_append and prediction.strip():

        updated_page = (
            f"{updated_page}\n{prediction}".strip()
            if updated_page
            else prediction
        )

    if updated_page.strip():

        page_file = "geez_manuscript_page.txt"

        with open(
            page_file,
            "w",
            encoding="utf-8"
        ) as f:
            f.write(updated_page)

    # ======================================
    # STATUS
    # ======================================

    status_html = f"""
    <div class="status-pill success">
        <span class="check-badge">✓</span>
        <span><b>Confidence:</b> {avg_conf:.1f}%</span>
        <span>•</span>
        <span><b>Characters:</b> {len(prediction)}</span>
    </div>
    """

    page_status_html = """
    <div class="page-status success-page">
        ✓ Recognition completed successfully.
    </div>
    """

    return (
        prediction,
        processed_img,
        status_html,
        line_file,
        updated_page,
        page_file,
        page_status_html
    )


# ==========================================
# 5. MANUAL APPEND
# ==========================================

def append_manual(current_line, full_page):

    if not current_line or not current_line.strip():

        return (
            full_page or "",
            None,
            """
            <div class="page-status warning-page">
                ⚠️ No recognized text to add.
            </div>
            """
        )

    updated = (
        f"{full_page}\n{current_line}".strip()
        if full_page
        else current_line.strip()
    )

    page_file = "geez_manuscript_page.txt"

    with open(
        page_file,
        "w",
        encoding="utf-8"
    ) as f:
        f.write(updated)

    return (
        updated,
        page_file,
        """
        <div class="page-status success-page">
            ✓ Line added to manuscript successfully.
        </div>
        """
    )


# ==========================================
# 6. CLEAR PAGE
# ==========================================

def clear_page():

    return (
        "",
        None,
        """
        <div class="page-status">
            Manuscript page cleared.
        </div>
        """
    )


# ==========================================
# 7. CUSTOM CSS
# ==========================================

custom_css = """
@import url(
'https://fonts.googleapis.com/css2?family=Noto+Serif+Ethiopic:wght@400;600;700&family=Inter:wght@400;500;600;700&display=swap'
);

:root {
    --royal-blue: #0f4c9c;
    --royal-hover: #0a3875;
    --bg-slate: #eef2f7;
    --card-white: #ffffff;
    --border-gray: #d5dde7;
    --green-bg: #e8f5e9;
    --green-border: #a5d6a7;
    --green-text: #1b5e20;
    --gold-accent: #f4b400;
}

body,
.gradio-container {
    background: var(--bg-slate) !important;
    font-family: 'Inter', sans-serif !important;
}

.gradio-container {
    max-width: 1250px !important;
    margin: auto !important;
    padding: 0 16px 25px !important;
}

/* HEADER */

.top-header {
    background: linear-gradient(
        110deg,
        #0b3c7d,
        #1256b0
    );

    color: white;
    padding: 20px 25px;
    border-radius: 0 0 14px 14px;

    display: flex;
    align-items: center;
    gap: 18px;

    box-shadow: 0 4px 12px rgba(15,76,156,.18);
    margin-bottom: 20px;
}

.cross-icon {
    display: flex;
    align-items: center;
    flex-shrink: 0;
}

.header-text h1 {
    font-family: Georgia, serif;
    font-size: 1.9rem;
    font-weight: 700;
    color: white;
    margin: 0;
}

.header-text p {
    font-family: Georgia, serif;
    font-style: italic;
    color: #dbe8fa;
    margin: 5px 0 0;
    font-size: .98rem;
}

/* CARDS */

.ui-card {
    background: white !important;
    border: 1px solid var(--border-gray) !important;
    border-radius: 11px !important;
    overflow: hidden !important;

    box-shadow: 0 3px 10px rgba(15,23,42,.05) !important;

    transition:
        box-shadow .2s ease,
        transform .2s ease;
}

.ui-card:hover {
    box-shadow: 0 6px 18px rgba(15,76,156,.10) !important;
}

.card-header {
    background: var(--royal-blue);
    color: white;

    font-size: 1rem;
    font-weight: 700;

    padding: 12px 16px;

    display: flex;
    align-items: center;
    gap: 9px;
}

.card-body {
    padding: 15px !important;
}

/* BUTTONS */

.primary-blue-btn {
    background: var(--royal-blue) !important;
    color: white !important;

    border: none !important;
    border-radius: 7px !important;

    font-weight: 600 !important;
    transition: background .2s ease !important;
}

.primary-blue-btn:hover {
    background: var(--royal-hover) !important;
}

.secondary-outline-btn {
    background: white !important;
    color: var(--royal-blue) !important;

    border: 1px solid #cbd5e1 !important;
    border-radius: 7px !important;

    font-weight: 600 !important;
}

.secondary-outline-btn:hover {
    background: #f1f5f9 !important;
}

/* STATUS */

.status-pill {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 9px;

    padding: 10px 13px;
    border-radius: 7px;

    font-size: .88rem;
    margin-bottom: 10px;
}

.status-pill.success {
    background: var(--green-bg);
    border: 1px solid var(--green-border);
    color: var(--green-text);
}

.status-pill.warn {
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    color: #334155;
}

.check-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;

    width: 21px;
    height: 21px;
    border-radius: 50%;

    background: #2e7d32;
    color: white;
    font-weight: 700;
}

/* TEXTBOXES */

.geez-textbox textarea {
    font-family: 'Noto Serif Ethiopic', serif !important;
    font-size: 1.35rem !important;
    line-height: 1.8 !important;

    color: #111827 !important;
    background: white !important;

    border: 1px solid #cbd5e1 !important;
    border-radius: 7px !important;
}

/* COMPILED PAGE */

#compiled-page-card textarea {
    min-height: 115px !important;
    max-height: 160px !important;
    overflow-y: auto !important;
}

/* SETTINGS */

.settings-accordion {
    border: 1px solid var(--border-gray) !important;
    border-radius: 8px !important;
    background: #f8fafc !important;
    margin-top: 12px !important;
}

.dim-badge {
    background: white;
    border: 1px solid #cbd5e1;
    color: var(--royal-blue);

    font-weight: 600;
    font-size: .82rem;

    padding: 6px 9px;
    border-radius: 6px;
    text-align: center;

    margin-top: 22px;
    white-space: nowrap;
}

/* PAGE STATUS */

.page-status {
    color: #64748b;
    font-size: .85rem;
    padding: 5px 2px;
}

.success-page {
    color: #1b5e20;
}

.warning-page {
    color: #9a6700;
}

/* FILE COMPONENTS */

.file-preview {
    border-radius: 7px !important;
}

/* RESPONSIVE */

@media screen and (max-width: 768px) {

    .gradio-container {
        padding: 0 8px 18px !important;
    }

    .top-header {
        padding: 15px;
        gap: 12px;
    }

    .header-text h1 {
        font-size: 1.4rem;
    }

    .header-text p {
        font-size: .82rem;
    }

    .cross-icon svg {
        width: 36px;
        height: 36px;
    }

    .card-body {
        padding: 11px !important;
    }

    .geez-textbox textarea {
        font-size: 1.15rem !important;
    }

    #compiled-page-card textarea {
        min-height: 100px !important;
        max-height: 140px !important;
    }

    .dim-badge {
        margin-top: 5px;
    }
}
"""


# ==========================================
# 8. GRADIO INTERFACE
# ==========================================

with gr.Blocks(
    title="Ge'ez Manuscript OCR",
    css=custom_css,
    theme=gr.themes.Soft(
        primary_hue="blue",
        neutral_hue="slate"
    )
) as demo:

    # --------------------------------------
    # HEADER
    # --------------------------------------

    gr.HTML("""
        <div class="top-header">

            <div class="cross-icon">
                <svg
                    width="46"
                    height="46"
                    viewBox="0 0 64 64"
                    fill="none"
                    xmlns="http://www.w3.org/2000/svg"
                >
                    <path
                        d="M28 4H36V12H42V18H36V28H46V22H52V28H60V36H52V42H46V36H36V46H42V52H36V60H28V52H22V46H28V36H18V42H12V36H4V28H12V22H18V28H28V18H22V12H28V4Z"
                        fill="#F4B400"
                    />

                    <circle cx="32" cy="32" r="5" fill="#0f4c9c"/>
                    <circle cx="32" cy="10" r="2" fill="#0f4c9c"/>
                    <circle cx="32" cy="54" r="2" fill="#0f4c9c"/>
                    <circle cx="10" cy="32" r="2" fill="#0f4c9c"/>
                    <circle cx="54" cy="32" r="2" fill="#0f4c9c"/>
                </svg>
            </div>

            <div class="header-text">
                <h1>Ge’ez Manuscript OCR</h1>
                <p>Upload • Crop • Recognize • Compile</p>
            </div>

        </div>
    """)

    # --------------------------------------
    # MAIN LAYOUT
    # --------------------------------------

    with gr.Row(equal_height=False):

        # ==================================
        # CONTAINER 1: IMAGE INPUT
        # ==================================

        with gr.Column(
            scale=5,
            min_width=300,
            elem_classes=["ui-card"]
        ):

            gr.HTML("""
                <div class="card-header">
                    🖼️ 1. Manuscript Image
                </div>
            """)

            with gr.Column(elem_classes=["card-body"]):

                image_input = gr.Image(
                    label="Drag & Drop Image Here or Click to Upload",
                    show_label=False,
                    type="numpy",
                    height=260
                )

                extract_btn = gr.Button(
                    "▶ Extract Ge'ez Text",
                    variant="primary",
                    elem_classes=["primary-blue-btn"]
                )

                with gr.Accordion(
                    "⚙️ Preprocessing & Model Settings",
                    open=True,
                    elem_classes=["settings-accordion"]
                ):

                    with gr.Row():

                        invert_chk = gr.Checkbox(
                            label="Invert dark background",
                            value=False
                        )

                        auto_append_chk = gr.Checkbox(
                            label="Auto-add to page",
                            value=True
                        )

                    cutoff_slider = gr.Slider(
                        minimum=0,
                        maximum=10,
                        value=1,
                        step=1,
                        label="Contrast Cutoff"
                    )

                    gr.Markdown("**Normalized CRNN Input**")

                    with gr.Row():

                        with gr.Column(scale=4):

                            model_view = gr.Image(
                                label="",
                                show_label=False,
                                interactive=False,
                                height=64
                            )

                        with gr.Column(scale=1):

                            gr.HTML("""
                                <div class="dim-badge">
                                    64 × 512
                                </div>
                            """)

        # ==================================
        # RIGHT SIDE
        # ==================================

        with gr.Column(scale=6, min_width=300):

            # ==============================
            # CONTAINER 2: RECOGNIZED LINE
            # ==============================

            with gr.Column(
                elem_classes=["ui-card"]
            ):

                gr.HTML("""
                    <div class="card-header">
                        📄 2. Recognized Ge'ez Line
                    </div>
                """)

                with gr.Column(
                    elem_classes=["card-body"]
                ):

                    status_display = gr.HTML("""
                        <div class="status-pill warn">
                            ℹ️ Ready — Upload a manuscript image
                            and crop a single line.
                        </div>
                    """)

                    text_output = gr.Textbox(
                        show_label=False,
                        lines=3,
                        placeholder="Recognized Ge'ez line will appear here...",
                        elem_classes=["geez-textbox"],
                        buttons=["copy"]
                    )

                    line_download = gr.File(
                        label="Download Recognized Line (.txt)",
                        height=65
                    )

            # ==============================
            # CONTAINER 3: COMPILED PAGE
            # ==============================

            with gr.Column(
                elem_classes=["ui-card"],
                elem_id="compiled-page-card"
            ):

                gr.HTML("""
                    <div class="card-header">
                        📑 3. ሙሉ ገጽ — Compiled Manuscript Page
                    </div>
                """)

                with gr.Column(
                    elem_classes=["card-body"]
                ):

                    page_output = gr.Textbox(
                        show_label=False,
                        lines=4,
                        max_lines=5,
                        placeholder="Your compiled manuscript transcription will appear here...",
                        elem_classes=["geez-textbox"],
                        buttons=["copy"]
                    )

                    page_status = gr.HTML("""
                        <div class="page-status">
                            Your compiled manuscript will appear here.
                        </div>
                    """)

                    # Both manuscript actions are in the same container
                    with gr.Row():

                        append_btn = gr.Button(
                            "➕ Add to Manuscript",
                            variant="primary",
                            elem_classes=["primary-blue-btn"]
                        )

                        clear_btn = gr.Button(
                            "🗑️ Clear",
                            elem_classes=["secondary-outline-btn"]
                        )

                    page_download = gr.File(
                        label="Download Full Manuscript Page (.txt)",
                        height=65
                    )

    # ======================================
    # 9. EVENT WIRING
    # ======================================

    extract_btn.click(
        fn=extract_geez,

        inputs=[
            image_input,
            invert_chk,
            cutoff_slider,
            auto_append_chk,
            page_output
        ],

        outputs=[
            text_output,
            model_view,
            status_display,
            line_download,
            page_output,
            page_download,
            page_status
        ]
    )

    append_btn.click(
        fn=append_manual,

        inputs=[
            text_output,
            page_output
        ],

        outputs=[
            page_output,
            page_download,
            page_status
        ]
    )

    clear_btn.click(
        fn=clear_page,

        inputs=[],

        outputs=[
            page_output,
            page_download,
            page_status
        ]
    )


# ==========================================
# 10. LAUNCH (RENDER + LOCAL)
# ==========================================

if __name__ == "__main__":

    is_render = "PORT" in os.environ

    port = int(os.environ.get("PORT", 7860))

    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=not is_render
    )
