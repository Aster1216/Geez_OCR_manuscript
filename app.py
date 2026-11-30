
import os
import gradio as gr
from PIL import Image, ImageOps
from torchvision import transforms
import torch
import torch.nn as nn


# =====================================================
# 1. DEVICE CONFIGURATION
# =====================================================

device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

print("Using device:", device)


# =====================================================
# 2. CRNN MODEL ARCHITECTURE
# =====================================================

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

        out = torch.relu(
            self.bn1(self.conv1(x))
        )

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

        self.fc = nn.Linear(
            hidden_size * 2,
            vocab_size
        )

    def forward(self, x):

        x = self.cnn(x)

        b, c, h, w = x.size()

        x = x.permute(0, 3, 1, 2).reshape(
            b, w, c * h
        )

        x, _ = self.rnn(x)

        return self.fc(x).log_softmax(2)


# =====================================================
# 3. LOAD TRAINED MODEL
# =====================================================

CHECKPOINT_PATH = "geez_ocr_deploy.pth"

if not os.path.exists(CHECKPOINT_PATH):

    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

num_to_char = checkpoint['num_to_char']

vocab_size = checkpoint['vocab_size']

model = CRNN(
    vocab_size,
    hidden_size=512
).to(device)

model.load_state_dict(
    checkpoint['model_state_dict']
)

model.eval()

print("Ge'ez OCR model loaded successfully!")


# =====================================================
# 4. OCR AND IMAGE PREPROCESSING
# =====================================================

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
                ⚠ Please upload and crop a manuscript line.
            </div>
            """,
            None,
            current_page,
            None
        )

    # Convert image to grayscale

    img = Image.fromarray(input_img).convert('L')

    # Invert image if selected

    if invert_colors:
        img = ImageOps.invert(img)

    # Improve contrast

    img = ImageOps.autocontrast(
        img,
        cutoff=int(contrast_cutoff)
    )

    # Resize image

    w, h = img.size

    ratio = w / h

    new_w = int(64 * ratio)

    img = img.resize(
        (min(new_w, 512), 64),
        Image.Resampling.LANCZOS
    )

    # White padding

    processed_img = ImageOps.expand(
        img,
        (0, 0, max(0, 512 - img.size[0]), 0),
        fill=255
    )

    # Tensor conversion

    tensor = transforms.Compose([

        transforms.ToTensor(),

        transforms.Normalize(
            (0.5,),
            (0.5,)
        )

    ])(processed_img).unsqueeze(0).to(device)

    # =================================================
    # CRNN PREDICTION
    # =================================================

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

    # =================================================
    # SAVE RECOGNIZED LINE
    # =================================================

    line_file = "geez_line.txt"

    with open(
        line_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(prediction)

    # =================================================
    # AUTOMATIC PAGE COMPILATION
    # =================================================

    updated_page = current_page

    page_file = None

    if auto_append and prediction.strip():

        updated_page = (
            f"{current_page}\n{prediction}".strip()
            if current_page
            else prediction
        )

        page_file = "geez_manuscript_page.txt"

        with open(
            page_file,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(updated_page)

    elif current_page and current_page.strip():

        page_file = "geez_manuscript_page.txt"

        with open(
            page_file,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(current_page)

    # =================================================
    # STATUS
    # =================================================

    status_html = f"""
    <div class="status-pill success">

        <span class="check-badge">✓</span>

        <span>
            <b>Confidence:</b> {avg_conf:.1f}%
        </span>

        <span>•</span>

        <span>
            <b>Characters:</b> {len(prediction)}
        </span>

        <span>• Recognition complete</span>

    </div>
    """

    return (
        prediction,
        processed_img,
        status_html,
        line_file,
        updated_page,
        page_file
    )


# =====================================================
# 5. MANUAL ADD TO MANUSCRIPT
# =====================================================

def append_manual(current_line, full_page):

    if not current_line or not current_line.strip():

        return full_page, None, """
        <div class="status-pill warn">
            ⚠ No recognized text available to add.
        </div>
        """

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

    return updated, page_file, """
    <div class="status-pill success">
        ✓ Recognized line added to manuscript page.
    </div>
    """


# =====================================================
# 6. CLEAR MANUSCRIPT PAGE
# =====================================================

def clear_page():

    return "", None, """
    <div class="status-pill warn">
        Manuscript page cleared.
    </div>
    """


# =====================================================
# 7. PROFESSIONAL RESPONSIVE CSS
# =====================================================

custom_css = """

@import url(
'https://fonts.googleapis.com/css2?family=Noto+Serif+Ethiopic:wght@400;500;600;700&family=Inter:wght@400;500;600;700;800&display=swap'
);

:root {

    --bg: #f7f4ed;
    --surface: #fffefa;
    --surface-soft: #f5f0e7;
    --border: #e4dccb;

    --wine: #792d32;
    --wine-dark: #5e2027;
    --wine-light: #f5e9e6;

    --gold: #bd9654;

    --text: #29251f;
    --muted: #81796e;

    --green: #28734c;
}


/* PAGE */

body,
.gradio-container {

    background: var(--bg) !important;

    font-family: 'Inter', sans-serif !important;

    color: var(--text) !important;
}

.gradio-container {

    max-width: 1380px !important;

    margin: auto !important;

    padding: 15px 22px 28px !important;
}


/* HEADER */

.top-header {

    background: var(--surface);

    border: 1px solid var(--border);

    border-top: 4px solid var(--wine);

    border-radius: 12px;

    padding: 17px 23px;

    margin-bottom: 17px;

    display: flex;

    align-items: center;

    gap: 15px;

    box-shadow: 0 3px 12px rgba(50,35,20,.04);
}

.cross-icon {

    width: 48px;

    height: 48px;

    background: var(--wine-light);

    border-radius: 10px;

    display: flex;

    align-items: center;

    justify-content: center;

    flex-shrink: 0;
}

.cross-icon svg {

    width: 34px;

    height: 34px;
}

.header-text h1 {

    font-family: 'Noto Serif Ethiopic', Georgia, serif;

    font-size: clamp(1.2rem, 3vw, 1.8rem);

    font-weight: 700;

    color: var(--wine-dark);

    margin: 0;
}

.header-text p {

    color: var(--muted);

    font-size: .8rem;

    margin: 5px 0 0;
}

.header-tag {

    margin-left: auto;

    background: var(--wine-light);

    color: var(--wine);

    border-radius: 20px;

    padding: 7px 12px;

    font-size: .7rem;

    font-weight: 700;
}


/* MAIN COLUMNS */

.main-layout {

    gap: 15px !important;

    align-items: flex-start !important;
}

.main-layout > .column {

    min-width: 0 !important;
}


/* CARD DESIGN */

.ui-card {

    background: var(--surface) !important;

    border: 1px solid var(--border) !important;

    border-radius: 11px !important;

    overflow: hidden !important;

    box-shadow: 0 2px 9px rgba(50,35,20,.045) !important;

    margin-bottom: 14px !important;

    transition: box-shadow .2s ease, transform .2s ease !important;
}

.ui-card:hover {

    box-shadow: 0 5px 17px rgba(50,35,20,.09) !important;

    transform: translateY(-1px);
}

.card-header {

    padding: 12px 15px;

    background: #fbf8f1;

    border-bottom: 1px solid var(--border);

    display: flex;

    align-items: center;

    gap: 9px;

    color: var(--wine-dark);

    font-size: .91rem;

    font-weight: 700;
}

.step-number {

    width: 24px;

    height: 24px;

    border-radius: 50%;

    background: var(--wine);

    color: white;

    display: inline-flex;

    justify-content: center;

    align-items: center;

    font-size: .73rem;
}

.card-body {

    padding: 14px !important;

    gap: 10px !important;
}

.section-description {

    color: var(--muted);

    font-size: .77rem;

    line-height: 1.6;

    margin: 0 0 5px;
}


/* IMAGE */

.ui-card .image-container,
.ui-card .image-frame {

    border-radius: 8px !important;

    overflow: hidden !important;
}


/* GE'EZ TEXT */

.geez-textbox textarea {

    font-family: 'Noto Serif Ethiopic', serif !important;

    font-size: 1.2rem !important;

    line-height: 1.7 !important;

    color: #28231e !important;

    background: #fffefa !important;

    border: 1px solid var(--border) !important;

    border-radius: 8px !important;

    padding: 11px !important;
}

.geez-textbox textarea:focus {

    border-color: var(--wine) !important;

    box-shadow: 0 0 0 2px rgba(121,45,50,.08) !important;
}


/* COMPACT MANUSCRIPT EDITOR */

.manuscript-box textarea {

    font-family: 'Noto Serif Ethiopic', serif !important;

    font-size: 1.1rem !important;

    line-height: 1.7 !important;

    min-height: 105px !important;

    max-height: 150px !important;

    overflow-y: auto !important;

    background: #fffefa !important;

    border: 1px solid var(--border) !important;

    border-radius: 8px !important;

    padding: 11px !important;
}


/* BUTTONS */

.primary-wine-btn button,
.primary-wine-btn {

    background: var(--wine) !important;

    color: white !important;

    border: 1px solid var(--wine) !important;

    border-radius: 7px !important;

    font-weight: 700 !important;

    transition: all .2s ease !important;
}

.primary-wine-btn button:hover {

    background: var(--wine-dark) !important;

    transform: translateY(-1px);
}

.secondary-btn button,
.secondary-btn {

    background: white !important;

    border: 1px solid var(--border) !important;

    color: var(--wine) !important;

    border-radius: 7px !important;

    font-weight: 600 !important;
}

.secondary-btn button:hover {

    background: var(--wine-light) !important;
}


/* STATUS */

.status-pill {

    display: flex;

    align-items: center;

    flex-wrap: wrap;

    gap: 8px;

    padding: 9px 11px;

    border-radius: 8px;

    font-size: .8rem;

    margin-bottom: 7px;
}

.status-pill.success {

    background: #edf5ee;

    color: var(--green);

    border: 1px solid #c8dfcc;
}

.status-pill.warn {

    background: #f7f3eb;

    color: #76664c;

    border: 1px solid #e6dac3;
}

.check-badge {

    display: inline-flex;

    align-items: center;

    justify-content: center;

    background: var(--green);

    color: white;

    width: 21px;

    height: 21px;

    border-radius: 50%;

    font-weight: 700;
}


/* SETTINGS */

.settings-panel {

    background: #fbf8f1;

    border: 1px solid var(--border);

    border-radius: 8px;

    padding: 11px 12px;

    margin-top: 5px;
}

.settings-title {

    font-weight: 700;

    color: var(--wine-dark);

    font-size: .85rem;

    margin-bottom: 5px;
}

.dim-badge {

    background: var(--wine-light);

    border: 1px solid #ead5d0;

    color: var(--wine);

    border-radius: 7px;

    padding: 8px 4px;

    text-align: center;

    font-size: .75rem;

    font-weight: 700;

    margin-top: 20px;
}


/* FOOTER */

.footer-note {

    text-align: center;

    padding: 15px 8px;

    color: var(--muted);

    font-size: .74rem;

    border-top: 1px solid var(--border);

    margin-top: 8px;

    line-height: 1.8;
}


/* MOBILE */

@media screen and (max-width: 760px) {

    .gradio-container {

        padding: 9px !important;
    }

    .main-layout {

        flex-direction: column !important;

        gap: 10px !important;
    }

    .main-layout > .column {

        width: 100% !important;

        flex: 1 1 100% !important;
    }

    .top-header {

        padding: 13px;

        gap: 10px;
    }

    .cross-icon {

        width: 40px;

        height: 40px;
    }

    .header-tag {

        display: none;
    }

    .card-body {

        padding: 11px !important;
    }

    .geez-textbox textarea {

        font-size: 1.05rem !important;
    }

}

@media screen and (max-width: 420px) {

    .header-text h1 {

        font-size: 1.05rem;
    }

    .header-text p {

        font-size: .7rem;
    }

}

"""


# =====================================================
# 8. GRADIO INTERFACE
# =====================================================

with gr.Blocks(
    title="Ge'ez Manuscript OCR",

    theme=gr.themes.Soft(
        primary_hue="rose",
        secondary_hue="amber",
        neutral_hue="stone"
    ),

    css=custom_css

) as demo:


    # ================================================
    # HEADER
    # ================================================

    gr.HTML("""
    <div class="top-header">

        <div class="cross-icon">

            <svg viewBox="0 0 64 64"
                 fill="none"
                 xmlns="http://www.w3.org/2000/svg">

                <path d="M28 4H36V12H42V18H36V28H46V22H52V28H60V36H52V42H46V36H36V46H42V52H36V60H28V52H22V46H28V36H18V42H12V36H4V28H12V22H18V28H28V18H22V12H28V4Z"
                      fill="#bd9654"/>

                <circle cx="32" cy="32" r="5"
                        fill="#792d32"/>

            </svg>

        </div>

        <div class="header-text">

            <h1>Ge'ez Manuscript OCR</h1>

            <p>Upload • Crop • Recognize • Compile</p>

        </div>

        <div class="header-tag">
            ETHIOPIAN MANUSCRIPT DIGITIZATION
        </div>

    </div>
    """)


    # ================================================
    # MAIN DASHBOARD
    # ================================================

    with gr.Row(elem_classes=["main-layout"]):


        # ============================================
        # CONTAINER 1: IMAGE INPUT
        # ============================================

        with gr.Column(
            scale=5,
            min_width=270,
            elem_classes=["ui-card"]
        ):

            gr.HTML("""
            <div class="card-header">

                <span class="step-number">1</span>

                Manuscript Image Input

            </div>
            """)

            with gr.Column(elem_classes=["card-body"]):

                gr.HTML("""
                <p class="section-description">

                    Upload a manuscript image and crop
                    a single horizontal line.

                </p>
                """)

                image_input = gr.Image(
                    label="Upload / Crop Manuscript",
                    type="numpy",
                    height=245
                )

                extract_btn = gr.Button(
                    "✦ Extract Ge'ez Text",
                    variant="primary",
                    size="lg",
                    elem_classes=["primary-wine-btn"]
                )

                gr.HTML("""
                <div class="settings-panel">

                    <div class="settings-title">
                        ⚙ Preprocessing Settings
                    </div>

                    <p class="section-description">
                        Configure image processing before recognition.
                    </p>

                </div>
                """)

                invert_chk = gr.Checkbox(
                    label="Invert dark background",
                    value=False
                )

                auto_append_chk = gr.Checkbox(
                    label="Automatically add to manuscript",
                    value=True
                )

                cutoff_slider = gr.Slider(
                    minimum=0,
                    maximum=10,
                    value=1,
                    step=1,
                    label="Contrast Cutoff"
                )

                gr.Markdown(
                    "**Normalized CRNN image preview**"
                )

                with gr.Row(equal_height=True):

                    with gr.Column(scale=4):

                        model_view = gr.Image(
                            label="Processed image",
                            show_label=False,
                            interactive=False,
                            height=70
                        )

                    with gr.Column(scale=1):

                        gr.HTML("""
                        <div class="dim-badge">
                            64 × 512
                        </div>
                        """)


        # ============================================
        # RIGHT COLUMN
        # ============================================

        with gr.Column(
            scale=7,
            min_width=290
        ):


            # ========================================
            # CONTAINER 2: RECOGNIZED LINE
            # ========================================

            with gr.Column(elem_classes=["ui-card"]):

                gr.HTML("""
                <div class="card-header">

                    <span class="step-number">2</span>

                    Recognized Ge'ez Line

                </div>
                """)

                with gr.Column(elem_classes=["card-body"]):

                    status_display = gr.HTML("""
                    <div class="status-pill warn">
                        ● Ready — Upload a manuscript image.
                    </div>
                    """)

                    text_output = gr.Textbox(
                        label="Recognized Text",
                        lines=3,
                        max_lines=5,
                        placeholder="የግዕዝ ጽሑፍ እዚህ ይታያል...",
                        elem_classes=["geez-textbox"],
                        buttons=["copy"]
                    )

                    with gr.Row(equal_height=True):

                        append_btn = gr.Button(
                            "＋ Add to Manuscript",
                            variant="primary",
                            elem_classes=["primary-wine-btn"]
                        )

                        line_download = gr.File(
                            label="Line TXT",
                            height=60
                        )


            # ========================================
            # CONTAINER 3: COMBINED MANUSCRIPT WORKSPACE
            # ========================================

            with gr.Column(
                elem_classes=["ui-card"],
                elem_id="compiled-page-card"
            ):

                gr.HTML("""
                <div class="card-header">

                    <span class="step-number">3</span>

                    ሙሉ ገጽ — Compiled Manuscript Page

                </div>
                """)

                with gr.Column(elem_classes=["card-body"]):

                    gr.HTML("""
                    <p class="section-description">

                        Manage all recognized manuscript lines
                        in one workspace.

                    </p>
                    """)

                    # Compact manuscript editor

                    page_output = gr.Textbox(
                        label="Manuscript Transcription",
                        lines=4,
                        max_lines=4,
                        placeholder="Your compiled Ge'ez manuscript appears here...",
                        elem_classes=[
                            "geez-textbox",
                            "manuscript-box"
                        ],
                        buttons=["copy"]
                    )

                    # Page status

                    page_status = gr.HTML("""
                    <div class="status-pill warn">
                        Manuscript workspace ready.
                    </div>
                    """)

                    # All manuscript controls together

                    with gr.Row(equal_height=True):

                        append_btn

                        clear_btn = gr.Button(
                            "Clear",
                            variant="secondary",
                            elem_classes=["secondary-btn"]
                        )

                        page_download = gr.File(
                            label="Download TXT",
                            height=60
                        )


    # ================================================
    # FOOTER
    # ================================================

    gr.HTML("""
    <div class="footer-note">

        <b>Ge'ez Manuscript OCR</b>

        <br>

        Preserving Ethiopian manuscript heritage
        through Artificial Intelligence and Deep Learning.

        <br>

        <span style="color:#bd9654">
            Digital Preservation • Recognition • Accessibility
        </span>

    </div>
    """)


    # ================================================
    # 9. EVENT CONNECTIONS
    # ================================================

    # OCR EXTRACTION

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
            page_download
        ]

    ).then(

        fn=lambda: """
        <div class="status-pill success">
            ✓ Manuscript updated successfully.
        </div>
        """,

        inputs=[],

        outputs=[page_status]

    )


    # MANUAL ADD TO MANUSCRIPT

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


    # CLEAR MANUSCRIPT

    clear_btn.click(

        fn=clear_page,

        inputs=[],

        outputs=[
            page_output,
            page_download,
            page_status
        ]

    )


# =====================================================
# 10. LAUNCH
# =====================================================

is_render = "PORT" in os.environ

demo.launch(

    server_name="0.0.0.0" if is_render else None,

    server_port=int(
        os.environ.get("PORT", 7860)
    ),

    share=not is_render

)
