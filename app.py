
import os
import gradio as gr
from PIL import Image, ImageOps
from torchvision import transforms
import torch
import torch.nn as nn

# ==========================================
# 1. DEVICE CONFIGURATION
# ==========================================

device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

print("Using device:", device)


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


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

CHECKPOINT_PATH = "geez_ocr_deploy.pth"

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(
        f"Model checkpoint not found: {CHECKPOINT_PATH}"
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


# ==========================================
# 4. IMAGE PREPROCESSING AND OCR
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
            current_page,
            None
        )

    # Convert image to grayscale

    img = Image.fromarray(input_img).convert('L')

    # Optional color inversion

    if invert_colors:
        img = ImageOps.invert(img)

    # Improve contrast

    img = ImageOps.autocontrast(
        img,
        cutoff=int(contrast_cutoff)
    )

    # Resize to 64 x 512

    w, h = img.size

    ratio = w / h

    new_w = int(64 * ratio)

    img = img.resize(
        (min(new_w, 512), 64),
        Image.Resampling.LANCZOS
    )

    # Add white padding

    processed_img = ImageOps.expand(
        img,
        (0, 0, max(0, 512 - img.size[0]), 0),
        fill=255
    )

    # Convert to tensor and normalize

    tensor = transforms.Compose([

        transforms.ToTensor(),

        transforms.Normalize(
            (0.5,),
            (0.5,)
        )

    ])(processed_img).unsqueeze(0).to(device)

    # ======================================
    # CRNN PREDICTION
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

        # CTC Greedy Decoding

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
    # SAVE RECOGNIZED LINE
    # ======================================

    line_file = "geez_line.txt"

    with open(
        line_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(prediction)

    # ======================================
    # AUTO APPEND TO MANUSCRIPT PAGE
    # ======================================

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

    # ======================================
    # STATUS DISPLAY
    # ======================================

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


# ==========================================
# 5. MANUAL ADD TO PAGE
# ==========================================

def append_manual(current_line, full_page):

    if not current_line or not current_line.strip():

        return full_page, None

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

    return updated, page_file


# ==========================================
# 6. CLEAR COMPILED PAGE
# ==========================================

def clear_page():

    return "", None


# ==========================================
# 7. PROFESSIONAL RESPONSIVE CSS
# ==========================================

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


/* GENERAL PAGE */

body,
.gradio-container {

    background: var(--bg) !important;

    font-family: 'Inter', sans-serif !important;

    color: var(--text) !important;
}

.gradio-container {

    max-width: 1450px !important;

    margin: auto !important;

    padding: 18px 24px 35px !important;
}


/* HEADER */

.top-header {

    background: var(--surface);

    border: 1px solid var(--border);

    border-top: 4px solid var(--wine);

    border-radius: 14px;

    padding: 22px 27px;

    margin-bottom: 22px;

    display: flex;

    align-items: center;

    gap: 18px;

    box-shadow: 0 4px 15px rgba(50,35,20,.04);
}

.cross-icon {

    width: 58px;

    height: 58px;

    background: var(--wine-light);

    border-radius: 12px;

    display: flex;

    align-items: center;

    justify-content: center;

    flex-shrink: 0;
}

.header-text h1 {

    font-family: 'Noto Serif Ethiopic', Georgia, serif;

    font-size: clamp(1.3rem, 3vw, 2rem);

    font-weight: 700;

    color: var(--wine-dark);

    margin: 0;
}

.header-text p {

    color: var(--muted);

    font-size: .88rem;

    margin: 6px 0 0;
}

.header-tag {

    margin-left: auto;

    padding: 8px 13px;

    background: var(--wine-light);

    color: var(--wine);

    border-radius: 30px;

    font-size: .75rem;

    font-weight: 700;

    white-space: nowrap;
}


/* MAIN LAYOUT */

.main-layout {

    gap: 20px !important;

    align-items: flex-start !important;
}

.main-layout > .column {

    min-width: 0 !important;
}


/* CARDS */

.ui-card {

    background: var(--surface) !important;

    border: 1px solid var(--border) !important;

    border-radius: 13px !important;

    overflow: hidden !important;

    box-shadow: 0 3px 12px rgba(50,35,20,.045) !important;

    margin-bottom: 17px !important;
}

.card-header {

    padding: 15px 18px;

    background: #fbf8f1;

    border-bottom: 1px solid var(--border);

    display: flex;

    align-items: center;

    gap: 11px;

    color: var(--wine-dark);

    font-size: .96rem;

    font-weight: 700;
}

.step-number {

    width: 27px;

    height: 27px;

    border-radius: 50%;

    background: var(--wine);

    color: white;

    display: inline-flex;

    justify-content: center;

    align-items: center;

    font-size: .78rem;
}

.card-body {

    padding: 19px !important;

    gap: 13px !important;
}

.section-description {

    color: var(--muted);

    font-size: .82rem;

    line-height: 1.7;

    margin: 0 0 10px;
}


/* IMAGE */

.ui-card .image-container,
.ui-card .image-frame {

    border-radius: 9px !important;

    overflow: hidden !important;
}

.ui-card img {

    border-radius: 8px;
}


/* INPUTS */

input,
textarea {

    border-radius: 8px !important;
}

.geez-textbox textarea {

    font-family: 'Noto Serif Ethiopic', serif !important;

    font-size: 1.35rem !important;

    line-height: 1.9 !important;

    color: #28231e !important;

    background: #fffefa !important;

    border: 1px solid var(--border) !important;

    border-radius: 9px !important;

    padding: 13px !important;

    min-height: 110px !important;
}

.geez-textbox textarea:focus {

    border-color: var(--wine) !important;

    box-shadow: 0 0 0 2px rgba(121,45,50,.08) !important;
}


/* BUTTONS */

.primary-wine-btn button,
.primary-wine-btn {

    background: var(--wine) !important;

    color: white !important;

    border: 1px solid var(--wine) !important;

    border-radius: 8px !important;

    font-weight: 700 !important;

    transition: all .2s ease !important;
}

.primary-wine-btn button:hover,
.primary-wine-btn:hover {

    background: var(--wine-dark) !important;

    transform: translateY(-1px);

    box-shadow: 0 5px 12px rgba(121,45,50,.16);
}

.secondary-btn button,
.secondary-btn {

    background: white !important;

    border: 1px solid var(--border) !important;

    color: var(--wine) !important;

    border-radius: 8px !important;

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

    gap: 10px;

    padding: 12px 14px;

    border-radius: 9px;

    font-size: .85rem;

    margin-bottom: 9px;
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

    width: 23px;

    height: 23px;

    border-radius: 50%;

    font-weight: 700;
}


/* SETTINGS - ALWAYS VISIBLE */

.settings-panel {

    background: #fbf8f1;

    border: 1px solid var(--border);

    border-radius: 10px;

    padding: 15px;

    margin-top: 8px;
}

.settings-title {

    font-weight: 700;

    color: var(--wine-dark);

    font-size: .9rem;

    margin-bottom: 12px;
}

.dim-badge {

    background: var(--wine-light);

    border: 1px solid #ead5d0;

    color: var(--wine);

    border-radius: 8px;

    padding: 10px 5px;

    text-align: center;

    font-size: .78rem;

    font-weight: 700;

    margin-top: 22px;
}


/* FOOTER */

.footer-note {

    text-align: center;

    padding: 22px 10px;

    color: var(--muted);

    font-size: .78rem;

    border-top: 1px solid var(--border);

    margin-top: 12px;

    line-height: 1.9;
}


/* RESPONSIVE DESIGN */

@media screen and (max-width: 760px) {

    .gradio-container {

        padding: 10px !important;
    }

    .main-layout {

        flex-direction: column !important;

        gap: 12px !important;
    }

    .main-layout > .column {

        width: 100% !important;

        flex: 1 1 100% !important;
    }

    .top-header {

        padding: 14px;

        gap: 11px;
    }

    .cross-icon {

        width: 43px;

        height: 43px;
    }

    .cross-icon svg {

        width: 32px;

        height: 32px;
    }

    .header-tag {

        display: none;
    }

    .card-body {

        padding: 13px !important;
    }

    .geez-textbox textarea {

        font-size: 1.15rem !important;
    }
}

@media screen and (max-width: 420px) {

    .header-text h1 {

        font-size: 1.15rem;
    }

    .header-text p {

        font-size: .72rem;
    }

}

"""


# ==========================================
# 8. PROFESSIONAL GRADIO INTERFACE
# ==========================================

with gr.Blocks(
    title="Ge'ez Manuscript OCR",

    theme=gr.themes.Soft(
        primary_hue="rose",
        secondary_hue="amber",
        neutral_hue="stone"
    ),

    css=custom_css

) as demo:


    # ======================================
    # HEADER
    # ======================================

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

            <p>
                Upload • Crop • Recognize • Compile
            </p>

        </div>

        <div class="header-tag">

            ETHIOPIAN MANUSCRIPT DIGITIZATION

        </div>

    </div>
    """)


    # ======================================
    # MAIN TWO-COLUMN LAYOUT
    # ======================================

    with gr.Row(elem_classes=["main-layout"]):


        # ==================================
        # LEFT COLUMN: IMAGE AND SETTINGS
        # ==================================

        with gr.Column(
            scale=5,
            min_width=280,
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
                    a single horizontal text line.

                </p>
                """)

                # IMAGE UPLOAD AND CROP

                image_input = gr.Image(
                    label="Upload or Crop Manuscript",
                    type="numpy",
                    height=300
                )

                # EXTRACTION BUTTON

                extract_btn = gr.Button(
                    "✦  Extract Ge'ez Text",
                    variant="primary",
                    size="lg",
                    elem_classes=["primary-wine-btn"]
                )


                # ==================================
                # ALWAYS VISIBLE SETTINGS
                # ==================================

                gr.HTML("""
                <div class="settings-panel">

                    <div class="settings-title">
                        ⚙ Preprocessing & Model Settings
                    </div>

                    <p class="section-description">
                        Configure the image before recognition.
                    </p>

                </div>
                """)

                invert_chk = gr.Checkbox(
                    label="Invert dark background",
                    value=False
                )

                auto_append_chk = gr.Checkbox(
                    label="Automatically add recognized line to page",
                    value=True
                )

                cutoff_slider = gr.Slider(
                    minimum=0,
                    maximum=10,
                    value=1,
                    step=1,
                    label="Contrast Cutoff"
                )


                # ==================================
                # PROCESSED IMAGE PREVIEW
                # ==================================

                gr.Markdown(
                    "**Processed image preview**"
                )

                with gr.Row(equal_height=True):

                    with gr.Column(scale=4):

                        model_view = gr.Image(
                            label="Normalized CRNN Input",
                            show_label=True,
                            interactive=False,
                            height=85
                        )

                    with gr.Column(scale=1):

                        gr.HTML("""
                        <div class="dim-badge">
                            64 × 512
                        </div>
                        """)


        # ==================================
        # RIGHT COLUMN
        # ==================================

        with gr.Column(
            scale=7,
            min_width=300
        ):


            # ==================================
            # CARD 2: RECOGNIZED LINE
            # ==================================

            with gr.Column(elem_classes=["ui-card"]):

                gr.HTML("""
                <div class="card-header">

                    <span class="step-number">2</span>

                    Recognized Ge'ez Line

                </div>
                """)

                with gr.Column(elem_classes=["card-body"]):

                    gr.HTML("""
                    <p class="section-description">

                        The model's recognized transcription
                        appears here. You can review and edit it.

                    </p>
                    """)


                    # RECOGNITION STATUS

                    status_display = gr.HTML("""
                    <div class="status-pill warn">

                        <span>●</span>

                        Ready — Upload and crop a manuscript line.

                    </div>
                    """)


                    # RECOGNIZED TEXT

                    text_output = gr.Textbox(
                        label="Recognized Transcription",
                        lines=4,
                        max_lines=8,
                        placeholder="የግዕዝ ጽሑፍ እዚህ ይታያል...",
                        elem_classes=["geez-textbox"],
                        buttons=["copy"]
                    )


                    # ACTION BUTTONS

                    with gr.Row(equal_height=True):

                        append_btn = gr.Button(
                            "＋ Add to Manuscript Page",
                            variant="primary",
                            elem_classes=["primary-wine-btn"]
                        )

                        line_download = gr.File(
                            label="Line TXT",
                            height=65
                        )


            # ==================================
            # CARD 3: COMPILED MANUSCRIPT PAGE
            # ==================================

            with gr.Column(
                elem_classes=["ui-card"],
                elem_id="compiled-page-card"
            ):

                gr.HTML("""
                <div class="card-header">

                    <span class="step-number">3</span>

                    Compiled Manuscript Page

                </div>
                """)

                with gr.Column(elem_classes=["card-body"]):

                    gr.HTML("""
                    <p class="section-description">

                        Combine recognized lines into a complete
                        digital manuscript transcription.

                    </p>
                    """)


                    # COMPILED PAGE TEXT

                    page_output = gr.Textbox(
                        label="Complete Manuscript Transcription",
                        lines=8,
                        max_lines=18,
                        placeholder="Your compiled Ge'ez manuscript text will appear here...",
                        elem_classes=["geez-textbox"],
                        buttons=["copy"]
                    )


                    # PAGE ACTIONS

                    with gr.Row(equal_height=True):

                        clear_btn = gr.Button(
                            "Clear Page",
                            variant="secondary",
                            elem_classes=["secondary-btn"]
                        )

                        page_download = gr.File(
                            label="Full Page TXT",
                            height=65
                        )


    # ======================================
    # FOOTER
    # ======================================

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


    # ======================================
    # 9. EVENT CONNECTIONS
    # ======================================

    # EXTRACT GE'EZ TEXT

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
    )


    # MANUALLY ADD LINE TO PAGE

    append_btn.click(
        fn=append_manual,

        inputs=[
            text_output,
            page_output
        ],

        outputs=[
            page_output,
            page_download
        ]
    )


    # CLEAR MANUSCRIPT PAGE

    clear_btn.click(
        fn=clear_page,

        inputs=[],

        outputs=[
            page_output,
            page_download
        ]
    )


# ==========================================
# 10. LAUNCH APPLICATION
# ==========================================

is_render = "PORT" in os.environ

demo.launch(

    server_name="0.0.0.0" if is_render else None,

    server_port=int(
        os.environ.get("PORT", 7860)
    ),

    share=not is_render

)
