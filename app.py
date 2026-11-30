import os
import gradio as gr
from PIL import Image, ImageOps
from torchvision import transforms
import torch
import torch.nn as nn

device = torch.device('cpu')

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

# 2. Load Weights & Vocabulary
checkpoint = torch.load('geez_ocr_deploy.pth', map_location=device, weights_only=False)
num_to_char = checkpoint['num_to_char']
vocab_size = checkpoint['vocab_size']

model = CRNN(vocab_size, hidden_size=512).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 3. Prediction Function
def predict_and_save(input_img):
    if input_img is None:
        return "Please upload or crop an image.", None

    img = Image.fromarray(input_img).convert('L')
    img = ImageOps.autocontrast(img, cutoff=1)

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
        out = model(tensor)
        chars = torch.argmax(out[0], dim=1)
        res, prev = [], -1
        for c in chars:
            val = c.item()
            if val != prev and val != 0:
                res.append(num_to_char[val])
            prev = val
        prediction = "".join(res)

    file_path = "geez_prediction.txt"
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(prediction)

    return prediction, file_path

# 4. Gradio UI
with gr.Blocks() as demo:
    gr.HTML("<h1 style='text-align: center; color: #2d3436;'>🇪🇹 Ge'ez OCR System</h1>")
    gr.Markdown("### Instructions: Upload an image, use the crop tool to select a single line of text, and click 'Extract'.")

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(label="Input Image", show_label=False, type="numpy")
            submit_btn = gr.Button("Extract Text", variant="primary")

        with gr.Column(scale=1):
            text_output = gr.Textbox(
                label="Extracted Ge'ez Text",
                lines=8,
                placeholder="The prediction will appear here...",
                buttons=["copy"]
            )
            file_download = gr.File(label="Download result (.txt)")

    submit_btn.click(
        fn=predict_and_save,
        inputs=image_input,
        outputs=[text_output, file_download]
    )

    gr.Markdown("---")
    gr.Markdown("**Tip:** For the best results, ensure the text is horizontal and use the crop tool to isolate one line at a time.")

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860)),
    theme=gr.themes.Soft(),
    css=".gradio-container {background-color: #f7f9fc}"
)
