import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import gradio as gr
import numpy as np
from PIL import Image
from skimage.color import rgb2lab, lab2rgb

device = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# Self Attention
# =========================
class SelfAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.query = nn.Conv2d(channels, channels // 8, 1)
        self.key   = nn.Conv2d(channels, channels // 8, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, H, W = x.size()
        q = self.query(x).view(B, -1, H * W).permute(0, 2, 1)
        k = self.key(x).view(B, -1, H * W)
        v = self.value(x).view(B, -1, H * W)
        attn = self.softmax(torch.bmm(q, k))
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(B, C, H, W)
        return self.gamma * out + x

# =========================
# Generator
# =========================
class DeOldifyGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)

        self.enc0 = nn.Sequential(
            nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False),
            resnet.bn1,
            resnet.relu,
        )
        self.enc0[0].weight.data = resnet.conv1.weight.data.mean(dim=1, keepdim=True)

        self.pool  = resnet.maxpool
        self.enc1  = resnet.layer1
        self.enc2  = resnet.layer2
        self.enc3  = resnet.layer3
        self.enc4  = resnet.layer4

        self.attn1 = SelfAttention(512)
        self.attn2 = SelfAttention(256)

        self.dec4 = self._up_block(512, 256)
        self.dec3 = self._up_block(512, 128)
        self.dec2 = self._up_block(256, 64)
        self.dec1 = self._up_block(128, 64)
        self.dec0 = self._up_block(128, 32)

        self.final = nn.Sequential(nn.Conv2d(32, 2, 1), nn.Tanh())

    def _up_block(self, in_c, out_c):
        return nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, 4, stride=2, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        e0 = self.enc0(x)
        ep = self.pool(e0)
        e1 = self.enc1(ep)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b  = self.attn1(e4)
        d4 = self.attn2(self.dec4(b))
        d3 = self.dec3(torch.cat([d4, e3], dim=1))
        d2 = self.dec2(torch.cat([d3, e2], dim=1))
        d1 = self.dec1(torch.cat([d2, e1], dim=1))
        d0 = self.dec0(torch.cat([d1, e0], dim=1))
        return self.final(d0)

# =========================
# Load Model
# =========================
model = DeOldifyGenerator().to(device)

checkpoint = torch.load("new_deoldify_best.pth", map_location=device)
model.load_state_dict(checkpoint['generator_state_dict'])

model.eval()

# =========================
# Inference Function
# =========================
def colorize(image):
    image = image.convert("RGB")
    w, h = image.size

    # resize for model
    img_256 = image.resize((256, 256))
    img_np  = np.array(img_256, dtype=np.float32) / 255.0

    lab = rgb2lab(img_np).astype(np.float32)
    L   = torch.from_numpy(lab[:, :, 0:1]).permute(2, 0, 1).unsqueeze(0).to(device)
    L   = L / 50.0 - 1.0

    with torch.no_grad():
        ab = model(L) * 110.0
        ab = F.interpolate(ab, size=(h, w), mode='bilinear', align_corners=False)

    # merge
    img_np_orig = np.array(image, dtype=np.float32) / 255.0
    L_orig      = rgb2lab(img_np_orig).astype(np.float32)[:, :, 0]
    ab_np       = ab.squeeze().permute(1, 2, 0).cpu().numpy()

    lab_out = np.concatenate([L_orig[:, :, None], ab_np], axis=2)
    rgb_out = (lab2rgb(lab_out) * 255).astype(np.uint8)

    return Image.fromarray(rgb_out)

# =========================
# Gradio UI
# =========================
with gr.Blocks() as demo:
    gr.Markdown("## 🎨 Image Colorization (DeOldify Style)")

    with gr.Row():
        input_image = gr.Image(type="pil", label="Upload Image")
        output_image = gr.Image(type="pil", label="Colorized Image")

    btn = gr.Button("Colorize")

    btn.click(fn=colorize, inputs=input_image, outputs=output_image)

demo.launch()