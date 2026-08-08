import torch
import cv2
import numpy as np
from torchvision import transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Auto-load model directly from GitHub
model = torch.hub.load(
    'xahidbuffon/FUnIE-GAN',
    'funiegan',
    pretrained=True
)

model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.ToTensor()
])

def enhance_funie(image):
    img = cv2.resize(image, (256,256))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)

    output = output.squeeze().cpu().numpy()
    output = np.transpose(output, (1,2,0))
    output = (output * 255).clip(0,255).astype(np.uint8)
    output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

    return output
