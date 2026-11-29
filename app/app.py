"""
Multi-Label Chest X-Ray Abnormality Detection - Streamlit demo
Run with:  streamlit run app.py
For education and research only. Not a medical diagnosis tool.
"""

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms


# ---------------- settings ----------------

LABELS = ['Mass', 'Nodule', 'Pneumonia', 'Consolidation',
          'Hernia', 'Infiltration', 'Effusion', 'No Finding']
DISEASES = LABELS[:-1]

MODEL_DIR = Path(__file__).parent / 'models'
IMG_SIZE = 224
MODEL_CHOICES = {'ResNet50': 'resnet50', 'DenseNet121': 'densenet121'}

TEAM = ['Rishi Kumar', 'Fahad Memon']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# same preprocessing as val/test in the notebook (no augmentation)
preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ---------------- grad-cam ----------------

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self.save_activation)

    def save_activation(self, module, inputs, output):
        self.activations = output
        # during normal predictions (no_grad) there are no gradients to catch
        if output.requires_grad:
            output.register_hook(self.save_gradient)

    def save_gradient(self, grad):
        self.gradients = grad

    def make_heatmap(self, image_tensor, class_idx):
        self.model.zero_grad()
        logits = self.model(image_tensor.unsqueeze(0).to(device))
        logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1)
        cam = torch.relu(cam)[0]

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam = F.interpolate(cam[None, None], size=(IMG_SIZE, IMG_SIZE),
                            mode='bilinear', align_corners=False)[0, 0]
        return cam.detach().cpu().numpy()


# ---------------- loading ----------------

def build_model(name):
    # weights=None: we don't need imagenet weights, we load our own trained ones
    if name == 'resnet50':
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(LABELS))
        target_layer = model.layer4
    else:
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, len(LABELS))
        target_layer = model.features.denseblock4
    return model, target_layer


@st.cache_resource
def load_model(name):
    model, target_layer = build_model(name)
    state = torch.load(MODEL_DIR / f'{name}_best.pth', map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, GradCAM(model, target_layer)


@st.cache_data
def load_thresholds():
    with open(MODEL_DIR / 'thresholds.json') as f:
        return json.load(f)


def missing_files():
    needed = ['resnet50_best.pth', 'densenet121_best.pth', 'thresholds.json']
    return [f for f in needed if not (MODEL_DIR / f).exists()]


# ---------------- helpers ----------------

def predict(model, image_tensor):
    with torch.no_grad():
        logits = model(image_tensor.unsqueeze(0).to(device))
    return torch.sigmoid(logits)[0].cpu().numpy()


def make_overlay(gray_img, cam, opacity):
    base = np.array(gray_img.convert('RGB').resize((IMG_SIZE, IMG_SIZE))) / 255.0
    heat = matplotlib.colormaps['jet'](cam)[..., :3]
    mixed = (1 - opacity) * base + opacity * heat
    out = Image.fromarray((mixed * 255).astype(np.uint8))
    return out.resize((448, 448), Image.BILINEAR)


def score_chart(probs, thresholds):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    y = np.arange(len(LABELS))
    colors = ['#dc2626' if p >= t else '#94a3b8' for p, t in zip(probs, thresholds)]

    ax.barh(y, probs, color=colors, height=0.6)
    ax.scatter(thresholds, y, marker='|', s=400, color='black', label='threshold', zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(LABELS)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel('probability')
    ax.legend(loc='lower right', frameon=False, fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    return fig


# ---------------- page ----------------

st.set_page_config(page_title='Chest X-Ray Abnormality Detection', page_icon='🩻', layout='wide')

st.title('Multi-Label Chest X-Ray Abnormality Detection')
st.caption('Upload a frontal chest X-ray to see a score for 7 findings plus No Finding, '
           'and a Grad-CAM heatmap of where the model looked.')
st.warning('For education and research only. This app does not give a medical diagnosis.')

missing = missing_files()
if missing:
    st.error('Missing files in the `models` folder: ' + ', '.join(missing) +
             '. Download them from your Google Drive project folder and put them in `models/`.')
    st.stop()

# sidebar
with st.sidebar:
    st.header('Settings')
    model_label = st.radio('Model', list(MODEL_CHOICES.keys()))
    opacity = st.slider('Heatmap opacity', 0.1, 0.8, 0.4, 0.05)

    st.divider()
    st.subheader('About')
    st.write('Deep Learning Project. ResNet50 and DenseNet121 fine-tuned on a subset of '
             'NIH ChestX-ray14 (224×224). Thresholds were tuned per label on the validation set.')
    st.write('Team: ' + ', '.join(TEAM))
    st.caption(f'Running on: {device.type.upper()}')

model_name = MODEL_CHOICES[model_label]
model, cam = load_model(model_name)
thresholds = np.array(load_thresholds()[model_name])

uploaded = st.file_uploader('Upload a chest X-ray (PNG or JPG)', type=['png', 'jpg', 'jpeg'])

if uploaded is None:
    st.info('Upload an image to get started.')
    st.stop()

xray = Image.open(uploaded).convert('L')
tensor = preprocess(xray)
probs = predict(model, tensor)
predicted = [l for l, p, t in zip(LABELS, probs, thresholds) if p >= t]

# results
left, right = st.columns([1, 1.3])

with left:
    st.subheader('X-ray')
    st.image(xray.resize((448, 448)), caption='Uploaded image')

with right:
    st.subheader(f'Results ({model_label})')

    if not predicted:
        st.info('No label is above its threshold.')
    else:
        found_diseases = [l for l in predicted if l != 'No Finding']
        if found_diseases:
            st.markdown('**Predicted findings:** ' + ', '.join(found_diseases))
        if 'No Finding' in predicted:
            st.markdown('**No Finding** is above its threshold.')

    fig = score_chart(probs, thresholds)
    st.pyplot(fig)
    plt.close(fig)

    with st.expander('Show scores as a table'):
        table = pd.DataFrame({
            'label': LABELS,
            'probability': np.round(probs, 3),
            'threshold': thresholds,
            'predicted': ['yes' if p >= t else 'no' for p, t in zip(probs, thresholds)],
        })
        st.dataframe(table, hide_index=True)

# grad-cam
st.divider()
st.subheader('Grad-CAM heatmaps')
st.info('**How to read the heatmaps:** red areas influenced the score the most, blue areas the least. '
        'A heatmap shows what the model looked at, not proof that a finding is there.')

default = [l for l in predicted if l != 'No Finding']
if not default:
    default = [DISEASES[int(np.argmax(probs[:len(DISEASES)]))]]   # highest scoring disease

chosen = st.multiselect('Labels to explain', LABELS, default=default)

if chosen:
    cols = st.columns(min(len(chosen), 3))
    for k, label in enumerate(chosen):
        i = LABELS.index(label)
        heatmap = cam.make_heatmap(tensor, i)
        with cols[k % len(cols)]:
            st.image(make_overlay(xray, heatmap, opacity), caption=f'{label}: {probs[i]:.2f}')