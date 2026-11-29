# Multi-Label Chest X-Ray Abnormality Detection

Deep Learning project by Rishi Kumar and Fahad Memon.

ResNet50 and DenseNet121 fine-tuned to detect 7 findings (Mass, Nodule, Pneumonia,
Consolidation, Hernia, Infiltration, Effusion) plus No Finding on chest X-rays,
with Grad-CAM heatmaps and a Streamlit demo app.

## Results (10,000 test images)
| Model | Macro ROC-AUC | Macro PR-AUC | Macro F1 |
|---|---|---|---|
| ResNet50 | 0.751 | 0.335 | 0.376 |
| DenseNet121 | 0.751 | 0.324 | 0.357 |


## Dataset
NIH ChestX-ray14 (https://nihcc.app.box.com/v/ChestXray-NIHCC), data provided by the
NIH Clinical Center. We used a 224×224 resized copy from Kaggle. The dataset is not
included in this repository.

## Run the app
The trained models and thresholds are already in `app/models/`.

1. `cd app`
2. `pip install -r requirements.txt`
3. `streamlit run app.py`

## Training
Open `notebook/Chest_Xray_project.ipynb` in Google Colab with a T4 GPU.

For education and research only. Not a medical diagnosis tool.