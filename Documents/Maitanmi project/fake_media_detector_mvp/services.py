import random, io
from PIL import Image
import torch, torchaudio
from models import audio_model, audio_processor, image_model, image_extractor, text_pipeline

def risk_label(score):
    if score < 0.3: return "High Risk"
    elif score < 0.5: return "Medium Risk"
    else: return "Low Risk"

# AUDIO
async def analyze_audio(file):
    waveform, sr = torchaudio.load(file.file)
    inputs = audio_processor(waveform.squeeze().numpy(), sampling_rate=sr, return_tensors="pt")
    with torch.no_grad():
        logits = audio_model(**inputs).logits
    pred = torch.argmax(logits, dim=-1).item()
    label = audio_model.config.id2label[pred]
    return {"media_type":"audio","verdict":label,"confidence":float(torch.softmax(logits, dim=-1)[0][pred]),"risk_level":risk_label(float(torch.softmax(logits, dim=-1)[0][pred]))}

# IMAGE
async def analyze_image(file):
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    inputs = image_extractor(images=image, return_tensors="pt")
    with torch.no_grad():
        logits = image_model(**inputs).logits
    pred = torch.argmax(logits, dim=-1).item()
    label = image_model.config.id2label[pred]
    score = float(torch.softmax(logits, dim=-1)[0][pred])
    return {"media_type":"image","verdict":label,"confidence":score,"risk_level":risk_label(score)}

# VIDEO (use random scoring for MVP)
async def analyze_video(file):
    score = round(random.uniform(0,1),2)
    return {"media_type":"video","verdict":"Likely Fake" if score<0.5 else "Likely Real","confidence":"High" if score<0.3 or score>0.7 else "Medium","risk_level":risk_label(score)}

# TEXT
async def analyze_text(text):
    result = text_pipeline(text)[0]
    score = result['score']
    return {"media_type":"text","verdict":result['label'],"confidence":score,"risk_level":risk_label(score)}
