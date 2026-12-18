from ultralytics import YOLOE
from ultralytics.utils.plotting import save_one_box
from PIL import Image
import matplotlib.pyplot as plt
from transformers import pipeline
import torch 


classes = [
    "plastic bottle", "plastic bag", "plastic cup", "food wrapper",
    "soda can", "tin can",
    "glass bottle", "glass jar",
    "cardboard box ","paper", "newspaper", "paper cup","wrapper","crumpled paper",
    "banana peel", "fruit peel", "leftover food",
    "mobile phone", "charger", "cable", "battery", "keyboard",
]

class PIPELINE():
  def __init__(self,path,classes,conf,iou,clip_model,labels,device):

    # self.transform = transform
    self.classes = classes
    self.conf = conf
    self.model = YOLOE(path)
    self.iou = iou
    self.model.set_classes(self.classes)
    self.clip = clip_model
    self.clip = clip = pipeline(
      "zero-shot-image-classification",
      model=clip_model,
      device=device
    )
    self.labels = labels

  def detect_image(self,img,padding):
    img = Image.open(img).convert("RGB")
    results = self.model.predict(
        source=img,
        stream=False,
        verbose=False,
        conf = self.conf,
        iou=self.iou
        )
    objects = []
    for r in results:
        for box in r.boxes:
            cls = int(box.cls)
            conf = float(box.conf)
            cropped_img = save_one_box(box.xyxy, r.orig_img,pad=padding, save=False)
            objects.append(cropped_img)
    return objects

  def annotate_image(self, img):
    if not isinstance(img, Image.Image):
      img = Image.open(img).convert("RGB")
    else:
      img = img.convert("RGB").resize((512, 512), resample=Image.Resampling.LANCZOS)

    results = self.model.predict(
        source=img,
        stream=False,
        verbose=False,
        conf = self.conf,
        iou=self.iou
        )
    
    annotated_bgr = results[0].plot()
    return Image.fromarray(annotated_bgr[..., ::-1])
  
  def clip_it(self,crop):
    matches = self.clip(
      crop,
      candidate_labels = list(self.labels.keys()),
      hypothesis_template="{}"
    )
  
      # clip returns {score:_____,label:_____}
    best_match = matches[0]
      
    material = [self.labels[best_match['label']],best_match["score"]]
    return material,best_match['label']

    
LABELS = {
    "a photo of cardboard waste": "cardboard",
    "a photo of paper waste": "paper",
    "a photo of a plastic item": "plastic",
    "a photo of a glass item": "glass",
    "a photo of a metal item": "metal",
    "a photo of food waste": "organic",
    "a photo of electronic waste": "e-waste"
}

# print("libraries loaded")
# pipe = PIPELINE("src/models/yoloe-26s-seg.pt",classes,0.1,0.15,"openai/clip-vit-base-patch32",LABELS,device = "cuda" if torch.cuda.is_available() else "cpu")
# ans = pipe.detect_image("src/pipeline/temp/bottle.jpeg",10)
# print("detection completed")
# img = ans[0]["object_img"]
# image = Image.fromarray(img)
# material,desc = pipe.clip_it(image)
# print(f"{material[0]} ==> {material[1]} ==> {desc}")
# plt.imshow(img)
# plt.show()