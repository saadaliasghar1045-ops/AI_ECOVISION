import cv2 
from ultralytics import YOLO
from PIL import Image
from torchvision.transforms import v2
import matplotlib.pyplot as plt

model = YOLO('yolo.pt')

class detection():
    def __init__(self,model):
        self.model = model
        
        self.transform = v2.Compose([
            v2.Resize((640,640)),
            v2.ToPILImage("RGB")
        ])
    
    def load_image(self,img):
        my_img = Image.open(img).convert("RGB")
        trans_img = self.transform(my_img)
        plt.imshow(trans_img)
        plt.show()
        return trans_img
        
    def Yolo_detection(self,img):
        return
    
# pipe = detection(model)
# pipe.load_image('temp/detection.png')
      
      
from PIL import Image
from ultralytics import YOLO

# model = YOLO("yolo11n.pt")
pil_img = Image.open("temp/3.png").convert("RGB")

results = model(pil_img,conf=0.25)

# 1. Draw boxes using Ultralytics (returns a BGR numpy array)
annotated_bgr = results[0].plot()
print(len(results[0].boxes))

# 2. Convert BGR to RGB and load back into PIL
annotated_pil = Image.fromarray(annotated_bgr[..., ::-1])

# Show or save the result
annotated_pil.show()
# annotated_pil.save("output.jpg")
  
