import cv2 
from ultralytics import YOLO
from PIL import Image
from torchvision.transforms import v2

model = YOLO('yolo.pt')

class detection():
    def __init__(self,model):
        self.model = model
        
        self.transform = v2.Compose([
            v2.Resize((640,640)),
            v2.ToPILImage("RGB")
        ])
    
    def load_image(self,img):
        my_img = Image.open('temp/detection.png').convert("RGB")
        trans_img = self.transform(my_img)
        return trans_img
        
    def Yolo_detection(self,img):
        return
        
