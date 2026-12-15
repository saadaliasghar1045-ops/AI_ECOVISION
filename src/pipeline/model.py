from ultralytics import YOLOE
from ultralytics.utils.plotting import save_one_box

class PIPELINE():
  def __init__(self,path,classes,conf):

    # self.transform = transform
    self.classes = classes
    self.conf = conf
    self.model = YOLOE(path)
    self.model.set_classes(self.classes)

  
  def detect_image(self,img):
    results = self.model.predict(source=img, stream=False, verbose=False)
    for r in results:
        for box in r.boxes:
            cropped_img = save_one_box(box.xyxy, r.orig_img, save=False)
            print(cropped_img)