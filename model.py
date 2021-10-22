import ast
import torch,torchvision
import detectron2
from detectron2.utils.logger import setup_logger
setup_logger()
import numpy as np
import pandas as pd
import wandb
import os, json, cv2, random
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor,DefaultTrainer
from detectron2.config import get_cfg
from detectron2.structures import BoxMode
from tqdm import tqdm
import matplotlib.pyplot as plt
from detectron2.utils.visualizer import ColorMode
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.data import build_detection_test_loader
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog, DatasetCatalog
PROJECT_NAME = 'Find-Human-Face'

data = pd.read_csv('./data.csv')
info = data.iloc[0]
img = cv2.imread(f'./Img/{info["Image"]}')
xmin,ymin,xmax,ymax = info['XMin'],info['YMin'],info['XMax'],info['YMax']
x = xmin
y = ymin
w = xmax - xmin
h = ymax - ymin
crop = img[y:y+h,x:x+w]
cv2.imwrite(crop,'./crop.png')
cv2.rectangle(img,(x,y),(x+w,y+h),(200,0,0),2)
cv2.imwrite(img,'./box.png')
def load_data(test=False):
    records = []
    for idx_img in tqdm(range(len(data))):
        record = {}
        info = data.iloc[idx_img]
        height,width = cv2.imwrite(f'./Img/{info["Image"]}')        
        record['height'] = height
        record['width'] = width
        record['file_name'] = f'./Img/{info["Image"]}'
        record['image_id'] = idx_img
        record['annotations'] = [
            {
                'bbox':[info['XMin']*width,info['YMin']*height,info['XMax']*width,info['YMax']*height],
                'bbox_mode':BoxMode.XYXY_ABS,
                'category_id':0
            }
        ]
        records.append(record)
    if test is True:
        return records[:125]
    return records
labels = ['Face']
DatasetCatalog.register('data',lambda : load_data())
MetadataCatalog.get('data').set(thing_classes=labels)
metadata = MetadataCatalog.get('data')
DatasetCatalog.register('test',lambda : load_data(True))
MetadataCatalog.get('test').set(thing_classes=labels)
metadata_test = MetadataCatalog.get('test')
model = ''
wandb.init(project=PROJECT_NAME)
cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file(model))
cfg.DATASETS.TRAIN = ('data')
cfg.DATASETS.TEST = ()
cfg.SOLVER.MAX_ITER = 1250
cfg.SOLVER.BASE_LR = 0.00025
cfg.SOLVER.IMS_PER_BATCH = 2
cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(labels)
cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128
cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(model)
trainer = DefaultTrainer(cfg)
trainer.resume_or_load(resume=False)
trainer.train()
cfg.SOLVER.SCORE_THRESH_TEST = 0.5
cfg.MODEL.WEIGHTS = './output/model_final.pth'
predictor = DefaultPredictor(cfg)
evaluator = COCOEvaluator('test',output_dir='./output/')
val_loader = build_detection_test_loader(cfg,'test')
metrics = inference_on_dataset(predictor.model,val_loader,evaluator)
wandb.log(metrics)
logs = open("./output/metrics.json", "r").read().split("\n")
for log in tqdm(range(len(logs))):
    res = ast.literal_eval(logs[log])
    wandb.log(res)
img = cv2.imred('./Img/0.png')
v = Visualizer(img[:,:,::-1],metadata=metadata)
v = v.draw_instance_predictions(predictor(img)['instances'].to('cpu'))
v = v.get_image()[:,:,::-1]
plt.figure(figsize=(12,6))
plt.imshow(v)
plt.savefig('./pred-0.png')
plt.close()
wandb.log({'Pred-0':wandb.Image(cv2.imread('./pred-0.png'))})
img = cv2.imred('./Img/0.png')
v = Visualizer(img[:,:,::-1],metadata=metadata_test)
v = v.draw_instance_predictions(predictor(img)['instances'].to('cpu'))
v = v.get_image()[:,:,::-1]
plt.figure(figsize=(12,6))
plt.imshow(v)
plt.savefig('./pred-1.png')
plt.close()
wandb.log({'Pred-0':wandb.Image(cv2.imread('./pred-1.png'))})
wandb.finish()
