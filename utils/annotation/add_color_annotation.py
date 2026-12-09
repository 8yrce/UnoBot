"""
add_color_annotation.py
    Adds color info to an Uno annotation, uses the crop of where number is to determine card color
Author: 8yrce
Created: 12/9/26
"""

import os
import json

def add_color_to_annotations(annotation_path: str):
    """
    Take in annotation path, read in annotation_coco.json, for each index open associated image,
    ,{"id":167,"image_id":358,"category_id":10,"bbox":[283,228,31,35.5],"area":1100.5,"segmentation":[],"iscrowd":0}]}
    
    Frame references: 
    ,{"id":167,"license":1,"file_name":"564479703_jpg.rf.81fe14be4b67fdcbcbeb53ff6f9ca942.jpg","height":640,"width":640,"date_captured":"2024-05-09T18:00:18+00:00"}

    Grab each item by 'ID' and align into { ID: 'image_path':str, 'image_meta'=[] }

    PARAMS:
        annotation_path: str = Path to data dir / _annotations_coco.json
    """
    # Open the annotation_coco.json
    annotation_json = None
    with open(os.path.join(annotation_path,"_annotations.coco.json")) as acj:
              annotation_json = json.load(acj)
    print(annotation_json)

    image_id_to_meta = {}
    # Go through annotations, grab all detections per each image id, organize into dict of image_id to meta
    for annotation in annotation_json['annotations']:
        image_id = annotation["image_id"]
        if image_id not in image_id_to_meta:
              image_id_to_meta[image_id] = []
        image_id_to_meta.append(annotation)

    # Using the dict of image id to meta, go through annotation images, open, crop, and determine primary color

if __name__ == "__main__":
    add_color_to_annotations(annotation_path="/home/byrce/workspace/byrce/UnoBot/data/uno.v1i.coco/valid")