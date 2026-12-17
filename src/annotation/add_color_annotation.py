"""
add_color_annotation.py
    Adds color info to an Uno annotation, uses the crop of where number is to determine card color
Author: 8yrce
Created: 12/9/26
"""

import cv2
import os
import sys
import json
from pathlib import Path
# Update python path so this can import normally
repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root))

from src.ai.cv.determine_primary_color import k_means_primary_color, color_values_to_color_name

def add_color_to_annotations(annotation_path: str, debug: bool = False):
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
    annotation_path = Path(annotation_path)
    try:
        with open(annotation_path / "_annotations.coco.json") as acj:
            annotation_json = json.load(acj)
    except FileNotFoundError:
        print("Unable to find annotation file, exiting")
        exit(1)

    image_id_to_meta = {}
    # Go through annotations, grab all detections per each image id, organize into dict of image_id to meta
    for annotation in annotation_json['annotations']:
        image_id = annotation["image_id"]
        if image_id not in image_id_to_meta:
              image_id_to_meta[image_id] = []
        image_id_to_meta[image_id].append(annotation)

    # Using the dict of image id to meta, go through annotation images, open, crop, and determine primary color
    for image in annotation_json['images']:
        image_id = image['id']
        image_path = image['file_name']

        try:
            # Load the image
            loaded_image = cv2.imread(annotation_path / image_path)

            # Grab annotation meta from image_id_to_meta
            annotations = image_id_to_meta[image_id]
            # For each annotation, grab crop and determine color, update annotation to include that info
            for annotation in annotations:
                annotation_bbox = annotation['bbox']
                crop_bbox_x1, crop_bbox_y1 = int(annotation_bbox[0]), int(annotation_bbox[1])
                crop_bbox_x2, crop_bbox_y2 = int(annotation_bbox[0]+annotation_bbox[2]), int(annotation_bbox[1]+annotation_bbox[3])

                image_crop = loaded_image[crop_bbox_y1:crop_bbox_y2, crop_bbox_x1:crop_bbox_x2]
                primary_color = k_means_primary_color(image_crop=image_crop)
                primary_color_name = color_values_to_color_name(color_values=primary_color)
                if debug:
                    print(primary_color_name)
                    # Visualize bbox on full image
                    cv2.rectangle(loaded_image, (crop_bbox_x1, crop_bbox_y1), (crop_bbox_x2, crop_bbox_y2), (int(primary_color[0]), int(primary_color[1]), int(primary_color[2])))
                    cv2.imshow("loaded image with crop bbox", loaded_image)
                    cv2.waitKey(0)

                # TODO Add color name into the annotation

        except Exception as e:
            print(f"Error loading image {image_id} at path {image_path}: {e}")

if __name__ == "__main__":
    add_color_to_annotations(annotation_path="/home/byrce/workspace/byrce/UnoBot/data/uno.v1i.coco/valid", debug=True)