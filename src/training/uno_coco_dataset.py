"""
uno_coco_dataset.py
    PyTorch dataset that reads a COCO json split (e.g. Roboflow export) for RT-DETR training
Author: 8yrce
Created: 12/9/26
"""

import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


class UnoCocoDataset(Dataset):
    """
    Reads one split folder containing images and a COCO json file.
    """

    def __init__(self, split_directory: str, image_processor, annotation_file_name: str = "_annotations.coco.json"):
        """
        PARAMS:
            split_directory: str = folder holding the images and the COCO json (e.g. data/uno.v1i.coco/train)
            image_processor: RTDetrImageProcessor = used to resize / normalize images and convert boxes
            annotation_file_name: str = name of the COCO json inside split_directory
        """
        self.split_directory = Path(split_directory)
        self.image_processor = image_processor

        with open(self.split_directory / annotation_file_name) as annotation_file:
            coco_json = json.load(annotation_file)

        self.image_id_to_image_meta = {image_meta["id"]: image_meta for image_meta in coco_json["images"]}
        self.image_ids = list(self.image_id_to_image_meta.keys())

        # Group annotations by image so each item can grab its boxes quickly
        self.image_id_to_annotations = defaultdict(list)
        for annotation in coco_json["annotations"]:
            self.image_id_to_annotations[annotation["image_id"]].append(annotation)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> dict:
        image_id = self.image_ids[index]
        image_meta = self.image_id_to_image_meta[image_id]
        try:
            image = Image.open(self.split_directory / image_meta["file_name"]).convert("RGB")
        except Exception as e:
            print(f"Error retrieving image: {e}")
            
        # The processor takes COCO-format targets directly and converts boxes to normalized (cx, cy, w, h)
        coco_target = {"image_id": image_id, "annotations": self.image_id_to_annotations[image_id]}
        processed = self.image_processor(images=image, annotations=coco_target, return_tensors="pt")

        return {"pixel_values": processed["pixel_values"][0], "labels": processed["labels"][0]}

    @staticmethod
    def collate(batch_items: list) -> dict:
        """
        Stacks images into one tensor; keep labels as a list since each image has a different number of boxes.
        """
        return {
            "pixel_values": torch.stack([batch_item["pixel_values"] for batch_item in batch_items]),
            "labels": [batch_item["labels"] for batch_item in batch_items],
        }
