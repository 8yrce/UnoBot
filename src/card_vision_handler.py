"""
infer_model.py
	Common format for Uno Bot to call out to interact with models. Accepts input images and handles passing them through the model
Author: 8yrce
Created: 12/9/26
"""

import sys
from pathlib import Path

from PIL import Image
import cv2
import numpy as np
import torch
from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection

# Update python path so this can import normally when run directly
repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from src.dataclasses.card_detection import CardDetection
from src.cv.determine_primary_color import get_primary_color_of_image_crop

class CardVisionHandler:
	def __init__(self, model_path: str, confidence_threshold: float = 0.5):
		"""
		PARAMS:
			model_path: str = Folder written by train_model.py (config.json, model.safetensors, preprocessor_config.json)
			confidence_threshold: float = Detections scoring below this are dropped
		"""
		self.model_path = Path(model_path)
		self.confidence_threshold = confidence_threshold
		self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

		# Load the processor saved during training, so images are resized / normalized exactly as in training
		self.image_processor = RTDetrImageProcessor.from_pretrained(self.model_path)
		# Load model weights + config (config holds id2label, our card names)
		self.model = RTDetrV2ForObjectDetection.from_pretrained(self.model_path).to(self.device)
		# Switch to inference behavior (no dropout / training-only tricks)
		self.model.eval()

	@torch.inference_mode()
	def infer(self, image_batch: list[np.ndarray], with_color: bool = True, debug: bool = False) -> list[list[CardDetection]]:
		"""
		Handles performing a forward pass through model
		PARAMS:
			image_batch: list = Batch of BGR images (as returned by cv2.imread / a cv2 camera) to run through model
		RETURNS:
			list with one entry per input image, each a list of CardDetection found in that image
		"""
		# OpenCV images are BGR, the model was trained on RGB
		#rgb_images = [Image.fromarray(image[:,:,::-1]) for image in image_batch]
		rgb_images = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in image_batch]

		# Pass image data through model
		model_inputs = self.image_processor(images=rgb_images, return_tensors="pt").to(self.device)
		model_outputs = self.model(**model_inputs)

		# Convert raw outputs to boxes in each original image's pixel coordinates, dropping low scores
		original_image_sizes = [image.shape[:2] for image in image_batch]  # (height, width)
		per_image_results = self.image_processor.post_process_object_detection(
			model_outputs, target_sizes=original_image_sizes, threshold=self.confidence_threshold
		)

		# Parse into CardDetection objects
		per_image_detections = []
		for i,image_result in enumerate(per_image_results):
			image_detections = []
			image = image_batch[i]
			for score, label, box in zip(image_result["scores"], image_result["labels"], image_result["boxes"]):
				box = box.tolist()
				
				if with_color:
					x1 = int(box[0])
					x2 = max(0,int(box[1]))
					y1 = int(box[2])
					y2 = max(0,int(box[3]))
					#image_crop = image.crop((x1, y2, x2, y2))
					image_crop = image[y1:y2, x1:x2]
					card_color = get_primary_color_of_image_crop(image_crop=image_crop)
					if debug:
						cv2.imshow("card color crop", image_crop)
						cv2.waitKey(0)

				category_id = int(label)
				image_detections.append(CardDetection(
					card_name=self.model.config.id2label[category_id],
					category_id=category_id,
					confidence=float(score),
					bounding_box_xyxy=tuple(int(coordinate) for coordinate in box),
					card_color=card_color,
				))
				
			per_image_detections.append(image_detections)

		return per_image_detections


if __name__ == "__main__":
	import cv2
	from src.dataclasses.run_config import RunConfig
	model_handler = CardVisionHandler(model_path=RunConfig.model_directory)
	
	image = cv2.imread(RunConfig.example_image_path)
	ground_truth_list = RunConfig.example_image_card_and_color
	total_ground_truths = len(ground_truth_list)
	for card_detection in model_handler.infer([image], debug=True)[0]:
		print(card_detection)
		to_pop = None
		# Check against expected outputs
		for i, (card_name,card_color)  in enumerate(ground_truth_list):
			if card_detection.card_name == card_name and card_detection.card_color == card_color:
				to_pop = i
				break
		ground_truth_list.pop(i)
	print(f"{total_ground_truths - len(ground_truth_list)}/{total_ground_truths} tests passed for image")