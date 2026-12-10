"""
infer_model.py
	Common format for Uno Bot to call out to interact with models. Accepts input images and handles passing them through the model
Author: 8yrce
Created: 12/9/26
"""

import sys
from pathlib import Path

from PIL import Image
import numpy as np
import torch
from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection

# Update python path so this can import normally when run directly
repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root))

from src.dataclasses.card_detection import CardDetection


class RtdetrModelHandler:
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
	def infer(self, image_batch: list[np.ndarray]) -> list[list[CardDetection]]:
		"""
		Handles performing a forward pass through model
		PARAMS:
			image_batch: list = Batch of BGR images (as returned by cv2.imread / a cv2 camera) to run through model
		RETURNS:
			list with one entry per input image, each a list of CardDetection found in that image
		"""
		# OpenCV images are BGR, the model was trained on RGB
		rgb_images = [Image.fromarray(image[:,:,::-1]) for image in image_batch]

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
		for image_result in per_image_results:
			image_detections = []
			for score, label, box in zip(image_result["scores"], image_result["labels"], image_result["boxes"]):
				category_id = int(label)
				image_detections.append(CardDetection(
					card_name=self.model.config.id2label[category_id],
					category_id=category_id,
					confidence=float(score),
					bounding_box_xyxy=tuple(int(coordinate) for coordinate in box.tolist()),
				))
			per_image_detections.append(image_detections)

		return per_image_detections


if __name__ == "__main__":
	import cv2
	# Quick check: python src/ai/infer_model.py <model folder> <image path>
	model_handler = RtdetrModelHandler(model_path=sys.argv[1])
	image = cv2.imread(sys.argv[2])
	for card_detection in model_handler.infer([image])[0]:
		print(card_detection)
