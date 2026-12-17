"""
uno_bot.py
	High level controller of Uno Bot, takes in images of the game and outputs a move to make on Uno Bot's behalf
Author: 8yrce
Created: 12/8/26
"""
import cv2
from pathlib import Path
from src.card_vision_handler import CardVisionHandler
from src.dataclasses.run_config import RunConfig
from src.cv.camera_input import CameraInput
from src.cv.card_region_finder import CardRegionFinder
from src.ai.model_output_to_name import model_output_to_name

class UnoBot:
	def __init__(self, ai_mode: bool = True, input_device_path: str = None, debug: bool = False):
		"""
		PARAMS: 
			ai_mode: bool = Do we want to run an AI model to play against (true) or use traditional CV (false)? 
		"""
		self.debug = debug
		self.ai_mode = ai_mode
		self.vision_handler = CameraInput(device_path=input_device_path) if input_device_path is not None else CameraInput()
		self.card_region_finder = CardRegionFinder()
		self.card_vision_handler = None
		if self.ai_mode:
			self.card_vision_handler = CardVisionHandler(model_path=RunConfig.model_directory)
		else:
			pass


	def _take_turn(self, samples: int = 1):
		move = None # TODO make an enum for this
		# Grab images of playing field
		images = []
		for i in range(samples):
			images.append(self.vision_handler.get_frame())

		# Call out to our inference handler with game images
		frame_to_card_type_detections = self.card_vision_handler.infer(image_batch=images)

		# Determine hand vs pile cards ( one SortedCardDetections per frame )
		frame_to_sorted_card_detections = [
			self.card_region_finder.sort_card_detections(frame=image, card_detections=frame_to_card_type_detections[i])
			for i, image in enumerate(images)
		]

		# TODO display output card type bboxes / class overlay for debug
		if self.debug:
			for i,image in enumerate(images):
				for output in frame_to_card_type_detections[i]:
					bbox = output.bounding_box_xyxy
					color = output.card_color
					cv2.rectangle(image, bbox, color)
				cv2.imshow("image", image)
				cv2.waitKey(0)

		# Determine move from outputs

		# TODO Decode outputs to human readable names before printing


		# Return resulting move
		return move


	def start_bot(self):
		"""
		Let Uno Bot loose!
		"""
		# TODO, create initial pipeline for processing Uno gameplay ( and listening to use for a prompt )
		print("Starting Uno Bot!")

		while True:
			i = input("Let me know when it's my turn, or 'q' to quit")
			if i == 'q':
				print("Exiting Uno Bot")
				break

			print("Uno Bot beginning turn")
			self._take_turn()


if __name__ == "__main__":
	ub = UnoBot()
	ub.start_bot()
