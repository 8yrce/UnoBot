"""
uno_bot.py
	High level controller of Uno Bot, takes in images of the game and outputs a move to make on Uno Bot's behalf
Author: 8yrce
Created: 12/8/26
"""
import argparse
import cv2
from pathlib import Path
from src.card_vision_handler import CardVisionHandler
from src.dataclasses.run_config import RunConfig
from src.cv.camera_input import CameraInput
from src.cv.image_folder_input import ImageFolderInput
from src.cv.card_region_finder import CardRegionFinder
from src.ai.model_output_to_name import model_output_to_name

class UnoBot:
	def __init__(self, ai_mode: bool = True, input_device_path: str = None, input_image_folder_path: str = None, debug: bool = False):
		"""
		PARAMS:
			ai_mode: bool = Do we want to run an AI model to play against (true) or use traditional CV (false)?
			input_device_path: str = Camera to read from ( None = first working camera )
			input_image_folder_path: str = Folder of images to play through instead of a camera ( one image per turn )
		"""
		self.debug = debug
		self.ai_mode = ai_mode
		# Both inputs share get_frame(), so the rest of Uno Bot doesn't care which one is used
		self.is_image_folder_mode = input_image_folder_path is not None
		if self.is_image_folder_mode:
			self.vision_handler = ImageFolderInput(folder_path=input_image_folder_path)
		else:
			self.vision_handler = CameraInput(device_path=input_device_path)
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
			frame = self.vision_handler.get_frame()
			if frame is not None:
				images.append(frame)
		if not images:
			print("No frames available this turn")
			return move

		# Call out to our inference handler with game images
		frame_to_card_type_detections = self.card_vision_handler.infer(image_batch=images)

		# Determine hand vs pile cards ( one SortedCardDetections per frame )
		frame_to_sorted_card_detections = [
			self.card_region_finder.sort_card_detections(frame=image, card_detections=frame_to_card_type_detections[i])
			for i, image in enumerate(images)
		]
		print(frame_to_sorted_card_detections)
		# Display card boxes for debug: green = pile, blue = hand, red = other
		if self.debug:
			for i, image in enumerate(images):
				cv2.imshow("Uno Bot debug ( green pile, blue hand, red other )", self._draw_sorted_card_detections(image, frame_to_sorted_card_detections[i]))
				cv2.waitKey(0)

		# Determine move from outputs

		# TODO Decode outputs to human readable names before printing


		# Return resulting move
		return move


	@staticmethod
	def _draw_sorted_card_detections(image, sorted_card_detections):
		"""
		Copy of image with each detection boxed and labeled, colored by where it is ( BGR: green pile, blue hand, red other )
		"""
		debug_image = image.copy()
		region_color_to_card_detections = [
			((0, 255, 0), sorted_card_detections.pile_card_detections),
			((255, 0, 0), sorted_card_detections.hand_card_detections),
			((0, 0, 255), sorted_card_detections.other_card_detections),
		]
		for region_color, card_detections in region_color_to_card_detections:
			for card_detection in card_detections:
				x1, y1, x2, y2 = card_detection.bounding_box_xyxy
				cv2.rectangle(debug_image, (x1, y1), (x2, y2), region_color, 2)
				label = f"{card_detection.card_name} {card_detection.card_color} {card_detection.confidence:.2f}"
				cv2.putText(debug_image, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, region_color, 1)

		# Pile outline, if one was found
		if sorted_card_detections.pile_card_corners is not None:
			cv2.polylines(debug_image, [sorted_card_detections.pile_card_corners.astype(int)], True, (0, 255, 0), 2)
		return debug_image


	def start_bot(self):
		"""
		Let Uno Bot loose!
		"""
		# TODO, create initial pipeline for processing Uno gameplay ( and listening to use for a prompt )
		print("Starting Uno Bot!")

		# Image folder mode: play one turn per image, no prompting, stop when the folder runs out
		if self.is_image_folder_mode:
			while self.vision_handler.has_frames_remaining:
				print("Uno Bot beginning turn")
				self._take_turn()
			print("No images left, exiting Uno Bot")
			return

		while True:
			i = input("Let me know when it's my turn, or 'q' to quit")
			if i == 'q':
				print("Exiting Uno Bot")
				break

			print("Uno Bot beginning turn")
			self._take_turn()


if __name__ == "__main__":
	argument_parser = argparse.ArgumentParser(description="Play Uno with Uno Bot")
	argument_parser.add_argument("--image-folder", default="data/test_hand_and_pile", help="Play through a folder of images instead of using a camera")
	argument_parser.add_argument("--device", help="Camera device path ( default: first working camera )")
	argument_parser.add_argument("--debug", action="store_true", default=False, help="Show debug output")
	arguments = argument_parser.parse_args()

	ub = UnoBot(input_device_path=arguments.device, input_image_folder_path=arguments.image_folder, debug=arguments.debug)
	#ub = UnoBot(input_device_path=arguments.device, input_image_folder_path=arguments.image_folder, debug=True)
	ub.start_bot()
