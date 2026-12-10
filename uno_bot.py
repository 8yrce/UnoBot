"""
uno_bot.py
	High level controller of Uno Bot, takes in images of the game and outputs a move to make on Uno Bot's behalf
Author: 8yrce
Created: 12/8/26
"""

import Path
from src.ai.rtdetr_model_handler import RtdetrModelHandler
from src.dataclasses.run_config import RunConfig
from src.cv.camera_input import CameraInput

class UnoBot:
	def __init__(self, ai_mode: bool = True, input_device_path: str = None):
		"""
		PARAMS: 
			ai_mode: bool = Do we want to run an AI model to play against (true) or use traditional CV (false)? 
		"""
		self.ai_mode = ai_mode
		self.vision_handler = CameraInput(device_path=input_device_path) if input_device_path is not None else CameraInput()
		self.inference_handler = None
		if self.ai_mode:
			self.inference_handler = RtdetrModelHandler(model_path=RunConfig.model_directory)
		else:
			pass


	def _take_turn(self):
		move = None # TODO make an enum for this
		# Grab images of playing field
		images = []
		for i in range(5):
			images.append(self.vision_handler.get_frame())

		# Call out to our inference handler with game images
		outputs = self.inference_handler.infer(image_batch=images)

		# Determine move from outputs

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
