"""
uno_bot.py
	High level controller of Uno Bot, takes in images of the game and outputs a move to make on Uno Bot's behalf
Author: 8yrce
Created: 12/8/26
"""

class UnoBot:
	def __init__(self, ai_mode: bool = False):
		"""
		Params: 
		ai_mode: bool = Do we want to run an AI model to play against (true) or use traditional CV (false)? 
		"""
		self.ai_mode = ai_mode

	def _take_turn(self):
		move = None # TODO make an enum for this
		# Grab images of playing field
		# If AI mode, call out to the model to get a response
		if self.ai_mode:
			pass
		# Else, run traditional CV
		else:
			pass
		# Return results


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
