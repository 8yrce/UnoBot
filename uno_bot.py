"""
uno_bot.py
	High level controller of Uno Bot, takes in images of the game and outputs a move to make on Uno Bot's behalf
Author: 8yrce
Created: 12/8/26
"""

class UnoBot:
	def __init__(self, ai_mode: bool = False):
		pass

	def _take_turn(self):
		pass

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
