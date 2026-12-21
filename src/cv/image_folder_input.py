"""
image_folder_input.py
    Stands in for CameraInput by serving frames from a folder of images, for testing Uno Bot without a camera
Author: 8yrce
Created: 12/17/26
"""

from pathlib import Path

import cv2

IMAGE_FILE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


class ImageFolderInput:
    def __init__(self, folder_path: str):
        """
        Serves the images in a folder one at a time, in file name order
        PARAMS:
            folder_path: str = folder holding the images to play through
        """
        self.folder_path = Path(folder_path)
        if not self.folder_path.is_dir():
            raise FileNotFoundError(f"Image folder not found: {self.folder_path}")

        self.image_paths = sorted(
            image_path for image_path in self.folder_path.iterdir()
            if image_path.suffix.lower() in IMAGE_FILE_EXTENSIONS
        )
        if not self.image_paths:
            raise FileNotFoundError(f"No images ({', '.join(sorted(IMAGE_FILE_EXTENSIONS))}) found in {self.folder_path}")

        self.next_image_index = 0

    @property
    def has_frames_remaining(self) -> bool:
        return self.next_image_index < len(self.image_paths)

    def get_frame(self):
        """
        Load the next image in the folder ( BGR, same as a camera frame ), or None once every image has been served
        """
        if not self.has_frames_remaining:
            return None

        image_path = self.image_paths[self.next_image_index]
        self.next_image_index += 1
        print(f"Loading image {self.next_image_index}/{len(self.image_paths)}: {image_path.name}")

        frame = cv2.imread(str(image_path))
        if frame is None:
            print(f"Unable to read image {image_path}, skipping")
        return frame
