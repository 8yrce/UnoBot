"""
train_model.py
    Allows training of a few preloaded model types for our Uno Bot
Author: 8yrce
Created: 12/9/26
"""
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection

# Update python path so this can import normally
repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root))

from utils.ai.model_output_to_name import category_id_to_card_name
from utils.ai.uno_coco_dataset import UnoCocoDataset
from utils.dataclasses.training_config import TrainingConfig


def run_one_epoch(model, data_loader: DataLoader, device: torch.device, optimizer=None) -> float:
    """
    Run one pass over data_loader and return the average loss.
    Trains when an optimizer is given, otherwise only evaluates.
    """
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0

    with torch.set_grad_enabled(is_training):
        for batch in data_loader:
            pixel_values = batch["pixel_values"].to(device)
            labels = [{key: value.to(device) for key, value in label.items()} for label in batch["labels"]]

            loss = model(pixel_values=pixel_values, labels=labels).loss

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
                optimizer.step()

            total_loss += loss.item()

    return total_loss / len(data_loader)


def train_rtdetr_uno(training_config: TrainingConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load the data ( has pre-existing splits )
    image_processor = RTDetrImageProcessor.from_pretrained(training_config.pretrained_model_name)
    split_name_to_data_loader = {}
    for split_name in ["train", "valid"]:
        dataset = UnoCocoDataset(
            split_directory=os.path.join(training_config.data_directory, split_name),
            image_processor=image_processor,
            annotation_file_name=training_config.annotation_file_name,
        )
        split_name_to_data_loader[split_name] = DataLoader(
            dataset,
            batch_size=training_config.batch_size,
            shuffle=(split_name == "train"),
            num_workers=training_config.dataloader_worker_count,
            collate_fn=UnoCocoDataset.collate,
        )

    # Load pretrained RT-DETR and swap its 80 COCO classes for our card classes.
    # Model labels match the COCO category ids, so id 0 (Roboflow's unused supercategory) is a placeholder.
    label_id_to_label_name = {0: "unused", **category_id_to_card_name}
    model = RTDetrV2ForObjectDetection.from_pretrained(
        training_config.pretrained_model_name,
        id2label=label_id_to_label_name,
        label2id={label_name: label_id for label_id, label_name in label_id_to_label_name.items()},
        ignore_mismatched_sizes=True,  # the class head is re-initialized for our class count
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=training_config.learning_rate, weight_decay=training_config.weight_decay)

    # Train until stops improving
    best_valid_loss = float("inf")
    epochs_without_improvement = 0
    for epoch in range(1, training_config.maximum_epochs + 1):
        train_loss = run_one_epoch(model, split_name_to_data_loader["train"], device, optimizer=optimizer)
        valid_loss = run_one_epoch(model, split_name_to_data_loader["valid"], device)
        print(f"Epoch {epoch}: train loss {train_loss:.4f}, valid loss {valid_loss:.4f}")

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            epochs_without_improvement = 0
            # Save model ( processor too, so inference can preprocess images the same way )
            model.save_pretrained(training_config.output_directory)
            image_processor.save_pretrained(training_config.output_directory)
            print(f"  New best, saved to {training_config.output_directory}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= training_config.early_stopping_patience:
                print(f"No improvement for {training_config.early_stopping_patience} epochs, stopping")
                break

    print(f"Done. Best valid loss {best_valid_loss:.4f}")


if __name__ == "__main__":
    os.chdir(repo_root)  # so the relative paths in TrainingConfig resolve from the repo root
    train_rtdetr_uno(TrainingConfig())
