import os
import cv2
import numpy as np
from tqdm import tqdm
import argparse
import yaml
import shutil

def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess dataset to a fixed size with padding.")
    parser.add_argument('--input_dir', type=str, required=True, help="Path to the input YOLO dataset directory (e.g., 'yolo_dataset').")
    parser.add_argument('--output_dir', type=str, required=True, help="Path to the output padded YOLO dataset directory (e.g., 'yolo_dataset_padded').")
    parser.add_argument('--img_size', type=int, default=1280, help="Target image size (width and height).")
    return parser.parse_args()

def pad_image(image, target_size):
    """
    Resizes and pads an image to a target square size, preserving aspect ratio.
    """
    h, w, _ = image.shape
    
    # Determine new size
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    
    # Resize image
    resized_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Create a black canvas and paste the resized image onto it
    delta_w = target_size - new_w
    delta_h = target_size - new_h
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)
    
    padded_image = cv2.copyMakeBorder(resized_image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    
    return padded_image, scale, (left, top)

def adjust_labels(label_path, output_label_path, original_shape, target_size, scale, padding):
    """
    Adjusts YOLO label files for the padded image.
    """
    h, w = original_shape
    pad_x, pad_y = padding
    
    with open(label_path, 'r') as f_in, open(output_label_path, 'w') as f_out:
        for line in f_in:
            parts = line.strip().split()
            class_id = parts[0]
            x_center, y_center, width, height = map(float, parts[1:])
            
            # Denormalize
            abs_x_center = x_center * w
            abs_y_center = y_center * h
            abs_width = width * w
            abs_height = height * h
            
            # Scale
            new_abs_x_center = abs_x_center * scale
            new_abs_y_center = abs_y_center * scale
            new_abs_width = abs_width * scale
            new_abs_height = abs_height * scale
            
            # Add padding offset
            padded_x_center = new_abs_x_center + pad_x
            padded_y_center = new_abs_y_center + pad_y
            
            # Normalize to target size
            final_x_center = padded_x_center / target_size
            final_y_center = padded_y_center / target_size
            final_width = new_abs_width / target_size
            final_height = new_abs_height / target_size
            
            f_out.write(f"{class_id} {final_x_center} {final_y_center} {final_width} {final_height}\n")

def process_partition(input_base, output_base, partition, target_size):
    """
    Processes a whole partition (train, val, test) of the dataset.
    """
    img_input_dir = os.path.join(input_base, 'images', partition)
    label_input_dir = os.path.join(input_base, 'labels', partition)
    
    img_output_dir = os.path.join(output_base, 'images', partition)
    label_output_dir = os.path.join(output_base, 'labels', partition)
    
    os.makedirs(img_output_dir, exist_ok=True)
    os.makedirs(label_output_dir, exist_ok=True)
    
    image_files = [f for f in os.listdir(img_input_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    print(f"Processing {partition} partition...")
    for filename in tqdm(image_files, desc=f"Padding {partition} images"):
        # Process image
        img_path = os.path.join(img_input_dir, filename)
        image = cv2.imread(img_path)
        if image is None:
            print(f"Warning: Could not read image {img_path}. Skipping.")
            continue
            
        original_h, original_w, _ = image.shape
        padded_image, scale, padding = pad_image(image, target_size)
        output_img_path = os.path.join(img_output_dir, filename)
        cv2.imwrite(output_img_path, padded_image)
        
        # Adjust and copy corresponding label file
        label_filename = os.path.splitext(filename)[0] + '.txt'
        label_path = os.path.join(label_input_dir, label_filename)
        if os.path.exists(label_path):
            output_label_path = os.path.join(label_output_dir, label_filename)
            adjust_labels(label_path, output_label_path, (original_h, original_w), target_size, scale, padding)

def main():
    args = parse_args()
    
    print("Starting dataset preprocessing...")
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Target size: {args.img_size}x{args.img_size}")

    if not os.path.isdir(args.input_dir):
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")

    # Create output structure
    os.makedirs(args.output_dir, exist_ok=True)

    # Process train, val, and test sets
    for partition in ['train', 'val', 'test']:
        partition_path = os.path.join(args.input_dir, 'images', partition)
        if os.path.isdir(partition_path):
            process_partition(args.input_dir, args.output_dir, partition, args.img_size)
        else:
            print(f"Partition '{partition}' not found in input directory. Skipping.")

    # Create the new dataset.yaml for the padded dataset
    original_yaml_path = os.path.join(args.input_dir, 'dataset.yaml')
    new_yaml_path = os.path.join(args.output_dir, 'dataset_padded.yaml')
    
    if os.path.exists(original_yaml_path):
        with open(original_yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        
        # Update paths to point to the new padded directory
        data['path'] = os.path.abspath(args.output_dir)
        # The train/val/test paths are relative to 'path', so they don't need changing
        
        with open(new_yaml_path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
        print(f"Successfully created new dataset YAML at {new_yaml_path}")
    else:
        print(f"Warning: {original_yaml_path} not found. Cannot create new dataset YAML.")

    print("Preprocessing complete.")

if __name__ == '__main__':
    main()
