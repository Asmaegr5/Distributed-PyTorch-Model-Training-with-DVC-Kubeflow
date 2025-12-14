import os
import argparse
import torch
import yaml
import numpy as np

def preprocess(config_path):
    with open(config_path, 'r') as f:
        params = yaml.safe_load(f)
    
    root_dir = params['preprocess']['root_dir']
    # Ensure we use the structure torchvision expects
    raw_dir = os.path.join(root_dir, 'MNIST', 'raw')
    processed_dir = os.path.join(root_dir, 'MNIST', 'processed')
    
    os.makedirs(processed_dir, exist_ok=True)
    
    print(f"Processing raw data from {raw_dir}...")
    
    # Map of standard usage -> user provided filename
    # User has dots instead of hyphens for extension separators
    files = {
        'train_img': 'train-images.idx3-ubyte',
        'train_lbl': 'train-labels.idx1-ubyte',
        'test_img':  't10k-images.idx3-ubyte',
        'test_lbl':  't10k-labels.idx1-ubyte'
    }

    # Helper to parse MNIST binaries
    def parse_images(filepath):
        print(f"Parsing {filepath}")
        with open(filepath, 'rb') as f:
            # Magic (4), Count (4), Rows (4), Cols (4) = 16 bytes
            data = np.frombuffer(f.read(), np.uint8, offset=16)
        return torch.from_numpy(data.copy()).view(-1, 28, 28)

    def parse_labels(filepath):
        print(f"Parsing {filepath}")
        with open(filepath, 'rb') as f:
            # Magic (4), Count (4) = 8 bytes
            data = np.frombuffer(f.read(), np.uint8, offset=8)
        return torch.from_numpy(data.copy()).long()

    # Process Training Data
    try:
        train_data = parse_images(os.path.join(raw_dir, files['train_img']))
        train_targets = parse_labels(os.path.join(raw_dir, files['train_lbl']))
        
        # Save as training.pt
        with open(os.path.join(processed_dir, 'training.pt'), 'wb') as f:
            torch.save((train_data, train_targets), f)
        print("Saved training.pt")

        # Process Test Data
        test_data = parse_images(os.path.join(raw_dir, files['test_img']))
        test_targets = parse_labels(os.path.join(raw_dir, files['test_lbl']))
        
        # Save as test.pt
        with open(os.path.join(processed_dir, 'test.pt'), 'wb') as f:
            torch.save((test_data, test_targets), f)
        print("Saved test.pt")
        
        # Create marker file for DVC in the configured processed_dir (data/processed/...)
        # Note: params.yaml says processed_dir is 'data/processed'. 
        # But torchvision needs files in data/MNIST/processed.
        # We'll save the DVC marker where params.yaml expects it.
        dvc_processed_dir = params['preprocess']['processed_dir']
        os.makedirs(dvc_processed_dir, exist_ok=True)
        
        with open(os.path.join(dvc_processed_dir, 'preprocessing_done.txt'), 'w') as f:
            f.write('done')
            
        print("Preprocessing and conversion completed successfully.")

    except FileNotFoundError as e:
        print(f"Error: {e}")
        print(f"Please ensure files are in {raw_dir} with names: {list(files.values())}")
        exit(1)
    except Exception as e:
        print(f"An error occurred: {e}")
        exit(1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--params', type=str, default='params.yaml')
    args = parser.parse_args()
    
    preprocess(args.params)
