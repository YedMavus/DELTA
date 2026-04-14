import torch
from DnCNN import make_net
from DnCNN import DnCNN
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
# Define the model using the same parameters as the original
num_levels = 17
out_channel = 1

from torchvision import transforms
class NoiseprintModel:
    def __init__(self, checkpoint_path):
        # Create the model with the same architecture that was trained
        self.model = make_net(
            nplanes_in=3,  # Input channels
            kernels=[3, ] * num_levels,
            features=[64, ] * (num_levels - 1) + [out_channel],
            bns=[False, ] + [True, ] * (num_levels - 2) + [False, ],
            acts=['relu', ] * (num_levels - 1) + ['linear', ],
            dilats=[1, ] * num_levels,
            bn_momentum=0.1,
            padding=1
        ).cuda()
        
        # Load the saved checkpoint
        self.load_checkpoint(checkpoint_path)
    
    def load_checkpoint(self, checkpoint_path):
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file not found at {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))  # Use 'cuda' if using GPU
        
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['state_dict'])
            print("Model loaded from checkpoint state_dict")
            
            if 'epoch' in checkpoint:
                print(f"Checkpoint was saved at epoch {checkpoint['epoch']}")
            if 'best_val_loss' in checkpoint:
                print(f"Best validation loss: {checkpoint['best_val_loss']}")
        else:
            self.model.load_state_dict(checkpoint)
            print("Model loaded directly from checkpoint")
        
        
        print("Model successfully loaded and ready for inference")
        
    def predict(self, image_tensor):
        self.model.eval()
        image_tensor = image_tensor.cuda()  # Move tensor to GPU if available
        with torch.no_grad():
            output = self.model(image_tensor)
        return output

    def extract_noiseprint(self, image_path):
        """Extract noiseprint features from an image path"""
        try:
            # Load and preprocess the image
            img = Image.open(image_path).convert('RGB') 
            # breakpoint()
            img_tensor = torch.tensor(np.array(img).transpose(2, 0, 1)).float().unsqueeze(0)
            img_tensor = img_tensor / 255.0  # Normalize to [0, 1]
            # Process through model
            self.model.cuda()
            noiseprint = self.predict(img_tensor) # 1,1,h,w
            
            # Convert to numpy and remove batch dimension
            noiseprint = noiseprint.squeeze(0).cpu()  # 1,h,w Convert to numpy array
            noiseprint_np = noiseprint.numpy()  # Convert to numpy array
            
            noiseprint_np = noiseprint_np.squeeze(0)
            
            # For PIL conversion, normalize to [0,1] range if not already
            # and convert properly preserving the values
            min_val = noiseprint.min()
            max_val = noiseprint.max()
            normalized = (noiseprint - min_val) / (max_val - min_val)
            noiseprint = transforms.ToPILImage()(normalized)
            
            # noiseprint = noiseprint.numpy().transpose(1, 2, 0)  # CHW -> HWC
            # breakpoint()
            
            # Convert to PIL Image
            # noiseprint_pil = Image.fromarray(noiseprint)
            # breakpoint()
            return noiseprint
            
        except Exception as e:
            print(f"Error processing image {image_path}: {str(e)}")
            # Return zeros as a fallback
            return np.zeros((224, 224))
    
    def process_batch(self, image_paths):
        """Process a batch of images from their paths"""
        noiseprints = []
        for path in image_paths:
            noiseprint = self.extract_noiseprint(path)
            noiseprints.append(noiseprint)
        
        # Stack along batch dimension
        return np.stack(noiseprints, axis=0)