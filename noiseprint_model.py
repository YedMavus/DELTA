
import torch
from DnCNN import make_net
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
# Define the model using the same parameters as the original
num_levels = 17
out_channel = 1

# Create the model with the same architecture that was trained
model = make_net(
    nplanes_in=3,  # Input channels
    kernels=[3, ] * num_levels,
    features=[64, ] * (num_levels - 1) + [out_channel],
    bns=[False, ] + [True, ] * (num_levels - 2) + [False, ],
    acts=['relu', ] * (num_levels - 1) + ['linear', ],
    dilats=[1, ] * num_levels,
    bn_momentum=0.1,
    padding=1
)

# Load the saved checkpoint
checkpoint_path = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/npp_checkpoint.pth'

# Check if file exists
if not os.path.exists(checkpoint_path):
    print(f"Error: Checkpoint file not found at {checkpoint_path}")
else:
    # Load the checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))  # Use 'cuda' if using GPU
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        # If checkpoint is a dictionary with 'state_dict' key
        model.load_state_dict(checkpoint['state_dict'])
        print("Model loaded from checkpoint state_dict")
        
        # Print additional information if available
        if 'epoch' in checkpoint:
            print(f"Checkpoint was saved at epoch {checkpoint['epoch']}")
        if 'best_val_loss' in checkpoint:
            print(f"Best validation loss: {checkpoint['best_val_loss']}")
    else:
        # If checkpoint contains just the model weights
        model.load_state_dict(checkpoint)
        print("Model loaded directly from checkpoint")
    
    # Set model to evaluation mode
    model.eval()
    print("Model successfully loaded and ready for inference")
model = model.cuda()  # Move model to GPU if available
# Example usage for inference
def predict(image_tensor):
    image_tensor = image_tensor.cuda()
    with torch.no_grad():
        output = model(image_tensor)
    return output

img = Image.open('/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_training/IMD2020/fake/00010_fake_02.png').convert('RGB')
# img = img.resize((224, 224), resample=Image.BICUBIC)  # Resize to match model input size if necessary
# breakpoint()
img_tensor = torch.tensor(np.array(img).transpose(2, 0, 1)).float().unsqueeze(0)   # Normalize to [0, 1]
img_tensor = img_tensor / 255.0  # Normalize to [0, 1]
output = predict(img_tensor).detach().cpu()  # Move output to CPU for visualization
plt.imshow(output.squeeze().cpu().numpy(), cmap='gray')
plt.axis('off')
plt.savefig('/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/npp_train_imgs/00010_2_fake_nppfake_notclass.png')
# Read fake and real paths from CSV files

# fake_paths_file = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/fake_paths.csv'
# real_paths_file = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/real_paths.csv'

# # Read fake paths
# fake_df = pd.read_csv(fake_paths_file)
# fake_paths = fake_df.iloc[:, 0].tolist()  # Assuming paths are in the first column
    
# # Read real paths
# real_df = pd.read_csv(real_paths_file)
# real_paths = real_df.iloc[:, 0].tolist()  # Assuming paths are in the first column
# # Combine both lists
# all_paths = fake_paths + real_paths

# for path in all_paths:
    