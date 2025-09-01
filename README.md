# ComputerVisionProject

This repository implements a deep learning pipeline for CAPTCHA recognition using PyTorch and PyTorch Lightning. It includes synthetic data generation, dataset loading, model architecture, and optimizer implementation.

## Directory Structure & File Significance

### Root Files
- **requirements.txt**  
  Lists Python dependencies: `pillow`, `numpy`, `torch`, `torchvision`.

- **.gitignore**  
  Specifies files and directories to be ignored by Git, including Python artifacts, data, logs, and IDE files.

### `.idea/`
Contains IDE configuration files for JetBrains IDEs (e.g., PyCharm).

### `data/`
- **generator.py**  
  Generates synthetic CAPTCHA datasets with various augmentations and saves images/labels.

- **loader.py**  
  Loads dataset samples and metadata, providing utilities for random or specific sample retrieval.

- **util/**  
  Utility package and data structures for sample representation, image manipulation, and randomization (split from the former `util.py`).

- **cv_dataset/**, **synth_dataset/**  
  Placeholder directories for storing real and synthetic datasets.

### `model/`
- **main_model.py**  
  Defines the main PyTorch Lightning model, including backbone, encoder head, loss, optimizer, and training/validation steps.

- **rlion_optimizer.py**  
  Implements the RLion optimizer, a refined version of Lion for training neural networks.

- **triplet_attention.py**  
  Implements Triplet Attention, enhancing feature extraction by attending to spatial dimensions.

#### `model/modules/`
- **backbone.py**  
  Implements the feature extraction backbone using residual and deformable convolutions with triplet attention.

- **encoder_head.py**  
  Collapses height, adds positional encoding, applies a Transformer encoder, and classifies output for CTC loss.

- **positional_encoding.py**  
  Provides sinusoidal positional encoding for sequence modeling.

- **residual_convolution.py**  
  Implements a residual convolutional block with batch normalization and GELU activation.

- **residual_deformable_convolution.py**  
  Implements a residual block using deformable convolutions for flexible receptive fields.

- **residual_module.py**  
  Abstract base class for residual modules, handling identity projection and activation.

### `proposals/`
Contains project proposal PDFs from team members.

---

## Usage

1. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
2. python data/generator.py

3. python -m lightning run model model/main_model.py -max_epochs 50 -batch_size 64 !! 

4. python eval.py -checkpoint checkpoints/model.ckpt

## Results
(Will be added once training is complete, like accuracy, loss plots, and example predictions)

## References

- RLion Optimizer: [`model/rlion_optimizer.py`](model/rlion_optimizer.py)
- Triplet Attention: [`model/triplet_attention.py`](model/modules/triplet_attention.py)
- Backbone & Modules: [`model/modules/`](model/modules/)
- Data Utilities: [`data/util/`](data/util/), [`data/loader.py`](data/loader.py), [`data/generator.py`](data/generator.py)

------END OF DETAILS --------

For more details, see the docstrings in each file or contact the authors listed in the proposals.
