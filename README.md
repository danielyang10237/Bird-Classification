# Bird Species Classification Project

A machine learning project for classifying different species of birds using deep learning techniques. This project was developed as part of the MLab Onboarding Project for Fall 2022. Goal is to deepen my knowledge on computer vision

## Project Overview

This repository contains a complete bird species classification system that can identify 20 different bird species from images. The project demonstrates various machine learning concepts including:

- Custom PyTorch dataset implementation
- Convolutional Neural Networks (CNNs)
- Data augmentation techniques
- Model training and evaluation
- Performance optimization for Google Colab

## Repository Structure

```
ACMproject/
├── bird_data/                    # Main training dataset (20 bird species)
│   ├── 0 - BALTIMORE ORIOLE/     # 147 images
│   ├── 1 - NORTHERN CARDINAL/    # 149 images
│   ├── 2 - MYNA/                 # 136 images
│   ├── 3 - BARN OWL/             # 153 images
│   ├── 4 - OSTRICH/              # 154 images
│   ├── 5 - PURPLE FINCH/         # 147 images
│   ├── 6 - PEACOCK/              # 150 images
│   ├── 7 - ALBATROSS/            # 129 images
│   ├── 8 - RUBY THROATED HUMMINGBIRD/ # 131 images
│   ├── 9 - HAWFINCH/             # 160 images
│   ├── 10 - ROBIN/               # 142 images
│   ├── 11 - SPOONBILL/           # 182 images
│   ├── 12 - SORA/                # 189 images
│   ├── 13 - SCARLET IBIS/        # 134 images
│   ├── 14 - OYSTER CATCHER/      # 196 images
│   ├── 15 - MAGPIE GOOSE/        # 137 images
│   ├── 16 - HOUSE FINCH/         # 233 images
│   ├── 17 - GREEN JAY/           # 150 images
│   ├── 18 - GOLDEN EAGLE/        # 155 images
│   └── 19 - FRIGATE/             # 153 images
├── small_data/                   # Small test dataset (3 species)
│   ├── 0 - GREAT XENOPS/         # 15 images
│   ├── 1 - KIWI/                 # 15 images
│   └── 2 - OSPREY/               # 15 images
├── MLab_Onboarding_Project_Fall_2022.ipynb  # Main Jupyter notebook
├── bird_data.csv                 # CSV metadata for main dataset
├── small_data.csv                # CSV metadata for small dataset
├── bird_data.hdf5                # HDF5 bundle for efficient data loading
├── utils.py                      # Utility functions for data loading
├── graph.py                      # Additional analysis scripts
└── *.h                          # C header files (legacy components)
```

### Dataset Information
- **Total Species**: 20 different bird species
- **Total Images**: ~2,800+ images
- **Image Format**: JPG files
- **Species Included**: Baltimore Oriole, Northern Cardinal, Myna, Barn Owl, Ostrich, Purple Finch, Peacock, Albatross, Ruby Throated Hummingbird, Hawfinch, Robin, Spoonbill, Sora, Scarlet Ibis, Oyster Catcher, Magpie Goose, House Finch, Green Jay, Golden Eagle, Frigate

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd ACMproject
```

2. Install required dependencies:
```bash
pip install torch torchvision pandas numpy matplotlib pillow h5py tqdm
```

**Note that datasets are not included in this repo due to size**

## Key Features

### 1. Custom Dataset Implementation
- **`BirdDatasetSmall`**: Loads images individually from CSV metadata (for small dataset)
- **`BirdDataset`**: Loads images from HDF5 bundle for efficient training (for main dataset)
- Support for data transformations and augmentation

### 2. Model Architecture
- Custom CNN implementation (`BirdModel`)
- Configurable number of classes (default: 20)
- Support for various hyperparameters

### 3. Training Pipeline
- Train/validation split functionality
- Data augmentation support
- GPU acceleration (CUDA)
- Model checkpointing and saving
- Performance evaluation metrics

### Making Predictions
```python
model = load_model()

prediction = predict(model, "path/to/bird_image.jpg")
print(f"Predicted bird species: {prediction}")
```
