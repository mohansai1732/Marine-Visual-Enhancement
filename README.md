# Marine Visual Enhancement

A deep learning-based underwater image enhancement project designed to improve the visual quality, color balance, contrast, and clarity of underwater images.

## Overview

Underwater images often suffer from color distortion, low contrast, haze, and reduced visibility due to light absorption and scattering in water.

This project uses deep learning-based image enhancement techniques to restore and improve underwater images, producing clearer and visually enhanced results.

## Features

- Underwater image enhancement using deep learning
- Improves image clarity and contrast
- Reduces underwater color distortion
- Enhances visibility of underwater scenes
- Supports testing on individual underwater images
- Includes training and enhancement scripts

## Project Structure

```text
Marine-Visual-Enhancement/
│
├── nets/
│   ├── funie.py
│   ├── funie_up.py
│   ├── pix2pix.py
│   └── resnet.py
│
├── utils/
│   ├── data_utils.py
│   └── plot_utils.py
│
├── testImages/
│   └── Sample underwater images
│
├── DataReader.py
├── WaterImageEnhance.py
├── train_residual_model.py
├── test.py
├── requirements.txt
├── run.bat
└── README.md