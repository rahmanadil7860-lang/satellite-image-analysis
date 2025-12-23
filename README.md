# Satellite Image Analysis Using RGB Images

This project performs basic satellite image analysis using RGB images to estimate vegetation coverage, detect changes over time, and predict future vegetation trends.

The program processes dated satellite images, applies image processing and machine learning techniques, and generates visual outputs and CSV reports.

## Features

- RGB-based vegetation index calculation
- K-Means clustering for land-cover segmentation
- Vegetation percentage estimation
- Change detection between dates
- Vegetation trend prediction using linear regression
- Command-line interface support

## Technologies Used

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- scikit-image

## How It Works

1. Images are loaded from a folder and resized.
2. Vegetation index is calculated using RGB values.
3. Pixels are clustered using K-Means.
4. Vegetation area percentage is computed.
5. Change detection is performed between the latest images.
6. Future vegetation trend is predicted using linear regression.
7. Outputs are saved in an `output` folder.


## Usage

```bash
python main.py <image_folder>
