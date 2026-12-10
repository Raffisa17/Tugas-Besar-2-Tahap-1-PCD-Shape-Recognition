
# Shape Recognition

### From pixels to patterns.

A geometric shape recognition system using classical
computer vision techniques, developed for the
Digital Image Processing course.

## Overview

Shape Recognition is an interactive web application
designed to detect, classify, and count basic
two-dimensional geometric shapes from binary images.

The system uses contour analysis and geometric feature
extraction without Machine Learning or Deep Learning.

## Features

- Binary image preprocessing
- Contour detection
- Geometric feature extraction
- Rule-based shape classification
- Automatic shape counting
- Interactive Streamlit dashboard
- Custom image upload
- Adjustable algorithm parameters
- PNG and CSV export

## Supported Shapes

| Shape | Supported |
|---|---|
| Circle | Yes |
| Triangle | Yes |
| Rectangle | Yes |
| Star | Yes |
| Pentagon | Yes |

## Image Processing Pipeline

1. Input Image
2. Preprocessing
3. Contour Detection
4. Feature Extraction
5. Shape Classification
6. Shape Counting and Visualization

## Geometric Features

The application extracts the following shape descriptors:

- Vertices
- Area
- Perimeter
- Aspect Ratio
- Circularity
- Solidity

## Technologies

- Python
- OpenCV
- NumPy
- Pandas
- Streamlit
- HTML
- CSS

## Project Structure

    Shape-Recognition/
    ├── .streamlit/
    │   └── config.toml
    ├── dataset/
    ├── docs/
    ├── screenshots/
    ├── main.py
    ├── app.py
    ├── generate_dataset.py
    ├── requirements.txt
    └── README.md

## Installation

Clone this repository and open the project directory.

Install the required libraries:

    py -m pip install -r requirements.txt

## Usage

Generate the test dataset:

    py generate_dataset.py

Run the recognition algorithm:

    py main.py --no-show

Run the Streamlit application:

    py -m streamlit run app.py

Open the application in your browser:

    http://localhost:8501

## Application Interface

The application provides six interactive stages:

| Stage | Description |
|---|---|
| Input Image | Select or upload an image |
| Preprocessing | Grayscale and binary conversion |
| Contours | Object boundary detection |
| Features | Geometric feature extraction |
| Classification | Rule-based shape recognition |
| Results | Shape counting and visualization |
![Shape Recognition Dashboard](screenshots/dashboard.png)

## Sample Output

    Hasil Deteksi Bentuk: lingkaran=1; segitiga=1; kotak=1; bintang=1; segilima=1

## Limitations

- Overlapping objects may not be detected separately.
- Very small objects may be ignored.
- Rounded or distorted corners may affect classification.
- Some quadrilateral shapes may be classified as rectangles.

## Author

Mochamad Raffi Sidiq Awaludin

Adhanafi Ilyasa Sutejo

Azzumardi Azzra

Informatics — Telkom University

Digital Image Processing
