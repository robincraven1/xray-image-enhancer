Chest X-Ray Image Enhancement Pipeline
=======================================

An image processing pipeline that restores corrupted chest
X-ray images using classical computer vision techniques.
Built to clean up images from a simulated broken medical
scanner so they can be correctly classified as healthy or
pneumonia by a downstream AI classifier.

The corrupted images suffer from perspective warping, gaussian
and salt-and-pepper noise, a missing circular region, colour
channel imbalance, and poor brightness/contrast. This pipeline
fixes all of these issues without any machine learning — only
conventional image processing with OpenCV.

Processing Pipeline
-------------------
Each image goes through these stages in order:

  1. Perspective correction  — detects the warped content boundary
     and maps it back to a 256x256 frame via projective transform.
  2. Hole detection          — locates the missing circular region
     using connected components and a circularity check.
  3. Bilateral denoising     — two-pass bilateral filter (first on
     the L channel in LAB space, then lightly on full BGR).
  4. Inpainting              — fills the hole with Telea inpainting.
  5. Channel balancing       — partially corrects the colour channel
     imbalance (10% strength to preserve classifier accuracy).
  6. Gamma correction        — gamma = 1.2 to fix brightness/contrast.

Results are saved as JPEG (quality 98, 4:4:4 chroma subsampling).

Project Structure
-----------------
main.py                        Processing script
image_processing_files/
  xray_images/                 100 corrupted input images (256x256)
  classify.py                  Pre-trained classifier evaluation script
  classifier.model             Model weights for the classifier
Results/                       100 enhanced output images

Requirements
------------
- Python 3.10+
- opencv-contrib-python
- numpy

Install dependencies:

    pip install opencv-contrib-python numpy

Usage
-----
    python main.py <image_directory>

Examples:

    python main.py image_processing_files/xray_images/
    python main.py path/to/other/images/

The script reads every image in the given directory, runs
the full pipeline, and saves results into a Results/ folder
(created automatically). Original filenames are preserved.

To evaluate classifier accuracy on the enhanced images:

    python image_processing_files/classify.py
