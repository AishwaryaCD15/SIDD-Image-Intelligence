# SIDD Intelligent Image Processing and Analysis Website

A Streamlit web application for the **SIDD-Small smartphone image denoising dataset**. It is designed to be deployed as a public website using GitHub + Streamlit Community Cloud.

## Modules implemented
1. Image acquisition, validation and visualization (PNG/JPG/JPEG uploads).
2. Grayscale/RGB views, histogram equalization, contrast enhancement, median/Gaussian/bilateral/non-local-means filtering and sharpening.
3. 2D FFT spectrum, low/high-frequency demonstration, Haar wavelet coefficient thresholding.
4. Threshold segmentation, Canny and Sobel edges, opening/closing/dilation/erosion.
5. Colour, GLCM texture, edge and contour/shape descriptors; CSV export.
6. Random Forest patch-level classifier distinguishing noisy vs clean patches from a paired SIDD image.
7. MSE, PSNR and SSIM comparison of noisy input and baseline denoisers against ground truth.
8. Download processed images, features and evaluation results.

## Dataset
Use **SIDD-Small** only for the project experiment. It contains 160 paired noisy/ground-truth scene instances. Use the sRGB PNG pairs for this application. Dataset information: https://abdokamel.github.io/sidd/

Kaggle search supplied for this project: https://www.kaggle.com/datasets?search=image+denoising

Do not commit the full dataset to GitHub. Upload a noisy sRGB image and its matching ground-truth sRGB image in the app sidebar. Confirm that each pair belongs to the same scene and has matching dimensions.

## Run in VS Code (optional local testing)
```bash
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
streamlit run app.py
```
Local testing is optional; the published website is hosted online after deployment.

## Important scientific limitations
- This is a complete working starter application, but it is not a trained deep-learning denoising model. Classical denoisers are baselines.
- The classifier is a feature-based educational module. Its patch-level random split is for demonstration only; for final reported performance, split by scene/image pair to prevent patches from the same scene appearing in both train and test sets.
- RAW SIDD processing, metadata-driven camera pipeline reconstruction, a deep CNN/UNet denoiser, and server-side permanent storage are not implemented.
- Streamlit Community Cloud resources are limited; upload and process a few images at a time rather than the entire dataset.
