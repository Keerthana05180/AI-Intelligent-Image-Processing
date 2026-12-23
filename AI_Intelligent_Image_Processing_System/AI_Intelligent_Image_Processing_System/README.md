# AI-Based Intelligent Image Processing and Analysis System

**Course:** DSC4019 – Digital Image Processing  
**Dataset suggestion:** LOL Low-Light Image Dataset (Kaggle): https://www.kaggle.com/datasets/soumikrakshit/lol-dataset

## Modules

- Image upload and validation
- Low-light enhancement: color denoising, gamma correction, LAB/CLAHE histogram contrast enhancement, sharpening
- Image quality indicators: brightness, contrast, Laplacian-variance sharpness
- Frequency analysis: FFT magnitude spectrum and low-pass filtering
- Segmentation: thresholding, morphological opening/closing, Canny edge detection
- Feature analytics: mean RGB, saturation, grayscale entropy texture proxy, edge percentage, largest contour area
- Histogram visualization and downloadable enhanced image / feature CSV
- Streamlit user interface

## Run locally in VS Code (Windows)

1. Extract this folder.
2. Open VS Code → File → Open Folder → select this project folder.
3. Open Terminal → New Terminal.
4. Create virtual environment:
   ```powershell
   python -m venv .venv
   ```
5. Activate it:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` then activate again.
6. Install packages:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
7. Run:
   ```powershell
   streamlit run app.py
   ```
8. Streamlit will print a local URL, usually `http://localhost:8501`. Open it in your browser.
9. Upload a low-light image from the LOL dataset, adjust the settings and explore each tab.

## Dataset usage

Download/extract the LOL dataset from Kaggle. Use its low-light/input images for testing by uploading them to the app. Keep the dataset outside GitHub if it is large or its terms do not allow redistribution. Do not upload private API keys or credentials.

## GitHub

From the project folder terminal:

```powershell
git init
git add app.py requirements.txt README.md .gitignore
git commit -m "Initial low-light image processing app"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/AI-Intelligent-Image-Processing.git
git push -u origin main
```

Create an empty repository on GitHub first, then replace `YOUR-USERNAME` with your GitHub username.

## Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io/ with GitHub.
2. Choose **Create app** → **Yup, I have an app**.
3. Select your repository, branch `main`, and entrypoint `app.py`.
4. Click **Deploy**. The repository must include `requirements.txt`.
5. After deployment, use the generated `*.streamlit.app` URL to share the app.

## Important project notes

- This is a classical image-processing pipeline with feature analytics, not a deep-learning model. The term “intelligent” refers to the integrated automated analysis and configurable processing workflow.
- Brightness/contrast/sharpness are useful indicators but are not full perceptual-quality metrics.
- Entropy is used as a texture proxy; full GLCM texture features can be added as a separate extension.
- For paired LOL images, PSNR/SSIM evaluation should be computed only when the enhanced output and ground-truth reference are aligned and the evaluation protocol is documented.
