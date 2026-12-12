import io, time, zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pywt
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from scipy.fft import fft2, fftshift
from skimage.feature import graycomatrix, graycoprops
from skimage.metrics import peak_signal_noise_ratio, structural_similarity, mean_squared_error
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="SIDD Image Intelligence and Analysis System", page_icon="🖼️", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:1.5rem;max-width:1400px}
.hero{padding:1.5rem;border-radius:16px;background:linear-gradient(120deg,#14213d,#245b78);color:white}
.hero h1{color:white;margin:0}.hero p{color:#e7f2f8;margin:.4rem 0 0}
.small-note{color:#64748b;font-size:.9rem}
</style>
""", unsafe_allow_html=True)

MAX_SIDE = 1024  # larger images are centre-cropped to stay within server memory

def load_image(upload):
    if upload is None:
        return None

    try:
        image_bytes = upload.getvalue()

        if not image_bytes:
            raise ValueError("The uploaded image is empty.")

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)

        if bgr is None:
            raise ValueError("Unable to read image. Please upload PNG, JPG or JPEG.")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if rgb.shape[0] < 16 or rgb.shape[1] < 16:
            raise ValueError("Please upload an image at least 16 × 16 pixels.")

        h, w = rgb.shape[:2]
        if max(h, w) > MAX_SIDE:
            # Crop instead of resizing: resizing would smooth away the noise being studied
            top, left = max(0, (h - MAX_SIDE) // 2), max(0, (w - MAX_SIDE) // 2)
            rgb = rgb[top:top + MAX_SIDE, left:left + MAX_SIDE].copy()
            st.info(f"Image is {w} × {h} px, so the central {rgb.shape[1]} × {rgb.shape[0]} px region is analysed.")

        return rgb

    except Exception as e:
        raise ValueError(f"Image upload failed: {e}")

def to_gray(img): return cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
def safe_uint8(a):
    a=np.asarray(a,dtype=np.float32)
    if a.max()<=1.0: a=a*255
    return np.clip(a,0,255).astype(np.uint8)
def fig_show(image, title="", cmap=None):
    fig,ax=plt.subplots(figsize=(6,4))
    ax.imshow(image,cmap=cmap); ax.set_title(title); ax.axis("off")
    st.pyplot(fig); plt.close(fig)

def image_metrics(ref, test):
    h = min(ref.shape[0], test.shape[0])
    w = min(ref.shape[1], test.shape[1])

    if h < 7 or w < 7:
        raise ValueError("Images must be at least 7 × 7 pixels.")

    a = ref[:h, :w].astype(np.uint8)
    b = test[:h, :w].astype(np.uint8)

    return {
        "MSE": float(mean_squared_error(
            a.astype(np.float32), b.astype(np.float32)
        )),
        "PSNR (dB)": float(
            peak_signal_noise_ratio(a, b, data_range=255)
        ),
        "SSIM": float(
            structural_similarity(
                a, b,
                channel_axis=-1,
                data_range=255,
                win_size=7
            )
        )
    }

def extract_features(img):
    gray=to_gray(img)
    hsv=cv2.cvtColor(img,cv2.COLOR_RGB2HSV)
    small=cv2.resize(gray,(min(256,gray.shape[1]),min(256,gray.shape[0])))
    q=(small//16).astype(np.uint8)
    gl=graycomatrix(q,[1],[0,np.pi/4,np.pi/2,3*np.pi/4],levels=16,symmetric=True,normed=True)
    lap=cv2.Laplacian(gray,cv2.CV_64F)
    edges=cv2.Canny(gray,80,160)
    contours,_=cv2.findContours(cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    areas=[cv2.contourArea(c) for c in contours]
    feats={
      "Brightness mean":float(np.mean(gray)), "Brightness std":float(np.std(gray)),
      "Red mean":float(img[:,:,0].mean()),"Green mean":float(img[:,:,1].mean()),"Blue mean":float(img[:,:,2].mean()),
      "Saturation mean":float(hsv[:,:,1].mean()),"Value mean":float(hsv[:,:,2].mean()),
      "Laplacian variance":float(lap.var()),"Edge density":float((edges>0).mean()),
      "Largest contour area":float(max(areas) if areas else 0),
    }
    for prop in ["contrast","homogeneity","energy","correlation"]:
        feats["GLCM "+prop]=float(graycoprops(gl,prop).mean())
    return feats
def wavelet_compress(img, level=2, keep=0.25):
    channels=[]
    for c in range(3):
        coeffs=pywt.wavedec2(img[:,:,c].astype(float),"haar",level=level)
        arr,slices=pywt.coeffs_to_array(coeffs)
        flat=np.abs(arr).ravel(); threshold=np.quantile(flat,1-keep)
        arr[np.abs(arr)<threshold]=0
        rec=pywt.waverec2(pywt.array_to_coeffs(arr,slices,output_format="wavedec2"),"haar")
        channels.append(np.clip(rec[:img.shape[0],:img.shape[1]],0,255))
    return np.stack(channels,axis=2).astype(np.uint8)
def make_patch_data(noisy, clean, patch=64, stride=64):
    h=min(noisy.shape[0],clean.shape[0]); w=min(noisy.shape[1],clean.shape[1])
    X=[]; y=[]
    for source,label in [(noisy[:h,:w],1),(clean[:h,:w],0)]:
        for yy in range(0,max(1,h-patch+1),stride):
            for xx in range(0,max(1,w-patch+1),stride):
                crop=source[yy:min(yy+patch,h),xx:min(xx+patch,w)]
                if crop.shape[0]<16 or crop.shape[1]<16: continue
                f=extract_features(crop)
                X.append(list(f.values())); y.append(label)
    return np.asarray(X),np.asarray(y),list(extract_features(noisy[:min(64,h),:min(64,w)]).keys())

st.markdown('<div class="hero"><h1>🖼️ SIDD Image Intelligence and Analysis System</h1><p>AI-Based Intelligent Image Processing and Analysis System · Smartphone Image Denoising Dataset (SIDD-Small)</p></div>',unsafe_allow_html=True)
st.caption("Academic demonstration application | Upload your own SIDD noisy image and its matching ground-truth image for quantitative evaluation.")
with st.sidebar:
    st.header("Image input")
    noisy_file=st.file_uploader("Upload noisy image",type=["png","jpg","jpeg"],key="noisy")
    clean_file=st.file_uploader("Upload matching clean / ground-truth image (optional)",type=["png","jpg","jpeg"],key="clean")
    st.divider()
    st.markdown("**Dataset reference**")
    st.markdown("[Kaggle: image denoising datasets](https://www.kaggle.com/datasets?search=image+denoising)")
    st.markdown("[SIDD-Small dataset information](https://abdokamel.github.io/sidd/)")
    st.caption("Keep the dataset separate from this app repository. Upload paired images for evaluation.")

if not noisy_file:
    st.info("Start by uploading a noisy SIDD image in the left panel. You can explore all processing modules after upload.")
    st.subheader("Project modules")
    cols=st.columns(4)
    for c,t in zip(cols,["Enhancement & filtering","FFT & wavelet analysis","Segmentation & morphology","Features, ML & metrics"]): c.markdown("**"+t+"**")
    st.markdown("""
    **Recommended SIDD-Small workflow**
    1. Select one noisy sRGB PNG image and its corresponding ground-truth sRGB PNG.
    2. Inspect enhancement, histogram, spatial filters and sharpening.
    3. Examine the Fourier spectrum and wavelet-based coefficient compression.
    4. Run thresholding, edge detection and morphology.
    5. Extract colour, texture and shape descriptors.
    6. Train the patch-level noisy/clean classifier and evaluate denoising quality.
    """)
    st.stop()

try:
    noisy=load_image(noisy_file)
    clean=load_image(clean_file) if clean_file else None
except Exception as e:
    st.error(str(e)); st.stop()

if clean is not None and clean.shape[:2]!=noisy.shape[:2]:
    st.warning("Ground-truth dimensions differ. Metrics will use the overlapping top-left region.")
st.subheader("1 · Image acquisition and visualization")
a,b,c=st.columns(3)
a.metric("Width",f"{noisy.shape[1]} px"); b.metric("Height",f"{noisy.shape[0]} px"); c.metric("Channels",str(noisy.shape[2]))
col1,col2=st.columns(2)
with col1: fig_show(noisy,"Uploaded noisy image")
with col2:
    if clean is not None: fig_show(clean,"Ground-truth image")
    else: st.info("Upload the matching ground-truth image to calculate PSNR, SSIM and MSE.")

tabs=st.tabs(["Enhancement","Frequency & wavelet","Segmentation","Feature extraction","AI classifier","Evaluation"])
with tabs[0]:
    st.subheader("2 · Preprocessing, histogram and enhancement")
    gray=to_gray(noisy)
    x1,x2,x3=st.columns(3)
    with x1: fig_show(gray,"Grayscale",cmap="gray")
    with x2:
        fig,ax=plt.subplots(); ax.hist(gray.ravel(),bins=256,range=(0,256)); ax.set_title("Grayscale histogram"); st.pyplot(fig); plt.close(fig)
    with x3:
        eq=cv2.equalizeHist(gray); fig_show(eq,"Histogram equalization",cmap="gray")
    mode=st.selectbox("Enhancement / filtering method",["Median denoising","Gaussian smoothing","Bilateral denoising","Non-local means denoising","Unsharp masking","CLAHE contrast enhancement"])
    strength=st.slider("Filter strength",1,15,5,2)
    if mode=="Median denoising": result=cv2.medianBlur(noisy, max(3,strength|1))
    elif mode=="Gaussian smoothing": result=cv2.GaussianBlur(noisy,(0,0),sigmaX=strength/3)
    elif mode=="Bilateral denoising": result=cv2.bilateralFilter(noisy,9,strength*5,strength*2)
    elif mode=="Non-local means denoising": result=cv2.fastNlMeansDenoisingColored(noisy,None, strength, strength,7,21)
    elif mode=="Unsharp masking":
        blur=cv2.GaussianBlur(noisy,(0,0),2); result=cv2.addWeighted(noisy,1.7,blur,-0.7,0)
    else:
        lab=cv2.cvtColor(noisy,cv2.COLOR_RGB2LAB); l,aa,bb=cv2.split(lab)
        l=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(l)
        result=cv2.cvtColor(cv2.merge([l,aa,bb]),cv2.COLOR_LAB2RGB)
    q1,q2=st.columns(2)
    with q1: fig_show(noisy,"Before")
    with q2: fig_show(result,mode)
    st.download_button("Download processed image",Image.fromarray(result).convert("RGB").tobytes(),file_name="processed_rgb.raw",mime="application/octet-stream",help="Raw RGB bytes. Use the PNG download below for a normal image.")
    buf=io.BytesIO(); Image.fromarray(result).save(buf,format="PNG")
    st.download_button("Download result as PNG",buf.getvalue(),file_name="processed_image.png",mime="image/png")
with tabs[1]:
    st.subheader("3 · Frequency-domain and wavelet analysis")
    g=to_gray(noisy).astype(float)
    spectrum=np.log1p(np.abs(fftshift(fft2(g))))
    fig,ax=plt.subplots(1,2,figsize=(10,4)); ax[0].imshow(g,cmap="gray"); ax[0].set_title("Grayscale image"); ax[1].imshow(spectrum,cmap="magma"); ax[1].set_title("Centered log-magnitude FFT"); [z.axis("off") for z in ax]; st.pyplot(fig); plt.close(fig)
    cutoff=st.slider("Low-pass cutoff radius",5,120,35)
    F=fftshift(fft2(g)); yy,xx=np.ogrid[:g.shape[0],:g.shape[1]]
    mask=((yy-g.shape[0]/2)**2+(xx-g.shape[1]/2)**2)<=cutoff**2
    low=np.real(np.fft.ifft2(np.fft.ifftshift(F*mask)))
    high=g-low
    p1,p2=st.columns(2)
    with p1: fig_show(np.clip(low,0,255).astype(np.uint8),"Low-pass reconstruction",cmap="gray")
    with p2: fig_show(np.clip(np.abs(high)*3,0,255).astype(np.uint8),"High-frequency details (amplified)",cmap="gray")
    keep=st.slider("Wavelet coefficients retained",0.05,1.0,0.25,0.05)
    compressed=wavelet_compress(noisy,keep=keep)
    d1,d2=st.columns(2)
    with d1: fig_show(compressed,"Haar wavelet reconstruction")
    with d2:
        original_bytes=noisy.nbytes; coeff_est=int(original_bytes*keep)
        st.metric("Coefficient retention",f"{keep:.0%}")
        st.metric("Estimated retained coefficient ratio",f"{keep:.0%}")
        st.caption("Educational coefficient-thresholding demonstration. This is not a measured encoded-file compression ratio.")
    bb=io.BytesIO(); Image.fromarray(compressed).save(bb,format="PNG")
    st.download_button("Download wavelet result",bb.getvalue(),"wavelet_result.png","image/png")
with tabs[2]:
    st.subheader("4 · Segmentation, edge detection and morphology")
    g=to_gray(noisy)
    threshold=st.slider("Threshold value",0,255, int(np.mean(g)))
    _,binary=cv2.threshold(g,threshold,255,cv2.THRESH_BINARY)
    canny1,canny2=st.slider("Canny thresholds",0,255,(60,150))
    edges=cv2.Canny(g,canny1,canny2)
    sobelx=cv2.Sobel(g,cv2.CV_32F,1,0); sobely=cv2.Sobel(g,cv2.CV_32F,0,1)
    sobel=cv2.convertScaleAbs(cv2.magnitude(sobelx,sobely))
    op=st.selectbox("Morphological operation",["Opening","Closing","Dilation","Erosion"])
    k=st.slider("Structuring element size",1,15,3,2)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    morph={"Opening":cv2.MORPH_OPEN,"Closing":cv2.MORPH_CLOSE,"Dilation":None,"Erosion":None}
    if op=="Dilation": mor=cv2.dilate(binary,kernel)
    elif op=="Erosion": mor=cv2.erode(binary,kernel)
    else: mor=cv2.morphologyEx(binary,morph[op],kernel)
    grid=st.columns(4)
    for c,img,title in zip(grid,[binary,edges,sobel,mor],["Otsu-style threshold (manual value)","Canny edges","Sobel gradient","Morphology: "+op]):
        with c: fig_show(img,title,cmap="gray")
with tabs[3]:
    st.subheader("5 · Shape, texture and colour feature extraction")
    features=extract_features(noisy)
    st.dataframe(pd.DataFrame({"Feature":list(features.keys()),"Value":list(features.values())}),use_container_width=True,hide_index=True)
    f1,f2=st.columns(2)
    with f1:
        fig,ax=plt.subplots(); ax.bar(list(features.keys())[:7],list(features.values())[:7]); ax.tick_params(axis="x",rotation=70); ax.set_title("Colour and intensity descriptors"); st.pyplot(fig); plt.close(fig)
    with f2:
        fig,ax=plt.subplots(); keys=list(features.keys())[7:]; ax.bar(keys,[features[k] for k in keys]); ax.tick_params(axis="x",rotation=70); ax.set_title("Texture, edge and shape descriptors"); st.pyplot(fig); plt.close(fig)
    st.download_button("Export features as CSV",pd.DataFrame([features]).to_csv(index=False).encode(),"image_features.csv","text/csv")
with tabs[4]:
    st.subheader("6 · Intelligent analytics: patch-level noise classifier")
    st.write("A Random Forest learns to distinguish patches from the uploaded noisy image (class 1) and its paired clean reference (class 0), using the extracted colour, texture, edge and shape descriptors. This is a demonstrator classifier, not a general-purpose object detector.")
    if clean is None:
        st.warning("Upload the matching clean/ground-truth image in the sidebar to train the classifier.")
    else:
        if st.button("Train patch-level Random Forest",type="primary"):
            with st.spinner("Extracting patch features and training..."):
                X,y,names=make_patch_data(noisy,clean)
                if len(np.unique(y))<2 or len(y)<4: st.error("Images are too small to create enough training patches (minimum 16 × 16 pixels).")
                else:
                    try:
                        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.25,random_state=42,stratify=y)
                        model=RandomForestClassifier(n_estimators=120,max_depth=10,class_weight="balanced",random_state=42,n_jobs=-1)
                        start=time.perf_counter(); model.fit(Xtr,ytr); elapsed=time.perf_counter()-start
                        pred=model.predict(Xte)
                        st.session_state["classifier_result"]={"accuracy":accuracy_score(yte,pred),"report":classification_report(yte,pred,labels=[0,1],target_names=["Clean","Noisy"],output_dict=True,zero_division=0),"cm":confusion_matrix(yte,pred,labels=[0,1]),"time":elapsed,"importance":dict(zip(names,model.feature_importances_))}
                    except Exception as e: st.error(f"Training failed: {e}")
        if "classifier_result" in st.session_state:
            r=st.session_state["classifier_result"]
            st.metric("Held-out patch accuracy",f"{r['accuracy']:.3f}")
            st.metric("Training time",f"{r['time']:.3f} s")
            st.dataframe(pd.DataFrame(r["report"]).T, use_container_width=True)
            st.write("Confusion matrix (rows = actual, columns = predicted; Clean then Noisy)")
            st.dataframe(pd.DataFrame(r["cm"],index=["Actual clean","Actual noisy"],columns=["Predicted clean","Predicted noisy"]))
            st.write("Feature importance")
            st.dataframe(pd.DataFrame({"Feature":list(r["importance"].keys()),"Importance":list(r["importance"].values())}).sort_values("Importance",ascending=False),hide_index=True)
with tabs[5]:
    st.subheader("7 · Quantitative image-quality evaluation")
    if clean is None:
        st.info("Upload the paired ground-truth image to calculate reference-based metrics.")
    else:
        # Evaluate original noisy and common baseline methods against reference
        h=min(noisy.shape[0],clean.shape[0]); w=min(noisy.shape[1],clean.shape[1])
        n=noisy[:h,:w]; gt=clean[:h,:w]
        methods={"Noisy input":n,"Median filter":cv2.medianBlur(n,5),"Gaussian filter":cv2.GaussianBlur(n,(0,0),1.2),"Bilateral filter":cv2.bilateralFilter(n,9,50,50),"Non-local means":cv2.fastNlMeansDenoisingColored(n,None,7,7,7,21)}
        rows=[]
        for name,img in methods.items():
            m=image_metrics(gt,img[:h,:w]); m["Method"]=name; rows.append(m)
        df=pd.DataFrame(rows)[["Method","MSE","PSNR (dB)","SSIM"]]
        st.dataframe(df,use_container_width=True,hide_index=True)
        best=df.sort_values("SSIM",ascending=False).iloc[0]
        st.success(f"Highest SSIM among these baselines: {best['Method']} (SSIM {best['SSIM']:.4f}).")
        st.caption("PSNR and SSIM are reference-based metrics; lower MSE is better, while higher PSNR and SSIM are better. Results depend on correct noisy/ground-truth pairing and matching image alignment.")
        st.download_button("Download evaluation table",df.to_csv(index=False).encode(),"quality_evaluation.csv","text/csv")

st.divider()
st.subheader("Project notes and limitations")
st.markdown("""
- The application processes uploaded **sRGB images**. SIDD also provides RAW data and metadata; RAW camera-pipeline reconstruction is outside this starter application's scope.
- SIDD-Small is a paired denoising dataset. It does not provide object-category labels, so the intelligent module is framed as patch-level noisy-versus-clean classification rather than unrelated object recognition.
- For a defensible experiment, evaluate several held-out SIDD scenes, not only one image pair. Keep all patches from a scene in the same split to avoid scene-level leakage in a final research evaluation.
- The wavelet module demonstrates coefficient thresholding; the displayed retained-coefficient percentage is not a true compressed-file size ratio.
""")
st.caption("AI-Based Intelligent Image Processing and Analysis System · SIDD-Small")
