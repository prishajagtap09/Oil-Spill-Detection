# src/app.py
import streamlit as st
import tempfile
import subprocess
import os
import sys

st.title('Oil Spill Detection Demo')
st.write('Upload an image and a trained model (.pth) to run detection')

uploaded_img = st.file_uploader('Image', type=['jpg','png','jpeg'])
uploaded_model = st.file_uploader('Model (.pth)', type=['pth','pt'])

if st.button('Run'):
    if uploaded_img is None or uploaded_model is None:
        st.warning('Please upload both image and model file')
    else:
        img_tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
        model_tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.pth')
        img_tmp.write(uploaded_img.read())
        model_tmp.write(uploaded_model.read())
        img_tmp.flush(); model_tmp.flush()
        # call inference script
        cmd = [sys.executable, 'src/inference.py', img_tmp.name.replace('\\','/'), model_tmp.name.replace('\\','/')]
        try:
            subprocess.run(cmd, check=True)
            if os.path.exists('out_overlay.png'):
                st.image('out_overlay.png', caption='Detection Output')
            else:
                st.error('No output image produced.')
        except subprocess.CalledProcessError as e:
            st.error('Inference script failed: ' + str(e))
