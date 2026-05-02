import streamlit as st
import sys
from pathlib import Path
import time
from src.inference import YOLOv11INference

from src.utils import save_metadata
sys.path.append(str(Path(__file__).parent))

def init_session_state():
    session_defaults={
       "metadata":None 
    }
    for key,value in session_defaults.items():
        if key not in st.session_state:
            st.session_state[key]=value

init_session_state()

st.set_page_config(page_title="YOLOv11 search App",layout="wide")
st.title("computer Vision powered Search Application")

#main option

option=st.radio("choose an option",
                ("process new image","Load existing metadata"),
                horizontal=True)

if option=="process new image":
    with st.expander("process new image",expanded=True):
        col1,col2=st.columns(2)
        with col1:
            image_dir=st.text_input("Image directory path:",placeholder="path/to/image")
        with col2:
            model_path=st.text_input("Model weight path:",placeholder="yolo11m.pt")
        if st.button("Start inference"):
            if image_dir:
                try:
                    with st.spinner("Running object detection..."):
                        inferencer=YOLOv11INference(model_path)
                        metadata=inferencer.process_directory(image_dir)
                        metadata_path=save_metadata(metadata,image_dir)
                        st.success(f"Processed {len(metadata)} images.meta data saved to:")
                        st.code(str(metadata_path))
                        st.session_state.metadata=metadata 
                        # st.code(str(metadata_path))
                except Exception as e:
                    st.error(f"Error during inference:{str(e)}")
            else:
                st.warning(f"Please enter an image directort path")
else:
    with st.expander("Load existing Metadata",expanded=True):
        metadata_path=st.text_input("Metadata file path:",placeholder="path/to/matadata.json")

        if st.button("Load Metadata"):
            if metadata_path:
                try:
                    with st.spinner("Loading Metadata...."):
                        time.sleep(3)
                        st.success("Loaded")
                except Exception as e:
                    st.error(f"Error Loading metadata:{str(e)}")
            else:
                st.warning("please enter a metadata file path")

