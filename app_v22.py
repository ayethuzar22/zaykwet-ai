import streamlit as st
import tempfile,json
from pathlib import Path
from engine import ASR,analyze
st.set_page_config(page_title='ZayKwet V22',layout='wide');st.title('ZayKwet AI V22 — pretrained preview')
@st.cache_resource
def load(threads):return ASR(Path(__file__).resolve().parent/'models'/'freococo-onnx',threads)
threads=st.sidebar.selectbox('CPU threads',[2,4,6],index=1);window=st.sidebar.selectbox('Window seconds',[8,12,16],index=1)
f=st.file_uploader('Recording',type=['wav','mp4','mp3','mkv','mov'])
if f and st.button('Analyze'):
 st.session_state.pop('report',None)
 try:
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/('input'+Path(f.name).suffix);p.write_bytes(f.getbuffer());bar=st.progress(0);st.session_state.report=analyze(p,load(threads),window,window-2,bar.progress);bar.progress(1.)
 except Exception as e:st.exception(e)
if 'report' in st.session_state:
 r=st.session_state.report;st.write('Distinct price candidates',r['distinct_prices']);st.metric('RTF',round(r['rtf'],3));st.caption('Uncalibrated candidates, not confirmed sales. Repeated rows are not orders.');st.dataframe(r['entities']);st.dataframe(r['segments']);st.download_button('Download report',json.dumps(r,ensure_ascii=False,indent=2),'v22_report.json')
