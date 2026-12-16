import streamlit as st
import tempfile,hashlib,json
from pathlib import Path
from engine import ASR,analyze
from v24_orders import registry,save,csv_bytes
from v31_agent import build_orders,extract_with_audit
from v28_ocr import OCRConfig
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='ZayKwet V31',layout='wide');st.title('ZayKwet AI — Orders')
@st.cache_resource
def model(threads):return ASR(ROOT/'models'/'freococo-onnx',threads)
mode=st.sidebar.radio('Input',['Video']);threads=st.sidebar.selectbox('CPU threads',[2,4,6],1)
exe=st.sidebar.text_input('Tesseract executable',r'C:\Program Files\Tesseract-OCR\tesseract.exe');layout=st.sidebar.selectbox('Comment layout',['replay']);roi=st.sidebar.slider('Horizontal crop',0.,1.,(.13,.80));vert=st.sidebar.slider('Vertical crop',0.,1.,(.50,.81))
f=st.file_uploader('Upload recording or report',type=['mp4','mov','mkv'] if mode=='Video' else ['json'])
if f and st.button('Analyze orders'):
 st.session_state.pop('v31',None)
 try:
  session=hashlib.sha256(f.getbuffer()).hexdigest()
  with st.spinner('Learning products and matching orders'):
   if mode=='Existing V23 report':
    r=json.loads(f.getvalue());report=r['report'];comments=r['comments']
   else:
    with tempfile.TemporaryDirectory() as tmp:
     p=Path(tmp)/('input'+Path(f.name).suffix);p.write_bytes(f.getbuffer());bar=st.progress(0.)
     report=analyze(p,model(threads),12,10,bar.progress);bar.progress(1.); bar=st.progress(0.,text="Comment OCR and recovery")
     raw,audit=extract_with_audit(p,OCRConfig(executable=exe,layout=layout,roi=(roi[0],vert[0],roi[1],vert[1])),progress=bar.progress)
     comments=[dict(comment_id=c.comment_id,username=c.buyer,text=c.text,observed_sec=c.timestamp) for c in raw]
   products,conflicts,evidence=registry(report);orders,pending=build_orders(products,comments,conflicts)
   save(ROOT/'v31_orders.sqlite3',session,products,orders)
   dest=ROOT/'exports';dest.mkdir(exist_ok=True);path=dest/f'{session[:16]}_v31_orders.csv';path.write_bytes(csv_bytes(orders))
   (dest/f"{session[:16]}_v31_quantity_audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
   st.session_state.v31=(products,orders,len(pending),len(conflicts),str(path))
 except Exception as e:st.error(str(e))
if 'v31' in st.session_state:
 products,orders,pending,conflicts,path=st.session_state.v31
 a,b,c=st.columns(3);a.metric('Products learned',len(products));b.metric('Order candidates',len(orders));c.metric('Estimated total MMK',f"{sum(o['total_price'] for o in orders):,}")
 st.caption(f'Uncalibrated OCR/ASR estimates. {pending} unmatched purchase candidates; {conflicts} conflicting codes. Replay timestamps are not used for matching.')
 st.subheader('Orders');st.dataframe([{k:o[k] for k in ('username','code','quantity','unit_price','total_price')} for o in orders],use_container_width=True)
 st.download_button('Download orders CSV',csv_bytes(orders),'orders.csv','text/csv');st.caption('Automatically saved: '+path)
