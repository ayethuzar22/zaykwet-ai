import streamlit as st
import tempfile,json,hashlib,csv,io
from pathlib import Path
from engine import ASR,analyze
from v23_orders import registry,build_orders,save
from v23_ocr import OCRConfig,extract_video_comments
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='ZayKwet V23',layout='wide');st.title('ZayKwet V23 — Automatic orders')
@st.cache_resource
def model(threads):return ASR(ROOT/'models'/'freococo-onnx',threads)
f=st.file_uploader('Live sale video',type=['mp4','mov','mkv']);threads=st.sidebar.selectbox('CPU threads',[2,4,6],1)
exe=st.sidebar.text_input('Tesseract executable',r'C:\Program Files\Tesseract-OCR\tesseract.exe');layout=st.sidebar.selectbox('Comment layout',['replay','inline']);roi=tuple(st.sidebar.slider('Comment crop horizontal',0.,1.,(.12,.80))) ; vert=tuple(st.sidebar.slider('Comment crop vertical',0.,1.,(.50,.855)))
if f and st.button('Analyze video'):
 st.session_state.pop('v23',None)
 try:
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/('input'+Path(f.name).suffix);p.write_bytes(f.getbuffer());session=hashlib.sha256(f.getbuffer()).hexdigest();bar=st.progress(0.)
   with st.spinner('Recognizing seller speech'):
    report=analyze(p,model(threads),12,10,bar.progress);bar.progress(1.)
   products,conflicts,evidence=registry(report)
   with st.spinner('Reading visible customer comments'):
    raw=extract_video_comments(p,OCRConfig(executable=exe,layout=layout,roi=(roi[0],vert[0],roi[1],vert[1])))
   comments=[dict(comment_id=c.comment_id,username=c.buyer,text=c.text,observed_sec=c.timestamp) for c in raw];orders,unresolved=build_orders(products,comments,conflicts);save(ROOT/'v23_orders.sqlite3',session,products,orders)
   st.session_state.v23=dict(products=products,conflicts=conflicts,evidence=evidence,comments=comments,orders=orders,unresolved=unresolved,report=report)
 except Exception as e:st.exception(e)
if 'v23' in st.session_state:
 r=st.session_state.v23;orders=r['orders'];a,b,c=st.columns(3);a.metric('Order candidates',len(orders));b.metric('Items',sum(o['quantity'] for o in orders));c.metric('Estimated total MMK',f"{sum(o['total_price'] for o in orders):,}")
 st.caption('Uncalibrated automatic estimates. Product codes must be unique per recording; OCR can miss or duplicate comments.')
 for title,key in [('Product memory','products'),('Orders','orders'),('Unresolved orders','unresolved'),('OCR comments','comments'),('Seller evidence','evidence'),('Conflicting codes','conflicts')]:
  st.subheader(title);st.write(r[key] if key in ('products','conflicts') else '');
  if key not in ('products','conflicts'):st.dataframe(r[key])
 buf=io.StringIO();fields=['username','code','quantity','unit_price','total_price','comment_id','text','observed_sec'];w=csv.DictWriter(buf,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(orders);st.download_button('Download orders CSV',buf.getvalue().encode('utf-8-sig'),'orders.csv');st.download_button('Download evidence JSON',json.dumps(r,ensure_ascii=False,indent=2),'v23_report.json')
