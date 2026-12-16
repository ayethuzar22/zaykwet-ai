import os
os.environ.setdefault('OMP_THREAD_LIMIT','1')
import streamlit as st
import pandas as pd
import hashlib, tempfile, json, time
from pathlib import Path
from datetime import datetime, timezone, timedelta
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='ZayKwet AI | Sales',page_icon='🛍️',layout='wide')
st.markdown('''<style>
.stApp {background:#f5f7f6;color:#18332b} [data-testid="stSidebar"] {background:#edf4f0} .block-container {padding-top:2.2rem;max-width:1450px} [data-testid="stMetric"] {background:white;border:1px solid #dce7e1;border-radius:14px;padding:18px} [data-testid="stMetricValue"] {font-size:1.65rem;color:#145c43} h1,h2,h3 {letter-spacing:-.025em} .zkhero {background:#124b38;color:white;padding:26px 30px;border-radius:16px;margin-bottom:22px} .zkhero h1 {color:white;margin:0;font-size:2rem} .zkhero p {color:#d3e8dd;margin:8px 0 0} .stButton button[kind="primary"] {background:#176548;border-color:#176548} </style>''',unsafe_allow_html=True)
FIELDS=['username','code','quantity','unit_price','total_price']
@st.cache_resource
def model(threads):
 from engine import ASR
 return ASR(ROOT/'models'/'freococo-onnx',threads)
def money(n):return f'{int(n):,} ကျပ်'
def analyze_video(f,threads,exe,roi,vert):
 from engine import analyze
 from v24_orders import registry,save,csv_bytes
 from v31_agent import build_orders,extract_with_audit
 from v28_ocr import OCRConfig
 start=time.perf_counter(); session=hashlib.sha256(f.getbuffer()).hexdigest()
 with st.status('Analyzing recording…',expanded=True) as status:
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/('input'+Path(f.name).suffix);p.write_bytes(f.getbuffer())
   st.write('1 / 3 · Learning product codes and prices'); a=st.progress(0.)
   report=analyze(p,model(threads),12,10,a.progress);a.progress(1.)
   st.write('2 / 3 · Reading and verifying customer comments'); b=st.progress(0.)
   raw,audit=extract_with_audit(p,OCRConfig(executable=exe,layout='replay',roi=(roi[0],vert[0],roi[1],vert[1])),progress=b.progress)
   comments=[dict(comment_id=c.comment_id,username=c.buyer,text=c.text,observed_sec=c.timestamp) for c in raw]
  st.write('3 / 3 · Matching orders and saving results')
  products,conflicts,evidence=registry(report);orders,pending=build_orders(products,comments,conflicts)
  save(ROOT/'v31_orders.sqlite3',session,products,orders)
  dest=ROOT/'exports';dest.mkdir(exist_ok=True);path=dest/f'{session[:16]}_v31_orders.csv';path.write_bytes(csv_bytes(orders))
  (dest/f'{session[:16]}_v31_quantity_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
  status.update(label='Analysis complete',state='complete',expanded=False)
 return dict(df=pd.DataFrame(orders,columns=FIELDS),products=products,pending=len(pending),conflicts=len(conflicts),audit=audit,source=f.name,path=str(path),elapsed=time.perf_counter()-start,demo=False)
with st.sidebar:
 st.markdown('## ZayKwet AI\nLive Sale Manager')
 page=st.radio('Navigation',['Overview · ခြုံငုံသုံးသပ်ချက်','Orders · အော်ဒါများ','Products · ကုန်ပစ္စည်းများ','Customers · ဖောက်သည်များ','New analysis · ဗီဒီယိုစစ်ဆေးရန်'],label_visibility='collapsed')
 st.divider()
 if st.button('Load sample dashboard',use_container_width=True):
  df=pd.read_csv(ROOT/'demo_orders.csv');st.session_state.sales=dict(df=df,products=dict(zip(df.code,df.unit_price)),pending=None,conflicts=None,audit=None,source='V31 replay preview',path=None,elapsed=None,demo=True)
 st.caption('V31 recognition engine · MMK')
 with st.expander('Advanced recognition settings'):
  threads=st.selectbox('CPU threads',[2,4,6],1);exe=st.text_input('Tesseract executable',r'C:\Program Files\Tesseract-OCR\tesseract.exe');roi=st.slider('Horizontal crop',0.,1.,(.13,.80));vert=st.slider('Vertical crop',0.,1.,(.50,.81))
st.markdown('<div class="zkhero"><h1>Live Sale Management</h1><p>တိုက်ရိုက်ရောင်းချမှု စီမံခန့်ခွဲရေး · ZayKwet AI</p></div>',unsafe_allow_html=True)
st.caption('Myanmar time · '+datetime.now(timezone(timedelta(hours=6,minutes=30))).strftime('%d %b %Y'))
if page.startswith('New analysis') or 'sales' not in st.session_state:
 st.subheader('Analyze a live sale recording')
 f=st.file_uploader('ဗီဒီယိုဖိုင် ရွေးချယ်ပါ',type=['mp4','mov','mkv'])
 if st.button('Analyze orders · အော်ဒါစစ်ဆေးရန်',type='primary',disabled=f is None):
  try:st.session_state.sales=analyze_video(f,threads,exe,roi,vert)
  except Exception as e:st.error(f'Analysis failed: {e}')
 if 'sales' not in st.session_state:st.info('Upload a recording or load the sample dashboard to get started.');st.stop()
s=st.session_state.sales;df=s['df'];st.caption('Source: '+s['source'])
if s['demo']:st.info('Sample data · V31 replay preview, not a new analysis.')
else:st.caption(f"Processing time: {s['elapsed']:.1f} seconds · Unmatched candidates: {s['pending']} · Conflicting codes: {s['conflicts']}")
st.caption('Recognized order estimates only — not confirmed payments or delivered sales.')
cols=st.columns(4)
for c,label,val in zip(cols,['Order value · အော်ဒါတန်ဖိုး','Orders · အော်ဒါ','Units · အရေအတွက်','Customers · ဖောက်သည်'],[money(df.total_price.sum()),len(df),int(df.quantity.sum()),df.username.nunique()]):c.metric(label,val)
prod=df.groupby('code',as_index=False).agg(orders=('code','size'),units=('quantity','sum'),value=('total_price','sum'))
customer=df.groupby('username',as_index=False).agg(orders=('code','size'),units=('quantity','sum'),value=('total_price','sum'))
def table(d):
 st.dataframe(d,use_container_width=True,hide_index=True,column_config={'username':'Customer / ဖောက်သည်','code':'Product code','quantity':st.column_config.NumberColumn('Qty',format='%d'),'unit_price':st.column_config.NumberColumn('Unit price (MMK)',format='%,d'),'total_price':st.column_config.NumberColumn('Total (MMK)',format='%,d'),'value':st.column_config.NumberColumn('Order value (MMK)',format='%,d')})
if page.startswith('Overview') or page.startswith('New analysis'):
 a,b=st.columns([3,2]);a.subheader('Order value by product');a.bar_chart(prod.set_index('code')['value'],color='#176548');b.subheader('Units by product');b.bar_chart(prod.set_index('code')['units'],color='#739d89');st.subheader('Recognized orders');table(df)
elif page.startswith('Orders'):
 st.subheader('Order register · အော်ဒါစာရင်း');a,b=st.columns(2);q=a.text_input('Search customer');codes=b.multiselect('Product code',sorted(df.code.unique()));filtered=df[df.username.str.contains(q,case=False,regex=False,na=False)];filtered=filtered[filtered.code.isin(codes)] if codes else filtered;table(filtered);st.caption(f'{len(filtered)} orders · {money(filtered.total_price.sum())}');st.download_button('Download filtered orders',filtered.to_csv(index=False).encode('utf-8-sig'),'filtered_orders.csv','text/csv')
elif page.startswith('Products'):
 st.subheader('Learned product catalogue');catalog=pd.DataFrame(list(s['products'].items()),columns=['code','unit_price']);table(catalog.merge(prod,on='code',how='left').fillna(0))
else:
 st.subheader('Customer order summary');table(customer.sort_values('value',ascending=False))
st.divider();st.download_button('Download all orders CSV · အော်ဒါစာရင်းရယူရန်',df.to_csv(index=False).encode('utf-8-sig'),'orders.csv','text/csv',type='primary')
if s['audit'] is not None:
 with st.expander('Technical diagnostics'):
  st.caption('Saved: '+s['path']);st.download_button('Download recognition audit',json.dumps(s['audit'],ensure_ascii=False,indent=2),'quantity_audit.json','application/json')
