"""Experimental offline currency workspace, independent of legacy order commits."""
import sys, json, time, tempfile, subprocess, threading
from pathlib import Path
import numpy as np
import streamlit as st

ROOT=Path(__file__).resolve().parent
MODEL=ROOT/'models'/'nara-sar'

class Engine:
    def __init__(self, threads):
        import onnxruntime as ort
        if not (MODEL/'onnx/acoustic.onnx').is_file():
            raise FileNotFoundError('Install Nara SAR and V15 in models/nara-sar first.')
        if str(MODEL) not in sys.path: sys.path.insert(0,str(MODEL))
        from nara_currency import CurrencyEngine, resolve
        from nara_adaptive_recovery import Recovery
        from transcribe import read_audio, normalize
        self.read_audio,self.normalize,self.resolve=read_audio,normalize,resolve
        self.meta=json.loads((MODEL/'sar.json').read_text(encoding='utf8'))
        mapping={v:int(k) for k,v in self.meta['id2char'].items() if len(v)==1}
        self.currency=CurrencyEngine(mapping,self.meta['blankId'])
        self.recovery=Recovery(self.currency,mapping,self.meta['blankId'])
        opts=ort.SessionOptions();opts.intra_op_num_threads=threads;opts.inter_op_num_threads=1
        opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session=ort.InferenceSession(str(MODEL/'onnx/acoustic.onnx'),opts,providers=['CPUExecutionProvider'])
        self.lock=threading.Lock()
    def run(self,path,hop,progress,adaptive=True):
        with self.lock:
            audio=self.read_audio(str(path)); duration=len(audio)/16000
            if not duration: raise ValueError('Empty audio')
            rows=[]; candidates=[];calls=0; recovery_calls=0;t=time.perf_counter()
            for s in range(0,len(audio),int(hop*16000)):
                e=min(len(audio),s+96000);x=audio[s:e];q=time.perf_counter();anchors=[];found=[];diagnostics={}
                if len(x)>=4000 and np.std(x)>=1e-5:
                    z=self.session.run(None,{'audio':self.normalize(x)[None]})[0][0];calls+=1
                    if z.ndim!=2 or not len(z) or z.shape[1]!=self.meta['vocabSize'] or not np.isfinite(z).all(): raise ValueError('Invalid acoustic logits')
                    anchors,found=self.currency.scan(z,len(x)/16000)
                    if adaptive:
                        extra,diagnostics=self.recovery.scan(z,len(x)/16000,anchors,found)
                        found.extend(extra)
                    for r in found:
                        r.update(start=s/16000+r['frame_start']*len(x)/16000/len(z),end=s/16000+r['frame_end']*len(x)/16000/len(z),status='experimental')
                    candidates.extend(found)
                    # At most one shifted context pass per unresolved unit window.
                    if adaptive and (any(a.get('reason') in ('no_joint_candidate','joint_threshold_or_margin') and a['anchor']['score']>=-.8 for a in diagnostics.get('attempts',[])) or any(not any(r['eligible'] and min(r['frame_end'],u['frame_end'])>max(r['frame_start'],u['frame_start']) for r in found) for u in diagnostics.get('units',[]))) and recovery_calls < max(1,int(duration/20)) and s>=16000:
                        rs=max(0,s-16000); re=min(len(audio),e+16000); xx=audio[rs:re]
                        zz=self.session.run(None,{'audio':self.normalize(xx)[None]})[0][0];calls+=1;recovery_calls+=1
                        if zz.ndim!=2 or not len(zz) or zz.shape[1]!=self.meta['vocabSize'] or not np.isfinite(zz).all():raise ValueError('Invalid recovery logits')
                        aa,ff=self.currency.scan(zz,len(xx)/16000)
                        rr,dd=self.recovery.scan(zz,len(xx)/16000,aa,ff)
                        for r in ff+rr:
                            r.update(start=rs/16000+r['frame_start']*len(xx)/16000/len(zz),end=rs/16000+r['frame_end']*len(xx)/16000/len(zz),status='experimental',source=r.get('source','shifted_context'))
                        candidates.extend(ff+rr);diagnostics['shifted']=dict(start=rs/16000,end=re/16000,candidates=ff+rr,details=dd)
                rows.append(dict(start=s/16000,end=e/16000,anchors=anchors,candidates=found,seconds=time.perf_counter()-q,recovery=diagnostics))
                progress(e/len(audio))
                if e==len(audio):break
            elapsed=time.perf_counter()-t
            return dict(duration=duration,processing_seconds=elapsed,rtf=elapsed/duration,acoustic_calls=calls,recovery_calls=recovery_calls,version=20,events=self.resolve(candidates),windows=rows,calibrated=False)

@st.cache_resource(show_spinner=False)
def cached_engine(threads): return Engine(threads)

def workspace():
    st.header('V20 | Automatic currency recognition')
    st.caption('Offline replay test • Nara INT8 + V20 adaptive recovery + joint CTC • No manual prices')
    media=st.file_uploader('Recording with spoken ကျပ်',type=['mp4','mov','mkv','webm','avi','wav','mp3','m4a'],key='v20_media')
    threads=st.selectbox('CPU threads',[4,6,2],key='v20_threads')
    hop=st.selectbox('Window hop (seconds)',[4,3],key='v20_hop',help='6-second windows; 3 seconds gives more overlap.')
    adaptive=st.checkbox('Enable adaptive recovery',value=True)
    if st.button('Analyze currency recording',disabled=media is None,key='v20_run'):
        st.session_state.pop('v20_report',None)
        try:
            with tempfile.TemporaryDirectory() as d:
                source=Path(d)/('input'+Path(media.name).suffix.lower());source.write_bytes(media.getvalue());wav=Path(d)/'audio.wav'
                t=time.perf_counter()
                subprocess.run(['ffmpeg','-nostdin','-y','-i',str(source),'-vn','-ac','1','-ar','16000','-c:a','pcm_s16le',str(wav)],check=True,capture_output=True,timeout=300)
                extraction=time.perf_counter()-t;t=time.perf_counter()
                with st.spinner('Preparing cached acoustic model...'): engine=cached_engine(threads)
                preparation=time.perf_counter()-t
                bar=st.progress(0.0)
                with st.spinner('Detecting currency and numerical expressions...'): report=engine.run(wav,hop,bar.progress,adaptive)
                report.update(media=media.name,extraction_seconds=extraction,preparation_seconds=preparation,total_seconds=extraction+preparation+report['processing_seconds'],threads=threads,hop=hop,adaptive=adaptive)
                st.session_state['v20_report']=report
        except subprocess.CalledProcessError as exc: st.error('FFmpeg failed: '+exc.stderr.decode(errors='replace')[-1500:])
        except Exception as exc: st.error(f'{type(exc).__name__}: {exc}')
    report=st.session_state.get('v20_report')
    if not report:return
    st.caption('Last analyzed recording: '+report['media'])
    a,b,c=st.columns(3);a.metric('Price events',len(report['events']));b.metric('Processing RTF',f"{report['rtf']:.3f}");c.metric('Total seconds',f"{report['total_seconds']:.2f}")
    st.warning('Experimental acoustic results, not confirmed sales. Scores are not calibrated probabilities.')
    if report['events']:
        st.dataframe([{'Price (MMK)':r['price'],'Start (s)':round(r['start'],2),'End (s)':round(r['end'],2),'Currency':r['anchor'],'Score':r['score'],'Margin':r['margin']} for r in report['events']])
    else: st.info('No price passed the current acoustic thresholds. Inspect the evidence below.')
    with st.expander('Currency and numerical evidence'): st.json(report['windows'])
    st.download_button('Download benchmark JSON',json.dumps(report,ensure_ascii=False,indent=2),file_name='v20_currency_report.json',mime='application/json')
    st.caption('Spoken product-code association and OCR order integration are not enabled in this workspace. No orders are written to SQLite.')
