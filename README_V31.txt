ZayKwet V31 — pilot release, not production-certified
Extract into D:\LiveSale (back up existing files). Keep models/freococo-onnx and existing Python environment.
PowerShell:
  cd D:\LiveSale
  $env:OMP_THREAD_LIMIT = "1"
  .\.venv-asr\Scripts\python.exe test_v31.py
  .\.venv-asr\Scripts\python.exe -m streamlit run app_v31.py
Requires existing engine dependencies, FFmpeg, Tesseract eng+mya. No new model.
Use original crop settings for comparison. Outputs in exports with v31 suffix.
Recovery uses up to six observed frames per unresolved track, three line OCR variants plus isolated glyph OCR. No manual correction. Unresolved tracks remain in audit, not CSV. Price-only comments match unique learned price (not necessarily correct if seller context differs). Full panel OCR remains two passes per sampled frame; speed not benchmarked. Same timestamp identical comments may merge. Isolated glyph method only handles clean single Arabic digits and requires existing semantic corroboration. Full video ASR+OCR not validated here.
