"""
Deep Analog — Web Application
FastAPI backend serving the StyleLUT + V7 film simulation pipeline.
"""

import os
import argparse
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from pipeline import DeepAnalogPipeline

# ---------------------------------------------------------------------------
#  Globals
# ---------------------------------------------------------------------------
pipeline: DeepAnalogPipeline = None  # initialized in lifespan


def parse_args():
    p = argparse.ArgumentParser(description='Deep Analog Web App')
    p.add_argument('--style-lut', required=True,
                   help='Path to style_lut_best.pth')
    p.add_argument('--v7', default=None,
                   help='Path to analyzer_best.pth (optional; uses defaults if omitted)')
    p.add_argument('--device', default='auto',
                   help='Device: auto | cuda | cpu')
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8000)
    return p.parse_args()


args = None  # set in __main__


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    pipeline = DeepAnalogPipeline(
        style_lut_path=args.style_lut,
        v7_path=args.v7,
        device=args.device,
    )
    print(f'\n  Ready at http://{args.host}:{args.port}\n')
    yield


app = FastAPI(title='Deep Analog', lifespan=lifespan)
app.mount('/static', StaticFiles(directory=os.path.join(os.path.dirname(__file__), 'static')),
          name='static')


# ---------------------------------------------------------------------------
#  Routes
# ---------------------------------------------------------------------------

@app.get('/', response_class=HTMLResponse)
async def index():
    html_path = os.path.join(os.path.dirname(__file__), 'static', 'index.html')
    with open(html_path, 'r') as f:
        return f.read()


@app.post('/api/process')
async def process(
    reference: UploadFile = File(...),
    target: UploadFile = File(...),
    tone_strength: float = Form(0.7),
    grain_mult: float = Form(1.0),
    film_tone_strength: float = Form(0.7),
):
    ref_bytes = await reference.read()
    tgt_bytes = await target.read()

    try:
        result = pipeline.process(
            reference_bytes=ref_bytes,
            target_bytes=tgt_bytes,
            tone_strength=tone_strength,
            grain_mult=grain_mult,
            film_tone_strength=film_tone_strength,
            reference_filename=reference.filename or '',
            target_filename=target.filename or '',
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse({'error': str(e)}, status_code=500)

    import base64
    return JSONResponse({
        'final': base64.b64encode(result['final_jpg']).decode(),
        'graded': base64.b64encode(result['graded_jpg']).decode(),
        'tone': base64.b64encode(result['tone_jpg']).decode(),
        'film': base64.b64encode(result['film_jpg']).decode(),
        'cube_lut': result['cube_lut'],
        'params': result['params'],
        'size': result['size'],
    })


# ---------------------------------------------------------------------------
#  Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    args = parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
