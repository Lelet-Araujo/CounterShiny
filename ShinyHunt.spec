# Windows: inclui o OCR local quando TESSERACT_HOME está disponível.
import os
import sys
from pathlib import Path

root = Path(SPECPATH)
tess = Path(os.environ.get('TESSERACT_HOME', r'C:\Program Files\Tesseract-OCR'))
datas = []
if sys.platform == 'win32':
    required = [tess/'tesseract.exe', tess/'tessdata/eng.traineddata']
    if not all(p.is_file() for p in required):
        raise SystemExit('Defina TESSERACT_HOME para uma instalação do Tesseract com inglês.')
    datas += [(str(p), 'tesseract') for p in [tess/'tesseract.exe', *tess.glob('*.dll')]]
    datas += [(str(tess/'tessdata/eng.traineddata'), 'tesseract/tessdata')]

a = Analysis([str(root/'iniciar.py')], pathex=[str(root)], binaries=[], datas=datas,
             hiddenimports=[], excludes=[], noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name='ShinyHunt',
          debug=False, strip=False, upx=False, console=False)
