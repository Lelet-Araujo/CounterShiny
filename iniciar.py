"""Entrada do contador. Usa o Tesseract incluído no executável Windows."""
import sys
import json
import tkinter as tk
from tkinter import messagebox


def main():
    from fontes import configure_ocr
    configure_ocr()
    import pytesseract
    pytesseract.get_tesseract_version()
    from app import App
    App().mainloop()


def self_test(output):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from fontes import configure_ocr
    from texto import analyse
    from app import Attempt
    configure_ocr()
    image = Image.new('RGB', (900, 240), 'white')
    ImageDraw.Draw(image).text((240, 80), 'Cyndaquil', fill='navy',
                               font=ImageFont.load_default(size=46))
    context, found = analyse(np.asarray(image)[:, :, ::-1].copy(), 'Cyndaquil')
    latch = Attempt()
    first = latch.observe(context, found)[0]
    repeat = latch.observe(context, found)[0]
    result = dict(ocr=bool(found), first=first, repeat=repeat)
    with open(output, 'w', encoding='utf-8') as f:
        json.dump(result, f)
    return 0 if found and first == 1 and repeat == 0 else 1


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--self-test':
        try:
            sys.exit(self_test(sys.argv[2]))
        except Exception:
            import traceback
            with open(sys.argv[2], 'w', encoding='utf-8') as output:
                traceback.print_exc(file=output)
            sys.exit(1)
    try:
        main()
    except Exception as exc:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror('ShinyHunt', 'Não foi possível iniciar o contador.\n'
            'Confira o Tesseract e as dependências no LEIA-ME.\n\n' + str(exc))
        root.destroy()
        sys.exit(1)
