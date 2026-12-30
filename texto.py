"""OCR de texto em toda a imagem, sem exigir um layout ou idioma de batalha."""
import re
import unicodedata
import cv2
import numpy as np
from leitura import ocr


def tokens(text):
    text = unicodedata.normalize('NFKD', text.casefold())
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return re.findall(r'[^\W_]+|[♀♂]', text, flags=re.UNICODE)


def name_matches(line, target):
    wanted = ''.join(tokens(target))
    words = tokens(line)
    if not wanted:
        return False
    for i in range(len(words)):
        candidate = ''
        for word in words[i:i+4]:
            candidate += word
            # OCR commonly reads O as zero in pixel fonts.
            normalized = ''.join('o' if c == '0' and p < len(wanted) and wanted[p] == 'o' else c
                                 for p, c in enumerate(candidate))
            if normalized == wanted:
                return True
            if not wanted.startswith(normalized):
                break
    return False


def excluded_line(line):
    # Suppress explicit attack and player messages when they are readable.
    words = set(tokens(line))
    return bool(words.intersection({'used', 'usou', 'utilizou', 'attack', 'atacou',
        'fainted', 'desmaiou', 'sent', 'enviou', 'treinador', 'trainer', 'go', 'flee', 'fugiu'}))


def matching_lines(text, target):
    return any(name_matches(line, target) and not excluded_line(line)
               for line in text.splitlines())


def prepare(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = min(3., 2400 / max(h, w))
    if scale >= 1:
        scale = max(1, int(scale))
    if scale != 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_NEAREST if scale >= 2 else cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    return gray


def analyse(frame, target):
    """Read all lines; image variants are alternatives for the same observation."""
    gray = prepare(frame)
    if gray.size == 0 or float(gray.std()) < .8:
        return 'absent', 0
    gray = cv2.copyMakeBorder(gray, 12, 12, 12, 12, cv2.BORDER_REPLICATE)
    for image, mode in ((gray, 11), (gray, 6)):
        result = ocr(image, f'--psm {mode}')
        if matching_lines(result, target):
            return 'starter', 1
    # Adaptive contrast helps text on textured backgrounds. The same image
    # and settings are shared by hunts through FrameOCR.
    enhanced = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    result = ocr(enhanced, '--psm 11')
    if matching_lines(result, target):
        return 'starter', 1
    # On large monitors, retain small lettering by reading overlapping tiles.
    h, w = frame.shape[:2]
    if max(h, w) > 2000:
        nx, ny = (2 if w > 2000 else 1), (2 if h > 2000 else 1)
        for y in range(ny):
            for x in range(nx):
                l, r = max(0, int((x-.08)*w/nx)), min(w, int((x+1.08)*w/nx))
                t, b = max(0, int((y-.08)*h/ny)), min(h, int((y+1.08)*h/ny))
                tile = prepare(frame[t:b, l:r])
                if matching_lines(ocr(tile, '--psm 11'), target):
                    return 'starter', 1
    return 'absent', 0
