import cv2
import numpy as np
import pytesseract
import os
import re
import unicodedata


from contextvars import ContextVar
from contextlib import contextmanager
from concurrent.futures import Future
from threading import Lock
from hashlib import blake2b


_current = ContextVar('current_ocr_frame', default=None)


class FrameOCR:
    """Share only this frame's OCR results, never the hunt counters."""
    def __init__(self):
        self.lock = Lock()
        self.results = {}

    @contextmanager
    def use(self):
        token = _current.set(self)
        try:
            yield
        finally:
            _current.reset(token)


def ocr(image, config, words=False):
    lang = os.environ.get('SHINYHUNT_OCR_LANG', 'eng')
    def read():
        if words:
            return pytesseract.image_to_data(image, config=config, lang=lang,
                timeout=15, output_type=pytesseract.Output.DICT)
        return pytesseract.image_to_string(image, config=config, lang=lang, timeout=15)

    batch = _current.get()
    if batch is None:
        return read()
    key = (words, config, lang, image.shape, blake2b(np.ascontiguousarray(image), digest_size=16).digest())
    with batch.lock:
        result = batch.results.get(key)
        owner = result is None
        if owner:
            result = batch.results[key] = Future()
    if owner:
        try:
            result.set_result(read())
        except Exception as exc:
            result.set_exception(exc)
    return result.result()


STARTERS = set(('bulbasaur charmander squirtle pikachu eevee chikorita cyndaquil totodile '
                'treecko torchic mudkip turtwig chimchar piplup snivy tepig oshawott '
                'chespin fennekin froakie rowlet litten popplio grookey scorbunny sobble '
                'sprigatito fuecoco quaxly ').split())


def clean(text):
    text = unicodedata.normalize('NFKD', text.casefold())
    return re.sub('[^a-z0-9]', '', text).replace('0', 'o')


def viewport(frame):
    # Trim sustained near-black margins, never crop to a single bright label.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    ys = np.flatnonzero(np.mean(gray > 21, axis=1) > .14)
    xs = np.flatnonzero(np.mean(gray > 21, axis=0) > .14)
    if len(xs) > w*.24 and len(ys) > h*.25:
        frame = frame[ys[0]:ys[-1]+1, xs[0]:xs[-1]+1]
    return frame


def bars(frame):
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    color = cv2.inRange(hsv, (0, 75, 68), (179, 255, 255))
    edges = cv2.Canny(gray, 45, 130)
    found = []
    for mask in (color, edges):
        for contour in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,b,t = cv2.boundingRect(contour)
            if not (.036*w <= b <= .72*w and 2 <= t <= .065*h and 5 <= b/t <= 120):
                continue
            if cv2.contourArea(contour) < .55*b*t or y < 4:
                continue
            if not any(abs(y-v)<max(t,r) and abs(x-u)<.25*b for u,v,q,r in found):
                found.append((x,y,b,t))
    return found


def lines(image):
    data = ocr(image,'--psm 11',words=True)
    groups = {}
    for i, raw in enumerate(data['text']):
        if not clean(raw):
            continue
        key = tuple(data[k][i] for k in ('block_num','par_num','line_num'))
        x,y,w,h = (data[k][i] for k in ('left','top','width','height'))
        groups.setdefault(key, []).append((raw,x,y,w,h))
    return list(groups.values())


def trainer_text(text):
    return any(t in text for t in ('trainer','treinador','sentout','enviou','desafiou','wouldliketobattle','challengedby','mandoupara'))


def label(row, target):
    # Require a complete name, allowing tokenized punctuation and level suffixes.
    text = ''.join(clean(t[0]) for t in row)
    if any(v in text for v in ('used','usou','attack','atacou','wild','selvagem','fainted','desmaiou','damage','chat')):
        return None
    for i,word in enumerate(row):
        if i and clean(row[i-1][0]) not in ('hp','ps') and not re.fullmatch(r'(lv|lvl|nv|nivel)\d+',clean(row[i-1][0])):
            continue
        name = ''
        for j in range(i,len(row)):
            name += clean(row[j][0])
            if not target.startswith(name):
                break
            if name == target:
                suffix = ''.join(clean(v[0]) for v in row[j+1:])
                if suffix and not re.fullmatch(r'([mf]?((lv|lvl|nv|nivel|l|n)[o0-9]+)?(hp|ps)?)',suffix):
                    continue
                _,x,y,w,h = word
                last = row[j]
                return x,y,last[1]+last[3]-x,h
    return None


def contains_name(raw, target):
    words = [clean(t) for t in re.findall(r'[^\W_]+', raw)]
    for i in range(len(words)):
        name = ''
        for word in words[i:]:
            name += word
            if name == target:
                return True
            if not target.startswith(name):
                break
    return False


def accent_name(frame, target):
    # Re-read isolated colored words as single words at their native scale.
    h,w = frame.shape[:2]
    hi,lo = frame.max(axis=2),frame.min(axis=2)
    mask = ((hi-lo > 60) & (hi > 100)).astype(np.uint8)*255
    hue = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)[:,:,0]
    regions = []
    candidates = []
    for left,right in ((0,180),(89,137),(36,88),(0,35),(138,179)):
        active = cv2.bitwise_and(mask,cv2.inRange(hue,left,right))
        merged = cv2.dilate(active,np.ones((2,max(5,min(15,round(w*.008)))),np.uint8))
        for c in cv2.findContours(merged,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,b,t = cv2.boundingRect(c)
            if not (7 <= t <= .15*h and .31*len(target)<b/t<1.08*len(target)):
                continue
            word = active[y:y+t,x:x+b]
            if not .13<cv2.countNonZero(word)/word.size<.68:
                continue
            if any(abs(x-u)<5 and abs(y-v)<5 for u,v in regions):
                continue
            regions.append((x,y))
            crop = cv2.copyMakeBorder(255-word,t//2,t//2,t//4,t//4,cv2.BORDER_CONSTANT,value=255)
            components = cv2.connectedComponents(word)[0]-1
            score = abs(b/t-.62*len(target)) + abs(components-len(target))*.14 + 6/t
            candidates.append((score,crop))
    for _,crop in sorted(candidates,key=lambda p:p[0])[:4]:
        text = ocr(crop,'--psm 8')
        if clean(text)==target:
            return True
    return False


def dialogue_text(frame, target):
    # Read entire light or dark text boxes, regardless of position or text hue.
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    h,w = gray.shape
    boxes = []
    for low, high in ((185,255),(0,72)):
        plane = cv2.inRange(gray,low,high)
        for contour in cv2.findContours(plane,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,b,t = cv2.boundingRect(contour)
            if not (.17*w < b <= w and 18 <= t < .55*h and 2 < b/t < 26):
                continue
            if cv2.contourArea(contour) < .77*b*t:
                continue
            if any(abs(x-u)+abs(y-v)<10 for _,u,v,_,_ in boxes):
                continue
            crop = gray[y+2:y+t-2,x+2:x+b-2]
            if crop.std()<10:
                continue
            boxes.append((b*t,x,y,crop,low))
    for _,x,y,crop,low in sorted(boxes,key=lambda item:-item[0])[:3]:
        if not low:
            crop = 255-crop
        scale = min(4., 1600/crop.shape[1], max(1., 200/crop.shape[0]))
        enlarged = cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        for image in (enlarged, cv2.threshold(enlarged,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]):
            result = full_text_match(image,target)
            if result != 'absent':
                return result
    return 'absent'


def full_text_match(gray, target):
    # Dense paragraphs can be missed by sparse-text OCR. Read every line,
    # including the edges of the source, without assuming a starter layout.
    image = cv2.copyMakeBorder(gray,16,16,16,16,cv2.BORDER_REPLICATE)
    text = ocr(image,'--psm 6')
    found = False
    for line in text.splitlines():
        if not contains_name(line, target):
            continue
        normalized = clean(line)
        if trainer_text(normalized):
            return 'trainer'
        if re.search(r'\d+\s*/\s*\d+',line) or any(k in normalized for k in
                ('usou','used','fight','lutar','fugir','attack','damage','fainted','desmaiou','mochila','pokecenter','party','chat')):
            return 'blocked'
        found = True
    return 'starter' if found else 'absent'


def analyse(frame, target):
    original = frame
    h,w = frame.shape[:2]
    scale = min(4., 1550/max(w,h), max(1., 1050/w))
    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h,w = gray.shape
    if gray.std() < 4:
        return 'absent',0
    hp = bars(frame)
    target = clean(target)
    # For portrait DS captures the top display normally contains both HUDs.
    split = h/w > 1.14
    top = h*.52 if split else h
    hits = []
    preview = False
    hud = False
    starter_seen = False
    unsafe = False
    for variant in range(2):
        image = gray if not variant else cv2.adaptiveThreshold(
            gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,35,9)
        rows = lines(image)
        texts = [''.join(clean(word[0]) for word in row) for row in rows]
        if any(any(k in t for k in ('usou','used','fight','lutar','fugir','attack','damage','fainted','desmaiou','mochila','pokecenter','party','chat')) for t in texts):
            unsafe = True
        if any(trainer_text(t) for t in texts):
            return 'trainer',0
        for row,text in zip(rows,texts):
            raw = ' '.join(t[0] for t in row)
            if re.search(r'\d+\s*/\s*\d+',raw):
                hud = True
            box = label(row,target)
            x,y,b,t = box or row[0][1:]
            if t < 4:
                continue
            cy = y+t*.5
            near = [(a,v,l,r) for a,v,l,r in hp
                    if y+.55*t <= v <= y+4.1*t and a <= x+b+5*t and a+l >= x-2*t
                    and l >= 2*t and r <= 1.6*t]
            level = re.search(r'(?:lv|lvl|nv|nivel)[o0-9]+',text)
            if (near and cy < top*.48 and text not in STARTERS and len(text)>2 and 6<t<.1*top and any(.06*top<v<.55*top and l>w*.065 for a,v,l,r in near)) or level:
                hud = True
            if not level and contains_name(raw,target):
                preview = True
            if text in STARTERS:
                starter_seen = True
            if not box or cy > .47*top or not (near or level):
                continue
            if any(re.search(r'\d+\s*/\s*\d+', ' '.join(z[0] for z in other))
                   and y < other[0][2] < y+6*t and abs(other[0][1]-x)<12*t for other in rows):
                continue
            center = (x+b/2,cy,t)
            if not any(abs(cx-center[0])<max(t,ct)*2 and abs(cy-yy)<max(t,ct)*.85
                       for cx,yy,ct in hits):
                hits.append(center)
        if hits or (preview and not hud):
            break
    if hits or hud:
        return 'battle',len(hits)
    if unsafe:
        return 'blocked',0
    if not preview:
        result = full_text_match(gray,target)
        if result in ('blocked','trainer'):
            return result,0
        preview = result == 'starter'
    if not preview:
        result = dialogue_text(original,target)
        if result != 'absent':
            return result,int(result=='starter')
    if preview or accent_name(original,target):
        return 'starter',1
    return ('starter',0) if starter_seen else ('absent',0)
