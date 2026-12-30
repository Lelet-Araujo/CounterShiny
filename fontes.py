"""Captura de fontes visíveis, com adaptadores opcionais por sistema."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytesseract


def configure_ocr():
    bundle = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
    candidates = [
        bundle / 'tesseract' / ('tesseract.exe' if sys.platform == 'win32' else 'tesseract'),
        os.environ.get('TESSERACT_CMD'),
        shutil.which('tesseract'),
        Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'Tesseract-OCR/tesseract.exe',
        Path.home() / 'AppData/Local/Programs/Tesseract-OCR/tesseract.exe',
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            pytesseract.pytesseract.tesseract_cmd = str(candidate)
            if (bundle / 'tesseract/tessdata').is_dir() and Path(candidate).parent == bundle / 'tesseract':
                os.environ['TESSDATA_PREFIX'] = str(bundle / 'tesseract/tessdata')
            return


if sys.platform == 'win32':
    import ctypes
    from ctypes import wintypes
    import win32con
    import win32gui
    import win32ui

    # MSS and window rectangles must use the same physical pixel coordinates.
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        pass
    _print_window = ctypes.WinDLL('user32')['PrintWindow']
    _print_window.argtypes = (wintypes.HWND, wintypes.HDC, wintypes.UINT)
    _print_window.restype = wintypes.BOOL


def windows():
    if sys.platform == 'win32':
        found = []
        def add(hwnd, _):
            title = win32gui.GetWindowText(hwnd)
            if title and win32gui.IsWindowVisible(hwnd):
                found.append((hwnd, title))
        win32gui.EnumWindows(add, None)
        return found
    if sys.platform == 'darwin':
        try:
            import Quartz as q
            items = q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly, q.kCGNullWindowID)
            return [(int(w[q.kCGWindowNumber]), str(w.get(q.kCGWindowName) or w.get(q.kCGWindowOwnerName)))
                    for w in items if w.get(q.kCGWindowLayer) == 0 and w.get(q.kCGWindowOwnerName)]
        except ImportError:
            return []
    try:
        output = subprocess.check_output(['wmctrl', '-l'], text=True, stderr=subprocess.DEVNULL)
        return [(int(parts[0], 16), parts[3]) for line in output.splitlines()
                if len(parts := line.split(None, 3)) == 4]
    except (OSError, subprocess.CalledProcessError, ValueError):
        return []


def _rect(hwnd):
    if sys.platform == 'win32':
        if not win32gui.IsWindow(hwnd) or win32gui.IsIconic(hwnd):
            raise RuntimeError('Janela fechada ou minimizada. Restaure-a.')
        l, t, r, b = win32gui.GetWindowRect(hwnd)
        return {'left': l, 'top': t, 'width': r-l, 'height': b-t}
    if sys.platform == 'darwin':
        import Quartz as q
        for w in q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly, q.kCGNullWindowID):
            if int(w[q.kCGWindowNumber]) == hwnd:
                b = w[q.kCGWindowBounds]
                return dict(left=int(b['X']), top=int(b['Y']), width=int(b['Width']), height=int(b['Height']))
    else:
        try:
            out = subprocess.check_output(['xwininfo', '-id', hex(hwnd)], text=True, stderr=subprocess.DEVNULL)
            def value(label):
                match = re.search(rf'{label}:\s*(-?\d+)', out)
                if not match:
                    raise ValueError(label)
                return int(match.group(1))
            return dict(left=value('Absolute upper-left X'), top=value('Absolute upper-left Y'),
                        width=value('Width'), height=value('Height'))
        except (OSError, ValueError, subprocess.CalledProcessError):
            pass
    raise RuntimeError('Janela indisponível. Selecione um monitor visível.')


def capture_source(screen, hwnd):
    rect = _rect(hwnd)
    if rect['width'] <= 0 or rect['height'] <= 0 or rect['width']*rect['height'] > 50000000:
        raise RuntimeError('Tamanho de janela inválido.')
    if sys.platform == 'win32':
        # Capture pixels directly when the foreground window is unobstructed.
        try:
            if win32gui.GetForegroundWindow() == hwnd:
                x, y = rect['left'], rect['top']
                r, b = x+rect['width'], y+rect['height']
                above = win32gui.GetWindow(hwnd, win32con.GW_HWNDPREV)
                visited = set()
                while above and above not in visited:
                    visited.add(above)
                    if win32gui.IsWindowVisible(above) and not win32gui.IsIconic(above):
                        l2,t2,r2,b2 = win32gui.GetWindowRect(above)
                        if x<r2 and r>l2 and y<b2 and b>t2:
                            break
                    above = win32gui.GetWindow(above, win32con.GW_HWNDPREV)
                if not above:
                    frame = np.asarray(screen.grab(rect))[:, :, :3].copy()
                    if frame.max() >= 5:
                        return frame
        except (OSError, win32gui.error, ValueError):
            pass
        # PrintWindow may be stale or black for GPU-rendered applications.
        l, t = rect['left'], rect['top']
        dc = win32gui.GetWindowDC(hwnd)
        source = win32ui.CreateDCFromHandle(dc)
        memory = source.CreateCompatibleDC()
        bitmap = win32ui.CreateBitmap()
        try:
            bitmap.CreateCompatibleBitmap(source, rect['width'], rect['height'])
            memory.SelectObject(bitmap)
            if not _print_window(hwnd, memory.GetSafeHdc(), 2):
                raise RuntimeError('Captura da janela falhou. Tente um monitor ou projeção do OBS.')
            info = bitmap.GetInfo()
            frame = np.frombuffer(bitmap.GetBitmapBits(True), dtype=np.uint8).reshape(
                info['bmHeight'], info['bmWidth'], 4)[:, :, :3].copy()
            if frame.max() < 5:
                raise RuntimeError('Captura preta. Tente um monitor ou projeção do OBS.')
            return frame
        finally:
            win32gui.DeleteObject(bitmap.GetHandle())
            memory.DeleteDC()
            source.DeleteDC()
            win32gui.ReleaseDC(hwnd, dc)
    # On macOS/X11 this is a visible desktop region; overlays can obscure it.
    return np.asarray(screen.grab(rect))[:, :, :3].copy()


configure_ocr()
