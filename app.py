import os
import re
import sys
import time
import threading
import queue
import tempfile
import unicodedata
import json
import urllib.request
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import mss
import numpy as np
import pytesseract
from fontes import windows, capture_source
from texto import analyse
from leitura import FrameOCR, ocr


def normalize(text):
    text = unicodedata.normalize('NFKD', text.casefold())
    return ''.join(c for c in text if c.isalnum() and not unicodedata.combining(c))


def read_count(path):
    text = Path(path).read_text(encoding='utf-8-sig').strip()
    if not text.isdigit():
        raise ValueError('O TXT deve conter apenas um número inteiro não negativo.')
    return int(text)


def save_count(path, count):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix='.shiny_', dir=str(path.parent), text=True)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(str(count))
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


# Serialize only the short TXT transaction. Capture and OCR remain independent.
count_lock = threading.RLock()


def increment_count(path, delta):
    with count_lock:
        total = read_count(path) + delta
        save_count(path, total)
        return total


PREFERENCES = Path(sys.executable if getattr(sys, 'frozen', False) else __file__).resolve().with_name('shinyhunt-preferencias.json')


def saved_hunts():
    try:
        items = json.loads(PREFERENCES.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return
    if not isinstance(items, list):
        return
    for item in items:
        if not isinstance(item, dict):
            continue
        name, path = item.get('name'), item.get('path')
        if not isinstance(name, str) or not normalize(name):
            continue
        if not isinstance(path, str) or not os.path.isabs(path) or '\x00' in path:
            continue
        try:
            elapsed = float(item.get('elapsed',0))
            if not 0 <= elapsed < 1e12:
                elapsed = 0
        except (TypeError,ValueError,OverflowError):
            elapsed = 0
        yield name, path, elapsed


def save_active(jobs):
    items = [dict(name=j['name'], path=j['path'],elapsed=j['elapsed']) for j in jobs.values() if not j['ended']]
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
            dir=PREFERENCES.parent, delete=False) as temp:
        json.dump(items, temp, ensure_ascii=False)
    os.replace(temp.name, PREFERENCES)





def ds_screen(frame):
    # DeSmuME horizontal, both 4:3 screens, game area below the menu.
    h, w = frame.shape[:2]
    sh = round(w * 3 / 8)
    if sh > h or sh < h * .60:
        raise ValueError('Use DeSmuME com duas telas lado a lado.')
    return cv2.resize(frame[-sh:, :w//2], (512, 384), interpolation=cv2.INTER_AREA)


def has_enemy_panel(screen):
    # Light name plate and recessed HP bar. Never use the dialogue area.
    gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
    plate = gray[49:76, 5:210]
    bar = gray[79:94, 71:198]
    return (np.mean(plate > 165) > .45 and np.mean(bar < 150) > .48
            and np.mean(gray[78:94, 12:60] > 155) > .55
            and np.mean(gray[37:48, 4:210] < 150) > .34)


def read_ds_text(mask, starters=False):
    # Isolate ink before enlarging to avoid blending pixel edges with the HUD.
    ink = cv2.resize(mask, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    image = cv2.copyMakeBorder(255-ink, 24,24,24,24,cv2.BORDER_CONSTANT,value=255)
    text = ocr(image, '--psm 11' if starters else '--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
    return [normalize(line).replace('0','o') for line in text.splitlines() if line.strip()]


def ds_panel(frame, target):
    screen = ds_screen(frame)
    if has_enemy_panel(screen):
        # The species is left of the gender and level. Restrict OCR to that field.
        crop = screen[49:76, 3:130]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        for threshold in (128, 160, 102):
            mask = cv2.inRange(gray, 0, threshold)
            mask = cv2.bitwise_or(mask, cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:,:,1], 98, 255))
            if target.replace('0','o') in read_ds_text(mask):
                return 'battle', True
        return 'battle', False
    # A player HUD can outlive the opponent during an attack or faint animation.
    gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
    if (np.mean(gray[202:226, 300:488] > 165) > .48
            and np.mean(gray[231:244, 370:496] < 150) > .48
            and np.mean(gray[246:259, 393:477] > 155) > .45):
        return 'battle', False
    return None


def observe_frame(frame, target):
    h,w = frame.shape[:2]
    if .375*w <= h <= .625*w and w/h > 1.95:
        reading = ds_panel(frame, normalize(target))
        if reading is not None:
            return reading
    context, count = analyse(frame, target)
    return ('absent', 0) if context == 'blocked' else (context, count)


class Attempt:
    def __init__(self):
        self.counted = 0
        self.context = None
        self.missing = 0
        self.trainer = False

    def observe(self, context, match):
        if context == 'trainer':
            self.trainer = True
            self.missing = 0
            return 0, 'Treinador detectado'
        # A different visible starter is also an absence of the selected name.
        # Brief OCR dropouts must not unlock a second count.
        if context == 'absent' or (context == 'starter' and not match):
            self.missing += 1
            if self.missing >= 3:
                self.counted = 0
                self.trainer = False
                self.context = None
            return 0, 'Procurando o nome escolhido'
        self.missing = 0
        if self.trainer:
            return 0, 'Batalha de treinador ignorada'
        if context == 'starter':
            match = int(bool(match))
        if context != self.context:
            self.context = context
            self.counted = 0
        added = max(0, int(match)-self.counted)
        self.counted += added
        if added:
            return added, '+1 aparição' if context == 'starter' else f'+{added} adversário(s)'
        if self.counted:
            return 0, 'Nome visível, já contado' if context == 'starter' else 'Batalha já contada'
        return 0, 'Painel sem alvo reconhecido' if context == 'battle' else 'Outro inicial'


stream_lock = threading.Lock()


class SharedStream:
    def __init__(self, source):
        self.listeners = set()
        self.done = threading.Event()
        self.thread = threading.Thread(target=sample_frames,
            args=(source,self,self.done),daemon=True)

    def put_nowait(self, frame):
        with stream_lock:
            if isinstance(frame, Exception):
                self.done.set()
            for listener in self.listeners:
                if listener.full():
                    try:
                        listener.get_nowait()
                    except queue.Empty:
                        pass
                listener.put_nowait(frame)


streams: dict[tuple[str, int], SharedStream] = {}


def subscribe(source, frames):
    with stream_lock:
        if source not in streams or streams[source].done.is_set():
            stream = streams[source] = SharedStream(source)
            stream.listeners.add(frames)
            stream.thread.start()
        else:
            stream = streams[source]
            stream.listeners.add(frames)
        return stream


def unsubscribe(source, stream, frames):
    with stream_lock:
        stream.listeners.discard(frames)
        if not stream.listeners:
            stream.done.set()
            if streams.get(source) is stream:
                streams.pop(source)


def sample_frames(source, frames, done):
    # Keep capture independent of slow OCR. Only the most recent changes
    # stay in memory, never on disk. Periodic samples recheck a static screen.
    previous: np.ndarray | None = None
    sent = 0.
    try:
        with mss.MSS() as screen:
            while not done.is_set():
                start = time.monotonic()
                if source[0] == 'window':
                    frame = capture_source(screen,source[1])
                else:
                    if source[1] >= len(screen.monitors):
                        raise RuntimeError('Monitor não está mais disponível.')
                    frame = np.array(screen.grab(screen.monitors[source[1]]))[:, :, :3].copy()
                longest = max(int(frame.shape[0]), int(frame.shape[1]))
                if longest > 3840:
                    ratio = 3840 / longest
                    frame = cv2.resize(frame,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
                thumb = np.asarray(cv2.resize(frame,(320,180),interpolation=cv2.INTER_AREA))
                if (previous is None or start-sent >= .65 or
                        np.count_nonzero(cv2.absdiff(previous,thumb)>12) >= 6):
                    frames.put_nowait((frame,FrameOCR()))
                    previous = thumb
                    sent = start
                done.wait(max(0., .15-(time.monotonic()-start)))
    except Exception as exc:
        frames.put_nowait(exc)


def elapsed_time(job, now):
    since = job['since']
    return job['elapsed'] + (max(0,now-since) if since is not None else 0)


def clock_text(seconds):
    hours, rem = divmod(int(seconds),3600)
    minutes, sec = divmod(rem,60)
    return f'{hours:02}:{minutes:02}:{sec:02}'


class HuntScroll(tk.Canvas):
    def __init__(self,parent,command):
        super().__init__(parent,width=14,bg='white',highlightthickness=0,bd=0)
        self.command = command
        self.first, self.last = 0.,1.
        self.drag = None
        self.hover = False
        self.bind('<Configure>', self.draw)
        self.bind('<Enter>', lambda _: self.highlight(True))
        self.bind('<Leave>', lambda _: self.highlight(False))
        self.bind('<Button-1>', self.press)
        self.bind('<B1-Motion>',self.move_thumb)
        self.bind('<ButtonRelease-1>',self.release)
        self.bind('<MouseWheel>',lambda e:self.command('scroll',-1 if e.delta>0 else 1,'units'))

    def highlight(self,value):
        self.hover = value
        self.draw()

    def set(self,first,last):
        self.first,self.last = float(first),float(last)
        self.draw()

    def bounds(self):
        length = max(1,self.winfo_height()-16)
        size = min(length,max(26,(self.last-self.first)*length))
        travel = length-size
        ratio = travel/max(1e-8,1-self.last+self.first)
        return 8+self.first*ratio,size,ratio

    def draw(self,_event=None):
        self.delete('all')
        if self.last-self.first>=.999999 or self.winfo_height()<24:
            return
        top,size,_ = self.bounds()
        self.create_line(7,8,7,self.winfo_height()-8,width=6,fill='#e8f0f3',capstyle='round')
        self.create_line(7,top,7,top+size,width=7,capstyle='round',
                         fill='#087668' if self.hover or self.drag is not None else '#64ad9f')

    def press(self,event):
        top,size,ratio = self.bounds()
        if ratio<=0:
            return
        if top-3<=event.y<=top+size+3:
            self.drag = event.y-top
        else:
            self.command('scroll',-1 if event.y<top else 1,'pages')

    def move_thumb(self,event):
        _,_,ratio = self.bounds()
        if self.drag is not None and ratio>0:
            self.command('moveto',max(0.,min(1.,(event.y-self.drag-8)/ratio)))

    def release(self,_event):
        self.drag = None
        self.draw()


def style_dropdown(combo):
    # Keep Tk's native keyboard navigation and list selection.
    popup = combo.tk.call('ttk::combobox::PopdownWindow', str(combo))
    bar = f'{popup}.f.sb'
    if combo.tk.call('winfo','exists',bar):
        combo.tk.call(bar,'configure','-style','Hunt.Vertical.TScrollbar')
        combo.tk.call(f'{popup}.f.l','configure','-background','white',
                      '-foreground','#172d46','-selectbackground','#ccefe8',
                      '-selectforeground','#064f48')


def scrollbar_images(root,style):
    def rounded(color,width):
        image = tk.PhotoImage(master=root,width=14,height=26)
        image.put('white',to=(0,0,14,26))
        for y in range(26):
            dy = max(0,4-y,y-21)
            half = int(max(0,(width/2)**2-dy**2)**.5)
            if half:
                image.put(color,to=(7-half,y,7+half,y+1))
        return image
    track = rounded('#e8f0f3',6)
    normal = rounded('#64ad9f',7)
    hover = rounded('#087668',7)
    style.element_create('Hunt.Vertical.Scrollbar.trough','image',track,border=(0,5),sticky='ns')
    style.element_create('Hunt.Vertical.Scrollbar.thumb','image',normal,
                         ('pressed',hover),('active',hover),border=(0,5),sticky='ns')
    style.layout('Hunt.Vertical.TScrollbar',[
        ('Hunt.Vertical.Scrollbar.trough',dict(sticky='ns',children=[
            ('Hunt.Vertical.Scrollbar.thumb',dict(sticky='nswe',unit=1))]))])
    return track,normal,hover


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Shiny Hunt — contador')
        self.geometry('990x660')
        self.events = queue.Queue()
        self.jobs: dict[str, dict] = {}
        self.minsize(800, 550)
        self.source_values = {}
        self.next_id = 1
        self.pokemon_names = ['Bulbasaur', 'Charmander', 'Squirtle', 'Pikachu', 'Chikorita', 'Cyndaquil', 'Totodile']
        bg,ink,muted,navy,teal = '#eff3f8','#172d46','#536984','#142941','#087668'
        self.configure(bg=bg)
        style = ttk.Style(self)
        style.theme_use('clam')
        self.scroll_images = scrollbar_images(self,style)
        style.configure('.',font=('Segoe UI',10),foreground=ink,background=bg)
        style.configure('Card.TFrame',background='white')
        style.configure('Caption.TLabel',background='white',foreground=muted,font=('Segoe UI',9,'bold'))
        style.configure('Quiet.TLabel',foreground=muted,font=('Segoe UI',9))
        for kind in ('TEntry','TCombobox'):
            style.configure(kind,fieldbackground='#f9fbfe',background='#f9fbfe',
                            bordercolor='#d2dce8',lightcolor='#f9fbfe',darkcolor='#f9fbfe',
                            arrowcolor=muted,padding=(8,6))
            style.map(kind,fieldbackground=[('readonly','#f9fbfe')],bordercolor=[('focus',teal)])
        for key,base,hover,fg in [('TButton','#e1e9f2','#cdddeb',ink),
                                  ('Start.TButton',teal,'#075e54','white'),
                                  ('Warn.TButton','#fce9e9','#f7d2d5','#a32940')]:
            style.configure(key,background=base,foreground=fg,borderwidth=0,
                            font=('Segoe UI',10,'bold'),padding=(12,8),anchor='center')
            style.map(key,background=[('disabled','#e5eaf0'),('pressed',hover),('active',hover)],
                      foreground=[('disabled','#8492a4')])
        style.configure('Treeview',background='white',fieldbackground='white',borderwidth=0,
                        rowheight=max(36,int(self.winfo_fpixels('1i')/3)+6),font=('Segoe UI',10))
        style.map('Treeview',background=[('selected','#ccefe8')],foreground=[('selected','#064f48')])
        style.configure('Treeview.Heading',background='#dee7f1',foreground='#344e6b',
                        padding=(4,8),font=('Segoe UI',9,'bold'),borderwidth=0)
        head = tk.Frame(self,bg=navy,padx=22,pady=13)
        head.pack(fill='x')
        icon = tk.Canvas(head,width=40,height=40,bg=navy,highlightthickness=0)
        icon.pack(side='left',padx=(0,10))
        icon.create_polygon(16,3,21,16,34,21,21,26,16,39,11,26,0,21,11,16,fill='#58e3c5')
        icon.create_polygon(32,0,34,6,40,8,34,10,32,16,30,10,24,8,30,6,fill='#ffd67e')
        tk.Label(head,text='Shiny Hunt',bg=navy,fg='white',font=('Segoe UI',19,'bold')).pack(side='left')
        self.summary = tk.Label(head,bg='#213e56',fg='#91f3da',font=('Segoe UI',10,'bold'),padx=14,pady=6)
        self.summary.pack(side='right')
        body = ttk.Frame(self,padding=(20,16,20,10))
        body.pack(fill='both',expand=True)
        self.name = tk.StringVar()
        self.path = tk.StringVar()
        self.source = tk.StringVar()
        form = ttk.Frame(body,padding=(16,12,16,16),style='Card.TFrame')
        form.pack(fill='x')
        form.columnconfigure(0,weight=1)
        form.columnconfigure(1,weight=3)
        for text,row,col in [('Pokémon',0,0),('Janela ou monitor',0,1),('Arquivo de contagem',2,0)]:
            ttk.Label(form,text=text,style='Caption.TLabel').grid(row=row,column=col,sticky='w',pady=(7 if row else 0,4))
        self.name_box = ttk.Combobox(form,textvariable=self.name,values=self.pokemon_names,width=18)
        self.name_box.grid(row=1,column=0,sticky='ew',padx=(0,12))
        style_dropdown(self.name_box)
        self.suggestion_panel = tk.Frame(self,bg='white',highlightbackground='#7cbcb1',highlightthickness=1)
        self.suggestions = tk.Listbox(self.suggestion_panel,exportselection=False,takefocus=False,
            activestyle='none',bg='white',fg=ink,selectbackground='#ccefe8',
            selectforeground='#064f48',font=('Segoe UI',11),highlightthickness=0,bd=0,relief='flat')
        self.suggestion_scroll = HuntScroll(self.suggestion_panel,self.suggestions.yview)
        self.suggestions.configure(yscrollcommand=self.suggestion_scroll.set)
        self.suggestions.pack(side='left',fill='both',expand=True)
        self.suggestions.bind('<ButtonPress-1>',self.pick_name)
        self.suggestions.bind('<Motion>',self.hover_name)
        self.name.trace_add('write',self.name_changed)
        self.name_box.bind('<Down>',lambda _:self.step_name(1))
        self.name_box.bind('<Up>',lambda _:self.step_name(-1))
        self.name_box.bind('<Return>',self.pick_name)
        self.name_box.bind('<Escape>',self.hide_names)
        self.name_box.bind('<FocusOut>',self.hide_names)
        self.name_box.bind('<<ComboboxSelected>>',self.hide_names)
        self.name_box.bind('<Button-1>',self.hide_names,add='+')
        self.bind('<Button-1>',self.outside_names,add='+')
        self.bind('<Configure>',self.position_names,add='+')
        self.source_box = ttk.Combobox(form,textvariable=self.source,state='readonly',postcommand=self.refresh,width=28)
        style_dropdown(self.source_box)
        self.source_box.grid(row=1,column=1,columnspan=2,sticky='ew')
        self.path_box = ttk.Entry(form,textvariable=self.path)
        self.path_box.grid(row=3,column=0,columnspan=2,sticky='ew',padx=(0,12))
        actions = ttk.Frame(form,style='Card.TFrame')
        actions.grid(row=3,column=2)
        ttk.Button(actions,text='Abrir TXT',command=self.choose_file).pack(side='left')
        ttk.Button(actions,text='Criar TXT',command=self.create_file).pack(side='left',padx=6)
        ttk.Button(actions,text='Iniciar caça',style='Start.TButton',command=self.start_job).pack(side='left')
        self.form_actions = actions
        self.editing = None
        self.edit_actions = ttk.Frame(form,style='Card.TFrame')
        self.edit_actions.grid(row=3,column=2,sticky='e')
        ttk.Button(self.edit_actions,text='Cancelar',command=self.cancel_change).pack(side='left',padx=6)
        self.apply_button = ttk.Button(self.edit_actions,text='Aplicar',style='Start.TButton',command=self.apply_source)
        self.apply_button.pack(side='left')
        self.edit_actions.grid_remove()
        self.source_box.bind('<Return>',lambda _:self.apply_source())
        self.source_box.bind('<Escape>',lambda _:self.cancel_change())

        title = ttk.Frame(body)
        title.pack(fill='x',pady=(12,7))
        ttk.Label(title,text='Minhas caças',font=('Segoe UI',13,'bold')).pack(side='left')
        self.hint = ttk.Label(title,style='Quiet.TLabel')
        self.hint.pack(side='right')
        footer = ttk.Frame(body)
        footer.pack(side='bottom',fill='x')
        bar = ttk.Frame(footer)
        bar.pack(fill='x',pady=(12,8))
        self.controls = []
        for text,action,style_name in [('Pausar',self.toggle_pause,'Start.TButton'),
                                       ('Alterar janela',self.change_source,'TButton'),
                                       ('Parar',self.stop_selected,'TButton'),
                                       ('Zerar contagem',self.reset_selected,'Warn.TButton'),
                                       ('Remover',self.remove_selected,'TButton')]:
            button = ttk.Button(bar,text=text,command=action,state='disabled',style=style_name)
            button.pack(side='right' if action==self.reset_selected else 'left',padx=(0,0 if action==self.reset_selected else 8))
            self.controls.append(button)
        panel = ttk.Frame(body,style='Card.TFrame')
        panel.pack(fill='both',expand=True)
        self.table = ttk.Treeview(panel,columns=('pokemon','fonte','contagem','tempo','estado'),show='tree headings',height=6,selectmode='extended')
        self.table.column('#0',width=42,minwidth=42,stretch=False,anchor='center')
        self.table.heading('#0',text='☐',command=self.toggle_all)
        self.table.bind('<ButtonPress-1>',self.toggle_check)
        self.table.bind('<Control-a>',self.select_all)
        self.table.bind('<Delete>',self.remove_selected)
        self.table.bind('<space>',self.keyboard_check)
        scroll = HuntScroll(panel,self.table.yview)
        scroll.pack(side='right',fill='y')
        self.table.configure(yscrollcommand=scroll.set)
        self.table['displaycolumns'] = ('pokemon','contagem','tempo','estado','fonte')
        for key,label,width in [('pokemon','Pokémon',135),('fonte','Fonte',253),('contagem','Encontros',105),('tempo','Tempo',112),('estado','Estado',246)]:
            self.table.heading(key,text=label)
            self.table.column(key,width=width,anchor='center',stretch=key not in ('tempo','contagem'))
        self.table.tag_configure('active',foreground='#08665a')
        self.table.tag_configure('paused',foreground='#87560c',background='#fff9eb')
        self.table.tag_configure('stopped',foreground='#61728a',background='#f3f5f8')
        self.table.pack(fill='both',expand=True)
        self.restore_list()
        self.table.bind('<<TreeviewSelect>>',self.select_job)
        self.update_controls()
        self.auto_refresh()
        threading.Thread(target=self.load_pokemon, daemon=True).start()
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.after(200, self.poll)
        self.tick()

    def name_changed(self,*_args):
        self.filter_names()

    def hide_names(self,_event=None):
        self.suggestion_panel.place_forget()

    def outside_names(self,event):
        if event.widget not in (self.name_box,self.suggestions,self.suggestion_scroll,self.suggestion_panel):
            self.hide_names()

    def position_names(self,event=None):
        if event is not None and (event.widget!=self or not self.suggestion_panel.winfo_manager()):
            return
        field = self.name_box
        self.suggestion_panel.place(x=field.winfo_rootx()-self.winfo_rootx(),
            y=field.winfo_rooty()-self.winfo_rooty()+field.winfo_height(),
            width=field.winfo_width())
        self.suggestion_panel.lift()

    def filter_names(self):
        term = normalize(self.name.get())
        matches = [name for name in self.pokemon_names if term in normalize(name)] if term else self.pokemon_names
        if term:
            matches = sorted(matches,key=lambda name:not normalize(name).startswith(term))
        self.name_box['values'] = matches
        if not term or not matches or str(self.tk.call('focus')) != str(self.name_box):
            self.hide_names()
            return
        box = self.suggestions
        box.delete(0,'end')
        box.insert('end',*matches)
        box.configure(height=min(7,len(matches)))
        if len(matches)>7:
            self.suggestion_scroll.pack(side='right',fill='y',before=box)
        else:
            self.suggestion_scroll.pack_forget()
        box.selection_set(0)
        box.yview_moveto(0)
        self.position_names()

    def mark_name(self,index):
        box = self.suggestions
        box.selection_clear(0,'end')
        box.selection_set(index)
        box.see(index)

    def hover_name(self,event):
        self.mark_name(self.suggestions.nearest(event.y))

    def step_name(self,delta):
        box = self.suggestions
        if not self.suggestion_panel.winfo_manager():
            return None
        index = box.curselection()[0] if box.curselection() else 0
        self.mark_name((index+delta)%box.size())
        return 'break'

    def pick_name(self,event):
        box = self.suggestions
        if not self.suggestion_panel.winfo_manager():
            return None
        index = box.nearest(event.y) if event.widget==box else box.curselection()[0]
        self.name.set(box.get(index))
        self.hide_names()
        self.name_box.icursor('end')
        self.name_box.selection_clear()
        return 'break'

    def load_pokemon(self):
        cache_dir = Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'ShinyHunt'
        cache_file = cache_dir / 'pokemon_ordem_pokedex.json'
        names = None
        try:
            request = urllib.request.Request('https://pokeapi.co/api/v2/pokemon-species?limit=2000', headers={'User-Agent': 'ShinyHunt/1.0'})
            with urllib.request.urlopen(request, timeout=15) as response:
                payload = json.load(response)
            entries = [item for item in payload['results'] if item.get('name') and item.get('url')]
            entries.sort(key=lambda item: int(item['url'].rstrip('/').rsplit('/', 1)[-1]))
            names = [item['name'].replace('-', ' ').title() for item in entries]
            if not names:
                raise ValueError('lista vazia')
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(names, ensure_ascii=False), encoding='utf-8')
            except OSError:
                pass
        except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError, IndexError):
            try:
                cached = json.loads(cache_file.read_text(encoding='utf-8'))
                if isinstance(cached, list) and cached and all(isinstance(n, str) for n in cached):
                    names = cached
            except (OSError, ValueError):
                pass
            if not names:
                names = self.pokemon_names
        self.events.put(('catalog', names, None, False))

    def auto_refresh(self):
        if not self.source_box.instate(['pressed']):
            self.refresh()
        self.after(2500, self.auto_refresh)

    def refresh(self):
        old = self.source_values
        selected = old.get(self.source.get())
        try:
            sources = {}
            for hwnd, title in windows():
                game = 'pokémon' in title.casefold() and 'explorador de arquivos' not in title.casefold()
                prefix = 'Jogo' if game else 'Janela'
                sources[f'{prefix}: {title} [{hwnd}]'] = ('window', hwnd)
        except (OSError, RuntimeError):
            sources = {k:v for k,v in old.items() if v[0]=='window'}
        try:
            with mss.MSS() as screen:
                for i in range(1, len(screen.monitors)):
                    sources[f'Monitor {i}'] = ('monitor', i)
        except (OSError, mss.ScreenShotError):
            sources.update({k:v for k,v in old.items() if v[0]=='monitor'})
        if sources != old:
            self.source_values = sources
            self.source_box['values'] = sorted(sources, key=lambda k:(not k.startswith('Jogo:'), k.casefold()))
            if selected:
                self.source.set(next((k for k,v in sources.items() if v==selected), ''))

    def choose_file(self):
        path = filedialog.askopenfilename(title='Escolha uma contagem existente', filetypes=[('Texto', '*.txt')])
        if path:
            self.path.set(path)

    def create_file(self):
        name = self.name.get().strip()
        if not normalize(name):
            messagebox.showerror('Escolha um Pokémon', 'Selecione ou informe o Pokémon antes de criar o TXT.')
            return
        safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', name).strip(' .')
        if not safe_name:
            messagebox.showerror('Nome inválido', 'Selecione um nome de Pokémon válido.')
            return
        chosen = filedialog.asksaveasfilename(
            title='Salvar como', initialfile=f'{safe_name}.txt',
            initialdir=str(Path.home() / 'Downloads'), defaultextension='.txt', filetypes=[('Texto', '*.txt')],
            confirmoverwrite=False)
        if not chosen:
            return
        folder = Path(chosen).parent
        safe_name = Path(chosen).name
        if safe_name.lower().endswith('.txt'):
            safe_name = safe_name[:-4]
        try:
            folder.mkdir(parents=True, exist_ok=True)
            number = 1
            while True:
                suffix = '' if number == 1 else f' ({number})'
                path = folder / f'{safe_name}{suffix}.txt'
                try:
                    with path.open('x', encoding='utf-8') as file:
                        file.write('0')
                    break
                except FileExistsError:
                    number += 1
            self.path.set(str(path))
            messagebox.showinfo('TXT criado', f'Contagem criada em:\n{path}')
        except OSError as exc:
            messagebox.showerror('Não foi possível criar o TXT', str(exc))

    def tick(self):
        now = time.monotonic()
        for item,job in self.jobs.items():
            if job['since'] is not None:
                value = clock_text(elapsed_time(job,now))
                if self.table.set(item,'tempo') != value:
                    self.table.set(item,'tempo',value)
        self.after(250,self.tick)

    def freeze(self,item):
        job = self.jobs[item]
        job['elapsed'] = elapsed_time(job,time.monotonic())
        job['since'] = None
        self.table.set(item,'tempo',clock_text(job['elapsed']))

    def add_row(self, name, path, elapsed=0.) -> str:
        item = str(self.next_id)
        self.next_id += 1
        try:
            total = read_count(path)
        except (OSError, ValueError):
            total = '—'
        self.jobs[item] = dict(name=name, path=path, source=None, label='', stop=None, attempt=Attempt(),elapsed=elapsed,since=None,ended=False)
        self.table.insert('', 'end', iid=item,text='  ☐',
                          values=(name, Path(path).name, total, clock_text(elapsed), 'Pausada • escolha a fonte'))
        return item

    def restore_list(self):
        for name, path, elapsed in saved_hunts():
            self.add_row(name,path,elapsed)

    def selection(self):
        return [key for key in self.table.selection() if key in self.jobs]

    def selected(self) -> str | None:
        rows = self.selection()
        return rows[0] if len(rows)==1 else None

    def select_all(self,_event=None):
        self.table.selection_set(*self.table.get_children())
        return 'break'

    def toggle_all(self):
        if len(self.selection()) == len(self.jobs):
            self.table.selection_remove(*self.selection())
        else:
            self.select_all()

    def toggle_check(self,event):
        row = self.table.identify_row(event.y)
        if row and self.table.identify_column(event.x)=='#0':
            self.table.focus(row)
            self.table.focus_set()
            self.table.selection_toggle(row)
            return 'break'
        return None

    def keyboard_check(self,_event):
        row = self.table.focus()
        if row:
            self.table.selection_toggle(row)
        return 'break'

    def update_controls(self):
        keys = set(self.selection())
        selected = self.selected()
        job = self.jobs[selected] if selected is not None else None
        n = len(keys)
        self.table.heading('#0',text='☑' if n and n==len(self.jobs) else '☐')
        running = any(self.jobs[k]['stop'] is not None for k in keys)
        stoppable = any(not self.jobs[k]['ended'] for k in keys)
        for button,enabled in zip(self.controls,(n,n==1,stoppable,n==1 and stoppable,n)):
            button.configure(state='normal' if enabled else 'disabled')
        suffix = f' ({n})' if n>1 else ''
        self.controls[0].configure(text=('Pausar' if running or not n else 'Retomar')+suffix)
        self.controls[2].configure(text='Parar'+suffix)
        self.controls[4].configure(text='Remover'+suffix)
        active = 0
        for item,row in self.jobs.items():
            tag = 'stopped' if row['ended'] else 'paused' if row['stop'] is None else 'active'
            self.table.item(item,tags=(tag,),text='  ☑' if item in keys else '  ☐')
            active += int(tag == 'active')
        self.summary.configure(text=f'{active} em andamento   /   {len(self.jobs)} na lista')
        if n>1:
            hint = f'{n} caças selecionadas • os arquivos TXT serão mantidos'
        elif job is None:
            hint = 'Marque as caixas para selecionar uma ou mais caças'
        elif job['ended']:
            hint = 'Retome ou remova antes de fechar. O TXT será mantido.'
        elif job['stop'] is None:
            hint = 'Tempo e contagem pausados'
        else:
            hint = 'Ao fechar, a caça fica pausada'
        if self.editing:
            hint = 'Escolha a nova fonte em Janela ou monitor e confirme acima.'
            for button in self.controls:
                button.configure(state='disabled')
        self.hint.configure(text=hint)

    def select_job(self, _event=None):
        if self.editing:
            if self.selected() == self.editing[0]:
                return
            self.cancel_change()
        self.update_controls()
        selected = self.selected()
        job = self.jobs[selected] if selected is not None else None
        if job is not None:
            self.name.set(job['name'])
            self.hide_names()
            self.path.set(job['path'])
            self.source.set(next((label for label,value in self.source_values.items()
                                  if value == job['source']), ''))

    def start_job(self):
        name, path, label = self.name.get().strip(), self.path.get().strip(), self.source.get()
        if not normalize(name) or not path or label not in self.source_values:
            messagebox.showerror('Dados incompletos', 'Informe o Pokémon, a fonte e o arquivo TXT.')
            return
        path = os.path.abspath(path)
        item = self.selected()
        job = self.jobs[item] if item is not None else None
        resume = (job is not None and job['stop'] is None and normalize(job['name']) == normalize(name)
                  and os.path.normcase(job['path']) == os.path.normcase(path))
        try:
            with count_lock:
                if not os.path.exists(path) and not resume:
                    save_count(path,0)
                read_count(path)
            pytesseract.get_tesseract_version()
        except Exception as exc:
            messagebox.showerror('Não foi possível iniciar',str(exc))
            return
        if item is None or not resume:
            item = self.add_row(name,path)
        self.launch(item,label)
        self.table.selection_set(item)
        self.table.see(item)

    def launch(self,item,label):
        job = self.jobs[item]
        source = self.source_values.get(label)
        if source is None:
            messagebox.showwarning('Fonte indisponível','Escolha uma janela ou monitor disponível.')
            return
        try:
            with count_lock:
                count = read_count(job['path'])
                if job['stop'] is not None:
                    job['stop'].set()
                if job['source'] != source:
                    job['attempt'] = Attempt()
                stop = threading.Event()
                if job['since'] is None:
                    job['since'] = time.monotonic()
                job.update(stop=stop,label=label,source=source,ended=False)
        except (OSError,ValueError) as exc:
            messagebox.showerror('Confira o TXT',str(exc))
            return
        self.table.item(item,values=(job['name'],label,count,clock_text(elapsed_time(job,time.monotonic())),'Iniciando'))
        threading.Thread(target=self.worker,args=(item,job['name'],job['path'],source,stop,job['attempt']),daemon=True).start()
        self.update_controls()

    def worker(self,item,name,path,source,stop,attempt):
        frames = queue.Queue(maxsize=6)
        target = name
        stream = None
        try:
            stream = subscribe(source,frames)
            while not stop.is_set():
                try:
                    packet = frames.get(timeout=.2)
                except queue.Empty:
                    continue
                if isinstance(packet,Exception):
                    raise packet
                frame,batch = packet
                with batch.use():
                    observation = observe_frame(frame,target)
                # Invalidate in-flight OCR before it can change the latch or TXT.
                with count_lock:
                    if stop.is_set():
                        break
                    added,state = attempt.observe(*observation)
                    if added:
                        increment_count(path,added)
                self.events.put((item,stop,state,False))
        except Exception as exc:
            self.events.put((item,stop,f'Pausada • {exc}',True))
        finally:
            if stream is not None:
                unsubscribe(source,stream,frames)

    def sync_total(self,path):
        try:
            with count_lock:
                total = read_count(path)
        except (OSError,ValueError):
            total = '—'
        for item,other in self.jobs.items():
            if os.path.normcase(other['path']) == os.path.normcase(path):
                self.table.set(item,'contagem',total)

    def poll(self):
        try:
            while True:
                item,token,status,finished = self.events.get_nowait()
                if item == 'catalog':
                    self.pokemon_names = token
                    self.filter_names()
                    continue
                if item not in self.jobs:
                    continue
                job = self.jobs[item]
                if job['stop'] is not token:
                    continue
                self.sync_total(job['path'])
                self.table.set(item,'estado',status)
                if finished:
                    self.freeze(item)
                    job['stop'] = None
                    job['source'] = None
                    self.update_controls()
        except queue.Empty:
            pass
        self.after(200,self.poll)

    def pause(self,item):
        job = self.jobs[item]
        with count_lock:
            if job['stop'] is not None:
                job['stop'].set()
                job['stop'] = None
        self.freeze(item)
        self.sync_total(job['path'])
        self.table.set(item,'estado','Pausada')
        self.update_controls()

    def toggle_pause(self):
        keys = self.selection()
        if len(keys)>1:
            running = [k for k in keys if self.jobs[k]['stop'] is not None]
            if running:
                for k in running:
                    self.pause(k)
            else:
                self.refresh()
                labels = {source:label for label,source in self.source_values.items()}
                if any(self.jobs[k]['source'] not in labels for k in keys):
                    messagebox.showwarning('Confira as fontes','Escolha uma janela para cada caça sem fonte antes de retomar o grupo.')
                    return
                for k in keys:
                    self.launch(k,labels[self.jobs[k]['source']])
            return
        item = self.selected()
        if not item:
            return
        job = self.jobs[item]
        if job['stop'] is not None:
            self.pause(item)
            return
        self.refresh()
        label = next((key for key,value in self.source_values.items() if value==job['source']),None)
        if job['source'] is None:
            label = self.source.get()
        if label not in self.source_values:
            self.change_source(resume=True)
            return
        self.launch(item,label)

    def change_source(self,resume=False):
        item = self.selected()
        if not item or self.editing:
            return
        job = self.jobs[item]
        self.refresh()
        self.editing = (item,resume,self.name.get(),self.path.get(),self.source.get())
        self.hide_names()
        self.name.set(job['name'])
        self.path.set(job['path'])
        self.name_box.configure(state='disabled')
        self.path_box.configure(state='readonly')
        self.form_actions.grid_remove()
        self.edit_actions.grid()
        self.apply_button.configure(text='Retomar' if resume else 'Aplicar')
        self.source_box.focus_set()
        self.update_controls()

    def cancel_change(self):
        if self.editing:
            _,_,name,path,label = self.editing
            self.editing = None
            self.edit_actions.grid_remove()
            self.form_actions.grid()
            self.name_box.configure(state='normal')
            self.path_box.configure(state='normal')
            self.name.set(name)
            self.path.set(path)
            self.source.set(label if label in self.source_values else '')
            self.hide_names()
            self.update_controls()

    def apply_source(self):
        if not self.editing:
            return
        item,resume,*_ = self.editing
        if item != self.selected():
            self.cancel_change()
            return
        self.refresh()
        label = self.source.get()
        if label not in self.source_values:
            self.hint.configure(text='Escolha uma janela ou monitor disponível para continuar.')
            self.source_box.focus_set()
            return
        source = self.source_values[label]
        job = self.jobs[item]
        self.cancel_change()
        if resume or job['stop'] is not None:
            if resume or source != job['source']:
                self.launch(item,label)
        else:
            if source != job['source']:
                job['attempt'] = Attempt()
            job.update(source=source,label=label)
            self.table.set(item,'fonte',label)
            self.table.set(item,'estado','Parada' if job['ended'] else 'Pausada')
        self.select_job()

    def stop_selected(self):
        for item in self.selection():
            if not self.jobs[item]['ended']:
                self.pause(item)
                self.jobs[item]['ended'] = True
                self.table.set(item,'estado','Parada')
        self.update_controls()

    def remove_selected(self,_event=None):
        keys = self.selection()
        if not keys:
            return
        label = self.jobs[keys[0]]['name'] if len(keys)==1 else f'as {len(keys)} caças selecionadas'
        if not messagebox.askyesno('Remover da lista',
                f'Remover {label}?\nO tempo dessas caças será descartado. Os arquivos TXT serão mantidos.',
                parent=self,default='no'):
            return
        with count_lock:
            for key in keys:
                job = self.jobs.pop(key)
                if job['stop'] is not None:
                    job['stop'].set()
        self.table.delete(*keys)
        self.update_controls()

    def confirm_reset(self,warning) -> bool | None:
        dialog = tk.Toplevel(self)
        dialog.title('Zerar contagem')
        dialog.transient(self)
        also = tk.BooleanVar(value=False)
        answer: bool | None = None
        ttk.Label(dialog,text=warning,wraplength=410).pack(anchor='w',padx=18,pady=14)
        ttk.Checkbutton(dialog,text='Zerar também o tempo desta caça',
                        variable=also).pack(anchor='w',padx=18)
        def accept():
            nonlocal answer
            answer = also.get()
            dialog.destroy()
        ttk.Button(dialog,text='Zerar',command=accept).pack(side='right',padx=16,pady=16)
        cancel = ttk.Button(dialog,text='Cancelar',command=dialog.destroy)
        cancel.pack(side='right')
        dialog.bind('<Escape>',lambda e: dialog.destroy())
        dialog.grab_set()
        cancel.focus_set()
        self.wait_window(dialog)
        return answer

    def reset_selected(self):
        item = self.selected()
        if not item:
            return
        path = self.jobs[item]['path']
        linked = [k for k,j in self.jobs.items() if not j['ended'] and os.path.normcase(j['path'])==os.path.normcase(path)]
        warning = f'Zerar a contagem de {Path(path).name}?'
        if len(linked)>1:
            warning += f'\nO total é compartilhado por {len(linked)} caças. Todas voltarão a zero.'
        reset_time = self.confirm_reset(warning)
        if reset_time is None:
            return
        try:
            with count_lock:
                read_count(path)
                save_count(path,0)
                if reset_time:
                    selected = self.jobs[item]
                    selected['elapsed'] = 0.
                    if selected['since'] is not None:
                        selected['since'] = time.monotonic()
                    self.table.set(item,'tempo','00:00:00')
                # Drop samples taken before reset, keeping the current encounter latched.
                for k in linked:
                    job = self.jobs[k]
                    if job['stop'] is not None:
                        job['stop'].set()
                        job['stop'] = None
                        label = next((l for l,v in self.source_values.items() if v==job['source']),None)
                        if label:
                            self.launch(k,label)
                        else:
                            self.freeze(k)
                            self.table.set(k,'estado','Pausada • escolha a fonte')
        except (ValueError,OSError) as exc:
            messagebox.showerror('Não foi possível zerar',str(exc))
        self.sync_total(path)
        self.update_controls()

    def close(self):
        with count_lock:
            for item,job in self.jobs.items():
                self.freeze(item)
                if job['stop'] is not None:
                    job['stop'].set()
                    job['stop'] = None
        try:
            save_active(self.jobs)
        except OSError as exc:
            messagebox.showwarning('Lista de caças', f'Não foi possível salvar a lista: {exc}')
        self.destroy()


if __name__ == '__main__':
    App().mainloop()
