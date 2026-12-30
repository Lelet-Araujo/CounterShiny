"""Testes locais. Use SHINY_OCR_TESTS=1 para executar também o Tesseract real."""
import os
from pathlib import Path
import tempfile
import threading
import unittest

from app import Attempt, increment_count, read_count
from texto import name_matches, matching_lines, analyse


class TextTests(unittest.TestCase):
    def test_names(self):
        for text in ('Wild Cyndaquil appeared!', 'Escolha Cyndaquil agora.', 'CYNDAQUIL'):
            self.assertTrue(name_matches(text, 'Cyndaquil'), text)
        for text in ('Cyndaquill', 'Quilava', 'Cyndaquilite', 'Cyndaquii'):
            self.assertFalse(name_matches(text, 'Cyndaquil'), text)
        self.assertTrue(name_matches('Mr. Mime', 'Mr Mime'))
        self.assertFalse(matching_lines('Cyndaquil used Ember!', 'Cyndaquil'))
        self.assertFalse(matching_lines('Trainer sent Cyndaquil', 'Cyndaquil'))
        self.assertTrue(matching_lines('Escolha Cyndaquil agora', 'Cyndaquil'))

    def test_latch(self):
        latch = Attempt()
        self.assertEqual(latch.observe('starter', 1)[0], 1)
        self.assertEqual(latch.observe('starter', 1)[0], 0)
        self.assertEqual(latch.observe('absent', 0)[0], 0)
        self.assertEqual(latch.observe('starter', 1)[0], 0)
        for _ in range(3):
            latch.observe('absent', 0)
        self.assertEqual(latch.observe('starter', 1)[0], 1)

    def test_shared_count(self):
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / 'Mareep.txt')
            Path(path).write_text('0', encoding='utf8')
            workers = [threading.Thread(target=lambda: [increment_count(path, 1) for _ in range(30)])
                       for _ in range(4)]
            for worker in workers: worker.start()
            for worker in workers: worker.join()
            self.assertEqual(read_count(path), 120)

    @unittest.skipUnless(os.environ.get('SHINY_OCR_TESTS') == '1', 'OCR real opcional')
    def test_real_ocr(self):
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        fonts = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
        examples = [
            ('Cyndaquil', 'Cyndaquil', 'arial.ttf', 'navy', 'white', (25, 30)),
            ('Escolha Totodile agora', 'Totodile', 'segoeui.ttf', '#58a9ff', '#151525', (400, 180)),
            ('Wild Mareep appeared', 'Mareep', 'consola.ttf', 'yellow', '#242424', (130, 95)),
            ('Chikorita', 'Chikorita', 'arial.ttf', 'black', '#f3e2c1', (520, 15)),
        ]
        for text, target, font, color, background, pos in examples:
            with self.subTest(text=text):
                image = Image.new('RGB', (1000, 260), background)
                ImageDraw.Draw(image).text(pos, text, font=ImageFont.truetype(str(fonts/font), 35), fill=color)
                self.assertEqual(analyse(np.asarray(image)[:, :, ::-1].copy(), target), ('starter', 1))
        # Low-resolution pixelated lettering, enlarged without smoothing.
        image = Image.new('RGB', (220, 80), '#e8e8ce')
        ImageDraw.Draw(image).text((80, 30), 'Cyndaquil', fill='black',
            font=ImageFont.truetype(str(fonts/'arial.ttf'), 12))
        image = image.resize((880, 320), Image.Resampling.NEAREST)
        self.assertEqual(analyse(np.asarray(image)[:, :, ::-1].copy(), 'Cyndaquil'), ('starter', 1))
        for width, height, size in ((160,144,9),(240,160,11),(256,384,12),
                (400,480,15),(1280,720,28),(1920,1080,32),(2560,1440,32)):
            with self.subTest(size=(width,height)):
                image = Image.new('RGB',(width,height),'#e8e8db')
                ImageDraw.Draw(image).text((int(width*.08),int(height*.72)), 'Cyndaquil',
                    font=ImageFont.truetype(str(fonts/'arial.ttf'),size),fill='#263889')
                self.assertEqual(analyse(np.asarray(image)[:, :, ::-1].copy(),'Cyndaquil'),('starter',1))
        for text in ('Mareep', 'Cyndaquill', 'Cyndaquil used Ember'):
            with self.subTest(negative=text):
                image = Image.new('RGB',(1000,260),'white')
                ImageDraw.Draw(image).text((50,45),text,fill='black',
                    font=ImageFont.truetype(str(fonts/'arial.ttf'),35))
                self.assertEqual(analyse(np.asarray(image)[:, :, ::-1].copy(),'Cyndaquil'),('absent',0))


if __name__ == '__main__':
    unittest.main(verbosity=2)
