# CounterShiny

**Direitos autorais** · Consulte [DIREITOS-AUTORAIS.md](./DIREITOS-AUTORAIS.md) para os termos sobre o código original.

> **Projeto piloto em desenvolvimento**
>
> Versão experimental para testes. O reconhecimento pode falhar ou contar incorretamente. Os resultados ainda precisam de validação em partidas reais.

Contador de shiny hunts com OCR local para janelas e monitores. O projeto é a versão Windows do ShinyHunt.

## Recursos

- Busca pelo nome selecionado em linhas de texto visíveis.
- Caças independentes, pausa, retomada, timer e troca de fonte.
- TXT compartilhado entre caças na mesma instância.
- Seleção de Pokémon e leitura local com Tesseract.

## Executar pelo código

Instale Python 3.11 ou 3.12 e Tesseract OCR com o idioma inglês.

~~~powershell
python -m pip install -r requirements.txt
python iniciar.py
~~~

No Windows, o programa procura o Tesseract na instalação padrão. Se necessário, defina TESSERACT_HOME para o diretório que contém tesseract.exe. Para outros idiomas instalados, use SHINYHUNT_OCR_LANG.

## Testes

~~~powershell
python testes.py
$env:SHINY_OCR_TESTS = '1'
python testes.py
~~~

O segundo comando também executa testes com Tesseract real.

## Gerar o executável Windows

Instale PyInstaller e configure TESSERACT_HOME se a instalação não estiver no diretório padrão.

~~~powershell
python -m pip install pyinstaller
python -m PyInstaller ShinyHunt.spec
~~~

O resultado fica em dist/ShinyHunt.exe. O executável não é incluído neste repositório.

## Uso e limitações

Consulte LEIA-ME.txt para instruções completas. OCR pode perder aparições rápidas ou reconhecer texto de menus e chats. Consoles físicos exigem uma fonte de captura visível no computador. As imagens são processadas localmente.

## Projeto visual separado

O detector visual esta no repositorio [CounterShiny-Yolo](https://github.com/Lelet-Araujo/CounterShiny-Yolo).
