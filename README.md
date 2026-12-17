# PDF to JSON

A local web page that turns a PDF into JSON you can save. It also reads scanned PDFs: scanned
pages go through PaddleOCR-VL, and Docling is the backup reader.

Needs macOS on Apple silicon and [uv](https://docs.astral.sh/uv/).

## Run it

1. Open a terminal in this folder.
2. Start the app:

   ```
   uv run app.py
   ```

   - The first run installs the Python packages, about 1 GB, which takes a few minutes.
   - It then prints "Loading models…". On a first run on a new machine this downloads about
     3 GB of models.
   - It is ready when it prints `PDF to JSON running at http://127.0.0.1:3456`.

3. Open http://127.0.0.1:3456 in your browser and choose a PDF.
4. Pick a view from the Output menu, then click Save JSON to download it:

   | Output                 | Saved as         | What it holds                                         |
   | ---------------------- | ---------------- | ----------------------------------------------------- |
   | Content by section     | `name.json`      | Title, intro, then one entry per section              |
   | Content by page        | `name.pages.json`| The text, tables and pictures of each page, in order  |
   | Content with positions | `name.full.json` | Docling's full document, with positions on the page   |

5. To stop the app, press Ctrl+C in the terminal. The model server it started stops too.

## Good to know

- Scanned pages are slower: an 8-page scan takes about 30 seconds.
- To use another port: `PORT=4000 uv run app.py`
- If PaddleOCR-VL can't start, or misses text on a page, that page is read with the backup
  reader and a warning appears in the status line under the file picker.
