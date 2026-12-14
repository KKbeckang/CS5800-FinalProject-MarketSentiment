# Presentation sources

`reports/presentation.pptx` is built from the files in this folder. They hold the same content as the online
Slides version (https://claude.ai/artifact/B5pLX5qb1SmUFHBtzL9Av5).

- `deck.json`: slide order and sections. `deck.css`: the online deck's styles.
- `slides/<id>.html`: one slide each; the `<aside>` is its speaker notes (Chinese, timed for the talk).
- `build.js`: rebuilds the PowerPoint with pptxgenjs. Each slide is written out by hand in it, so a change to a slide's
  html must be made in `build.js` too; only the notes are read from the html.
- `render.ps1`: exports every slide to PNG through PowerPoint, to check the layout.

```powershell
cd reports/deck; npm install; cd ../..
node reports/deck/build.js . reports/deck reports/presentation.pptx
powershell -File reports/deck/render.ps1 -src "$PWD\reports\presentation.pptx" -out "$PWD\reports\deck\render"
```

Figures come from `results/figures/` (made by `src/make_figures.py`). The word-for-word scripts are
`reports/talk_script.md` (English) and `reports/talk_script_zh.md` (Chinese).
