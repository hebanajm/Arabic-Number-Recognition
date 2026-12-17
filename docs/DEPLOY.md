# Deploying this site

The site is a static bundle: `index.html`, `styles.css`, `app.js`, `engine.js`,
`model.json`, `model.bin` and `assets/`. No build step, no server, no API keys.
The model runs in the visitor's browser, so any static host works.

## Option A — Netlify Drop (fastest, ~30 seconds)

1. Open https://app.netlify.com/drop
2. Drag this whole folder onto the page.
3. Netlify gives you a URL like `https://random-name.netlify.app` immediately.
   Sign in (free) if you want to keep it and rename it.

## Option B — GitHub Pages (keeps it next to the code)

1. In the `hebanajm/Arabic-Number-Recognition` repository, click **Add file → Upload files**.
2. Drag the contents of this folder (not the folder itself) into the page and commit.
3. **Settings → Pages → Source: Deploy from a branch → Branch: main, folder: / (root) → Save**.
4. The site appears at `https://hebanajm.github.io/Arabic-Number-Recognition/` in a minute or two.

If you would rather keep the repository root as the Python project, upload the files into a
`site/` folder instead and choose `/site` as the Pages folder.

## Option C — Vercel

```
npm i -g vercel
cd Arabic-Number-Recognition-Website
vercel --prod
```

## Running it locally

The page loads `model.bin` with `fetch`, so it needs a local server (opening the file directly
will not work):

```
cd Arabic-Number-Recognition-Website
python -m http.server 8000
# then open http://localhost:8000
```

## What is inside

| file | what it is |
|---|---|
| `index.html` | the page |
| `styles.css` | styling |
| `app.js` | demo UI, drawing pad, charts |
| `engine.js` | the segmentation pipeline and the CNN forward pass, in plain JavaScript |
| `model.json` / `model.bin` | the custom CNN's weights, 1.76 MB, batch norm folded into the convolutions |
| `assets/` | figures and the demo sheet |
