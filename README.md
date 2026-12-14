# MAHI MUSIC ♡
*Every mood deserves a melody.*

A static, Spotify-inspired mood music app for Mahi. No backend, no database.

## Put these files in the repo root (no subfolders)
index.html, style.css, app.js, songs.json, README.md, all 25 MP3s (original filenames), mahi-1.png to mahi-5.png.

## Publish on GitHub Pages
1. Create a repository named `MAHI-MUSIC` and upload every file to the root.
2. Settings > Pages > Deploy from a branch > `main` and `/(root)` > Save.
3. Wait a minute, then open the Pages URL.

## Test locally
Browsers block `fetch` on `file://`, so run `python -m http.server` in this folder and open http://localhost:8000.

## How the ML works
Each song in `songs.json` has a mood vector `v` (happy, romantic, sad, energetic, calm, missing). Ranking = initial mood fit + a TensorFlow.js sigmoid neuron (trained in the browser on likes, skips before 20s, and full listens, per mood) + a per-song preference score. Everything is saved in localStorage, so learning stays on that device and browser.

Edit `v` values or `art` in `songs.json` to retune moods or artwork. Filenames must match exactly. Only publish photos with Mahi's permission.
