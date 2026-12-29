# ASCII Portrait

A browser-based ASCII close-up that builds from individual flying characters in time with `music.mp3`.

## Run locally

Open `ascii_portrait_browser.html` through a local web server so the image and audio assets can load:

```sh
python3 -m http.server 8000
```

Then visit <http://localhost:8000/ascii_portrait_browser.html>.

## Deployment

The browser experience is published with GitHub Pages from the `gh-pages` branch. The root `index.html` forwards visitors to the portrait, and the page loads `IMG.jpg` and `music.mp3` beside it.

The portrait and soundtrack are included in this public repository and will be publicly accessible.
