# gym17_count

Shows residents **how many people are in the gym** without showing them the video.

- Residents' page: `https://avihai88.github.io/gym17_count/`
- Admin check page (needs `ADMIN_KEY`): `https://avihai88.github.io/gym17_count/admin.html`

## How it works

```
resident's browser ──► GitHub Pages (index.html)
                            │ every 60 s
                            ▼
        Cloudflare Worker gym17-count  (worker/worker.js)
          • at most once a minute: snapshot of channel D19 from the NVR
          • Workers AI (DETR) finds people → counts those inside the ROI
          • returns only {"ok":true,"count":2,"updated":"…"}
```

The image is used for the check and then dropped. Nothing is stored. Only `/debug`, protected by
`ADMIN_KEY`, sends the image, and it sends it only to the admin page so you can see who was counted.

Free limits: Workers AI gives 10,000 neurons a day. One check uses less than 1 neuron, so a
check every minute around the clock (≈1,440 a day) fits easily. The Worker only checks when
someone has the page open, at most once a minute.

## Setting up the Worker (Cloudflare dashboard, ~10 min)

1. **Workers & Pages → Create → Start with Hello World.** Name it `gym17-count` → Deploy.
2. **Edit code** → replace everything with `worker/worker.js` → Deploy.
3. **Settings → Bindings → Add → Workers AI**, with variable name `AI`.
4. **Settings → Variables and secrets**:
   | name | type | value |
   |---|---|---|
   | `NVR_HOST` | secret | the NVR public address |
   | `NVR_PORT` | secret | the NVR web port |
   | `NVR_USER` | secret | the limited NVR user |
   | `NVR_PASS` | secret | its password |
   | `ADMIN_KEY` | secret | a long random string, only for you |
   | `NVR_CHANNEL` | text (optional) | default `1901` |
   | `MIN_SCORE` | text (optional) | default `0.7` |
   | `ROI` | text (optional) | from the admin page |
5. Open `https://gym17-count.avihai88.workers.dev/`. You should see `{"ok":true,"count":…}`.

## Checking the count

Open `admin.html`, enter `ADMIN_KEY`, and press the button. You get the current snapshot with
a box around every person the model found:

- **green**: counted
- **orange**: confident, but outside the counting area (for example, a reflection in the mirror)
- **gray**: below the confidence threshold, so not counted

If reflections or people in the corridor get counted, click the floor corners on the
image and paste the resulting line into the Worker's `ROI` variable.
If real people are missed, lower `MIN_SCORE` (e.g. `0.6`). If you get false counts, raise it.

## Local check (optional)

`count.py` is an older YOLOv8 version of the counter, kept for checks on your own computer:
`python count.py --debug` writes `debug.jpg` with boxes. It is not used by the site.
