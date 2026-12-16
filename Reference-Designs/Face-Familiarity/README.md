# Face Familiarity

Recognize the people who walk past a camera against a library of people you have
labeled, and notice strangers who come back. Built on EyePop's
[temporal context](https://docs.eyepop.ai/platform/temporal-context): people are
tracked on every frame, and a face-ID vector is computed only from the frames that show
a person's face best: at most every 2 s while they are in view, not on every frame. It is the
[Best Face-ID Vector from Walk-Bys](https://docs.eyepop.ai/platform/temporal-context/example-face-id-from-walk-bys)
example, grown into an application with two ways to deploy it:

| | **Client mode** (`client.py`) | **On-premise mode** (`receiver.py`) |
|---|---|---|
| Where the Pop runs | EyePop's cloud | An [on-premise instance](https://docs.eyepop.ai/deploying/on-premise) next to the cameras |
| Who holds the source | This app, as long as it runs | The instance, as a [persistent stream](https://docs.eyepop.ai/deploying/on-premise/streams), restarted on failure and reboot |
| How results arrive | Over the SDK connection | POSTed to a [webhook](https://docs.eyepop.ai/platform/outputs), only `prediction.selected` |
| Video leaves the site | Yes | No |
| Cameras it can read | Only ones reachable from the internet: EyePop's cloud fetches the URL | Any camera on the site's network |
| A webcam or video file in the browser (`/watch`) | Streamed to EyePop's cloud over WebRTC | Streamed to the instance over WebRTC |
| Face thumbnails | From the file; from a camera or webcam's recording, where EyePop records (`MEDIA_CACHE_SECONDS`) | From the stream's recording in the instance's media cache |
| Use it for | Enrolling people from photos and videos, trying it out | Cameras that run unattended |

Every mode ends in the same place: `recognize.py` matches each face against the
library, records the sighting and keeps a thumbnail of the face.

> [!WARNING]
> A face-ID vector identifies a person. Before you collect them from real cameras,
> make sure you have the consent and the legal basis your jurisdiction requires, and
> store them as the personal data they are.

## Components and data flow

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/modes-dark.svg">
  <img alt="Client mode: client.py and the /watch page send media to EyePop's cloud and get selected predictions and face frames back. On-premise mode: the instance runs the cameras and posts selected predictions to receiver.py, which reads the face frame back; /watch can stream a webcam to the instance too. Every mode hands selected faces to recognize.py, library.py and the server.py UI." src="docs/modes-light.svg">
</picture>

**Client mode.** `client.py` holds the SDK connection to EyePop's cloud for as long as
it runs: it sends the Pop and the media, and EyePop sends back one selected prediction
per person. The `/watch` page does the same from a browser, streaming its webcam, or a video
file as it plays, over WebRTC with the EyePop Node SDK and a short-lived token from `server.py`.

**On-premise mode.** The CLI starts a persistent stream once; from then on the instance
reads the camera, runs the Pop on its own hardware, records the video to its media
cache, and POSTs each selection to the receiver with the recording's `media_id`. The
receiver reads the face's frame back from the instance. No video leaves the site; the
instance only reaches out to EyePop to register and download models. `/watch` with
`WATCH_MODE=instance` streams a browser's webcam to the same instance.

A selection arrives after its frame has passed, often seconds later, when the person
leaves. Its thumbnail is read from the source's recording by the selected frame's
timestamp; a local file is read directly.

With `--relay --relay-results instance` the instance sends the video to EyePop's cloud
to run the Pop instead, and the results come back through the same webhook.

## How it works

```
person.medium ──crop──▶ tracking (reid) ──select_crop──▶ face.short-range ──crop──▶ face-id.large
 every frame             every frame      ≤ every 2 s each  conf ≥ 0.8, top 1    aligned    512 floats
```

`pop.py` defines it, with the docs' settings:

* `eyepop.person.medium:latest` finds people; `tracking` with `eyepop.person.reid:latest` keeps each person's `trackId` when paths cross.
* `select_crop` with `eyepop.person.face.short-range:latest` as the **relevancy model** picks the frame where the face is seen best. A person whose face is never found is never selected. Tracks shorter than 2 s are fragments and are skipped.
* On that one crop, the face detector keeps the person's one face at 0.8 confidence or more, the face's box, padded as in the docs (`boxPadding=1.25`), is rotated upright along the eye line, and `eyepop.face-id.large:latest` embeds it. Without the padding, a person who came back in other clothes scored 0.10 against their first visit, below two strangers' 0.17. Thumbnails show the face's box unpadded.
* `intervalSeconds` is 2: a person is first selected 2 s into their track, then at most every 2 s, and only when a better face turned up since, so they are recognized while still in view, on `/watch` and on a camera. The docs' walk-by example leaves it out, selecting each person once, when they leave; `client.py watch --interval 0` does that, and `SELECT_INTERVAL_SECONDS = None` in `pop.py` makes it the default everywhere.

A still photo never starts a track, so photos run `PHOTO_POP`: the same face-ID stages on every person, no tracking.

Matching (`library.py`) is nearest neighbor: a face is as familiar as its best cosine similarity to any **one** of a person's enrolled faces. At or above `FAMILIARITY_THRESHOLD` it is that person, below it, unknown. An unknown face with a clear view (≥ 0.9 confidence, ≥ 80 px wide) is enrolled unlabeled, so a stranger who comes back shows up as a group you can name.

| File | What it is |
|---|---|
| `pop.py`, `pop.json` | The Pops; `pop.json` is `VIDEO_POP` for the CLI (`python pop.py > pop.json`) |
| `faces.py` | Reads face-ID vectors out of a prediction, from the SDK or a webhook alike |
| `library.py` | SQLite: people, enrolled faces, sightings; matching and grouping |
| `recognize.py` | `enroll()` and `recognize()`, which every transport calls |
| `client.py` | Client mode: the SDK runs the Pop and streams the selections back |
| `receiver.py` | On-premise mode: the webhook receiver for persistent streams |
| `server.py`, `static/index.html` | The library UI, which also starts the receiver |
| `static/watch.html`, `static/eyepop.min.js` | `/watch`: a browser's webcam or a video file, to the cloud or the instance, with the EyePop Node SDK 4.7.2 |
| `docs/diagram.py` | Draws the picture above (`python docs/diagram.py`) |

## Set up

```bash
python3 -m pip install -r requirements.txt
cp .env.example .env      # set EYEPOP_API_KEY
python3 server.py         # http://localhost:8090
```

The library is `data/` (`DATA_DIR`): `library.db`, a SQLite database, and one JPEG per
face in `thumbnails/`. To start over, stop `server.py` and delete them, including
SQLite's write-ahead files, or the old library comes back:

```bash
rm -rf data/library.db data/library.db-wal data/library.db-shm data/thumbnails
```

## 1. Enroll and label people

```bash
python3 client.py enroll team-photo.jpg lobby-walkthrough.mp4
```

or pick the files in the UI and **Enroll**. Each person who walks through a video gives
a face from their best frame, and another every 2 s that a better one turns up; each
person in a photo gives one. In the UI, select
the unlabeled faces of one person and **Label selected** with their name.
**Suggest groups** gathers alike faces so you can label a person's faces at once.

## 2a. Recognize: client mode

```bash
python3 client.py watch lobby.mp4
python3 client.py watch rtsps://camera.example.com/stream1
```

EyePop's cloud fetches a camera URL itself, so the camera must be reachable from the
internet. A camera on a private network needs on-premise mode.

On the docs' walk-by video, with the first visit of each person enrolled from the same
video (hence 1.00), the two people who come back in other clothes are recognized:

```
   20.38s  person #2    Ana                  similarity 1.00
   23.42s  person #3    Alex                 similarity 1.00
   34.67s  person #4    Sam                  similarity 1.00
   48.04s  person #7    Bo                   similarity 1.00
   52.92s  person #6    Cy                   similarity 1.00
   57.17s  person #5    Alex                 similarity 0.61
   81.21s  person #10   Di                   similarity 1.00
   86.75s  person #9    Sam                  similarity 0.30
```

The client asks only for `prediction.selected` events, so it receives a few messages per
person instead of one per frame. It runs as long as the client does: when it stops,
the camera stops being watched.

A camera gets thumbnails because EyePop records it, for `MEDIA_CACHE_SECONDS` (600 by
default; `0` records nothing), and each selection's face is read back from the
recording. Recording needs a pipeline API with a media cache. Where EyePop has none, it
refuses the recording ("this pipeline API has none"); the client then runs the camera
again unrecorded, says so, and sightings come without a picture.

### Watch a webcam in the browser

Open <http://localhost:8090/watch> and **Start webcam**, or **Play a video…** to pick an
MP4 (any video the browser plays). The page streams the webcam, or the video as it plays,
in real time like a camera, to EyePop over WebRTC, draws each person and face live on the
webcam (a video just plays: boxes arrive a second after their frame), and posts every selected
prediction to `server.py`, which matches it like any other. The webcam is recorded as a
camera is, and the page reads each face's frame from the recording, so the sighting has
a picture; where EyePop refuses to record, the page runs the webcam again unrecorded and
its status says there are no thumbnails. In cloud mode the page asks `server.py` for a short-lived
token; the API key never reaches the browser.

## 2b. Recognize: on-premise mode

The instance runs the Pop on the camera around the clock and delivers each selection
to this app's webhook receiver. No video leaves the site, and this app holds no
connection to EyePop.

Setup has two parts, in this order: first this app and its webhook receiver, then
the EyePop instance with its cameras. They can run on one machine or on two (say, the
app on a server and the instance on a GPU box by the cameras). The commands below
assume one machine; each part says what changes on two.

### Part 1: the app and its webhook receiver

On the machine that runs `server.py`, set up as in [Set up](#set-up).

1. Give the receiver a token. It runs inside `server.py`, beside the UI, and starts only when it has one. Set it in `.env`, on its `WEBHOOK_TOKEN=` line (typing it in the shell does not reach `server.py`); this fills in a random one:

   ```bash
   sed -i "s/^WEBHOOK_TOKEN=.*/WEBHOOK_TOKEN=$(openssl rand -hex 24)/" .env
   ```

2. Start `server.py`, or stop and start it again if it already runs:

   ```bash
   python3 server.py
   ```

   It prints `Webhook receiver on port 9099, for persistent streams' outputs` beside the UI's address; `Webhook receiver off` means it found no token. The receiver listens on every interface (`WEBHOOK_PORT`, 9099), since the instance reaches it from outside its container, and refuses a request without the token.

3. Check that it answers; a 401 means it runs and wants the token:

   ```bash
   curl -s -o /dev/null -w '%{http_code}\n' -X POST http://127.0.0.1:9099/eyepop   # 401
   ```

The receiver reads each face's thumbnail from the instance at `INSTANCE_URL`, by
default `http://127.0.0.1:8080`: the instance on this machine.

**On two machines:** a firewall on this one must let the instance's machine reach port
9099. The instance listens only on its own machine (`127.0.0.1:8080`) and asks for no
credentials, so to read thumbnails, forward its port to this machine over SSH and keep
`INSTANCE_URL` as it is:

```bash
ssh -N -L 8080:127.0.0.1:8080 user@instance-host   # placeholder: the instance's machine
```

(The instance can also listen on the network with `eyepop instance init --bind 0.0.0.0`,
and `INSTANCE_URL` then names its machine; but anyone who reaches the port can use it,
so only behind a firewall that lets just this machine in.)

### Part 2: the EyePop instance and its cameras

On the machine with the cameras' network, with the [EyePop CLI](https://docs.eyepop.ai/install/cli) 0.29.0 or later (worker 4.34.12 or later), and `pop.json` from this folder.

1. Set up the instance, with its history on, which streams need, and a [media cache](https://docs.eyepop.ai/deploying/on-premise/media-cache) to record the cameras to:

   ```bash
   eyepop instance init --pop pop.json --history on --media-cache disk --media-cache-retention 1h
   ```

   For an instance you already have, `eyepop instance set` takes the same flags: `eyepop instance set --history on --media-cache disk --media-cache-retention 1h`.

2. Find the receiver's address, as the instance sees it, and check that it answers there (401). The instance runs in a container on Docker's `eyepop` network, where `localhost` is the container itself, so on one machine it reaches the receiver at that network's gateway:

   ```bash
   RECEIVER_IP=$(docker network inspect eyepop --format '{{range .IPAM.Config}}{{.Gateway}}{{end}}')
   curl -s -o /dev/null -w '%{http_code}\n' -X POST http://$RECEIVER_IP:9099/eyepop   # 401
   ```

   **On two machines:** `RECEIVER_IP` is the LAN address of the machine running `server.py` (`hostname -I` there lists its addresses, the LAN one usually first).

3. Start a stream per camera, named for where it is, with an output to the receiver. Set `CAMERA_URL` to your camera's RTSP url (the one below is a placeholder). The token is read from an environment variable, so it never lands in your shell history; on one machine it comes from the app's `.env`:

   ```bash
   export CAMERA_URL=rtsp://192.168.1.20:554/stream1   # placeholder: your camera's RTSP url
   export FF_WEBHOOK_AUTH="Bearer $(sed -n 's/^WEBHOOK_TOKEN=//p' .env)"
   ```

   Then start the stream:

   ```bash
   eyepop instance stream start door --url "$CAMERA_URL" --pop pop.json \
     --media-cache-seconds 3600 \
     --output "webhook=http://$RECEIVER_IP:9099/eyepop,events=prediction.selected+stream.status_changed,header=Authorization:env:FF_WEBHOOK_AUTH"
   ```

   **On two machines:** there is no `.env` here; set `FF_WEBHOOK_AUTH="Bearer <the WEBHOOK_TOKEN from the app's .env>"`.

   `eyepop instance stream list` shows how its deliveries go. The terminal running `server.py` logs what arrives, with the time and the stream: each sighting, each change of the stream's status, with the cause when it fails (`STREAM FAILED, stream error: …`), an event it could not handle, and a delivery it refused, such as one with a wrong token. The UI's Streams list shows each stream's last status. Sightings appear in the UI under the stream's name, `door`, each with its face read back from the recording. A selection's frame is read back seconds after it happened, so an hour of recording is plenty.

4. Optionally, once sightings arrive, [optimize the models](https://docs.eyepop.ai/deploying/on-premise/optimize) for the machine's accelerator (NVIDIA GPU, Jetson, Intel OpenVINO or Qualcomm QNN; a CPU-only machine has nothing to optimize) and restart the instance to serve them:

   ```bash
   eyepop instance optimize
   eyepop instance restart
   ```

   It is not needed to get going, so come back to it after the setup works. On CUDA it takes long, minutes per model on a desktop GPU and around 8 minutes per model on a Jetson Orin, but only once: the compiled models are kept and reused by every later start, until the Pop changes. The instance keeps serving while it compiles, so it can be done any time later, when you want more throughput.

Delivery is at least once and retried, so the receiver skips an event it has handled
(`event_id`) and accepts batched outputs. It answers a delivery as soon as it has queued
it and reads the thumbnail afterwards: the media cache can take seconds to hold a frame
that was just selected (a read waits up to 10 s for it), longer than the instance waits
for an answer before it delivers again. An event still queued when the server stops is
lost. A webcam on the machine works the same with `--video-device /dev/video0`.
No GPU on site? Add `--relay --relay-results instance`: the instance sends the video
to EyePop's cloud to run the Pop and delivers the results to the receiver as before
([Relay to the Cloud](https://docs.eyepop.ai/deploying/on-premise/relay)).

A sighting whose frame has expired, or a stream started without
`--media-cache-seconds`, is recorded without a picture.

To watch a browser's webcam on the instance instead of EyePop's cloud, set
`WATCH_MODE=instance` and open `/watch` as in client mode.

## Tuning

| Setting | Where | Default | What it trades |
|---|---|---|---|
| `FAMILIARITY_THRESHOLD` | `.env` | `0.25` | How alike a face must be to a labeled person to get their name; see [below](#familiarity_threshold) |
| `FACE_CONFIDENCE` | `pop.py` | `0.8` | Below it a face is often too small, blurred or turned to embed, or the back of a head |
| `ENROLL_MIN_CONFIDENCE`, `ENROLL_MIN_WIDTH_PX` | `faces.py` | `0.9`, `80` | An enrolled face stands for a person from then on, so the bar is higher |
| `MIN_TRACK_SECONDS` | `pop.py` | `2.0` | Shorter tracks are fragments, e.g. as a group comes through a door |
| `--interval` / `SELECT_INTERVAL_SECONDS` | `client.py watch` / `pop.py` | 2 | How often a person in view is selected again, at most; 0 / `None` selects each once, when they leave, at fewer face-ID runs |
| `MEDIA_CACHE_SECONDS` | `.env` | `600` | Thumbnails for cameras and the webcam in client mode, at the cost of recording them; `0` records nothing |
| `--media-cache-seconds` | `instance stream start` | none | The same on premise: how long a camera's video is kept to read faces from |
| `WATCH_MODE`, `INSTANCE_URL` | `.env` | `cloud`, `http://127.0.0.1:8080` | Where `/watch` streams, and the instance the receiver reads frames from |
| `PERSON_DETECTOR` | `pop.py` | `eyepop.person.medium` | Step down to `.small` or `.nano` for more frames per second on a busy camera |

### `FAMILIARITY_THRESHOLD`

Every sighting shows a **similarity**, from 0 to 1: how alike face-ID finds the face to
the closest face of a labeled person. 1 is the same picture; two photos of one person
from different angles, in other light or a month apart score far lower. A sighting gets
that person's name when its similarity is `FAMILIARITY_THRESHOLD` or more, and is
**Unknown** below it.

0.25 looks low, but face-ID scores are lower than they sound. On the docs' walk-by video,
two people who came back in other clothes scored 0.61 and 0.30 against their first visit,
while no two different people scored above 0.16. 0.25 sits between those two groups.

* **Go higher** (0.30, 0.35) when a sighting carries the **wrong name**: a stranger is
  named as someone in the library. That happens more as the library grows, with people
  who look alike, or with small, blurred faces. A wrong name costs more than a missed one
  when the name triggers something, such as letting someone in.
* **Go lower** (0.20) only when **known people show as Unknown** and no wrong names
  appear. Enrolling more faces of them, from other angles and days, is usually the better
  fix: a face is compared with every enrolled face of a person, so more of them raise
  the best score.

To choose, look at the similarities in the sightings list for a day of your own camera:
put the threshold between the scores of right names and the scores of wrong ones.

Every vector in the library must come from the same face-ID model: vectors from two
sizes are not comparable. Re-enroll if you change `FACE_ID`.

## Limits

This is a reference design, not a hosted service. The UI has no login and listens on
localhost only. SQLite suits one site's library, not many concurrent writers.

`/watch` on an instance has no thumbnails yet: the Node SDK 4.7.2 does not ask an
instance to record a WebRTC source, so its sightings come without a picture. In
cloud mode and on persistent streams they have one.

## License

MIT. See `LICENSE`.
