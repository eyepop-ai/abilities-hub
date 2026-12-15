# Face Familiarity

Recognize the people who walk past a camera against a library of people you have
labeled, and notice strangers who come back. Built on EyePop's
[temporal context](https://docs.eyepop.ai/platform/temporal-context): people are
tracked on every frame, and a face-ID vector is computed **once per person**, from the
frame that shows their face best. It is the
[Best Face-ID Vector from Walk-Bys](https://docs.eyepop.ai/platform/temporal-context/example-face-id-from-walk-bys)
example, grown into an application with two ways to deploy it:

| | **Client mode** (`client.py`, `camera.py`) | **On-premise mode** (`receiver.py`) |
|---|---|---|
| Where the Pop runs | EyePop's cloud | An [on-premise instance](https://docs.eyepop.ai/deploying/on-premise) next to the cameras |
| Who holds the source | This app, as long as it runs | The instance, as a [persistent stream](https://docs.eyepop.ai/deploying/on-premise/streams), restarted on failure and reboot |
| How results arrive | Over the SDK connection | POSTed to a [webhook](https://docs.eyepop.ai/platform/outputs), only `prediction.selected` |
| Video leaves the site | Yes | No |
| Cameras it can read | `client.py`: ones reachable from the internet, which EyePop's cloud fetches. `camera.py`: any camera this machine can reach, relayed | Any camera on the site's network |
| A webcam in the browser (`/watch`) | Streamed to EyePop's cloud over WebRTC | Streamed to the instance over WebRTC |
| Face thumbnails | From the file; from a relayed camera (`camera.py`) always; from a camera or webcam when it is recorded (`MEDIA_CACHE_SECONDS`) | From the stream's recording in the instance's media cache |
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
per person. The `/watch` page does the same from a browser, streaming its webcam over
WebRTC with the EyePop Node SDK and a short-lived token from `server.py`. `camera.py`
does the same for a camera on your network: it reads the camera with the SDK's RTSP
relay and uploads its video, keeping the last 30 s to cut each face from.

**On-premise mode.** The CLI starts a persistent stream once; from then on the instance
reads the camera, runs the Pop on its own hardware, records the video to its media
cache, and POSTs each selection to the receiver with the recording's `media_id`. The
receiver reads the face's frame back from the instance. No video leaves the site; the
instance only reaches out to EyePop to register and download models. `/watch` with
`WATCH_MODE=instance` streams a browser's webcam to the same instance.

A selection arrives after its frame has passed, often seconds later, when the person
leaves. Its thumbnail is read from the source's recording by the selected frame's
timestamp; a local file is read directly, and `camera.py` reads the video it uploaded.

With `--relay --relay-results instance` the instance sends the video to EyePop's cloud
to run the Pop instead, and the results come back through the same webhook.

## How it works

```
person.medium ──crop──▶ tracking (reid) ──select_crop──▶ face.short-range ──crop──▶ face-id.large
 every frame             every frame      once per person   conf ≥ 0.8, top 1    aligned    512 floats
```

`pop.py` defines it, with the docs' settings:

* `eyepop.person.medium:latest` finds people; `tracking` with `eyepop.person.reid:latest` keeps each person's `trackId` when paths cross.
* `select_crop` with `eyepop.person.face.short-range:latest` as the **relevancy model** picks the frame where the face is seen best. A person whose face is never found is never selected. Tracks shorter than 2 s are fragments and are skipped.
* On that one crop, the face detector keeps the person's one face at 0.8 confidence or more, the crop is rotated upright along the eye line, and `eyepop.face-id.large:latest` embeds it.
* Without an interval each person is selected once, when they leave: right for walk-bys. `client.py watch --interval 5` selects people who stay in view every 5 s instead, so they are recognized before they leave.

A still photo never starts a track, so photos run `PHOTO_POP`: the same face-ID stages on every person, no tracking.

Matching (`library.py`) is nearest neighbor: a face is as familiar as its best cosine similarity to any **one** of a person's enrolled faces. At or above `FAMILIARITY_THRESHOLD` it is that person, below it, unknown. An unknown face with a clear view (≥ 0.9 confidence, ≥ 80 px wide) is enrolled unlabeled, so a stranger who comes back shows up as a group you can name.

| File | What it is |
|---|---|
| `pop.py`, `pop.json` | The Pops; `pop.json` is `VIDEO_POP` for the CLI (`python pop.py > pop.json`) |
| `faces.py` | Reads face-ID vectors out of a prediction, from the SDK or a webhook alike |
| `library.py` | SQLite: people, enrolled faces, sightings; matching and grouping |
| `recognize.py` | `enroll()` and `recognize()`, which every transport calls |
| `client.py` | Client mode: the SDK runs the Pop and streams the selections back |
| `camera.py` | Client mode for a camera on your network: relays it to the cloud, reports its state to the UI |
| `stream_tap.py` | Keeps the last 30 s of the video `camera.py` uploads, to cut face thumbnails and snapshots from |
| `receiver.py` | On-premise mode: the webhook receiver for persistent streams |
| `server.py`, `static/index.html` | The library UI, which also starts the receiver |
| `static/watch.html`, `static/eyepop.min.js` | `/watch`: a browser's webcam, to the cloud or the instance, with the EyePop Node SDK 4.7.2 |
| `docs/diagram.py` | Draws the picture above (`python docs/diagram.py`) |

## Set up

```bash
python3 -m pip install -r requirements.txt   # Python 3.12 or later
cp .env.example .env      # set EYEPOP_API_KEY
python3 server.py         # http://localhost:8090
```

`.env` does not override variables already in your environment: an `EYEPOP_API_KEY`
exported by your shell wins over the one in `.env`.

The docs' walk-by video, used in the examples below, is in the Python SDK repository:

```bash
mkdir -p media && curl -L -o media/office_walk_by.mp4 \
  https://github.com/eyepop-ai/eyepop-sdk-python/raw/main/examples/temporal_context/media/office_walk_by.mp4
```

## 1. Enroll and label people

```bash
python3 client.py enroll team-photo.jpg lobby-walkthrough.mp4
```

or pick the files in the UI and **Enroll**. Each person who walks through a video gives
one face, from their best frame; each person in a photo gives one. In the UI, select
the unlabeled faces of one person and **Label selected** with their name.
**Suggest groups** gathers alike faces so you can label a person's faces at once.

An unknown face in **Sightings** has an **Enroll** button: give it a name, or none to
add it to the unlabeled faces. It works for any unknown sighting, including faces too
small or blurred to be enrolled automatically, since each sighting keeps its face-ID
vector. The other sightings of the same track from the last 5 minutes take the name too.

## 2a. Recognize: client mode

```bash
python3 client.py watch lobby.mp4
python3 client.py watch rtsps://camera.example.com/stream1
```

EyePop's cloud fetches a camera URL itself, so the camera must be reachable from the
internet. For a camera on your own network, use `camera.py` below.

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

The client asks only for `prediction.selected` events, so it receives one message per
person instead of one per frame. It runs as long as the client does: when it stops,
the camera stops being watched.

A camera gets thumbnails when EyePop records it: set `MEDIA_CACHE_SECONDS` (say `600`)
and each selection's face is read back from the recording. This needs a pipeline API
with a media cache; where it has none, EyePop refuses the source with "this pipeline
API has none", so leave the setting empty there and sightings come without a picture.

### Watch a webcam in the browser

Open <http://localhost:8090/watch> and **Start webcam**. The page streams the webcam to
EyePop over WebRTC, draws each person and face live, and posts every selected
prediction to `server.py`, which matches it like any other. With `MEDIA_CACHE_SECONDS`
set, the page reads each face's frame from the webcam's recording first, so the
sighting has a picture. In cloud mode the page asks `server.py` for a short-lived
token; the API key never reaches the browser.

### A camera on your network

```bash
python3 camera.py "rtsp://user:pass@192.168.1.20:554/stream1" --label door --interval 5
```

The SDK's RTSP relay reads the camera on this machine and uploads its video to EyePop's
cloud as it is recorded, so the cloud never has to reach the camera and no on-premise
instance is needed. The video does leave the site. The camera is retried when it drops,
and the sightings are recorded under the label, never the URL, which can hold a password.

The cloud returns no pictures, only the selected frame's timestamp, the face's box and its
vector. `stream_tap.py` keeps the last 30 s of the uploaded video, compressed, and decodes
just the selected frame to cut the thumbnail from. The cloud can answer before that frame
has been parsed here, so the tap waits up to 5 s for it, and saves no thumbnail rather
than one from the wrong moment.

In the UI, **Streams** shows each camera: a snapshot every 10 s, whether it is
watching (red once it stops reporting for 15 s), frames sent and dropped, and how many
people are in view. The runner also asks for `prediction.tracked` events, which start
and end each track, so a sighting of someone still in view has a pulsing green dot.

## 2b. Recognize: on-premise mode

The instance runs the Pop on the camera around the clock and delivers each selection
to this app's webhook receiver. No video leaves the machine, and this app holds no
connection to EyePop.

1. Set up an instance with the [EyePop CLI](https://docs.eyepop.ai/install/cli) 0.29.0 or later (worker 4.34.12 or later), with its history on, which streams need, and a [media cache](https://docs.eyepop.ai/deploying/on-premise/media-cache) to record the cameras to:

   ```bash
   eyepop instance init --pop pop.json
   eyepop instance set --history on
   eyepop instance set --media-cache disk --media-cache-retention 1h
   ```

2. Give the receiver a token in `.env` and restart `server.py`. It listens on port 9099 on every interface, since the instance's container reaches it by the machine's address, and refuses requests without the token:

   ```bash
   WEBHOOK_TOKEN=a-long-random-string
   ```

3. Start a stream per camera, named for where it is, with an output to the receiver. Use the machine's LAN address, not `127.0.0.1`, which is the container itself. The token is read from an environment variable, so it never lands in your shell history:

   ```bash
   export FF_WEBHOOK_AUTH="Bearer a-long-random-string"
   eyepop instance stream start door --url rtsp://192.168.1.20:554/stream1 --pop pop.json \
     --media-cache-seconds 3600 \
     --output 'webhook=http://192.168.1.50:9099/eyepop,events=prediction.selected+stream.status_changed,header=Authorization:env:FF_WEBHOOK_AUTH'
   ```

   `eyepop instance stream list` shows how its deliveries go. Sightings appear in the UI under the stream's name, `door`, each with its face read back from the recording. A person is selected when they leave, so keep the recording longer than anyone stays in view; an hour is plenty for a door.

Delivery is at least once and retried, so the receiver skips an event it has handled
(`event_id`), answers 5xx when it fails so the instance retries, and accepts batched
outputs. A webcam on the machine works the same with `--video-device /dev/video0`.
No GPU on site? Add `--relay --relay-results instance`: the instance sends the video
to EyePop's cloud to run the Pop and delivers the results to the receiver as before
([Relay to the Cloud](https://docs.eyepop.ai/deploying/on-premise/relay)).

The receiver reads each face from the instance at `INSTANCE_URL`
(`http://127.0.0.1:8080`), which answers a request from its own machine without
credentials. A sighting whose frame has expired, or a stream started without
`--media-cache-seconds`, is recorded without a picture.

To watch a browser's webcam on the instance instead of EyePop's cloud, set
`WATCH_MODE=instance` and open `/watch` as in client mode.

## Tuning

| Setting | Where | Default | What it trades |
|---|---|---|---|
| `FAMILIARITY_THRESHOLD` | `.env` | `0.25` | Missed matches against false ones. On the docs' walk-by video, two people in changed clothes match their first visit at 0.61 and 0.30, and no two different people score above 0.16. Tune it on your own cameras |
| `FACE_CONFIDENCE` | `pop.py` | `0.8` | Below it a face is often too small, blurred or turned to embed, or the back of a head |
| `ENROLL_MIN_CONFIDENCE`, `ENROLL_MIN_WIDTH_PX` | `faces.py` | `0.9`, `80` | An enrolled face stands for a person from then on, so the bar is higher |
| `MIN_TRACK_SECONDS` | `pop.py` | `2.0` | Shorter tracks are fragments, e.g. as a group comes through a door |
| `--interval` | `client.py watch`, `camera.py` | none | Recognize people who stay in view, at more face-ID runs |
| `MEDIA_CACHE_SECONDS` | `.env` | empty | Thumbnails for cameras and the webcam in client mode, at the cost of recording them |
| `--media-cache-seconds` | `instance stream start` | none | The same on premise: how long a camera's video is kept to read faces from |
| `WATCH_MODE`, `INSTANCE_URL` | `.env` | `cloud`, `http://127.0.0.1:8080` | Where `/watch` streams, and the instance the receiver reads frames from |
| `PERSON_DETECTOR` | `pop.py` | `eyepop.person.medium` | Step down to `.small` or `.nano` for more frames per second on a busy camera |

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
