# Face Familiarity: notes for agents

README.md is the design. Notes on keeping it right:

- The Pop follows https://docs.eyepop.ai/platform/temporal-context/example-face-id-from-walk-bys
  (source: eyepop-docs-external/platform/temporal-context/, runnable twin:
  eyepop-sdk-python/examples/temporal_context/walk_by_face_id.py). When that example changes
  its aliases or thresholds, change `pop.py` to match and regenerate `pop.json`
  (`python pop.py > pop.json`).
- `faces.faces_in` is the one parser of predictions. A selected prediction from the SDK and
  the `content` of a webhook's `prediction.selected` event have the same shape; keep it that
  way instead of adding per-transport parsing.
- Every vector in a library comes from one face-ID model. Changing `FACE_ID` means re-enrolling.
- `FAMILIARITY_THRESHOLD` (0.25) was checked on the docs' walk-by video (return visits 0.61 and
  0.30, different people at most 0.12). Re-check it when the Pop changes.
- `camera.py` thumbnails come from `stream_tap.py`: a prediction's `seconds` is the offset
  of its frame's pts from the first packet uploaded, the same offset the tap keeps. Checked
  on the walk-by video uploaded from mid-GOP, live and paced, and with `--interval`. The
  cloud can answer before the tap has parsed the selected frame: `wait_for` it first, and
  off the event loop, which is what feeds the tap. Without the wait, crops show the
  moment before, empty chairs where someone walking in is about to be.
- Track ids restart with every relay session. Anything that matches tracks to sightings
  (the UI's live dot, `library.enroll_sighting`) bounds itself by the session or by time.
- Sightings keep their face-ID vector so an unknown one can be enrolled later from the UI,
  including faces below the automatic enroll bar.
- Persistent streams cannot record to the media cache, so webhook sightings have no thumbnail.
  If the instance gains that, fetch the selected frame by `timestamp` in `receiver.py`.
- The design log of the earlier frame-sampling version (dataset switcher, browser WebRTC
  `/watch`, YouTube ingest, calibration of landmark filters) is in git history before the
  temporal-context rewrite.
