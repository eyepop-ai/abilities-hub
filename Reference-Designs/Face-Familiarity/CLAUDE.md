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
- Persistent streams cannot record to the media cache, so webhook sightings have no thumbnail.
  If the instance gains that, fetch the selected frame by `timestamp` in `receiver.py`.
- The design log of the earlier frame-sampling version (dataset switcher, browser WebRTC
  `/watch`, YouTube ingest, calibration of landmark filters) is in git history before the
  temporal-context rewrite.
