import marimo

__generated_with = "0.14.17"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _():
    import ultralytics as yolo
    import torch

    model_path = "assets/models/ball-yoloV11n.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.backends.mps.is_available():
        device = "mps"
    model = yolo.YOLO(model_path)
    return (model,)


@app.cell(hide_code=True)
def _(mo):
    import pathlib
    file_browser = mo.ui.file_browser(
        initial_path=pathlib.Path("./assets/videos"), filetypes=[".mp4"], multiple=False
    )

    mo.md(f"""Let's choose a video to run our analysis on: {file_browser}""")
    return (file_browser,)


@app.cell
def _(file_browser, mo):
    print(file_browser.value)
    file_viewer = mo.video(file_browser.value[0].path) if file_browser.value else None
    file_viewer
    return


@app.cell
def _(file_browser, mo, model):
    from PIL import Image
    from collections import defaultdict
    import numpy as np
    import cv2
    import tempfile

    @mo.cache
    def predict(file_browser):
        if file_browser.value:
            return model.track(file_browser.value[0].path, visualize=False, tracker="botsort.yaml")

    @mo.cache
    def visualize(bbox_preds):
        _tempfile = tempfile.mkstemp(suffix=".mp4")[1]
        print(_tempfile)
        _video_writer = cv2.VideoWriter(_tempfile,cv2.VideoWriter_fourcc(*'mp4v'),30,bbox_preds[0].orig_img.shape[0:2][::-1])
    
        track_history = defaultdict(lambda: [])
        for res in bbox_preds:
            im_bgr = res.plot()
            if res.boxes.id != None and res.boxes.id.any():
                boxes = res.boxes.xywh.cpu()
                track_ids = res.boxes.id.int().cpu().tolist()
        
                for box, track_id in zip(boxes, track_ids):
                    x, y, w, h = box
                    track = track_history[track_id]
                    track.append((float(x), float(y)))  # x, y center point
                    if len(track) > 30:  # retain 30 tracks for 30 frames
                        track.pop(0)
        
                    # Draw the tracking lines
                    points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(im_bgr, [points], isClosed=False, color=(0, 0, 230), thickness=10)
            _video_writer.write(im_bgr)
        _video_writer.release()
        return _tempfile

    bbox_preds = predict(file_browser)

    print(bbox_preds[0].orig_img.shape[0:2:][::-1])
    _tempfile = visualize(bbox_preds)
    mo.video(_tempfile)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
