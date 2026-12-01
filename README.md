# Flight Image Restoration

Restoring bad-weather aircraft camera images so that a runway segmentation model keeps working in fog, rain and low light.

A runway segmenter trained on clear images loses accuracy when the weather gets worse. This project puts an image-restoration network in front of a **frozen** segmenter and measures how much each restoration method recovers. The score is runway IoU, not only how good the image looks.

## Pipeline

```
bad-weather image ──► restorer ──► restored image ──► frozen runway segmenter ──► runway mask
                                                                                    │
                                                    IoU against the true runway ◄───┘
```

1. **Data:** images and runway corner labels from the [LARD V2](https://huggingface.co/datasets/DEEL-AI/LARD_V2) dataset on Hugging Face. The 4 labelled runway corners are drawn into a binary mask, and images are resized to 256×256. Train and validation are split **by airport**, so no airport appears in both. The test set is the official LARD test split.
2. **Synthetic weather:** each clean image can be degraded with one of three effects:
   - **fog:** gets thicker with distance, so the top of the image is hazier
   - **rain:** slanted bright streaks with a washed-out look
   - **lowlight:** strong darkening plus sensor noise
3. **Segmenter:** a U-Net with a ResNet34 backbone (`segmentation_models_pytorch`), trained on **clean** images with BCE + Dice loss, then frozen.
4. **Restorer:** trained to turn a degraded image back into the clean one. The checkpoint kept is the one with the best runway IoU on the degraded validation set.

## Files

| File | What it does |
|---|---|
| [simple.py](simple.py) | The full baseline pipeline: downloads the data, builds masks, trains the segmenter, trains one restorer (`SmallUNet`, L1 loss), and reports IoU before and after restoration. |
| [benchmark.py](benchmark.py) | Standalone benchmark. Prepares the same data and segmenter, then compares 6 restoration methods against a no-restoration baseline under identical conditions. |
| [test.py](test.py) | Quick demo. Loads `segmenter.pt` and `restorer.pt`, applies each weather effect to one image, restores it, and shows the runway prediction before and after. |

## Methods compared in `benchmark.py`

| Method | Type | Description |
|---|---|---|
| `none` | baseline | No restoration |
| `classical` | OpenCV, no learning | Dark Channel Prior dehazing / median filter + CLAHE deraining / gamma + denoise + CLAHE brightening. It is **told the weather type**; the learned methods are not. |
| `dncnn` | learned | DnCNN: a plain stack of conv layers that predicts the noise to subtract |
| `unet` | learned | `SmallUNet`: a small U-Net that predicts a correction added to the input |
| `nafnet` | learned | NAFNet-style U-Net built from "simple gate" blocks |
| `restormer` | learned | Restormer-lite: a small transformer with channel attention |
| `taskaware` | learned | Same `SmallUNet`, trained with L1 loss **plus** the frozen segmenter's loss (weight 0.1), so restoration is tuned to help find the runway |

All learned methods are trained the same way: same data, epochs (10), batch size (8), learning rate (3e-4), L1 loss, and checkpoint rule (best validation IoU). Only the network, and for `taskaware` the extra loss, changes.

## How to run

The scripts are written for a **Kaggle notebook with a GPU** (tested setup: T4). They also run locally. Outputs go to `/kaggle/working` on Kaggle, otherwise to `./output`.

### Requirements

```bash
pip install torch numpy pandas opencv-python matplotlib tqdm huggingface_hub segmentation-models-pytorch
```

A Hugging Face token is optional. If needed, set it as a Kaggle secret named `HF_TOKEN` or as the `HF_TOKEN` environment variable.

### Steps

```bash
python simple.py      # baseline: segmenter.pt, restorer.pt, results
python test.py        # demo on one image (needs the .pt files from simple.py)
python benchmark.py   # full comparison of all methods (standalone)
```

In a notebook, paste each script into its own cell and run it.

- `test.py` uses a random downloaded LARD image by default. Set `IMAGE_PATH` at the top to use your own.
- `benchmark.py` trains the segmenter plus 5 restoration networks, so it takes about 1 to 1.5 hours on a T4.
- Main settings (`N_TRAIN`, `N_VAL`, `N_TEST`, epochs, batch size) are constants at the top of each script.

## Outputs

| Script | Files |
|---|---|
| `simple.py` | `segmenter.pt`, `restorer.pt`, `results.csv`, `check_masks.png`, `weather_examples.png`, `results_bar.png`, `results_examples.png` |
| `benchmark.py` | `segmenter.pt`, `bench_<method>.pt`, `benchmark_all.csv`, `benchmark_summary.csv`, `benchmark_iou.png`, `benchmark_psnr_vs_iou.png`, `benchmark_examples.png` |
| `test.py` | `test_demo.png` |

`benchmark_summary.csv` holds the main results table: IoU per condition, average over bad weather, gain over no restoration, PSNR, speed (ms per image) and parameter count for each method.

## Metrics

- **IoU (Intersection over Union):** overlap between the predicted and true runway masks (1.0 = perfect). This is the main metric.
- **PSNR:** how close the restored image is to the clean original, in dB (higher = closer). The `benchmark_psnr_vs_iou.png` plot checks whether a better-looking image actually leads to better runway detection.

## Notes

- Weather is simulated, not real captured fog, rain or night footage.
- The test-set weather uses fixed random seeds, so every method is evaluated on exactly the same degraded images.
