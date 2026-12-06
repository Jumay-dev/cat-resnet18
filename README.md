# Recognize my cat with ResNet-18

A local two-class photo classifier. It starts with ImageNet weights, freezes the ResNet-18 backbone, and trains a new classification layer. Use pictures with one clearly visible cat.

![Cat Index comparing two photos of the target cat with a No prediction](docs/photo-comparison.png)

Photos by Tzu-Yuan Lin, from [Cat Individual Images](data/SOURCE.txt).

## Prepare your photos

| Folder | Contents |
| --- | --- |
| `data/train/my_cat/` | Training photos of your cat |
| `data/train/other_cats/` | Training photos of several other cats |
| `data/val/my_cat/` | Held-out photos of your cat |
| `data/val/other_cats/` | Held-out photos of other cats |

Use JPEG or PNG images in all four folders. A simple starting split is 80% training and 20% validation for each class. Keep each burst or photo session entirely in one split. Include other cats with similar markings, vary rooms and lighting, and aim for similar class counts in validation.

## Train and predict

From this repository on the configured Mac:

```sh
source .venv/bin/activate
python cat.py train
python cat.py predict "/path/to/cat-photo.jpg"
```

Training saves the checkpoint with the highest validation accuracy to `cat.pt`. To set the training length, use `python cat.py train --epochs 20`. Prediction prints the winning class and its model score. For a final check, try photos from a new session after choosing the checkpoint.

## Recreate the environment

The local setup uses Python 3.9.6 on Apple Silicon. From a fresh checkout with a compatible Python 3.9 interpreter:

```sh
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first training run downloads the pretrained weights into the PyTorch cache. The script uses Apple Metal when available and otherwise runs on CPU. The sample photos and trained `cat.pt` are included in the repository. Additional photos, checkpoints, and the virtual environment are ignored by default.

## Run the photo comparison UI

![Dark photo gallery with an uploaded photo preselected](docs/photo-gallery.png)

From the repository root, start the inference service with `.venv/bin/python inference_server.py`.
In a second terminal run `cd ui && npm ci && npm run dev`, then open the local URL printed by Vite.
Each click on Check runs the selected gallery photo through the loaded checkpoint. The reference photo shows the target cat.

To try your own photo, open the left square, upload a JPEG, PNG, or WebP, and click **Select**. The backend normalizes the image in memory and returns the prepared input to the browser. **Check** runs a fresh prediction each time. Reloading the page clears uploaded photos from the gallery. Uploads are limited to 10 MiB and 24 megapixels.

The physical server runs Caddy from the deployment directory containing the `source` checkout. Its [Caddyfile](deploy/Caddyfile) forwards both API routes to the inference service.

## Identify an enrolled cat

In **Which cat?**, choose a gallery photo or upload one and click **Check**. The B triplet encoder compares the photo with cats 0185, 0190, and 0454. It picks the highest calibration-standardized similarity and displays **Unknown** if that candidate falls below its own cosine cutoff. The separate **Same cat?** check still uses the binary classifier.

The service loads the trained identity head, enrollment centroids, and cutoffs from `identity-b.pt`. This bundle requires the included `cat.pt`. If you train your own binary classifier, save it to a different path using `--output` to preserve the matching backbone.

B correctly accepted 26 of 30 held-out known photos, rejected four, and assigned zero wrong identities. On the larger unfamiliar-cat validation set it incorrectly accepted 16 of 200 (8%, exact 95% interval 4.64%–12.67%). These results use the original 85-identity calibration. [Evaluation and encoder comparison](docs/identity-validation.md)
