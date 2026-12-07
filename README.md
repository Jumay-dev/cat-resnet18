# Cat Index

Cat Index uses ResNet-18 to identify individual cats from a photo. It knows three enrolled cats and can return **Unknown** when a photo is too far from the best match. The model and browser UI run locally, with the trained weights included.

**On 30 held-out photos of the enrolled cats, the model identified 26 correctly, rejected four, and assigned zero wrong identities.** In a separate test with 200 unfamiliar cats, it rejected 184 and mistakenly accepted 16.

![The live app identifies held-out photo 0190_091 as cat 0190. Its cosine similarity of 0.930 exceeds that cat’s cutoff of 0.457.](docs/cat-identification.png)

## How a photo becomes an identity

1. **Enroll.** A triplet-trained ResNet-18 encodes each photo as a normalized, 128-dimensional vector. Ten enrollment photos per cat are averaged and normalized to form one reference vector per identity.
2. **Rank.** The model compares the query with each reference using cosine similarity. It standardizes each score against that cat’s scores on unfamiliar calibration photos, then selects the highest standardized score.
3. **Accept or reject.** The winner’s raw cosine similarity must reach its own calibrated cutoff. The UI shows the score and cutoff for each decision. In the screenshot, photo `0190_091` clears cat 0190’s cutoff by a wide margin.

The identity model shares the frozen part of ResNet-18 with the original **Same cat?** binary classifier. Its trained head, reference vectors, and cutoffs ship together in `identity-b.pt`. At startup, the service checks the SHA-256 hash of `cat.pt` to verify that the two checkpoints match.

## Why this model

The **B triplet encoder** and frozen **MegaDescriptor** were evaluated on the same queries. Each unfamiliar query came from a different cat.

| Held-out outcome | B triplet encoder | Frozen MegaDescriptor |
| --- | ---: | ---: |
| Known photos correctly identified (of 30) | **26** | 19 |
| Known photos assigned the wrong identity | **0** | 3 |
| Known photos rejected | 4 | 8 |
| Unfamiliar cats mistakenly accepted (of 200) | 16 (8.0%) | 9 (4.5%) |

B earned its place in the app by correctly identifying more enrolled cats while avoiding wrong-ID assignments on this test. MegaDescriptor accepted fewer strangers in the sample. The confidence intervals for unfamiliar false accepts overlapped. For B, the exact 95% interval was **4.64%–12.67%**. The original 15-photo unfamiliar pilot produced zero false accepts, which is why the larger test matters.

B’s cutoffs were fitted using 30 known photos and 85 unfamiliar identities. On the held-out known photos it identified all ten each for cats 0190 and 0454, and six of ten for cat 0185. Capture dates were unavailable for 0185 and 0190, so independence across photo sessions is unverified. [Per-cat cutoffs and validation details](docs/identity-validation.md)

## Run it locally

The tested setup uses Python 3.9.6 on Apple Silicon. Inference uses Apple Metal when available and otherwise runs on CPU. From the repository root, start the API in one terminal:

```sh
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python inference_server.py
```

Start the UI in a second terminal and open the local URL printed by Vite:

```sh
cd ui
npm ci
npm run dev
```

Choose a gallery photo or upload a JPEG, PNG, or WebP with one clearly visible cat. Click **Check** under **Which cat?** to identify it, or under **Same cat?** to compare it with the original target cat. The service processes uploads in memory, up to 10 MiB and 24 megapixels. Reloading the page clears uploaded photos from the gallery.

<details>
<summary>Photo gallery and binary classifier screenshots</summary>

![Gallery with an uploaded photo selected](docs/photo-gallery.png)

![Binary classifier comparing a selected photo with the reference cat](docs/photo-comparison.png)

</details>

The [Caddy configuration](deploy/Caddyfile) serves the built UI and forwards both API routes to the inference service.

## Train your own binary classifier

Place JPEG or PNG photos in `data/{train,val}/{my_cat,other_cats}/`. Keep each burst or photo session in one split. Include similar-looking cats, vary the lighting and setting, and aim for similar class counts in validation.

With the virtual environment active, train a new classification layer on the frozen ImageNet backbone. A separate output path preserves the checkpoint used by the identity model.

```sh
python cat.py train --epochs 20 --output my-classifier.pt
python cat.py predict "/path/to/cat-photo.jpg" --model my-classifier.pt
```

The first training run downloads the pretrained weights. Training saves the checkpoint with the highest validation accuracy. Prediction prints the winning class and its model score.

Photos by Tzu-Yuan Lin, from *Cat Individual Images*, licensed under CC BY 4.0. [Dataset source and attribution](data/SOURCE.txt)
