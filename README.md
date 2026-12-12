# Face recognition with PCA and a CNN autoencoder

I started with a question about the UMIST face dataset. Could I recognize a person from a new photo using only the distances to 20 groups of training images?

My first approach used principal component analysis (PCA). It correctly identified 108 of 113 test photos. I then tried a convolutional autoencoder to see whether a smaller representation could improve recognition. It gave K-Means **50 features instead of 226** and helped the classifier identify **two more test photos**.

## Results

Both experiments used the same split and the same artificial neural network (ANN) architecture. The scores below come from the saved runs.

| Metric | [PCA](PCA.ipynb) | [CNN autoencoder](CNN_Autoencoder.ipynb) |
| --- | ---: | ---: |
| Features per photo before clustering | 226 | 50 |
| K-Means clusters | 20 | 20 |
| Standardized distances per ANN input | 20 | 20 |
| Best ANN epoch by validation loss | 222 | 193 |
| Validation accuracy at that epoch | 95.58% | 97.35% |
| Test loss | 0.1056 | 0.0607 |
| Correct test predictions | 108 / 113 | 110 / 113 |
| Test accuracy | 95.58% | **97.35%** |

The CNN used 77.88% fewer features before clustering and improved test accuracy by 1.77 percentage points on this split. The smaller feature vector still required training an encoder and decoder. Results can vary with initialization and hardware.

## How the models work

1. **Prepare the photos.** I removed 10 exact duplicates from 575 grayscale images and made a stratified split of 339 training, 113 validation and 113 test photos. All 20 people appeared in each split.
2. **Balance the training set.** I fitted the pixel scaler on the original training photos. Small shifts and brightness changes added 241 training examples, giving each person 29 photos. I tracked the original photo IDs to check for overlap.
3. **Reduce the dimensions.** PCA retained 98% of training variance. The autoencoder learned to reconstruct each 112 × 92 image through a 50-value latent layer without identity labels.
4. **Fit K-Means.** I chose 20 centers to keep the input size consistent. I used person labels to score candidate settings with the adjusted Rand index in five grouped folds. Each original and its augmented copies stayed together.
5. **Predict the person.** I standardized the 20 distances using training statistics. The ANN learned from the full pattern of distances using 64 ReLU neurons and a 20-class softmax output. I saved the weights with the lowest validation loss.

## Run locally

Use a fresh Python environment with Jupyter. Select a PyTorch installation compatible with your hardware if you plan to use CUDA.

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

Place your own copy of `umist_cropped.mat` beside the notebooks. The file must contain the UMIST `facedat` and `dirnames` arrays. Run each notebook from the top in a separate kernel. Keras uses the PyTorch backend. The first cell reports the available device.

Start with [PCA](PCA.ipynb), then run the [CNN autoencoder](CNN_Autoencoder.ipynb). Each notebook prepares the dataset independently and displays training curves and sample predictions. Checkpoints go to `~/COMP257_checkpoints` and the PCA search uses `~/pca_cache`. Repeating a run can replace its previous checkpoint.

## Interpreting the comparison

Both models identify new photos of people already seen in training. The experiment did not test unfamiliar identities. The K-Means searches also differed in size and fold scoring. PCA refitted the projection inside each fold, while the CNN search used precomputed features and scored original photos only. I would repeat the comparison across several splits with matched search settings before drawing a broader conclusion.

Amir Saad · COMP257 Unsupervised Learning · Centennial College
