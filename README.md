# We recognize money at a glance. But can a machine learn to see its value without ever understanding what money is?

## Saudi Currency Recognition | Teaching Machines to See Value

**Portfolio contributor:** Alaa Eshfaq Shuftai  
**Domain:** Computer Vision · Deep Learning · Multi-class Image Classification

A banknote is more than a number: it contains visual patterns, colors, and textures. This project explores how a convolutional neural network (CNN) can learn to distinguish Saudi banknote categories directly from images.

Unlike a general-purpose image classification benchmark, this project focuses on a specific, practical recognition task.

## Technical Experience Demonstrated

- Image dataset ingestion and folder-based label encoding.
- Image preprocessing with OpenCV and NumPy.
- CNN architecture design using TensorFlow and Keras.
- Training-time data augmentation and dropout regularization.
- Iterative training with early stopping and adaptive learning rates.
- Prediction inspection and confusion matrix visualization.
- Model serialization for potential reuse.

## What does a machine actually see?

The input is a color image resized to 128 × 128 pixels and normalized to the range [0, 1]. Folder names are mapped to integer class labels.

The classifier targets seven categories:

| Category | Label |
| --- | --- |
| 5 SAR (polymer) | 0 |
| 5 SAR (paper) | 1 |
| 10 SAR | 2 |
| 50 SAR | 3 |
| 100 SAR | 4 |
| 200 SAR | 5 |
| 500 SAR | 6 |

The dataset is split into training and held-out subsets using an 80/20 split.

## From pixels to predictions

```text
Banknote image
    -> Resize and normalize
    -> Convolution and pooling
    -> Convolution and pooling
    -> Flatten and dense layers
    -> Softmax class probabilities
    -> Predicted banknote category
```

The sequential CNN uses two convolutional blocks with ReLU activation, max pooling and dropout, followed by a dense classification head. Adam and sparse categorical cross-entropy are used for optimization.

## Can a model learn beyond the images it has already seen?

To encourage generalization, the training pipeline applies rotations, horizontal and vertical shifts, shear, zoom and horizontal flips using `ImageDataGenerator`.

Dropout is incorporated into the network to reduce reliance on individual activations. Successive training stages explore different batch sizes and use `EarlyStopping` and `ReduceLROnPlateau` to respond to validation loss.

These techniques are intended to improve generalization; their effectiveness is not independently established here.

## What happens when the model gets it wrong?

Evaluation is designed to go beyond a single accuracy figure:

- Accuracy and loss are computed on the held-out subset.
- Sample predictions are displayed alongside their true labels.
- A confusion matrix is generated to investigate class-level errors.

The script also includes an export step for saving the trained network as `currency_classifier.h5`.

## Technology Stack

| Tool | Purpose |
| --- | --- |
| Python | Implementation |
| TensorFlow / Keras | CNN development and training |
| OpenCV | Image loading and resizing |
| NumPy | Numerical arrays and prediction processing |
| scikit-learn | Data splitting and confusion matrix |
| Matplotlib / Seaborn | Evaluation visualization |
| Google Colab | Original execution environment |

## Getting Started

Install the dependencies in a Python environment or use Google Colab:

```bash
pip install tensorflow opencv-python numpy scikit-learn matplotlib seaborn
```

The original script expects a Google Drive dataset with the following folder structure:

```text
Images Dataset/
    5 SR Poly/
    5 SR/
    10 SR/
    50 SR/
    100 SR/
    200 SR/
    500 SR/
```

Update `data_dir` to point to your dataset. Outside Colab, remove the Google Drive import and mount commands.

Before running, comment out the standalone Arabic heading `تقييم النموذج على بيانات الاختبار` in the original script; it is not valid Python syntax. Then execute:

```bash
python practical_computer_vision_project.py
```

The dataset and trained model weights were not included in the supplied project files. Training requires access to the dataset.

## Beyond the prototype

- Introduce an independent test set: the current held-out subset is also used for validation during training.
- Check class balance, duplicate images and unreadable files before training.
- Convert OpenCV BGR images to RGB for accurate visualization.
- Test whether horizontal flips are appropriate for banknote imagery.
- Evaluate robustness under different lighting, backgrounds and camera angles.
- Explore transfer learning and accessible currency-recognition interfaces.

This is an educational denomination-classification prototype, not a counterfeit detector or a validated production system. The implementation was reviewed statically; training and performance were not independently reproduced.

---

*The challenge is not simply teaching a machine to recognize a banknote, but teaching it which visual differences matter.*
