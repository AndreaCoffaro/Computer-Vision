# Computer Vision

Three university assignments exploring image registration and aerial scene classification, from classical image processing to deep learning.

| Project | Approach | Recorded result |
| --- | --- | --- |
| [Image registration](01-image-registration/) | Mutual information and rigid transformations | Alignment and convergence plots |
| [Bag of visual words](02-bag-of-visual-words/) | SIFT, K-means, RBF SVM and random forest | 73.52% accuracy (3-fold cross-validation, best configuration) |
| [Residual CNN](03-residual-cnn/) | AID pretraining and UC Merced fine-tuning | 90.79% test accuracy, 90.80% macro F1 |

Each folder contains the original Python implementation, dependencies and instructions. Results are from the original experiments, not a new benchmark. The evaluation protocols differ, so the two classification scores are not directly comparable.

Datasets and trained weights are not distributed here. See the individual READMEs for the expected input layout. Use a separate virtual environment for each assignment.
