# Five-minute demonstration notes

1. Explain the four categories and the MWD source. This is the processed 1,123-image mirror; two images from the original count are unavailable.
2. Show the split CSV: after removing 26 exact resized duplicates, training / validation / test = 767 / 165 / 165.
3. Explain the descriptors: HSV counts colour, four statistics describe contrast, and LBP summarizes local texture. SVM learns decision boundaries. C is selected using validation.
4. Explain MobileNetV2: pretrained convolutional layers extract features. Freeze the trunk, train the four-class head, and fine-tune the final block with a lower learning rate and validation-based early stopping.
5. Show the code and run the commands in README (download dependencies and dataset before the demonstration, and allow time for training). Show metrics, both confusion matrices and example errors.
6. Discuss held-out accuracy (157/165 each), stronger colour importance, and limits of the small four-class dataset. State AI assistance honestly.

## Practice questions
- Why remove duplicate images? To reduce train/test leakage.
- Why use a validation split? To choose C and early stopping without tuning on test data.
- What is LBP? A local pattern of pixel comparisons between a pixel and its neighbours.
- Why freeze early layers? Reuse general learned visual features and reduce trainable parameters.
- Why can models with identical accuracy make different errors? They use different representations, so individual predictions differ.
- What does permutation importance measure? Accuracy change when a selected feature family is shuffled while other features remain fixed.
