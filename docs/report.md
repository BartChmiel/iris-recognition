# Iris Recognition

## 1. Project Goal

The goal of the project was to build an iris-based biometric identification system. The system recognizes enrolled users and rejects people who are not enrolled in the system.

The project implements an open-set identification scenario. This means that the system does not assume that every input sample must belong to one of the known classes. For an input image, the system can either identify an enrolled user or reject the sample.

## 2. Environment And Libraries

The project was implemented in Python. OpenCV, NumPy, Pandas, and Matplotlib were used for basic image processing and result analysis.

Basic image operations come from libraries, while the key system stages were implemented in the project:

- pupil and iris boundary selection,
- iris normalization to polar coordinates,
- binary iris code generation,
- unreliable-region masking,
- Hamming distance matching,
- decision threshold selection,
- user identification or out-of-system rejection.

## 3. Dataset

The experiment used CASIA-Iris-Interval. It contains grayscale iris images captured in controlled conditions.

One biometric class was defined as one specific iris, that is a combination of person identifier and eye side. For example, `001_R` and `001_L` are different biometric templates. In the final experiment, physical-person disjointness was also enforced: a person present in the enrolled-user set does not appear in the out-of-system set.

Data split:

- 100 biometric classes as enrolled users,
- 100 other physical people as out-of-system people,
- 3 images from each enrolled class for template creation,
- 1 image from each enrolled class for threshold validation,
- 1 image from each enrolled class for final testing,
- separate validation and test samples from out-of-system people.

Out-of-system people do not have any images in the enrollment part.

## 4. Algorithm

The project uses a classic iris recognition pipeline: segmentation, Daugman normalization, texture encoding, and Hamming distance matching.

### 4.1. Segmentation

For each image, the pupil and the outer iris boundary are detected. The pupil is found by analyzing dark regions with correction for light reflections. The iris boundary is estimated using a radial intensity profile and geometric constraints.

The goal of segmentation is to isolate the region that actually contains iris texture. This stage has the strongest influence on the quality of the whole system.

### 4.2. Normalization

The iris ring is unwrapped into a rectangle using Daugman's rubber sheet model:

```text
x(r, theta) = (1 - r) * x_pupil(theta) + r * x_iris(theta)
y(r, theta) = (1 - r) * y_pupil(theta) + r * y_iris(theta)
```

Normalization reduces the influence of pupil size, image scale, and eye position differences.

### 4.3. Encoding

The normalized image is filtered with a bank of Gabor filters. The sign of the filter responses creates the binary iris code. The code is additionally extended with local texture comparisons in the normalized image.

A valid-bit mask is created in parallel to reduce the influence of reflections, very dark areas, and unreliable iris regions.

### 4.4. Matching

Two codes are compared using masked Hamming distance:

```text
HD = number of different valid bits / number of compared valid bits
```

The comparison allows small horizontal shifts of the code. This partially compensates for eye rotation without rotating the input image.

### 4.5. Decision

For a test sample, the system selects the nearest enrolled template. If the minimum Hamming distance is less than or equal to the threshold, the sample is assigned to the nearest user. Otherwise, it is rejected as out-of-system.

The threshold is selected on the validation set and then applied to the test set without further tuning.

## 5. Results

The experiment is stored in:

```text
outputs/interval_100x100_final
```

Selected Hamming distance threshold: `0.405`.

| Metric | Validation | Test |
| --- | ---: | ---: |
| Closed-set accuracy | 89.0% | 89.0% |
| Open-set accuracy | 93.5% | 90.5% |
| FAR | 0.0% | 0.0% |
| FRR | 13.0% | 19.0% |
| Misidentification rate | 0.0% | 0.0% |

The required accuracy above 80% was achieved. On the final test set, the system reached 90.5% open-set accuracy with 100 enrolled users and 100 other physical people outside the system.

Additional plots were generated:

- `far_frr.png` - FAR, FRR, and accuracy as functions of the decision threshold,
- `distance_distribution_test.png` - minimum Hamming distance distribution for enrolled users and out-of-system people.

Intermediate images showing the algorithm stages were generated in `outputs/demo_pipeline`.

## 6. Conclusions

Segmentation quality had the largest influence on the result. Improving pupil and iris boundary localization significantly improved performance.

Open-set identification is harder than ordinary multiclass classification because the system must not only choose the nearest template, but also decide whether the sample should be rejected. Therefore, threshold analysis and FAR/FRR metrics are essential.

The achieved result shows that a classic algorithm based on segmentation, Daugman normalization, texture encoding, and Hamming distance can work effectively on a controlled iris image dataset.
