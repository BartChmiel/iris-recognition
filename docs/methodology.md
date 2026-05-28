# Project Methodology

## Goal

The goal of the project is to implement an iris-based biometric identification system. The system recognizes enrolled users and rejects people who are not enrolled.

The final variant includes:

- 100 enrolled users,
- 100 other people outside the system,
- separate images for enrollment, threshold validation, and final testing.

## Data

The experiment uses CASIA-Iris-Interval. A biometric class means one specific iris, for example `001_R` or `001_L`.

Data split:

- `enrollment` - images used to create templates for enrolled users,
- `validation` - images used to choose the Hamming distance threshold,
- `test` - images used only for the final performance evaluation.

Out-of-system people appear only in the `validation` and `test` parts. In the final split, enrolled users and out-of-system people are also disjoint at the physical person level.

## Segmentation

Segmentation localizes:

- the pupil,
- the outer iris boundary.

Low-level operations use OpenCV. The boundary selection logic is part of the project implementation: candidates are evaluated using intensity, radius, position, and geometric consistency.

## Normalization

The iris is transformed from a ring into a rectangle using Daugman's rubber sheet model:

```text
x(r, theta) = (1 - r) * x_pupil(theta) + r * x_iris(theta)
y(r, theta) = (1 - r) * y_pupil(theta) + r * y_iris(theta)
```

Here, `r` is the relative distance from the pupil to the iris boundary, and `theta` is the angle around the eye. The default normalized image size is `48 x 384`.

## Encoding

The normalized iris is filtered with a bank of Gabor filters. The sign of the filter response is converted into binary iris code bits. The code is extended with local ordinal texture comparisons in radial and angular directions.

A valid-bit mask is created in parallel. It excludes regions affected by reflections, image borders, and unreliable areas.

## Matching

Two codes are compared using masked Hamming distance:

```text
HD = number of different valid bits / number of compared valid bits
```

The comparison checks small horizontal shifts of the code, which partially compensates for eye or head rotation.

For codes from different irises, the expected Hamming distance is close to `0.5`. For codes from the same iris, the distance should be lower. Therefore, the decision threshold is selected using validation data.

## Decision

For each test image, the system:

1. creates an iris code,
2. compares it with all enrolled templates,
3. selects the nearest template,
4. accepts the user if the minimum distance does not exceed the threshold,
5. rejects the sample if the minimum distance is above the threshold.

## Evaluation

Reported metrics:

- `closed_set_accuracy` - correctness of the nearest-user decision for enrolled-user samples,
- `open_set_accuracy` - correctness of the identify/reject decision,
- `FAR` - false acceptance rate for out-of-system people,
- `FRR` - false rejection rate for enrolled users,
- `misidentification_rate` - rate of enrolled users assigned to the wrong class.

Generated plots:

- `far_frr.png` - influence of the threshold on FAR, FRR, and open-set accuracy,
- `distance_distribution_test.png` - minimum Hamming distance distributions for enrolled users and out-of-system people.
