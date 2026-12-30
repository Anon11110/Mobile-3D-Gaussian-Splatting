#include "test_support.h"
#include "train_backward.h"
#include "train_buffers.h"
#include "train_forward.h"

// Track 1 (train-kernels-author): register finite-difference gradient verification tests
// across all 6 parameter groups (pos, logScale, quat, opacityLogit, shDC, shRest) and
// WaveActiveSum vs portable TGSM parity checks here.
