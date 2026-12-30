#include "test_support.h"
#include "train_densify.h"
#include "train_loss.h"
#include "train_optimizer.h"

// Track 2 (train-optim-author): register fused 3x3 SSIM + L1 + L2 gradient checks,
// FP16 (m, sqrt(v)) Adam unit tests, and 3-pass quantile pruning + compaction tests here.
